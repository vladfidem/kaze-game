pub mod effects;
pub mod palette;

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use kaze_core::{GameMode, SimEvent, Simulation, WorldSnapshot};
use winit::application::ApplicationHandler;
#[cfg(not(target_arch = "wasm32"))]
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
#[cfg(not(target_arch = "wasm32"))]
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::audio::AudioEngine;
use crate::haptics;
use crate::i18n::Locale;
use crate::input::{FixedStepper, InputController};
use crate::leaderboard::{
    compute_ema_markers, encode_base64, project_ema_markers, EmaMarker, LeaderboardState,
    ProjectedEma, RunSubmission, MAX_REPLAY_B64_CHARS,
};
use crate::meshes::math::Vec3;
use crate::meshes::{build_diorama_mesh, SceneMesh, Vertex3D};
use crate::storage::{
    current_utc_date, load_profile, route_seed, save_profile, PlayerProfile, RouteKind,
};
use crate::ui::{HudHandle, HudState, UiCommand};
use effects::VisualEffects;
use palette::srgb_rgb_to_color;

pub use palette::{srgb_to_linear, washi_clear_color, WASHI_CREAM_SRGB};

const INITIAL_VERTEX_CAPACITY: usize = 4096;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;

#[cfg(target_arch = "wasm32")]
const CANVAS_ID: &str = "kaze-canvas";

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SceneUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir_time: [f32; 4],
    pub sun_color_wet: [f32; 4],
    pub ambient_sky_night: [f32; 4],
    pub ambient_ground_fog: [f32; 4],
    pub fog_color_unused: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PostUniforms {
    pub params: [f32; 4],
}

struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    opaque_pipeline: wgpu::RenderPipeline,
    translucent_pipeline: wgpu::RenderPipeline,
    post_pipeline: wgpu::RenderPipeline,
    scene_uniform_buf: wgpu::Buffer,
    scene_bind_group: wgpu::BindGroup,
    post_uniform_buf: wgpu::Buffer,
    post_bind_group: wgpu::BindGroup,
    opaque_vertex_buf: wgpu::Buffer,
    opaque_capacity: usize,
    translucent_vertex_buf: wgpu::Buffer,
    translucent_capacity: usize,
    sample_count: u32,
    msaa_color_texture: Option<wgpu::Texture>,
    msaa_color_view: Option<wgpu::TextureView>,
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    mesh_scratch: SceneMesh,
    is_srgb: bool,
    configured: bool,
}

/// Caps device pixel ratio to avoid oversized render targets on 3x mobile screens.
pub fn clamp_dpr(raw_dpr: f64) -> f64 {
    if raw_dpr.is_finite() && raw_dpr > 0.0 {
        raw_dpr.min(2.0)
    } else {
        1.0
    }
}

#[cfg(target_arch = "wasm32")]
fn viewport_physical_size() -> Option<(u32, u32)> {
    let win = web_sys::window()?;
    let dpr = clamp_dpr(win.device_pixel_ratio());
    let width = win.inner_width().ok()?.as_f64()?;
    let height = win.inner_height().ok()?.as_f64()?;
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    Some(((width * dpr).round() as u32, (height * dpr).round() as u32))
}

#[cfg(target_arch = "wasm32")]
fn query_prefers_reduced_motion() -> bool {
    web_sys::window()
        .and_then(|w| w.match_media("(prefers-reduced-motion: reduce)").ok())
        .flatten()
        .map(|mq| mq.matches())
        .unwrap_or(false)
}

#[cfg(not(target_arch = "wasm32"))]
fn query_prefers_reduced_motion() -> bool {
    false
}

pub fn resolve_required_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    let base = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter_limits.clone());
    if base.check_limits(adapter_limits) {
        base
    } else {
        log::info!("adapter limits are below WebGL2 defaults; using adapter limits");
        adapter_limits.clone()
    }
}

fn initial_surface_size(window: &Window) -> (u32, u32) {
    #[cfg(target_arch = "wasm32")]
    if let Some(size) = viewport_physical_size() {
        return size;
    }

    let size = window.inner_size();
    (size.width, size.height)
}

fn create_vertex_buffer(device: &wgpu::Device, label: &str, capacity: usize) -> wgpu::Buffer {
    let byte_size = (capacity * std::mem::size_of::<Vertex3D>()) as wgpu::BufferAddress;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: byte_size.max(std::mem::size_of::<Vertex3D>() as wgpu::BufferAddress),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn choose_sample_count(adapter: &wgpu::Adapter, format: wgpu::TextureFormat) -> u32 {
    let color_flags = adapter.get_texture_format_features(format).flags;
    let depth_flags = adapter.get_texture_format_features(DEPTH_FORMAT).flags;
    let supports_4x = color_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
        && depth_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4);
    if supports_4x {
        4
    } else {
        1
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Interpolates dynamic world entities smoothly between consecutive simulation ticks
/// for jitter-free presentation across 60/120/144Hz monitors.
fn interpolate_snapshot(prev: &WorldSnapshot, curr: &WorldSnapshot, alpha: f32) -> WorldSnapshot {
    let t = alpha.clamp(0.0, 1.0);
    if prev.mode != curr.mode
        || curr.tick <= prev.tick
        || (curr.crane.x - prev.crane.x).abs() > 4.0
        || t >= 1.0
    {
        return curr.clone();
    }

    let mut out = curr.clone();
    out.crane.x = lerp(prev.crane.x, curr.crane.x, t);
    out.crane.y = lerp(prev.crane.y, curr.crane.y, t);
    out.crane.pitch = lerp(prev.crane.pitch, curr.crane.pitch, t);
    out.crane.wing_angle = lerp(prev.crane.wing_angle, curr.crane.wing_angle, t);

    for lantern in &mut out.lanterns {
        if let Some(p) = prev.lanterns.iter().find(|l| l.id == lantern.id) {
            lantern.angle = lerp(p.angle, lantern.angle, t);
            lantern.x = lerp(p.x, lantern.x, t);
            lantern.y = lerp(p.y, lantern.y, t);
        }
    }

    for bamboo in &mut out.bamboos {
        if let Some(p) = prev.bamboos.iter().find(|b| b.id == bamboo.id) {
            bamboo.sway_angle = lerp(p.sway_angle, bamboo.sway_angle, t);
        }
    }

    out
}

fn create_msaa_color_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    sample_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("kaze-msaa-color-texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sample_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("kaze-depth-texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

impl Renderer {
    async fn finish_init(
        window: Arc<Window>,
        surface: wgpu::Surface<'static>,
        adapter: wgpu::Adapter,
        label: &str,
    ) -> Result<Self, String> {
        let info = adapter.get_info();
        log::info!(
            "wgpu adapter selected ({label}): {} ({:?})",
            info.name,
            info.backend
        );

        if !adapter.is_surface_supported(&surface) {
            return Err(format!("adapter does not support surface ({label})"));
        }

        let limits = resolve_required_limits(&adapter.limits());
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("kaze-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::default(),
                },
                None,
            )
            .await
            .map_err(|err| format!("failed to request wgpu device ({label}): {err}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "surface reports no supported texture formats".to_string())?;

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo)
        };

        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let (width, height) = initial_surface_size(&window);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        let sample_count = choose_sample_count(&adapter, format);
        let configured = width > 0 && height > 0;
        let (msaa_color_texture, msaa_color_view, depth_texture, depth_view) = if configured {
            surface.configure(&device, &config);
            let (d_tex, d_view) = create_depth_target(&device, width, height, sample_count);
            if sample_count > 1 {
                let (m_tex, m_view) =
                    create_msaa_color_target(&device, format, width, height, sample_count);
                (Some(m_tex), Some(m_view), Some(d_tex), Some(d_view))
            } else {
                (None, None, Some(d_tex), Some(d_view))
            }
        } else {
            (None, None, None, None)
        };

        // --- Diorama 3D pipelines (opaque + translucent) ---
        let diorama_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kaze-diorama-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/diorama.wgsl").into()),
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kaze-scene-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let scene_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kaze-scene-uniforms"),
            size: std::mem::size_of::<SceneUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kaze-scene-bg"),
            layout: &scene_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniform_buf.as_entire_binding(),
            }],
        });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kaze-diorama-layout"),
            bind_group_layouts: &[&scene_bgl],
            push_constant_ranges: &[],
        });

        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kaze-diorama-opaque"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &diorama_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex3D::LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &diorama_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let translucent_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kaze-diorama-translucent"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &diorama_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex3D::LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &diorama_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // --- Washi paper grain post overlay pipeline (3-vertex full-screen tri, no VBO) ---
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kaze-washi-post-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/washi_post.wgsl").into()),
        });

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kaze-post-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let post_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kaze-post-uniforms"),
            size: std::mem::size_of::<PostUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let post_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kaze-post-bg"),
            layout: &post_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: post_uniform_buf.as_entire_binding(),
            }],
        });

        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kaze-post-layout"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });

        let post_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kaze-washi-post-pipeline"),
            layout: Some(&post_layout),
            vertex: wgpu::VertexState {
                module: &post_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let opaque_vertex_buf =
            create_vertex_buffer(&device, "kaze-opaque-vertices", INITIAL_VERTEX_CAPACITY);
        let translucent_vertex_buf = create_vertex_buffer(
            &device,
            "kaze-translucent-vertices",
            INITIAL_VERTEX_CAPACITY,
        );
        let is_srgb = format.is_srgb();

        log::info!(
            "wgpu diorama ready: {format:?} (srgb={is_srgb}), msaa={sample_count}x, {width}x{height}, configured={configured}"
        );

        Ok(Self {
            surface,
            device,
            queue,
            config,
            opaque_pipeline,
            translucent_pipeline,
            post_pipeline,
            scene_uniform_buf,
            scene_bind_group,
            post_uniform_buf,
            post_bind_group,
            opaque_vertex_buf,
            opaque_capacity: INITIAL_VERTEX_CAPACITY,
            translucent_vertex_buf,
            translucent_capacity: INITIAL_VERTEX_CAPACITY,
            sample_count,
            msaa_color_texture,
            msaa_color_view,
            depth_texture,
            depth_view,
            mesh_scratch: SceneMesh::default(),
            is_srgb,
            configured,
        })
    }

    async fn init_with_backends(
        window: Arc<Window>,
        backends: wgpu::Backends,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let surface = instance
            .create_surface(window.clone())
            .map_err(|err| format!("failed to create wgpu surface ({backends:?}): {err}"))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| format!("no compatible wgpu adapter found ({backends:?})"))?;

        Self::finish_init(window, surface, adapter, &format!("{backends:?}")).await
    }

    async fn new(window: Arc<Window>) -> Result<Self, String> {
        #[cfg(target_arch = "wasm32")]
        {
            // Probe WebGPU adapter with compatible_surface: None BEFORE calling
            // create_surface so #kaze-canvas is not locked to a WebGPU context
            // when navigator.gpu exists but requestAdapter() returns null.
            let webgpu_instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::BROWSER_WEBGPU,
                ..Default::default()
            });
            if let Some(adapter) = webgpu_instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
            {
                let surface = webgpu_instance
                    .create_surface(window.clone())
                    .map_err(|err| format!("failed to create WebGPU surface: {err}"))?;
                return Self::finish_init(window, surface, adapter, "WebGPU").await;
            }

            log::info!("no WebGPU adapter available; using WebGL2 backend");
            Self::init_with_backends(window, wgpu::Backends::GL).await
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::init_with_backends(window, wgpu::Backends::all()).await
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            self.config.width = width;
            self.config.height = height;
            self.msaa_color_texture = None;
            self.msaa_color_view = None;
            self.depth_texture = None;
            self.depth_view = None;
            self.configured = false;
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        let (d_tex, d_view) = create_depth_target(&self.device, width, height, self.sample_count);
        self.depth_texture = Some(d_tex);
        self.depth_view = Some(d_view);
        if self.sample_count > 1 {
            let (m_tex, m_view) = create_msaa_color_target(
                &self.device,
                self.config.format,
                width,
                height,
                self.sample_count,
            );
            self.msaa_color_texture = Some(m_tex);
            self.msaa_color_view = Some(m_view);
        } else {
            self.msaa_color_texture = None;
            self.msaa_color_view = None;
        }
        self.configured = true;
    }

    fn reconfigure(&mut self) {
        if self.config.width > 0 && self.config.height > 0 {
            self.resize(self.config.width, self.config.height);
        } else {
            self.msaa_color_texture = None;
            self.msaa_color_view = None;
            self.depth_texture = None;
            self.depth_view = None;
            self.configured = false;
        }
    }

    fn ensure_opaque_capacity(&mut self, needed: usize) {
        if needed <= self.opaque_capacity {
            return;
        }
        let mut next = self.opaque_capacity.max(INITIAL_VERTEX_CAPACITY);
        while next < needed {
            next = next.saturating_mul(2);
        }
        self.opaque_vertex_buf = create_vertex_buffer(&self.device, "kaze-opaque-vertices", next);
        self.opaque_capacity = next;
    }

    fn ensure_translucent_capacity(&mut self, needed: usize) {
        if needed <= self.translucent_capacity {
            return;
        }
        let mut next = self.translucent_capacity.max(INITIAL_VERTEX_CAPACITY);
        while next < needed {
            next = next.saturating_mul(2);
        }
        self.translucent_vertex_buf =
            create_vertex_buffer(&self.device, "kaze-translucent-vertices", next);
        self.translucent_capacity = next;
    }

    fn render(
        &mut self,
        snapshot: &WorldSnapshot,
        fx: &VisualEffects,
        ema_markers: &[EmaMarker],
    ) -> Result<Option<effects::CameraRig>, wgpu::SurfaceError> {
        if !self.configured || self.depth_view.is_none() {
            return Ok(None);
        }

        let rig = fx.camera_rig(self.config.width, self.config.height);
        let pal = fx.palette();
        build_diorama_mesh(
            snapshot,
            fx,
            &rig,
            ema_markers,
            self.is_srgb,
            &mut self.mesh_scratch,
        );

        if !self.mesh_scratch.opaque.is_empty() {
            self.ensure_opaque_capacity(self.mesh_scratch.opaque.len());
            self.queue.write_buffer(
                &self.opaque_vertex_buf,
                0,
                bytemuck::cast_slice(&self.mesh_scratch.opaque),
            );
        }
        if !self.mesh_scratch.translucent.is_empty() {
            self.ensure_translucent_capacity(self.mesh_scratch.translucent.len());
            self.queue.write_buffer(
                &self.translucent_vertex_buf,
                0,
                bytemuck::cast_slice(&self.mesh_scratch.translucent),
            );
        }

        let sun_dir = Vec3::from_array(pal.sun_dir).normalize();
        let sun_col = srgb_rgb_to_color(pal.sun_color, 1.0, self.is_srgb);
        let amb_sky = srgb_rgb_to_color(pal.ambient_sky, 1.0, self.is_srgb);
        let amb_ground = srgb_rgb_to_color(pal.ambient_ground, 1.0, self.is_srgb);
        let fog_col = srgb_rgb_to_color(pal.fog, 1.0, self.is_srgb);

        let scene_uniforms = SceneUniforms {
            view_proj: rig.view_proj.to_cols_array_2d(),
            sun_dir_time: [sun_dir.x, sun_dir.y, sun_dir.z, fx.time_s()],
            sun_color_wet: [sun_col[0], sun_col[1], sun_col[2], snapshot.wetness],
            ambient_sky_night: [amb_sky[0], amb_sky[1], amb_sky[2], pal.night_factor],
            ambient_ground_fog: [
                amb_ground[0],
                amb_ground[1],
                amb_ground[2],
                0.72 + pal.night_factor * 0.12,
            ],
            fog_color_unused: [fog_col[0], fog_col[1], fog_col[2], rig.eye.z],
        };
        self.queue.write_buffer(
            &self.scene_uniform_buf,
            0,
            bytemuck::bytes_of(&scene_uniforms),
        );

        let post_uniforms = PostUniforms {
            params: [
                fx.time_s(),
                pal.night_factor,
                if self.is_srgb { 1.0 } else { 0.0 },
                rig.aspect,
            ],
        };
        self.queue.write_buffer(
            &self.post_uniform_buf,
            0,
            bytemuck::bytes_of(&post_uniforms),
        );

        let output = self.surface.get_current_texture()?;
        let color_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = self.depth_view.as_ref().expect("depth view verified above");

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kaze-diorama-encoder"),
            });

        let clear_color = pal.clear_color(self.is_srgb);
        // Pass 1: 3D Diorama (MSAA render target resolved into surface view when 4x MSAA is enabled).
        {
            let (pass_view, resolve_target, store_op) = match self.msaa_color_view.as_ref() {
                Some(msaa_view) => (msaa_view, Some(&color_view), wgpu::StoreOp::Discard),
                None => (&color_view, None, wgpu::StoreOp::Store),
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kaze-diorama-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: pass_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: store_op,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            pass.set_bind_group(0, &self.scene_bind_group, &[]);

            if !self.mesh_scratch.opaque.is_empty() {
                let bytes = (self.mesh_scratch.opaque.len() * std::mem::size_of::<Vertex3D>())
                    as wgpu::BufferAddress;
                pass.set_pipeline(&self.opaque_pipeline);
                pass.set_vertex_buffer(0, self.opaque_vertex_buf.slice(0..bytes));
                pass.draw(0..self.mesh_scratch.opaque.len() as u32, 0..1);
            }

            if !self.mesh_scratch.translucent.is_empty() {
                let bytes = (self.mesh_scratch.translucent.len() * std::mem::size_of::<Vertex3D>())
                    as wgpu::BufferAddress;
                pass.set_pipeline(&self.translucent_pipeline);
                pass.set_vertex_buffer(0, self.translucent_vertex_buf.slice(0..bytes));
                pass.draw(0..self.mesh_scratch.translucent.len() as u32, 0..1);
            }
        }

        // Pass 2: Full-screen subtle washi paper fiber grain & warm vignette overlay.
        {
            let mut post_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kaze-washi-post-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            post_pass.set_pipeline(&self.post_pipeline);
            post_pass.set_bind_group(0, &self.post_bind_group, &[]);
            post_pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(Some(rig))
    }
}

struct MonotonicClock {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl MonotonicClock {
    fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    fn now_ms(&self) -> f64 {
        #[cfg(target_arch = "wasm32")]
        {
            web_sys::window()
                .and_then(|w| w.performance())
                .map(|p| p.now())
                .unwrap_or(0.0)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_secs_f64() * 1000.0
        }
    }
}

enum AppEvent {
    RendererReady(Result<Renderer, String>),
}

struct App {
    proxy: EventLoopProxy<AppEvent>,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    hud: Option<HudHandle>,
    initializing: bool,
    sim: Simulation,
    prev_snapshot: WorldSnapshot,
    fx: VisualEffects,
    audio: AudioEngine,
    frame_events: Vec<SimEvent>,
    last_frame_ms: Option<f64>,
    mode: GameMode,
    route: RouteKind,
    today_utc: String,
    run_counter: u64,
    run_recorded: bool,
    run_submitted: bool,
    zen_ticks_unsaved: u64,
    seed: u64,
    locale: Locale,
    profile: PlayerProfile,
    leaderboard: LeaderboardState,
    leaderboard_open: bool,
    paused_before_lb: bool,
    ema_markers: Vec<EmaMarker>,
    projected_ema: Vec<ProjectedEma>,
    paused: bool,
    input: InputController,
    stepper: FixedStepper,
    clock: MonotonicClock,
}

impl App {
    fn new(proxy: EventLoopProxy<AppEvent>) -> Self {
        #[cfg(target_arch = "wasm32")]
        let locale = crate::i18n::detect_browser_locale();
        #[cfg(not(target_arch = "wasm32"))]
        let locale = Locale::En;

        let reduced_motion = query_prefers_reduced_motion();
        let today_utc = current_utc_date();
        let mut profile = load_profile();
        profile.rollover_daily(&today_utc);
        let leaderboard = LeaderboardState::new();

        let mode = GameMode::Classic;
        let route = RouteKind::Endless;
        let run_counter = 0u64;
        let seed = route_seed(route, &today_utc, run_counter);
        let sim = Simulation::new(seed, mode);
        let prev_snapshot = sim.snapshot();
        let mut fx = VisualEffects::new(reduced_motion);
        fx.reset(&prev_snapshot);

        Self {
            proxy,
            window: None,
            renderer: None,
            hud: None,
            initializing: false,
            sim,
            prev_snapshot,
            fx,
            audio: AudioEngine::new(),
            frame_events: Vec::with_capacity(16),
            last_frame_ms: None,
            mode,
            route,
            today_utc,
            run_counter,
            run_recorded: false,
            run_submitted: false,
            zen_ticks_unsaved: 0,
            seed,
            locale,
            profile,
            leaderboard,
            leaderboard_open: false,
            paused_before_lb: false,
            ema_markers: Vec::new(),
            projected_ema: Vec::new(),
            paused: false,
            input: InputController::new(),
            stepper: FixedStepper::new(),
            clock: MonotonicClock::new(),
        }
    }

    fn flush_zen_progress(&mut self) {
        if self.mode != GameMode::Zen || self.run_recorded {
            return;
        }
        let snap = self.sim.snapshot();
        if snap.stats.gates_passed > 0 || snap.stats.distance >= 1.0 || self.zen_ticks_unsaved > 0 {
            self.profile.record_run(
                GameMode::Zen,
                false,
                &self.today_utc,
                &snap.stats,
                snap.score,
            );
            self.profile.record_zen_ticks(self.zen_ticks_unsaved);
            self.zen_ticks_unsaved = 0;
            self.run_recorded = true;
            save_profile(&self.profile);
        }
    }

    fn maybe_submit_classic_run(&mut self, snapshot: &WorldSnapshot) {
        if self.run_submitted || snapshot.mode != GameMode::Classic || snapshot.active {
            return;
        }
        if snapshot.score == 0 || self.leaderboard.api_base_url.is_none() {
            return;
        }
        let Some(player_name) = self.profile.name.clone() else {
            return;
        };
        let replay_b64 = {
            let encoded = encode_base64(&self.sim.replay_log().encode_bytes());
            if encoded.len() <= MAX_REPLAY_B64_CHARS {
                Some(encoded)
            } else {
                None
            }
        };
        let is_daily = self.route == RouteKind::Daily;
        let submission = RunSubmission {
            mode: "classic".to_string(),
            player_name,
            route_type: self.route.as_str().to_string(),
            route_date: if is_daily {
                Some(self.today_utc.clone())
            } else {
                None
            },
            seed: self.seed.to_string(),
            score: snapshot.score,
            clean_gates: snapshot.stats.clean_passes,
            best_streak: snapshot.stats.best_streak,
            distance: snapshot.stats.distance,
            max_speed: snapshot.stats.max_speed,
            elapsed_ticks: snapshot.tick,
            replay_b64,
        };
        self.run_submitted = true;
        self.leaderboard.submit_run(submission);
    }

    fn restart(&mut self, mode: GameMode) {
        self.flush_zen_progress();
        self.today_utc = current_utc_date();
        self.profile.rollover_daily(&self.today_utc);
        self.mode = mode;
        self.run_counter = self.run_counter.wrapping_add(1);
        self.seed = if self.mode == GameMode::Classic {
            route_seed(self.route, &self.today_utc, self.run_counter)
        } else {
            route_seed(RouteKind::Endless, &self.today_utc, self.run_counter)
        };
        self.sim.reset(self.seed, self.mode);
        let snap = self.sim.snapshot();
        self.prev_snapshot = snap.clone();
        self.fx.reset(&snap);
        self.run_recorded = false;
        self.run_submitted = false;
        self.zen_ticks_unsaved = 0;
        self.paused = false;
        self.leaderboard_open = false;
        self.paused_before_lb = false;
        self.audio.set_paused(false);
        self.input.reset();
        self.stepper.reset();
        self.last_frame_ms = None;
    }

    fn toggle_mode(&mut self) {
        let next = match self.mode {
            GameMode::Classic => GameMode::Zen,
            GameMode::Zen => GameMode::Classic,
        };
        self.restart(next);
    }

    fn toggle_route(&mut self) {
        if self.mode != GameMode::Classic {
            return;
        }
        self.route = self.route.toggle();
        self.restart(GameMode::Classic);
    }

    fn open_leaderboard(&mut self) {
        if self.leaderboard_open {
            return;
        }
        self.today_utc = current_utc_date();
        self.profile.rollover_daily(&self.today_utc);
        self.paused_before_lb = self.paused;
        self.leaderboard_open = true;
        self.paused = true;
        self.audio.set_paused(true);
        self.input.reset();
        self.stepper.reset();
        self.last_frame_ms = None;
        self.leaderboard
            .request_refresh(self.leaderboard.tab, &self.today_utc);
    }

    fn close_leaderboard(&mut self) {
        if !self.leaderboard_open {
            return;
        }
        self.leaderboard_open = false;
        self.paused = self.paused_before_lb;
        self.audio.set_paused(self.paused);
        self.input.reset();
        self.stepper.reset();
        self.last_frame_ms = None;
    }

    fn toggle_pause(&mut self) {
        if self.leaderboard_open {
            self.close_leaderboard();
            return;
        }
        if !self.sim.snapshot().active {
            return;
        }
        self.paused = !self.paused;
        self.audio.set_paused(self.paused);
        self.input.reset();
        self.stepper.reset();
        self.last_frame_ms = None;
    }

    fn toggle_locale(&mut self) {
        self.locale = self.locale.toggle();
        if let Some(hud) = &self.hud {
            hud.persist_locale(self.locale);
        }
    }

    fn drain_ui_commands(&mut self) {
        let commands = self
            .hud
            .as_ref()
            .map(HudHandle::drain_commands)
            .unwrap_or_default();
        let now_ms = self.clock.now_ms();
        for cmd in commands {
            match cmd {
                UiCommand::ToggleMute => {
                    self.audio.unlock_on_gesture();
                    self.audio.toggle_mute();
                }
                UiCommand::ToggleMode => {
                    self.audio.unlock_on_gesture();
                    self.toggle_mode();
                }
                UiCommand::ToggleRoute => {
                    self.audio.unlock_on_gesture();
                    self.toggle_route();
                }
                UiCommand::ToggleLocale => {
                    self.audio.unlock_on_gesture();
                    self.toggle_locale();
                }
                UiCommand::TogglePause => {
                    self.audio.unlock_on_gesture();
                    self.toggle_pause();
                }
                UiCommand::OpenLeaderboard => {
                    self.audio.unlock_on_gesture();
                    self.open_leaderboard();
                }
                UiCommand::CloseLeaderboard => {
                    self.close_leaderboard();
                }
                UiCommand::SelectLeaderboardTab(tab) => {
                    self.leaderboard.set_tab(tab);
                    self.leaderboard.request_refresh(tab, &self.today_utc);
                }
                UiCommand::SavePlayerName(raw) => {
                    if self.profile.set_name(&raw).is_some() {
                        save_profile(&self.profile);
                        let snap = self.sim.snapshot();
                        self.maybe_submit_classic_run(&snap);
                    }
                }
                UiCommand::DismissNamePrompt => {
                    self.profile.dismiss_name_prompt();
                    save_profile(&self.profile);
                }
                UiCommand::Restart => {
                    self.audio.unlock_on_gesture();
                    self.restart(self.mode);
                }
                UiCommand::RestartIfInactive => {
                    if !self.leaderboard_open && !self.sim.snapshot().active {
                        self.audio.unlock_on_gesture();
                        self.restart(self.mode);
                    }
                }
                UiCommand::FlapPress => {
                    if self.leaderboard_open {
                        continue;
                    }
                    self.audio.unlock_on_gesture();
                    if !self.sim.snapshot().active {
                        self.restart(self.mode);
                    } else if !self.paused {
                        self.input.press(now_ms);
                    }
                }
                UiCommand::FlapRelease => self.input.release(),
                UiCommand::VisibilityHidden => {
                    self.input.reset();
                    self.stepper.reset();
                    self.last_frame_ms = None;
                    self.audio.set_paused(true);
                }
            }
        }
    }

    fn build_window_attributes(&self) -> WindowAttributes {
        let attrs = Window::default_attributes().with_title(self.locale.strings().title);

        #[cfg(not(target_arch = "wasm32"))]
        let attrs = attrs.with_inner_size(LogicalSize::new(1280.0, 720.0));

        #[cfg(target_arch = "wasm32")]
        let attrs = {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;

            let canvas = web_sys::window()
                .and_then(|w| w.document())
                .and_then(|d| d.get_element_by_id(CANVAS_ID))
                .and_then(|el| el.dyn_into::<web_sys::HtmlCanvasElement>().ok());

            if canvas.is_none() {
                log::warn!("canvas element #{CANVAS_ID} not found; falling back to new canvas");
            }
            attrs.with_canvas(canvas)
        };

        attrs
    }
}

impl ApplicationHandler<AppEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let window = match event_loop.create_window(self.build_window_attributes()) {
            Ok(window) => Arc::new(window),
            Err(err) => {
                log::error!("failed to create window: {err}");
                event_loop.exit();
                return;
            }
        };

        self.window = Some(window.clone());
        self.hud = HudHandle::attach();

        if self.initializing || self.renderer.is_some() {
            return;
        }
        self.initializing = true;

        #[cfg(target_arch = "wasm32")]
        {
            let proxy = self.proxy.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let result = Renderer::new(window).await;
                let _ = proxy.send_event(AppEvent::RendererReady(result));
            });
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let result = pollster::block_on(Renderer::new(window));
            let _ = self.proxy.send_event(AppEvent::RendererReady(result));
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: AppEvent) {
        match event {
            AppEvent::RendererReady(Ok(mut renderer)) => {
                self.initializing = false;
                if let Some(window) = &self.window {
                    let (width, height) = initial_surface_size(window);
                    renderer.resize(width, height);
                    window.request_redraw();
                }
                self.stepper.reset();
                self.last_frame_ms = None;
                self.renderer = Some(renderer);
            }
            AppEvent::RendererReady(Err(err)) => {
                self.initializing = false;
                log::error!("renderer initialization failed: {err}");
                event_loop.exit();
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if self.renderer.is_some() {
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => {
                self.input.reset();
                self.stepper.reset();
                self.last_frame_ms = None;
                self.audio.set_paused(true);
            }
            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                }
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                match event.state {
                    ElementState::Pressed if !event.repeat => {
                        self.audio.unlock_on_gesture();
                        match code {
                            KeyCode::Space | KeyCode::ArrowUp | KeyCode::KeyW => {
                                if !self.sim.snapshot().active && code == KeyCode::Space {
                                    self.restart(self.mode);
                                } else if !self.paused {
                                    self.input.press(self.clock.now_ms());
                                }
                            }
                            KeyCode::KeyP | KeyCode::Escape => self.toggle_pause(),
                            KeyCode::KeyR => self.restart(self.mode),
                            KeyCode::Enter => {
                                if !self.sim.snapshot().active {
                                    self.restart(self.mode);
                                }
                            }
                            KeyCode::KeyM => self.toggle_mode(),
                            _ => {}
                        }
                    }
                    ElementState::Released => {
                        if matches!(code, KeyCode::Space | KeyCode::ArrowUp | KeyCode::KeyW) {
                            self.input.release();
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => match state {
                ElementState::Pressed => {
                    if !self.leaderboard_open && !self.paused && self.sim.snapshot().active {
                        self.audio.unlock_on_gesture();
                        self.input.press(self.clock.now_ms());
                    }
                }
                ElementState::Released => self.input.release(),
            },
            WindowEvent::Touch(touch) => match touch.phase {
                TouchPhase::Started => {
                    if !self.leaderboard_open && !self.paused && self.sim.snapshot().active {
                        self.audio.unlock_on_gesture();
                        self.input.press(self.clock.now_ms());
                    }
                }
                TouchPhase::Ended | TouchPhase::Cancelled => self.input.release(),
                TouchPhase::Moved => {}
            },
            WindowEvent::RedrawRequested => {
                self.drain_ui_commands();
                self.leaderboard.poll_outcomes(&self.today_utc);
                self.fx.set_reduced_motion(query_prefers_reduced_motion());

                let now_ms = self.clock.now_ms();
                let frame_dt_s = match self.last_frame_ms.replace(now_ms) {
                    Some(prev) => ((now_ms - prev) / 1000.0).clamp(0.0, 0.05) as f32,
                    None => 0.0,
                };

                self.frame_events.clear();
                let ticks = self.stepper.tick_at(now_ms / 1000.0);
                if !self.paused {
                    for _ in 0..ticks {
                        self.prev_snapshot = self.sim.snapshot();
                        let input = self.input.next_input(now_ms);
                        let evs = self.sim.step(input);
                        self.frame_events.extend(evs);
                        if self.mode == GameMode::Zen {
                            self.zen_ticks_unsaved = self.zen_ticks_unsaved.saturating_add(1);
                        }
                    }
                }

                let snapshot = self.sim.snapshot();
                if snapshot.mode == GameMode::Classic && !snapshot.active && !self.run_recorded {
                    self.run_recorded = true;
                    let is_daily = self.route == RouteKind::Daily;
                    self.profile.record_run(
                        GameMode::Classic,
                        is_daily,
                        &self.today_utc,
                        &snapshot.stats,
                        snapshot.score,
                    );
                    save_profile(&self.profile);
                    self.maybe_submit_classic_run(&snapshot);
                }

                if !self.paused {
                    self.fx.update(&snapshot, &self.frame_events, frame_dt_s);
                    haptics::trigger_haptics(&self.frame_events, self.fx.reduced_motion());
                }
                self.audio
                    .update(&snapshot, &self.frame_events, self.paused);

                let render_snapshot = if self.paused || !snapshot.active {
                    snapshot.clone()
                } else {
                    interpolate_snapshot(&self.prev_snapshot, &snapshot, self.stepper.alpha())
                };

                self.ema_markers = compute_ema_markers(
                    &render_snapshot,
                    &self.profile,
                    self.route,
                    &self.today_utc,
                    self.leaderboard.entries_for_route(self.route),
                    self.locale.strings().your_best_marker,
                );

                let mut active_rig = None;
                if let Some(renderer) = &mut self.renderer {
                    match renderer.render(&render_snapshot, &self.fx, &self.ema_markers) {
                        Ok(rig) => active_rig = rig,
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            if let Some(window) = &self.window {
                                let size = window.inner_size();
                                renderer.resize(size.width, size.height);
                            } else {
                                renderer.reconfigure();
                            }
                        }
                        Err(wgpu::SurfaceError::Timeout) => {
                            log::warn!("surface frame timed out");
                        }
                        Err(wgpu::SurfaceError::OutOfMemory) => {
                            log::error!("surface out of memory");
                            event_loop.exit();
                        }
                        Err(wgpu::SurfaceError::Other) => {
                            log::warn!("surface error occurred; reconfiguring");
                            renderer.reconfigure();
                        }
                    }
                }

                if let Some(rig) = active_rig {
                    self.projected_ema =
                        project_ema_markers(&self.ema_markers, &rig, self.fx.time_s());
                } else {
                    self.projected_ema.clear();
                }

                if let Some(hud) = &self.hud {
                    let display_entries = self.leaderboard.display_entries(
                        &self.profile,
                        &self.today_utc,
                        self.locale.strings().your_best_marker,
                    );
                    hud.sync(&HudState {
                        snapshot: &snapshot,
                        locale: self.locale,
                        route: self.route,
                        today_utc: &self.today_utc,
                        profile: &self.profile,
                        paused: self.paused,
                        muted: self.audio.is_muted(),
                        audio_unlocked: self.audio.is_unlocked(),
                        reduced_motion: self.fx.reduced_motion(),
                        leaderboard_open: self.leaderboard_open,
                        leaderboard_tab: self.leaderboard.tab,
                        leaderboard_offline: self.leaderboard.offline,
                        leaderboard_entries: &display_entries,
                        ema_count: self.ema_markers.len(),
                        projected_ema: &self.projected_ema,
                    });
                }
            }
            _ => {}
        }
    }
}

pub fn run() -> Result<(), String> {
    let event_loop = EventLoop::<AppEvent>::with_user_event()
        .build()
        .map_err(|err| format!("failed to build event loop: {err}"))?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let proxy = event_loop.create_proxy();
    let app = App::new(proxy);

    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::EventLoopExtWebSys;
        event_loop.spawn_app(app);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut app = app;
        event_loop
            .run_app(&mut app)
            .map_err(|err| format!("event loop error: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_dpr_caps_at_two_and_handles_invalid_values() {
        assert_eq!(clamp_dpr(1.0), 1.0);
        assert_eq!(clamp_dpr(1.5), 1.5);
        assert_eq!(clamp_dpr(2.0), 2.0);
        assert_eq!(clamp_dpr(3.0), 2.0);
        assert_eq!(clamp_dpr(4.2), 2.0);
        assert_eq!(clamp_dpr(0.0), 1.0);
        assert_eq!(clamp_dpr(-2.0), 1.0);
        assert_eq!(clamp_dpr(f64::NAN), 1.0);
        assert_eq!(clamp_dpr(f64::INFINITY), 1.0);
    }

    #[test]
    fn uniform_structs_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<SceneUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<SceneUniforms>(), 144);
        assert_eq!(std::mem::size_of::<PostUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<PostUniforms>(), 16);
    }

    #[test]
    fn resolve_required_limits_handles_swiftshader_max_color_attachments() {
        let mut swiftshader = wgpu::Limits::downlevel_webgl2_defaults();
        swiftshader.max_color_attachments = 6;
        let resolved = resolve_required_limits(&swiftshader);
        assert!(resolved.check_limits(&swiftshader));
        assert_eq!(resolved.max_color_attachments, 6);

        let capable = wgpu::Limits::default();
        let resolved_capable = resolve_required_limits(&capable);
        assert!(resolved_capable.check_limits(&capable));
        assert_eq!(
            resolved_capable.max_texture_dimension_2d,
            capable.max_texture_dimension_2d
        );
    }

    #[test]
    fn interpolate_snapshot_blends_crane_lantern_and_bamboo_by_id() {
        let mut sim = Simulation::new(42, GameMode::Zen);
        sim.step(kaze_core::InputState::default());
        let prev = sim.snapshot();
        sim.step(kaze_core::InputState {
            pressed: false,
            flap_triggered: true,
        });
        let curr = sim.snapshot();

        let mid = interpolate_snapshot(&prev, &curr, 0.5);
        assert!(mid.crane.x > prev.crane.x && mid.crane.x < curr.crane.x);
        let expected_y = (prev.crane.y + curr.crane.y) * 0.5;
        assert!((mid.crane.y - expected_y).abs() < 1e-5);
        let expected_pitch = (prev.crane.pitch + curr.crane.pitch) * 0.5;
        assert!((mid.crane.pitch - expected_pitch).abs() < 1e-5);
        let expected_wing = (prev.crane.wing_angle + curr.crane.wing_angle) * 0.5;
        assert!((mid.crane.wing_angle - expected_wing).abs() < 1e-5);

        // Endpoints match cleanly.
        assert_eq!(
            interpolate_snapshot(&prev, &curr, 0.0).crane.x,
            prev.crane.x
        );
        assert_eq!(
            interpolate_snapshot(&prev, &curr, 1.0).crane.x,
            curr.crane.x
        );
    }
}
