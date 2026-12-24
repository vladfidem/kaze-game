pub mod effects;
pub mod ema_texture;
pub mod palette;

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use kaze_core::{DayPhase, GameMode, SimEvent, Simulation, WorldSnapshot};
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
    compute_ema_markers, encode_base64, EmaMarker, LeaderboardState, RunSubmission,
    MAX_REPLAY_B64_CHARS,
};
use crate::meshes::math::Vec3;
use crate::meshes::{build_diorama_mesh, EmaVertex, SceneMesh, Vertex3D};
use crate::storage::{
    current_utc_date, load_profile, route_seed, save_profile, PlayerProfile, RouteKind,
};
use crate::ui::{HudHandle, HudState, UiCommand};
use effects::VisualEffects;
use ema_texture::EmaTextureCache;
use palette::{celestial_state, srgb_rgb_to_color};

pub use palette::{srgb_to_linear, washi_clear_color, WASHI_CREAM_SRGB};

const INITIAL_VERTEX_CAPACITY: usize = 4096;
const INITIAL_WATER_CAPACITY: usize = 256;
const INITIAL_EMA_CAPACITY: usize = 48;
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
    pub fog_color_clip: [f32; 4],
    pub camera_pos_phase: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WaterUniforms {
    pub refl_view_proj: [[f32; 4]; 4],
    pub celestial_info: [f32; 4],
    pub highlight_color_srgb: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PostUniforms {
    pub params: [f32; 4],
    pub sun_uv_ray: [f32; 4],
    pub grade_tint: [f32; 4],
}

struct OffscreenTargets {
    _refl_color_texture: wgpu::Texture,
    refl_color_view: wgpu::TextureView,
    _refl_depth_texture: wgpu::Texture,
    refl_depth_view: wgpu::TextureView,
    _msaa_color_texture: Option<wgpu::Texture>,
    msaa_color_view: Option<wgpu::TextureView>,
    _scene_resolve_texture: wgpu::Texture,
    scene_resolve_view: wgpu::TextureView,
    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    water_bind_group: wgpu::BindGroup,
    post_bind_group: wgpu::BindGroup,
}

struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    refl_opaque_pipeline: wgpu::RenderPipeline,
    refl_translucent_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    ema_pipeline: wgpu::RenderPipeline,
    translucent_pipeline: wgpu::RenderPipeline,
    post_pipeline: wgpu::RenderPipeline,
    refl_scene_uniform_buf: wgpu::Buffer,
    refl_scene_bind_group: wgpu::BindGroup,
    scene_uniform_buf: wgpu::Buffer,
    scene_bind_group: wgpu::BindGroup,
    water_bgl: wgpu::BindGroupLayout,
    water_uniform_buf: wgpu::Buffer,
    refl_sampler: wgpu::Sampler,
    post_bgl: wgpu::BindGroupLayout,
    post_uniform_buf: wgpu::Buffer,
    scene_sampler: wgpu::Sampler,
    ema_cache: EmaTextureCache,
    opaque_vertex_buf: wgpu::Buffer,
    opaque_capacity: usize,
    water_vertex_buf: wgpu::Buffer,
    water_capacity: usize,
    translucent_vertex_buf: wgpu::Buffer,
    translucent_capacity: usize,
    ema_vertex_buf: wgpu::Buffer,
    ema_capacity: usize,
    ema_vertex_scratch: Vec<EmaVertex>,
    ema_bind_group_scratch: Vec<wgpu::BindGroup>,
    sample_count: u32,
    targets: Option<OffscreenTargets>,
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

fn create_vertex_buffer<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    capacity: usize,
) -> wgpu::Buffer {
    let elem_size = std::mem::size_of::<T>().max(1);
    let byte_size = (capacity.max(1) * elem_size) as wgpu::BufferAddress;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: byte_size,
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

fn create_linear_clamp_sampler(device: &wgpu::Device, label: &str) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    })
}

fn create_color_target(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    sample_count: u32,
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_depth_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    sample_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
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

#[allow(clippy::too_many_arguments)]
fn create_offscreen_targets(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    sample_count: u32,
    water_bgl: &wgpu::BindGroupLayout,
    refl_sampler: &wgpu::Sampler,
    water_uniform_buf: &wgpu::Buffer,
    post_bgl: &wgpu::BindGroupLayout,
    scene_sampler: &wgpu::Sampler,
    post_uniform_buf: &wgpu::Buffer,
) -> OffscreenTargets {
    let refl_w = (width / 2).max(1);
    let refl_h = (height / 2).max(1);
    let (refl_color_texture, refl_color_view) = create_color_target(
        device,
        "kaze-refl-color-texture",
        format,
        refl_w,
        refl_h,
        1,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (refl_depth_texture, refl_depth_view) =
        create_depth_target(device, "kaze-refl-depth-texture", refl_w, refl_h, 1);

    let (scene_resolve_texture, scene_resolve_view) = create_color_target(
        device,
        "kaze-scene-resolve-texture",
        format,
        width,
        height,
        1,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (depth_texture, depth_view) =
        create_depth_target(device, "kaze-depth-texture", width, height, sample_count);
    let (msaa_color_texture, msaa_color_view) = if sample_count > 1 {
        let (tex, view) = create_color_target(
            device,
            "kaze-msaa-color-texture",
            format,
            width,
            height,
            sample_count,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        (Some(tex), Some(view))
    } else {
        (None, None)
    };

    let water_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("kaze-water-bg"),
        layout: water_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&refl_color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(refl_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: water_uniform_buf.as_entire_binding(),
            },
        ],
    });

    let post_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("kaze-post-bg"),
        layout: post_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&scene_resolve_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(scene_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: post_uniform_buf.as_entire_binding(),
            },
        ],
    });

    OffscreenTargets {
        _refl_color_texture: refl_color_texture,
        refl_color_view,
        _refl_depth_texture: refl_depth_texture,
        refl_depth_view,
        _msaa_color_texture: msaa_color_texture,
        msaa_color_view,
        _scene_resolve_texture: scene_resolve_texture,
        scene_resolve_view,
        _depth_texture: depth_texture,
        depth_view,
        water_bind_group,
        post_bind_group,
    }
}

#[allow(clippy::too_many_arguments)]
fn create_diorama_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    sample_count: u32,
    depth_write_enabled: bool,
    blend: wgpu::BlendState,
    vertex_layout: wgpu::VertexBufferLayout<'static>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[vertex_layout],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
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
            depth_write_enabled,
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
    })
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
        if configured {
            surface.configure(&device, &config);
        }

        // --- Shared scene uniform layout + reflection/main buffers ---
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

        let refl_scene_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kaze-refl-scene-uniforms"),
            size: std::mem::size_of::<SceneUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let refl_scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kaze-refl-scene-bg"),
            layout: &scene_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: refl_scene_uniform_buf.as_entire_binding(),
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

        // --- Diorama 3D pipelines (half-res reflection + main MSAA diorama) ---
        let diorama_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kaze-diorama-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/diorama.wgsl").into()),
        });

        let refl_opaque_pipeline = create_diorama_pipeline(
            &device,
            "kaze-refl-opaque",
            &scene_layout,
            &diorama_shader,
            format,
            1,
            true,
            wgpu::BlendState::REPLACE,
            Vertex3D::LAYOUT,
        );
        let refl_translucent_pipeline = create_diorama_pipeline(
            &device,
            "kaze-refl-translucent",
            &scene_layout,
            &diorama_shader,
            format,
            1,
            false,
            wgpu::BlendState::ALPHA_BLENDING,
            Vertex3D::LAYOUT,
        );
        let opaque_pipeline = create_diorama_pipeline(
            &device,
            "kaze-diorama-opaque",
            &scene_layout,
            &diorama_shader,
            format,
            sample_count,
            true,
            wgpu::BlendState::REPLACE,
            Vertex3D::LAYOUT,
        );
        let translucent_pipeline = create_diorama_pipeline(
            &device,
            "kaze-diorama-translucent",
            &scene_layout,
            &diorama_shader,
            format,
            sample_count,
            false,
            wgpu::BlendState::ALPHA_BLENDING,
            Vertex3D::LAYOUT,
        );

        // --- Planar-reflective pond water pipeline ---
        let water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kaze-water-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/water.wgsl").into()),
        });
        let water_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kaze-water-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let water_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kaze-water-uniforms"),
            size: std::mem::size_of::<WaterUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let water_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kaze-water-layout"),
            bind_group_layouts: &[&scene_bgl, &water_bgl],
            push_constant_ranges: &[],
        });
        let water_pipeline = create_diorama_pipeline(
            &device,
            "kaze-water-pipeline",
            &water_layout,
            &water_shader,
            format,
            sample_count,
            true,
            wgpu::BlendState::REPLACE,
            Vertex3D::LAYOUT,
        );

        // --- Textured cedar ema plaque pipeline ---
        let ema_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kaze-ema-plaque-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/ema_plaque.wgsl").into()),
        });
        let ema_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kaze-ema-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let ema_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kaze-ema-layout"),
            bind_group_layouts: &[&scene_bgl, &ema_bgl],
            push_constant_ranges: &[],
        });
        let ema_pipeline = create_diorama_pipeline(
            &device,
            "kaze-ema-pipeline",
            &ema_layout,
            &ema_shader,
            format,
            sample_count,
            true,
            wgpu::BlendState::REPLACE,
            EmaVertex::LAYOUT,
        );
        let ema_cache = EmaTextureCache::new(&device, ema_bgl);

        // --- Full-screen filmic grading, god-rays, and washi paper grain post pipeline ---
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kaze-washi-post-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/washi_post.wgsl").into()),
        });

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kaze-post-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let post_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kaze-post-uniforms"),
            size: std::mem::size_of::<PostUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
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
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let refl_sampler = create_linear_clamp_sampler(&device, "kaze-refl-sampler");
        let scene_sampler = create_linear_clamp_sampler(&device, "kaze-scene-sampler");
        let targets = if configured {
            Some(create_offscreen_targets(
                &device,
                format,
                width,
                height,
                sample_count,
                &water_bgl,
                &refl_sampler,
                &water_uniform_buf,
                &post_bgl,
                &scene_sampler,
                &post_uniform_buf,
            ))
        } else {
            None
        };

        let opaque_vertex_buf = create_vertex_buffer::<Vertex3D>(
            &device,
            "kaze-opaque-vertices",
            INITIAL_VERTEX_CAPACITY,
        );
        let water_vertex_buf = create_vertex_buffer::<Vertex3D>(
            &device,
            "kaze-water-vertices",
            INITIAL_WATER_CAPACITY,
        );
        let translucent_vertex_buf = create_vertex_buffer::<Vertex3D>(
            &device,
            "kaze-translucent-vertices",
            INITIAL_VERTEX_CAPACITY,
        );
        let ema_vertex_buf =
            create_vertex_buffer::<EmaVertex>(&device, "kaze-ema-vertices", INITIAL_EMA_CAPACITY);
        let is_srgb = format.is_srgb();

        log::info!(
            "wgpu diorama ready: {format:?} (srgb={is_srgb}), msaa={sample_count}x, {width}x{height}, configured={configured}"
        );

        Ok(Self {
            surface,
            device,
            queue,
            config,
            refl_opaque_pipeline,
            refl_translucent_pipeline,
            opaque_pipeline,
            water_pipeline,
            ema_pipeline,
            translucent_pipeline,
            post_pipeline,
            refl_scene_uniform_buf,
            refl_scene_bind_group,
            scene_uniform_buf,
            scene_bind_group,
            water_bgl,
            water_uniform_buf,
            refl_sampler,
            post_bgl,
            post_uniform_buf,
            scene_sampler,
            ema_cache,
            opaque_vertex_buf,
            opaque_capacity: INITIAL_VERTEX_CAPACITY,
            water_vertex_buf,
            water_capacity: INITIAL_WATER_CAPACITY,
            translucent_vertex_buf,
            translucent_capacity: INITIAL_VERTEX_CAPACITY,
            ema_vertex_buf,
            ema_capacity: INITIAL_EMA_CAPACITY,
            ema_vertex_scratch: Vec::with_capacity(INITIAL_EMA_CAPACITY),
            ema_bind_group_scratch: Vec::with_capacity(8),
            sample_count,
            targets,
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
            self.targets = None;
            self.configured = false;
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.targets = Some(create_offscreen_targets(
            &self.device,
            self.config.format,
            width,
            height,
            self.sample_count,
            &self.water_bgl,
            &self.refl_sampler,
            &self.water_uniform_buf,
            &self.post_bgl,
            &self.scene_sampler,
            &self.post_uniform_buf,
        ));
        self.configured = true;
    }

    fn reconfigure(&mut self) {
        if self.config.width > 0 && self.config.height > 0 {
            self.resize(self.config.width, self.config.height);
        } else {
            self.targets = None;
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
        self.opaque_vertex_buf =
            create_vertex_buffer::<Vertex3D>(&self.device, "kaze-opaque-vertices", next);
        self.opaque_capacity = next;
    }

    fn ensure_water_capacity(&mut self, needed: usize) {
        if needed <= self.water_capacity {
            return;
        }
        let mut next = self.water_capacity.max(INITIAL_WATER_CAPACITY);
        while next < needed {
            next = next.saturating_mul(2);
        }
        self.water_vertex_buf =
            create_vertex_buffer::<Vertex3D>(&self.device, "kaze-water-vertices", next);
        self.water_capacity = next;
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
            create_vertex_buffer::<Vertex3D>(&self.device, "kaze-translucent-vertices", next);
        self.translucent_capacity = next;
    }

    fn ensure_ema_capacity(&mut self, needed: usize) {
        if needed <= self.ema_capacity {
            return;
        }
        let mut next = self.ema_capacity.max(INITIAL_EMA_CAPACITY);
        while next < needed {
            next = next.saturating_mul(2);
        }
        self.ema_vertex_buf =
            create_vertex_buffer::<EmaVertex>(&self.device, "kaze-ema-vertices", next);
        self.ema_capacity = next;
    }

    fn render(
        &mut self,
        snapshot: &WorldSnapshot,
        fx: &VisualEffects,
        ema_markers: &[EmaMarker],
    ) -> Result<(), wgpu::SurfaceError> {
        if !self.configured || self.targets.is_none() {
            return Ok(());
        }

        let rig = fx.camera_rig(self.config.width, self.config.height);
        let pal = fx.palette();
        let phase_progress = fx.phase_progress();
        let cel = celestial_state(phase_progress);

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
        if !self.mesh_scratch.water.is_empty() {
            self.ensure_water_capacity(self.mesh_scratch.water.len());
            self.queue.write_buffer(
                &self.water_vertex_buf,
                0,
                bytemuck::cast_slice(&self.mesh_scratch.water),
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

        self.ema_vertex_scratch.clear();
        self.ema_bind_group_scratch.clear();
        for item in &self.mesh_scratch.ema_faces {
            self.ema_vertex_scratch.extend_from_slice(&item.vertices);
            let bg = self.ema_cache.get_or_create(
                &self.device,
                &self.queue,
                &item.label,
                item.is_personal_best,
            );
            self.ema_bind_group_scratch.push(bg.clone());
        }
        if !self.ema_vertex_scratch.is_empty() {
            self.ensure_ema_capacity(self.ema_vertex_scratch.len());
            self.queue.write_buffer(
                &self.ema_vertex_buf,
                0,
                bytemuck::cast_slice(&self.ema_vertex_scratch),
            );
        }

        let refl_vp = rig.reflection_view_proj();
        let sun_dir = Vec3::from_array(pal.sun_dir).normalize();
        let sun_col = srgb_rgb_to_color(pal.sun_color, 1.0, self.is_srgb);
        let amb_sky = srgb_rgb_to_color(pal.ambient_sky, 1.0, self.is_srgb);
        let amb_ground = srgb_rgb_to_color(pal.ambient_ground, 1.0, self.is_srgb);
        let fog_col = srgb_rgb_to_color(pal.fog, 1.0, self.is_srgb);
        let fog_density = 0.72 + pal.night_factor * 0.12;
        let camera_pos_phase = [rig.eye.x, rig.eye.y, rig.eye.z, phase_progress];

        let refl_scene_uniforms = SceneUniforms {
            view_proj: refl_vp.to_cols_array_2d(),
            sun_dir_time: [sun_dir.x, sun_dir.y, sun_dir.z, fx.time_s()],
            sun_color_wet: [sun_col[0], sun_col[1], sun_col[2], snapshot.wetness],
            ambient_sky_night: [amb_sky[0], amb_sky[1], amb_sky[2], pal.night_factor],
            ambient_ground_fog: [amb_ground[0], amb_ground[1], amb_ground[2], fog_density],
            fog_color_clip: [fog_col[0], fog_col[1], fog_col[2], 1.0],
            camera_pos_phase,
        };
        self.queue.write_buffer(
            &self.refl_scene_uniform_buf,
            0,
            bytemuck::bytes_of(&refl_scene_uniforms),
        );

        let scene_uniforms = SceneUniforms {
            view_proj: rig.view_proj.to_cols_array_2d(),
            sun_dir_time: [sun_dir.x, sun_dir.y, sun_dir.z, fx.time_s()],
            sun_color_wet: [sun_col[0], sun_col[1], sun_col[2], snapshot.wetness],
            ambient_sky_night: [amb_sky[0], amb_sky[1], amb_sky[2], pal.night_factor],
            ambient_ground_fog: [amb_ground[0], amb_ground[1], amb_ground[2], fog_density],
            fog_color_clip: [fog_col[0], fog_col[1], fog_col[2], 0.0],
            camera_pos_phase,
        };
        self.queue.write_buffer(
            &self.scene_uniform_buf,
            0,
            bytemuck::bytes_of(&scene_uniforms),
        );

        // Match celestial disc positions in meshes/mod.rs (z = -17.0).
        let sun_world = Vec3::new(
            rig.anchor_x + cel.sun_offset[0] * 11.5,
            2.6 + cel.sun_offset[1] * 7.4,
            -17.0,
        );
        let moon_world = Vec3::new(
            rig.anchor_x + cel.moon_offset[0] * 10.5,
            2.8 + cel.moon_offset[1] * 7.2,
            -17.0,
        );
        let (active_cel, shimmer_rgb) = if cel.sun_alpha >= cel.moon_alpha {
            (sun_world, pal.light)
        } else {
            (moon_world, [0.97, 0.95, 0.89])
        };
        let shimmer_col = srgb_rgb_to_color(shimmer_rgb, 1.0, self.is_srgb);
        let is_srgb_f = if self.is_srgb { 1.0 } else { 0.0 };

        let water_uniforms = WaterUniforms {
            refl_view_proj: refl_vp.to_cols_array_2d(),
            celestial_info: [active_cel.x, active_cel.y, cel.moon_alpha, cel.sun_alpha],
            highlight_color_srgb: [shimmer_col[0], shimmer_col[1], shimmer_col[2], is_srgb_f],
        };
        self.queue.write_buffer(
            &self.water_uniform_buf,
            0,
            bytemuck::bytes_of(&water_uniforms),
        );

        let cel_uv = rig.project_to_uv(active_cel);
        let grade_tint = srgb_rgb_to_color(pal.light, 1.0, self.is_srgb);
        let post_uniforms = PostUniforms {
            params: [fx.time_s(), pal.night_factor, is_srgb_f, rig.aspect],
            sun_uv_ray: [
                cel_uv[0],
                cel_uv[1],
                cel.god_ray_strength,
                if fx.reduced_motion() { 1.0 } else { 0.0 },
            ],
            grade_tint: [grade_tint[0], grade_tint[1], grade_tint[2], phase_progress],
        };
        self.queue.write_buffer(
            &self.post_uniform_buf,
            0,
            bytemuck::bytes_of(&post_uniforms),
        );

        let targets = self
            .targets
            .as_ref()
            .expect("offscreen targets verified above");
        let output = self.surface.get_current_texture()?;
        let swapchain_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kaze-diorama-encoder"),
            });

        let clear_color = pal.clear_color(self.is_srgb);

        // Pass 1: Half-res planar reflection (clipped below y = -0.02 in shader).
        {
            let mut refl_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kaze-reflection-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.refl_color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.refl_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            refl_pass.set_bind_group(0, &self.refl_scene_bind_group, &[]);

            if !self.mesh_scratch.opaque.is_empty() {
                let bytes = (self.mesh_scratch.opaque.len() * std::mem::size_of::<Vertex3D>())
                    as wgpu::BufferAddress;
                refl_pass.set_pipeline(&self.refl_opaque_pipeline);
                refl_pass.set_vertex_buffer(0, self.opaque_vertex_buf.slice(0..bytes));
                refl_pass.draw(0..self.mesh_scratch.opaque.len() as u32, 0..1);
            }

            if !self.mesh_scratch.translucent.is_empty() {
                let bytes = (self.mesh_scratch.translucent.len() * std::mem::size_of::<Vertex3D>())
                    as wgpu::BufferAddress;
                refl_pass.set_pipeline(&self.refl_translucent_pipeline);
                refl_pass.set_vertex_buffer(0, self.translucent_vertex_buf.slice(0..bytes));
                refl_pass.draw(0..self.mesh_scratch.translucent.len() as u32, 0..1);
            }
        }

        // Pass 2: Main 3D diorama (resolves MSAA into scene_resolve_view when 4x MSAA is enabled).
        {
            let (pass_view, resolve_target, store_op) = match targets.msaa_color_view.as_ref() {
                Some(msaa_view) => (
                    msaa_view,
                    Some(&targets.scene_resolve_view),
                    wgpu::StoreOp::Discard,
                ),
                None => (&targets.scene_resolve_view, None, wgpu::StoreOp::Store),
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
                    view: &targets.depth_view,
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

            if !self.mesh_scratch.water.is_empty() {
                let bytes = (self.mesh_scratch.water.len() * std::mem::size_of::<Vertex3D>())
                    as wgpu::BufferAddress;
                pass.set_pipeline(&self.water_pipeline);
                pass.set_bind_group(1, &targets.water_bind_group, &[]);
                pass.set_vertex_buffer(0, self.water_vertex_buf.slice(0..bytes));
                pass.draw(0..self.mesh_scratch.water.len() as u32, 0..1);
            }

            if !self.ema_bind_group_scratch.is_empty() {
                let bytes = (self.ema_vertex_scratch.len() * std::mem::size_of::<EmaVertex>())
                    as wgpu::BufferAddress;
                pass.set_pipeline(&self.ema_pipeline);
                pass.set_vertex_buffer(0, self.ema_vertex_buf.slice(0..bytes));
                for (i, bg) in self.ema_bind_group_scratch.iter().enumerate() {
                    let start = (i * 6) as u32;
                    pass.set_bind_group(1, bg, &[]);
                    pass.draw(start..start + 6, 0..1);
                }
            }

            if !self.mesh_scratch.translucent.is_empty() {
                let bytes = (self.mesh_scratch.translucent.len() * std::mem::size_of::<Vertex3D>())
                    as wgpu::BufferAddress;
                pass.set_pipeline(&self.translucent_pipeline);
                pass.set_vertex_buffer(0, self.translucent_vertex_buf.slice(0..bytes));
                pass.draw(0..self.mesh_scratch.translucent.len() as u32, 0..1);
            }
        }

        // Pass 3: Full-screen warm filmic grading, god-rays, and washi paper grain.
        {
            let mut post_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kaze-washi-post-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swapchain_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            post_pass.set_pipeline(&self.post_pipeline);
            post_pass.set_bind_group(0, &targets.post_bind_group, &[]);
            post_pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(())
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
    title_glide: bool,
    title_x: f32,
    title_time_s: f32,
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
            title_glide: true,
            title_x: 0.0,
            title_time_s: 0.0,
            paused: false,
            input: InputController::new(),
            stepper: FixedStepper::new(),
            clock: MonotonicClock::new(),
        }
    }

    fn build_title_snapshot(&self) -> WorldSnapshot {
        let mut snap = self.sim.snapshot();
        snap.mode = self.mode;
        snap.day_phase = DayPhase::Day;
        snap.active = true;
        snap.wetness = 0.0;
        snap.score = 0;
        snap.crane.x = self.title_x;
        snap.crane.y = 5.2 + (self.title_time_s * 1.35).sin() * 0.32;
        snap.crane.vx = 4.6;
        snap.crane.vy = (self.title_time_s * 1.35).cos() * 0.43;
        snap.crane.pitch = snap.crane.vy * 0.22;
        snap.crane.wing_angle = (self.title_time_s * 2.2).sin() * 0.34;
        snap.crane.diving = false;
        snap.gates.clear();
        snap.lanterns.clear();
        snap.bamboos.clear();
        snap.onsens.clear();
        snap.mist_zones.clear();
        snap
    }

    fn begin_run_from_title(&mut self, now_ms: f64) {
        self.title_glide = false;
        self.sim.reset(self.seed, self.mode);
        let snap = self.sim.snapshot();
        self.fx.begin_run_from_title(self.title_x, &snap);
        self.prev_snapshot = snap;
        self.run_recorded = false;
        self.run_submitted = false;
        self.zen_ticks_unsaved = 0;
        self.paused = false;
        self.leaderboard_open = false;
        self.paused_before_lb = false;
        self.audio.set_paused(false);
        self.stepper.reset();
        self.last_frame_ms = None;
        self.input.press(now_ms);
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
        self.title_glide = false;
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
        if self.title_glide {
            self.mode = next;
            self.seed = if self.mode == GameMode::Classic {
                route_seed(self.route, &self.today_utc, self.run_counter)
            } else {
                route_seed(RouteKind::Endless, &self.today_utc, self.run_counter)
            };
            self.sim.reset(self.seed, self.mode);
            self.prev_snapshot = self.sim.snapshot();
        } else {
            self.restart(next);
        }
    }

    fn toggle_route(&mut self) {
        if self.mode != GameMode::Classic {
            return;
        }
        self.route = self.route.toggle();
        if self.title_glide {
            self.seed = route_seed(self.route, &self.today_utc, self.run_counter);
            self.sim.reset(self.seed, self.mode);
            self.prev_snapshot = self.sim.snapshot();
        } else {
            self.restart(GameMode::Classic);
        }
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
                    if self.title_glide {
                        self.begin_run_from_title(now_ms);
                    } else if !self.sim.snapshot().active {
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
                                if self.title_glide {
                                    if !self.leaderboard_open {
                                        self.begin_run_from_title(self.clock.now_ms());
                                    }
                                } else if !self.sim.snapshot().active && code == KeyCode::Space {
                                    self.restart(self.mode);
                                } else if !self.paused {
                                    self.input.press(self.clock.now_ms());
                                }
                            }
                            KeyCode::KeyP | KeyCode::Escape => self.toggle_pause(),
                            KeyCode::KeyR => self.restart(self.mode),
                            KeyCode::Enter => {
                                if self.title_glide {
                                    if !self.leaderboard_open {
                                        self.begin_run_from_title(self.clock.now_ms());
                                    }
                                } else if !self.sim.snapshot().active {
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
                        if self.title_glide {
                            self.begin_run_from_title(self.clock.now_ms());
                        } else {
                            self.input.press(self.clock.now_ms());
                        }
                    }
                }
                ElementState::Released => self.input.release(),
            },
            WindowEvent::Touch(touch) => match touch.phase {
                TouchPhase::Started => {
                    if !self.leaderboard_open && !self.paused && self.sim.snapshot().active {
                        self.audio.unlock_on_gesture();
                        if self.title_glide {
                            self.begin_run_from_title(self.clock.now_ms());
                        } else {
                            self.input.press(self.clock.now_ms());
                        }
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
                let (hud_snapshot, render_snapshot) = if self.title_glide {
                    if !self.paused {
                        self.title_time_s += frame_dt_s;
                        self.title_x += 4.6 * frame_dt_s;
                    }
                    let title_snap = self.build_title_snapshot();
                    if !self.paused {
                        self.fx.update_title_glide(&title_snap, frame_dt_s);
                    }
                    self.ema_markers.clear();
                    (title_snap.clone(), title_snap)
                } else {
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
                    if snapshot.mode == GameMode::Classic && !snapshot.active && !self.run_recorded
                    {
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
                    (snapshot, render_snapshot)
                };

                if let Some(renderer) = &mut self.renderer {
                    match renderer.render(&render_snapshot, &self.fx, &self.ema_markers) {
                        Ok(()) => {}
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

                if let Some(hud) = &self.hud {
                    let display_entries = self.leaderboard.display_entries(
                        &self.profile,
                        &self.today_utc,
                        self.locale.strings().your_best_marker,
                    );
                    hud.sync(&HudState {
                        snapshot: &hud_snapshot,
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
                        title_glide: self.title_glide,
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
        assert_eq!(std::mem::size_of::<SceneUniforms>(), 160);
        assert_eq!(std::mem::size_of::<WaterUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<WaterUniforms>(), 96);
        assert_eq!(std::mem::size_of::<PostUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<PostUniforms>(), 48);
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

    #[test]
    fn all_wgsl_shaders_parse_and_validate() {
        let shaders = [
            ("diorama.wgsl", include_str!("../shaders/diorama.wgsl")),
            ("water.wgsl", include_str!("../shaders/water.wgsl")),
            (
                "ema_plaque.wgsl",
                include_str!("../shaders/ema_plaque.wgsl"),
            ),
            (
                "washi_post.wgsl",
                include_str!("../shaders/washi_post.wgsl"),
            ),
        ];

        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        );

        for (name, source) in shaders {
            let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
                panic!("failed to parse {name}:\n{}", err.emit_to_string(source))
            });
            validator.validate(&module).unwrap_or_else(|err| {
                panic!("failed to validate {name}:\n{}", err.emit_to_string(source))
            });
        }
    }
}
