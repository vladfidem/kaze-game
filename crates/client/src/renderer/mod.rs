pub mod scene;

use std::sync::Arc;

use kaze_core::{GameMode, Simulation, WorldSnapshot};
use winit::application::ApplicationHandler;
#[cfg(not(target_arch = "wasm32"))]
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
#[cfg(not(target_arch = "wasm32"))]
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::i18n::Locale;
use crate::input::{FixedStepper, InputController};
use crate::ui::{HudHandle, UiCommand};
use scene::{build_scene_vertices, clear_color_for_phase, Vertex};

pub use scene::srgb_to_linear;

pub const WASHI_CREAM_SRGB: [u8; 3] = [0xF4, 0xED, 0xE1];
const INITIAL_VERTEX_CAPACITY: usize = 4096;
const DEFAULT_SEED: u64 = 42;

#[cfg(target_arch = "wasm32")]
const CANVAS_ID: &str = "kaze-canvas";

pub fn washi_clear_color(format: wgpu::TextureFormat) -> wgpu::Color {
    let [r, g, b] = WASHI_CREAM_SRGB.map(|v| f64::from(v) / 255.0);
    if format.is_srgb() {
        wgpu::Color {
            r: srgb_to_linear(r),
            g: srgb_to_linear(g),
            b: srgb_to_linear(b),
            a: 1.0,
        }
    } else {
        wgpu::Color { r, g, b, a: 1.0 }
    }
}

struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    is_srgb: bool,
    configured: bool,
}

#[cfg(target_arch = "wasm32")]
fn viewport_physical_size() -> Option<(u32, u32)> {
    let win = web_sys::window()?;
    let dpr = win.device_pixel_ratio();
    let dpr = if dpr.is_finite() && dpr > 0.0 {
        dpr
    } else {
        1.0
    };
    let width = win.inner_width().ok()?.as_f64()?;
    let height = win.inner_height().ok()?.as_f64()?;
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    Some(((width * dpr).round() as u32, (height * dpr).round() as u32))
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

fn create_vertex_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    let byte_size = (capacity * std::mem::size_of::<Vertex>()) as wgpu::BufferAddress;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("kaze-greybox-vertices"),
        size: byte_size.max(std::mem::size_of::<Vertex>() as wgpu::BufferAddress),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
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

        let configured = width > 0 && height > 0;
        if configured {
            surface.configure(&device, &config);
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kaze-greybox-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("greybox.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kaze-greybox-layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kaze-greybox-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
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

        let vertex_buffer = create_vertex_buffer(&device, INITIAL_VERTEX_CAPACITY);
        let is_srgb = format.is_srgb();

        log::info!(
            "wgpu surface ready: {format:?} (srgb={is_srgb}), {width}x{height}, configured={configured}"
        );

        Ok(Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            vertex_buffer,
            vertex_capacity: INITIAL_VERTEX_CAPACITY,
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
            self.configured = false;
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.configured = true;
    }

    fn reconfigure(&mut self) {
        if self.config.width > 0 && self.config.height > 0 {
            self.surface.configure(&self.device, &self.config);
            self.configured = true;
        } else {
            self.configured = false;
        }
    }

    fn ensure_vertex_capacity(&mut self, needed: usize) {
        if needed <= self.vertex_capacity {
            return;
        }
        let mut next = self.vertex_capacity.max(INITIAL_VERTEX_CAPACITY);
        while next < needed {
            next = next.saturating_mul(2);
        }
        self.vertex_buffer = create_vertex_buffer(&self.device, next);
        self.vertex_capacity = next;
    }

    fn render(&mut self, snapshot: &WorldSnapshot) -> Result<(), wgpu::SurfaceError> {
        if !self.configured {
            return Ok(());
        }

        let vertices = build_scene_vertices(
            snapshot,
            self.config.width,
            self.config.height,
            self.is_srgb,
        );
        if !vertices.is_empty() {
            self.ensure_vertex_capacity(vertices.len());
            self.queue
                .write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
        }

        let output = self.surface.get_current_texture()?;
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kaze-greybox-encoder"),
            });

        let clear_color = clear_color_for_phase(snapshot.day_phase, self.is_srgb);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kaze-greybox-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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

            if !vertices.is_empty() {
                let bytes = (vertices.len() * std::mem::size_of::<Vertex>()) as wgpu::BufferAddress;
                pass.set_pipeline(&self.pipeline);
                pass.set_vertex_buffer(0, self.vertex_buffer.slice(0..bytes));
                pass.draw(0..vertices.len() as u32, 0..1);
            }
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
    mode: GameMode,
    seed: u64,
    locale: Locale,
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

        let mode = GameMode::Classic;
        let seed = DEFAULT_SEED;
        Self {
            proxy,
            window: None,
            renderer: None,
            hud: None,
            initializing: false,
            sim: Simulation::new(seed, mode),
            mode,
            seed,
            locale,
            paused: false,
            input: InputController::new(),
            stepper: FixedStepper::new(),
            clock: MonotonicClock::new(),
        }
    }

    fn restart(&mut self, mode: GameMode) {
        self.mode = mode;
        self.seed = self.seed.wrapping_add(1);
        self.sim.reset(self.seed, self.mode);
        self.paused = false;
        self.input.reset();
        self.stepper.reset();
    }

    fn toggle_mode(&mut self) {
        let next = match self.mode {
            GameMode::Classic => GameMode::Zen,
            GameMode::Zen => GameMode::Classic,
        };
        self.restart(next);
    }

    fn toggle_pause(&mut self) {
        if !self.sim.snapshot().active {
            return;
        }
        self.paused = !self.paused;
        self.input.reset();
        self.stepper.reset();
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
                UiCommand::ToggleMode => self.toggle_mode(),
                UiCommand::ToggleLocale => self.toggle_locale(),
                UiCommand::TogglePause => self.toggle_pause(),
                UiCommand::Restart => self.restart(self.mode),
                UiCommand::RestartIfInactive => {
                    if !self.sim.snapshot().active {
                        self.restart(self.mode);
                    }
                }
                UiCommand::FlapPress => {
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
                    ElementState::Pressed if !event.repeat => match code {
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
                    },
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
                    if !self.paused && self.sim.snapshot().active {
                        self.input.press(self.clock.now_ms());
                    }
                }
                ElementState::Released => self.input.release(),
            },
            WindowEvent::Touch(touch) => match touch.phase {
                TouchPhase::Started => {
                    if !self.paused && self.sim.snapshot().active {
                        self.input.press(self.clock.now_ms());
                    }
                }
                TouchPhase::Ended | TouchPhase::Cancelled => self.input.release(),
                TouchPhase::Moved => {}
            },
            WindowEvent::RedrawRequested => {
                self.drain_ui_commands();

                let now_ms = self.clock.now_ms();
                let ticks = self.stepper.tick_at(now_ms / 1000.0);
                if !self.paused {
                    for _ in 0..ticks {
                        let input = self.input.next_input(now_ms);
                        let _ = self.sim.step(input);
                    }
                }

                let snapshot = self.sim.snapshot();
                if let Some(renderer) = &mut self.renderer {
                    match renderer.render(&snapshot) {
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
                    hud.sync(&snapshot, self.locale, self.paused);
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
    fn srgb_to_linear_endpoints_and_curve() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-12);
        assert!((srgb_to_linear(0.04045) - (0.04045 / 12.92)).abs() < 1e-12);
        assert!(srgb_to_linear(0.5) < 0.5);
        assert_eq!(srgb_to_linear(-0.5), 0.0);
        assert_eq!(srgb_to_linear(1.5), 1.0);
    }

    #[test]
    fn washi_clear_color_for_srgb_and_non_srgb_formats() {
        let [er, eg, eb] = WASHI_CREAM_SRGB.map(|v| f64::from(v) / 255.0);

        let non_srgb = washi_clear_color(wgpu::TextureFormat::Rgba8Unorm);
        assert!((non_srgb.r - er).abs() < 1e-12);
        assert!((non_srgb.g - eg).abs() < 1e-12);
        assert!((non_srgb.b - eb).abs() < 1e-12);
        assert_eq!(non_srgb.a, 1.0);

        let srgb = washi_clear_color(wgpu::TextureFormat::Bgra8UnormSrgb);
        assert!((srgb.r - srgb_to_linear(er)).abs() < 1e-12);
        assert!((srgb.g - srgb_to_linear(eg)).abs() < 1e-12);
        assert!((srgb.b - srgb_to_linear(eb)).abs() < 1e-12);
        assert_eq!(srgb.a, 1.0);
        assert!(srgb.r < non_srgb.r);
        assert!(srgb.g < non_srgb.g);
        assert!(srgb.b < non_srgb.b);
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
}
