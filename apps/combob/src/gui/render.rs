//! The wgpu renderer: owns the device and the window surface, and draws the egui output.
//!
//! Every pixel of the workspace is egui geometry. Images reach the screen as egui textures, which
//! [`egui_wgpu`] uploads and samples, so the renderer needs no pipeline of its own.

use std::error::Error;
use std::sync::Arc;

use winit::window::Window;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Owns the GPU device, the window surface, and the egui renderer.
///
/// Call it only from the UI thread that owns the window.
pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui: egui_wgpu::Renderer,
    /// Name and backend of the selected GPU, for the status bar and smoke-test output.
    pub adapter_name: String,
}

impl Renderer {
    /// Creates the device and surface for `window`.
    ///
    /// # Errors
    ///
    /// Fails if no suitable adapter or device is available, or the surface has no gamma-space
    /// format.
    pub async fn new(window: Arc<Window>) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: backends(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("ComboBee"),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            })
            .await?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("adapter has no compatible surface configuration")?;
        // egui's shader expects a gamma-space output target.
        config.format = surface
            .get_capabilities(&adapter)
            .formats
            .into_iter()
            .find(|format| !format.is_srgb())
            .ok_or("surface has no gamma-space format")?;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);
        let mut egui = egui_wgpu::Renderer::new(
            &device,
            config.format,
            egui_wgpu::RendererOptions::default(),
        );
        egui.callback_resources
            .insert(super::cloud_view::PointCloudGpu::new(
                &device,
                config.format,
            ));
        Ok(Self {
            surface,
            device,
            queue,
            config,
            egui,
            adapter_name,
        })
    }

    /// Reconfigures the surface for a new window size in physical pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        // A minimized window reports zero, which is not a valid surface size.
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    /// Draws one frame: `background`, then the egui output over the whole window.
    ///
    /// Returns `Ok(false)` when the frame was skipped because the surface was unavailable, which
    /// is recoverable.
    ///
    /// # Errors
    ///
    /// Fails if the surface fails unrecoverably.
    pub fn render(
        &mut self,
        context: &egui::Context,
        mut output: egui::FullOutput,
        background: egui::Color32,
    ) -> Result<bool> {
        // egui sends each texture only once, so a skipped frame must still apply the deltas.
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                self.egui
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
        }
        let pixels = output.pixels_per_point;
        let jobs = context.tessellate(std::mem::take(&mut output.shapes), pixels);
        let result = self.draw(&jobs, pixels, background);
        for id in &output.textures_delta.free {
            self.egui.free_texture(id);
        }
        // egui asserts that its deltas are consumed rather than dropped.
        output.textures_delta.clear();
        result
    }

    /// Acquires the next frame, draws `jobs` into it, and presents it.
    ///
    /// Returns `Ok(false)` when the frame could not be acquired and was skipped.
    fn draw(
        &mut self,
        jobs: &[egui::ClippedPrimitive],
        pixels_per_point: f32,
        background: egui::Color32,
    ) -> Result<bool> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                eprintln!("GPU surface changed; reconfiguring");
                self.surface.configure(&self.device, &self.config);
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Timeout => {
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err("the GPU rejected the surface texture request".into());
            }
        };
        let target = frame.texture.create_view(&Default::default());
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        // egui may return extra command buffers; they must be submitted before the encoder's.
        let commands =
            self.egui
                .update_buffers(&self.device, &self.queue, &mut encoder, jobs, &screen);
        {
            let [r, g, b, _] = background.to_array().map(|value| f64::from(value) / 255.0);
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("workspace"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.egui.render(&mut pass.forget_lifetime(), jobs, &screen);
        }
        self.queue
            .submit(commands.into_iter().chain([encoder.finish()]));
        self.queue.present(frame);
        Ok(true)
    }
}

/// The primary backends on Windows and macOS, where wgpu's OpenGL backend only costs driver
/// memory. Elsewhere OpenGL stays as a fallback for machines without Vulkan.
fn backends() -> wgpu::Backends {
    if cfg!(any(windows, target_os = "macos")) {
        wgpu::Backends::PRIMARY
    } else {
        wgpu::Backends::all()
    }
}
