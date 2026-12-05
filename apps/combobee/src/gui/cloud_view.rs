//! Interactive 3D `wgpu` point cloud viewport embedded in the Inspector panel.
//!
//! Points are rendered as camera-facing circular sprites using instanced quads in a custom WGSL
//! shader, so point size works consistently across Vulkan, DX12, and Metal.

use std::sync::Arc;

use combobee_utils::i18n::{LocalizedDynamicText, localized};
use combobee_vision::point_cloud::PointCloud;
use combobee_workflow::NodeId;
use egui::{Color32, Grid, PointerButton, Pos2, Rect, RichText, Sense, Stroke, Ui, pos2, vec2};

use super::theme;
use super::widgets;

const VIEWPORT_HEIGHT: f32 = 320.0;
const MAX_DISPLAY_POINTS: usize = 200_000;
const MAX_NORMAL_VECTORS: usize = 2_000;

const SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    point_size_ndc: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) local: vec2<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
) -> VertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid];
    let center = uniforms.view_proj * vec4<f32>(position, 1.0);
    var out: VertexOut;
    out.clip_pos = vec4<f32>(
        center.xy + corner * uniforms.point_size_ndc * center.w,
        center.z,
        center.w,
    );
    out.color = color;
    out.local = corner;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    if (dot(in.local, in.local) > 1.0) {
        discard;
    }
    return vec4<f32>(in.color, 1.0);
}
"#;

/// How points are colored in the 3D viewport.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CloudColorMode {
    #[default]
    HeightZ,
    Rgb,
    Normals,
    Intensity,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    point_size_ndc: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PointInstance {
    position: [f32; 3],
    color: [f32; 3],
}

struct ViewportAdjustment {
    matrix: [[f32; 4]; 4],
    point_scale: [f32; 2],
}

/// GPU pipeline and buffers registered in `egui_wgpu::Renderer::callback_resources`.
pub struct PointCloudGpu {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buffer: Option<wgpu::Buffer>,
    instance_capacity: usize,
    instance_count: u32,
}

impl PointCloudGpu {
    /// Creates the point-cloud render pipeline for `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("point-cloud-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("point-cloud-uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("point-cloud-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("point-cloud-bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("point-cloud-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("point-cloud-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<PointInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                    ],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            uniform_buffer,
            bind_group,
            instance_buffer: None,
            instance_capacity: 0,
            instance_count: 0,
        }
    }
}

struct CloudCallback {
    viewport: Rect,
    uniforms: Uniforms,
    instances: Vec<PointInstance>,
}

impl egui_wgpu::CallbackTrait for CloudCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(gpu) = callback_resources.get_mut::<PointCloudGpu>() else {
            return Vec::new();
        };
        let adjustment = viewport_adjustment(
            self.viewport,
            screen_descriptor.pixels_per_point,
            screen_descriptor.size_in_pixels,
        );
        let uniforms = Uniforms {
            view_proj: mul_mat4(&adjustment.matrix, &self.uniforms.view_proj),
            point_size_ndc: [
                self.uniforms.point_size_ndc[0] * adjustment.point_scale[0],
                self.uniforms.point_size_ndc[1] * adjustment.point_scale[1],
            ],
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&gpu.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        gpu.instance_count = self.instances.len() as u32;
        if !self.instances.is_empty() {
            if self.instances.len() > gpu.instance_capacity {
                let cap = self.instances.len().next_power_of_two().max(1024);
                gpu.instance_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("point-cloud-instances"),
                    size: (cap * std::mem::size_of::<PointInstance>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                gpu.instance_capacity = cap;
            }
            if let Some(buffer) = &gpu.instance_buffer {
                queue.write_buffer(buffer, 0, bytemuck::cast_slice(&self.instances));
            }
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(gpu) = callback_resources.get::<PointCloudGpu>() else {
            return;
        };
        if gpu.instance_count == 0 {
            return;
        }
        let Some(buffer) = &gpu.instance_buffer else {
            return;
        };
        render_pass.set_pipeline(&gpu.pipeline);
        render_pass.set_bind_group(0, &gpu.bind_group, &[]);
        render_pass.set_vertex_buffer(0, buffer.slice(..));
        render_pass.draw(0..6, 0..gpu.instance_count);
    }
}

/// Interactive orbit-camera state for inspecting a [`PointCloud`].
pub struct CloudViewer {
    yaw: f32,
    pitch: f32,
    distance: f32,
    target: [f32; 3],
    color_mode: CloudColorMode,
    point_size: f32,
    show_normal_vectors: bool,
    fitted_key: Option<(NodeId, usize)>,
}

impl CloudViewer {
    pub fn new() -> Self {
        Self {
            yaw: 0.7,
            pitch: 0.45,
            distance: 20.0,
            target: [0.0, 0.0, 0.0],
            color_mode: CloudColorMode::HeightZ,
            point_size: 3.0,
            show_normal_vectors: true,
            fitted_key: None,
        }
    }

    /// Renders controls, the interactive 3D `wgpu` viewport, and bounding-box statistics.
    pub fn show(&mut self, ui: &mut Ui, node: NodeId, port: usize, cloud: &Arc<PointCloud>) {
        if self.fitted_key != Some((node, port)) {
            self.fit(cloud);
            self.fitted_key = Some((node, port));
            if cloud.normals.is_some() {
                self.color_mode = CloudColorMode::Normals;
            } else if (self.color_mode == CloudColorMode::Rgb && cloud.colors.is_none())
                || (self.color_mode == CloudColorMode::Normals && cloud.normals.is_none())
                || (self.color_mode == CloudColorMode::Intensity && cloud.intensities.is_none())
            {
                self.color_mode = CloudColorMode::HeightZ;
            }
        }

        ui.horizontal(|ui| {
            let mut summary = LocalizedDynamicText::new(
                format!("{} points", cloud.len()),
                format!("{} 个点", cloud.len()),
            )
            .render()
            .to_owned();
            if cloud.normals.is_some() {
                summary.push_str(localized!(" · normals", " · 法线"));
            }
            ui.label(RichText::new(summary).color(theme::TEXT_DIM));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(localized!("Fit", "适应视图")).clicked() {
                    self.fit(cloud);
                }
            });
        });

        ui.horizontal(|ui| {
            ui.label(RichText::new(localized!("Color", "颜色")).color(theme::TEXT_DIM));
            let mut color_modes = vec![(CloudColorMode::HeightZ, "Z")];
            if cloud.colors.is_some() {
                color_modes.push((CloudColorMode::Rgb, "RGB"));
            }
            if cloud.normals.is_some() {
                color_modes.push((CloudColorMode::Normals, localized!("Norm", "法线")));
            }
            if cloud.intensities.is_some() {
                color_modes.push((CloudColorMode::Intensity, localized!("Int", "强度")));
            }
            widgets::segmented(
                ui,
                55.0 * color_modes.len() as f32,
                &mut self.color_mode,
                &color_modes,
            );
        });
        if cloud.normals.is_some() {
            ui.checkbox(
                &mut self.show_normal_vectors,
                localized!("Show normal vectors", "显示法线"),
            );
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new(localized!("Point size", "点大小")).color(theme::TEXT_DIM));
            ui.add(egui::Slider::new(&mut self.point_size, 1.5..=8.0).suffix(" px"));
        });

        let (rect, response) = ui.allocate_exact_size(
            vec2(ui.available_width(), VIEWPORT_HEIGHT),
            Sense::click_and_drag(),
        );
        ui.painter().rect_filled(rect, 0.0, theme::CANVAS);

        if response.dragged_by(PointerButton::Primary) {
            let delta = response.drag_delta();
            self.yaw -= delta.x * 0.01;
            self.pitch = (self.pitch + delta.y * 0.01).clamp(-1.5, 1.5);
        }
        if response.dragged_by(PointerButton::Secondary)
            || response.dragged_by(PointerButton::Middle)
        {
            let delta = response.drag_delta();
            let (_, right, up) = self.camera_basis();
            let scale = self.distance * 0.002;
            for k in 0..3 {
                self.target[k] -= right[k] * delta.x * scale;
                self.target[k] += up[k] * delta.y * scale;
            }
        }
        if response.double_clicked() {
            self.fit(cloud);
        }
        let scroll = widgets::take_vertical_scroll(ui, &response);
        if scroll != 0.0 {
            self.distance = (self.distance * (-scroll * 0.002).exp()).clamp(0.05, 1e6);
        }

        if !cloud.is_empty() && rect.width() > 1.0 && rect.height() > 1.0 {
            let (eye, right, up) = self.camera_basis();
            let forward = normalize([
                self.target[0] - eye[0],
                self.target[1] - eye[1],
                self.target[2] - eye[2],
            ]);
            let aspect = rect.width() / rect.height();
            let near = (self.distance * 0.01).max(1e-3);
            let far = (self.distance * 100.0).max(100.0);
            let view = look_at(eye, right, up, forward);
            let proj = perspective(45.0_f32.to_radians(), aspect, near, far);
            let view_proj = mul_mat4(&proj, &view);

            let instances = build_instances(cloud, self.color_mode, forward);
            let point_size_ndc = [
                self.point_size / rect.width(),
                self.point_size / rect.height(),
            ];
            let callback = egui_wgpu::Callback::new_paint_callback(
                rect,
                CloudCallback {
                    viewport: rect,
                    uniforms: Uniforms {
                        view_proj,
                        point_size_ndc,
                        _pad: [0.0, 0.0],
                    },
                    instances,
                },
            );
            ui.painter().add(callback);

            if self.show_normal_vectors && cloud.normals.is_some() {
                paint_normal_vectors(ui, rect, cloud, &view_proj);
            }
        }

        ui.label(
            RichText::new(localized!(
                "Left-drag orbit · Right-drag pan · Scroll zoom · Double-click fit",
                "左键拖动旋转 · 右键拖动平移 · 滚轮缩放 · 双击适配"
            ))
            .small()
            .color(theme::TEXT_FAINT),
        );

        if let Some(bounds) = cloud.bounds() {
            ui.add_space(6.0);
            widgets::section_title(ui, localized!("Bounds", "边界"));
            Grid::new("cloud-bounds")
                .num_columns(4)
                .spacing([14.0, 4.0])
                .show(ui, |ui| {
                    for h in [
                        localized!("Axis", "轴"),
                        localized!("Min", "最小"),
                        localized!("Max", "最大"),
                        localized!("Span", "跨度"),
                    ] {
                        ui.label(RichText::new(h).small().color(theme::TEXT_FAINT));
                    }
                    ui.end_row();
                    let ext = bounds.extents();
                    for (axis, k) in [("X", 0), ("Y", 1), ("Z", 2)] {
                        ui.label(RichText::new(axis).color(theme::TEXT_DIM));
                        ui.label(
                            RichText::new(format!("{:.3}", bounds.min[k]))
                                .monospace()
                                .small(),
                        );
                        ui.label(
                            RichText::new(format!("{:.3}", bounds.max[k]))
                                .monospace()
                                .small(),
                        );
                        ui.label(RichText::new(format!("{:.3}", ext[k])).monospace().small());
                        ui.end_row();
                    }
                });
        }
    }

    fn fit(&mut self, cloud: &PointCloud) {
        if let Some(bounds) = cloud.bounds() {
            self.target = bounds.center();
            let ext = bounds.extents();
            let radius = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2])
                .sqrt()
                .max(1e-2)
                * 0.5;
            self.distance = radius * 2.8;
        } else {
            self.target = [0.0, 0.0, 0.0];
            self.distance = 10.0;
        }
        self.yaw = 0.7;
        self.pitch = 0.45;
    }

    fn camera_basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let eye = [
            self.target[0] + self.distance * cp * cy,
            self.target[1] + self.distance * cp * sy,
            self.target[2] + self.distance * sp,
        ];
        let forward = normalize([
            self.target[0] - eye[0],
            self.target[1] - eye[1],
            self.target[2] - eye[2],
        ]);
        let world_up = [0.0, 0.0, 1.0];
        let right = normalize(cross(forward, world_up));
        let up = cross(right, forward);
        (eye, right, up)
    }
}

impl Default for CloudViewer {
    fn default() -> Self {
        Self::new()
    }
}

fn build_instances(
    cloud: &PointCloud,
    mode: CloudColorMode,
    view_forward: [f32; 3],
) -> Vec<PointInstance> {
    let n = cloud.len();
    if n == 0 {
        return Vec::new();
    }
    let step = (n / MAX_DISPLAY_POINTS).max(1);
    let bounds = cloud.bounds().unwrap();
    let z_min = bounds.min[2];
    let z_span = (bounds.max[2] - z_min).max(1e-6);

    let (i_min, i_span) = if let Some(ints) = &cloud.intensities {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in ints {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        (lo, (hi - lo).max(1e-6))
    } else {
        (0.0, 1.0)
    };

    let mut keyed: Vec<(f32, PointInstance)> = (0..n)
        .step_by(step)
        .map(|i| {
            let p = cloud.positions[i];
            let color = match mode {
                CloudColorMode::HeightZ => turbo_colormap((p[2] - z_min) / z_span),
                CloudColorMode::Rgb => cloud
                    .colors
                    .as_ref()
                    .map(|c| {
                        [
                            c[i][0] as f32 / 255.0,
                            c[i][1] as f32 / 255.0,
                            c[i][2] as f32 / 255.0,
                        ]
                    })
                    .unwrap_or_else(|| turbo_colormap((p[2] - z_min) / z_span)),
                CloudColorMode::Normals => cloud
                    .normals
                    .as_ref()
                    .map(|ns| {
                        [
                            (ns[i][0] * 0.5 + 0.5).clamp(0.0, 1.0),
                            (ns[i][1] * 0.5 + 0.5).clamp(0.0, 1.0),
                            (ns[i][2] * 0.5 + 0.5).clamp(0.0, 1.0),
                        ]
                    })
                    .unwrap_or([0.6, 0.7, 0.9]),
                CloudColorMode::Intensity => cloud
                    .intensities
                    .as_ref()
                    .map(|ints| turbo_colormap((ints[i] - i_min) / i_span))
                    .unwrap_or_else(|| turbo_colormap((p[2] - z_min) / z_span)),
            };
            let depth = p[0] * view_forward[0] + p[1] * view_forward[1] + p[2] * view_forward[2];
            (depth, PointInstance { position: p, color })
        })
        .collect();
    // Back-to-front painter's order so closer points render over farther points.
    keyed.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    keyed.into_iter().map(|(_, inst)| inst).collect()
}

fn paint_normal_vectors(ui: &Ui, rect: Rect, cloud: &PointCloud, view_proj: &[[f32; 4]; 4]) {
    let Some(normals) = &cloud.normals else {
        return;
    };
    let Some(bounds) = cloud.bounds() else {
        return;
    };
    let ext = bounds.extents();
    let length = (dot(ext, ext)).sqrt() * 0.035;
    let step = (cloud.len() / MAX_NORMAL_VECTORS).max(1);
    let painter = ui.painter();

    for index in (0..cloud.len()).step_by(step) {
        let point = cloud.positions[index];
        let normal = normals[index];
        if !normal.iter().all(|value| value.is_finite()) || dot(normal, normal) <= 1e-8 {
            continue;
        }
        let endpoint = [
            point[0] + normal[0] * length,
            point[1] + normal[1] * length,
            point[2] + normal[2] * length,
        ];
        let Some(start) = project(point, view_proj, rect) else {
            continue;
        };
        let Some(end) = project(endpoint, view_proj, rect) else {
            continue;
        };
        let direction = end - start;
        let direction_length = direction.length();
        if direction_length < 1.0 {
            continue;
        }

        let color = Color32::from_rgb(
            ((normal[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8,
            ((normal[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8,
            ((normal[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8,
        );
        let stroke = Stroke::new(1.0, color);
        painter.line_segment([start, end], stroke);

        let direction = direction.normalized();
        let perpendicular = vec2(-direction.y, direction.x);
        let head_size = 5.0_f32.min(direction_length * 0.35);
        let base = end - direction * head_size;
        painter.line_segment([end, base + perpendicular * head_size * 0.5], stroke);
        painter.line_segment([end, base - perpendicular * head_size * 0.5], stroke);
    }
}

fn project(point: [f32; 3], view_proj: &[[f32; 4]; 4], viewport: Rect) -> Option<Pos2> {
    let x = view_proj[0][0] * point[0]
        + view_proj[1][0] * point[1]
        + view_proj[2][0] * point[2]
        + view_proj[3][0];
    let y = view_proj[0][1] * point[0]
        + view_proj[1][1] * point[1]
        + view_proj[2][1] * point[2]
        + view_proj[3][1];
    let z = view_proj[0][2] * point[0]
        + view_proj[1][2] * point[1]
        + view_proj[2][2] * point[2]
        + view_proj[3][2];
    let w = view_proj[0][3] * point[0]
        + view_proj[1][3] * point[1]
        + view_proj[2][3] * point[2]
        + view_proj[3][3];
    if ![x, y, z, w].iter().all(|value| value.is_finite()) || w <= 0.0 {
        return None;
    }

    let ndc_x = x / w;
    let ndc_y = y / w;
    if !(-1.0..=1.0).contains(&ndc_x) || !(-1.0..=1.0).contains(&ndc_y) {
        return None;
    }
    Some(pos2(
        viewport.left() + (ndc_x * 0.5 + 0.5) * viewport.width(),
        viewport.top() + (0.5 - ndc_y * 0.5) * viewport.height(),
    ))
}

/// Smooth perceptually uniform Turbo-like colormap for `t in [0, 1]`.
fn turbo_colormap(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    let r = (0.1357
        + t * (4.6153 + t * (-42.6603 + t * (132.131 + t * (-152.9423 + t * 59.2863)))))
        .clamp(0.0, 1.0);
    let g = (0.0914 + t * (2.1941 + t * (4.8429 + t * (-14.1850 + t * (4.2772 + t * 2.8295)))))
        .clamp(0.0, 1.0);
    let b = (0.1066
        + t * (12.6419 + t * (-60.5820 + t * (110.3627 + t * (-89.9031 + t * 27.3482)))))
        .clamp(0.0, 1.0);
    [r, g, b]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let n = dot(v, v).sqrt();
    if n > 1e-6 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Column-major look-at view matrix.
fn look_at(eye: [f32; 3], r: [f32; 3], u: [f32; 3], f: [f32; 3]) -> [[f32; 4]; 4] {
    [
        [r[0], u[0], -f[0], 0.0],
        [r[1], u[1], -f[1], 0.0],
        [r[2], u[2], -f[2], 0.0],
        [-dot(r, eye), -dot(u, eye), dot(f, eye), 1.0],
    ]
}

/// Column-major perspective projection for WebGPU depth range `[0, 1]`.
fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (fov_y * 0.5).tan();
    let nf = 1.0 / (near - far);
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far * nf, -1.0],
        [0.0, 0.0, far * near * nf, 0.0],
    ]
}

fn viewport_adjustment(
    viewport: Rect,
    pixels_per_point: f32,
    screen_size: [u32; 2],
) -> ViewportAdjustment {
    // egui-wgpu clamps callback viewports to the window. Correct the clip-space mapping back to
    // the original rectangle so scrolling offscreen crops the canvas instead of resizing it.
    let screen_width = screen_size[0] as i32;
    let screen_height = screen_size[1] as i32;
    let viewport_left = (viewport.min.x * pixels_per_point).round() as i32;
    let viewport_right = (viewport.max.x * pixels_per_point).round() as i32;
    let viewport_top = (viewport.min.y * pixels_per_point).round() as i32;
    let viewport_bottom = (viewport.max.y * pixels_per_point).round() as i32;

    let visible_left = viewport_left.clamp(0, screen_width);
    let visible_right = viewport_right.clamp(visible_left, screen_width);
    let visible_top = viewport_top.clamp(0, screen_height);
    let visible_bottom = viewport_bottom.clamp(visible_top, screen_height);
    let viewport_width = viewport_right - viewport_left;
    let viewport_height = viewport_bottom - viewport_top;
    let visible_width = visible_right - visible_left;
    let visible_height = visible_bottom - visible_top;

    if visible_width <= 0 || visible_height <= 0 || viewport_width <= 0 || viewport_height <= 0 {
        return ViewportAdjustment {
            matrix: identity_mat4(),
            point_scale: [1.0, 1.0],
        };
    }

    let scale_x = viewport_width as f32 / visible_width as f32;
    let scale_y = viewport_height as f32 / visible_height as f32;
    let viewport_center_x = (viewport_left + viewport_right) as f32 * 0.5;
    let viewport_center_y = (viewport_top + viewport_bottom) as f32 * 0.5;
    let visible_center_x = (visible_left + visible_right) as f32 * 0.5;
    let visible_center_y = (visible_top + visible_bottom) as f32 * 0.5;
    let offset_x = 2.0 * (viewport_center_x - visible_center_x) / visible_width as f32;
    let offset_y = 2.0 * (visible_center_y - viewport_center_y) / visible_height as f32;

    ViewportAdjustment {
        matrix: [
            [scale_x, 0.0, 0.0, 0.0],
            [0.0, scale_y, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [offset_x, offset_y, 0.0, 1.0],
        ],
        point_scale: [scale_x, scale_y],
    }
}

fn identity_mat4() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mul_mat4(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fully_visible_viewport_does_not_adjust_projection() {
        let adjustment = viewport_adjustment(
            Rect::from_min_max(egui::pos2(100.0, 80.0), egui::pos2(420.0, 400.0)),
            1.0,
            [800, 600],
        );

        assert_eq!(adjustment.matrix, identity_mat4());
        assert_eq!(adjustment.point_scale, [1.0, 1.0]);
    }

    #[test]
    fn viewport_above_screen_preserves_original_geometry() {
        let adjustment = viewport_adjustment(
            Rect::from_min_max(egui::pos2(100.0, -100.0), egui::pos2(420.0, 220.0)),
            1.0,
            [800, 600],
        );

        assert_eq!(adjustment.point_scale, [1.0, 320.0 / 220.0]);
        assert_eq!(adjustment.matrix[0][0], 1.0);
        assert_eq!(adjustment.matrix[1][1], 320.0 / 220.0);
        assert!((adjustment.matrix[3][1] - 100.0 / 220.0).abs() < 1e-6);
    }

    #[test]
    fn viewport_beyond_right_edge_preserves_original_geometry() {
        let adjustment = viewport_adjustment(
            Rect::from_min_max(egui::pos2(600.0, 80.0), egui::pos2(920.0, 400.0)),
            1.0,
            [800, 600],
        );

        assert_eq!(adjustment.point_scale, [320.0 / 200.0, 1.0]);
        assert!((adjustment.matrix[3][0] - 120.0 / 200.0).abs() < 1e-6);
    }

    #[test]
    fn projects_origin_to_viewport_center() {
        let viewport = Rect::from_min_max(pos2(100.0, 50.0), pos2(500.0, 350.0));

        assert_eq!(
            project([0.0, 0.0, 0.0], &identity_mat4(), viewport),
            Some(viewport.center())
        );
    }

    #[test]
    fn rejects_points_behind_camera() {
        let viewport = Rect::from_min_max(pos2(0.0, 0.0), pos2(100.0, 100.0));
        let mut projection = identity_mat4();
        projection[2][3] = 1.0;

        assert_eq!(project([0.0, 0.0, -1.0], &projection, viewport), None);
    }
}
