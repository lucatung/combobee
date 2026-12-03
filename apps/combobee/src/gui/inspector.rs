//! The inspector: everything about the selected node's output, in one panel.
//!
//! It shows the node's parameters, a zoomable view of its latest image with optional geometric
//! annotations and pixel values under the pointer, and the run's timing. The crop operator shows
//! its input image so a rectangle can be drawn in the coordinate space used by its parameters.
//! Images are converted to display pixels here, on the UI thread, only for the selected node and
//! only when its report changes, so a large image cannot make the interface sluggish.

use combobee_utils::i18n::{localized, tr, tr_text, trf};
use combobee_vision::image::Image;
use combobee_vision::preview::{self, DisplayRange};
use combobee_workflow::{
    ImageAnnotation, ImageAnnotationShape, ImageEdit, Metrics, NodeId, NodeReport, NodeStatus,
    ParamValue, Params, Payload, Table, Workbench,
};
use egui::{
    Align2, Color32, ColorImage, CursorIcon, FontId, Grid, PointerButton, Rect, RichText,
    ScrollArea, Sense, Stroke, TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};

use super::canvas::{format_duration, sample_label};
use super::cloud_view::CloudViewer;
use super::dialogs::Dialogs;
use super::theme;
use super::widgets;

const VIEWER_HEIGHT: f32 = 300.0;
const MAX_VIEW_ZOOM: f32 = 64.0;

struct Shown {
    node: NodeId,
    port: usize,
    sequence: u64,
    range: DisplayRange,
    nearest: bool,
    texture: TextureHandle,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Roi {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[derive(Default)]
struct RoiEdit {
    roi: Option<Roi>,
    history_started: bool,
    history_stopped: bool,
}

/// The output views and cached conversions behind the inspector panel.
pub struct Inspector {
    shown: Option<Shown>,
    cloud_viewer: CloudViewer,
    selected_node: Option<NodeId>,
    selected_output: usize,
    range: DisplayRange,
    /// Fit the image into the viewer instead of using `zoom` and `pan`.
    fit: bool,
    zoom: f32,
    /// The offset of the image center from the viewer center, in screen points.
    pan: Vec2,
    show_annotations: bool,
}

impl Inspector {
    pub fn new() -> Self {
        Self {
            shown: None,
            cloud_viewer: CloudViewer::new(),
            selected_node: None,
            selected_output: 0,
            range: DisplayRange::Full,
            fit: true,
            zoom: 1.0,
            pan: Vec2::ZERO,
            show_annotations: true,
        }
    }

    /// Draws the panel for `node`, or an overview when nothing is selected. Parameter edits are
    /// applied to the workbench's workflow; the returned message reports a refused edit.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        bench: &mut Workbench,
        node: Option<NodeId>,
        dialogs: &mut Dialogs,
    ) -> Option<String> {
        let Some(id) = node.filter(|id| bench.workflow().node(*id).is_some()) else {
            self.overview(ui, bench);
            return None;
        };
        let mut notice = None;
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                notice = self.details(ui, bench, id, dialogs);
            });
        notice
    }

    fn overview(&self, ui: &mut Ui, bench: &Workbench) {
        ui.add_space(24.0);
        ui.vertical_centered(|ui| {
            ui.label(RichText::new(tr!("Nothing selected", "未选中节点")).heading());
            ui.label(
                RichText::new(tr!(
                    "Select a node to see its output and parameters.",
                    "选择一个节点以查看其输出和参数。"
                ))
                .color(theme::TEXT_DIM),
            );
        });
        ui.add_space(16.0);
        widgets::section_title(ui, tr!("Workflow", "工作流"));
        let workflow = bench.workflow();
        ui.label(trf!(
            "{0} nodes · {1} connections",
            "{0} 个节点 · {1} 条连线",
            &[
                &workflow.len().to_string(),
                &workflow.edges().count().to_string(),
            ],
        ));
        if let Some(report) = bench.report() {
            let elapsed = format_duration(report.elapsed);
            let evaluations = report.sequence.to_string();
            let plural = if report.sequence == 1 { "" } else { "s" };
            ui.label(
                RichText::new(trf!(
                    "Last run {0} · {1} evaluation{2}",
                    "上次运行 {0} · 求值 {1} 次",
                    &[&elapsed, &evaluations, plural],
                ))
                .color(theme::TEXT_DIM),
            );
        }
    }

    fn details(
        &mut self,
        ui: &mut Ui,
        bench: &mut Workbench,
        id: NodeId,
        dialogs: &mut Dialogs,
    ) -> Option<String> {
        let mut notice = None;
        let (operator, params) = {
            let node = bench.workflow().node(id)?;
            (node.operator(), node.params().clone())
        };
        let report = bench.report().and_then(|report| {
            report
                .nodes
                .get(&id)
                .map(|node| (report.sequence, node.clone()))
        });
        ui.add_space(4.0);
        ui.label(RichText::new(localized(operator.title)).heading());
        ui.label(RichText::new(localized(operator.description)).color(theme::TEXT_DIM));
        ui.add_space(8.0);

        if !operator.params.is_empty() {
            widgets::section_title(ui, tr!("Parameters", "参数"));
            for definition in operator.params {
                let Some(value) = params.get(definition.name) else {
                    continue;
                };
                let edit = ui
                    .push_id(("inspector", id, definition.name), |ui| {
                        widgets::param_row(ui, definition, value, dialogs.busy())
                    })
                    .inner;
                if edit.history_started {
                    bench.workflow_mut().begin_edit();
                }
                if let Some(edited) = edit.value
                    && let Err(error) = bench.workflow_mut().set_param(id, definition.name, edited)
                {
                    notice = Some(error.to_string());
                }
                if edit.history_stopped {
                    bench.workflow_mut().end_edit();
                }
                if let Some((kind, initial)) = edit.browse {
                    dialogs.pick_parameter(
                        id,
                        definition.name,
                        kind,
                        &initial,
                        localized(definition.label),
                    );
                }
            }
            ui.add_space(8.0);
        }

        widgets::section_title(ui, tr!("Output", "输出"));
        let Some((sequence, report)) = report else {
            ui.label(
                RichText::new(tr!(
                    "Run the workflow to see this node's output.",
                    "运行工作流以查看此节点的输出。"
                ))
                .color(theme::TEXT_DIM),
            );
            return notice;
        };
        if self.selected_node != Some(id) {
            self.selected_node = Some(id);
            self.selected_output = report
                .outputs
                .iter()
                .position(|payload| !payload.image_annotations().is_empty())
                .unwrap_or(0);
        }
        self.status_line(ui, &report);
        if report.status != NodeStatus::Done {
            return notice;
        }
        if report.outputs.is_empty() {
            ui.label(
                RichText::new(tr!(
                    "This operator is a sink and produces no output payload.",
                    "此算子是输出端，不产生输出数据。"
                ))
                .color(theme::TEXT_DIM),
            );
            return notice;
        }
        if self.selected_output >= report.outputs.len() {
            self.selected_output = 0;
        }
        if report.outputs.len() > 1 {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for (index, port_def) in operator.outputs.iter().enumerate() {
                    let selected = self.selected_output == index;
                    if ui
                        .selectable_label(selected, localized(port_def.label))
                        .clicked()
                    {
                        self.selected_output = index;
                    }
                }
            });
            ui.add_space(4.0);
        }
        let port = self.selected_output;
        match &report.outputs[port] {
            Payload::Image(image) => {
                let image = image.clone();
                self.refresh(ui, id, port, sequence, &image);
                self.viewer_controls(ui, &image, &[]);
                self.viewer(ui, &image, &[], None);
                ui.add_space(16.0);
            }
            Payload::AnnotatedImage(image) => {
                let annotations = image.annotations();
                let edit = image.edit();
                let display_image = image.inspector_image().clone();
                self.refresh(ui, id, port, sequence, &display_image);
                self.viewer_controls(ui, &display_image, annotations);
                let roi = edit.map(|edit| roi_from_params(&params, edit));
                let edit_result = self.viewer(ui, &display_image, annotations, roi);
                if edit_result.history_started {
                    bench.workflow_mut().begin_edit();
                }
                if let (Some(edit), Some(roi)) = (edit, edit_result.roi) {
                    for (name, value) in roi.params(edit) {
                        if let Err(error) =
                            bench
                                .workflow_mut()
                                .set_param(id, name, ParamValue::Int(value as i64))
                        {
                            notice = Some(error.to_string());
                        }
                    }
                }
                if edit_result.history_stopped {
                    bench.workflow_mut().end_edit();
                }
                ui.add_space(16.0);
            }
            Payload::PointCloud(cloud) => {
                let cloud = cloud.clone();
                self.cloud_viewer.show(ui, id, port, &cloud);
                ui.add_space(16.0);
            }
            Payload::Metrics(metrics) => {
                metrics_view(ui, metrics);
                ui.add_space(16.0);
            }
            Payload::Table(table) => {
                table_view(ui, table);
                ui.add_space(16.0);
            }
        }
        notice
    }

    fn status_line(&self, ui: &mut Ui, report: &NodeReport) {
        let (text, color) = match &report.status {
            NodeStatus::Done => {
                let duration = format_duration(report.duration);
                let frame = report.frame.map_or(String::new(), |frame| {
                    trf!(" · frame {0}", " · 第 {0} 帧", &[&frame.to_string()])
                });
                (
                    trf!("Done in {0}{1}", "完成，耗时 {0}{1}", &[&duration, &frame]),
                    theme::OK,
                )
            }
            NodeStatus::Failed(message) => (tr_text(message).into_owned(), theme::ERROR),
            NodeStatus::Blocked(message) => (tr_text(message).into_owned(), theme::WARNING),
            NodeStatus::Skipped => (tr!("Skipped", "已跳过").into(), theme::TEXT_DIM),
            NodeStatus::Ended => (
                tr!("The source has no more frames.", "源已没有更多帧。").into(),
                theme::WARNING,
            ),
        };
        ui.label(RichText::new(text).color(color));
    }

    /// Rebuilds the display texture when the node, output port, report, or display range changed.
    fn refresh(&mut self, ui: &Ui, node: NodeId, port: usize, sequence: u64, image: &Image) {
        let target_changed = self
            .shown
            .as_ref()
            .is_none_or(|shown| shown.node != node || shown.port != port);
        let stale = target_changed
            || self
                .shown
                .as_ref()
                .is_some_and(|shown| shown.sequence != sequence || shown.range != self.range);
        if target_changed {
            self.fit = true;
        }
        if stale {
            let color = shown_image(image, self.range);
            let nearest = self.shown.as_ref().is_some_and(|shown| shown.nearest);
            let options = texture_options(nearest);
            match self.shown.as_mut() {
                Some(shown) => {
                    shown.texture.set(color, options);
                    shown.node = node;
                    shown.port = port;
                    shown.sequence = sequence;
                    shown.range = self.range;
                }
                None => {
                    let texture = ui.ctx().load_texture("inspector-image", color, options);
                    self.shown = Some(Shown {
                        node,
                        port,
                        sequence,
                        range: self.range,
                        nearest,
                        texture,
                    });
                }
            }
        }
    }

    fn viewer_controls(&mut self, ui: &mut Ui, image: &Image, annotations: &[ImageAnnotation]) {
        ui.horizontal(|ui| {
            let channels = image.channels().to_string();
            let channel_plural = if image.channels() == 1 { "" } else { "s" };
            let sample = sample_label(image.sample_type());
            ui.label(
                RichText::new(trf!(
                    "{0}×{1} · {2} channel{3} · {4}",
                    "{0}×{1} · {2} 通道 · {4}",
                    &[
                        &image.width().to_string(),
                        &image.height().to_string(),
                        &channels,
                        channel_plural,
                        &sample,
                    ],
                ))
                .color(theme::TEXT_DIM),
            );
        });
        if !annotations.is_empty() {
            ui.horizontal(|ui| {
                ui.checkbox(
                    &mut self.show_annotations,
                    tr!("Show annotations", "显示标注"),
                );
            });
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr!("Range", "范围")).color(theme::TEXT_DIM))
                .on_hover_text(tr!("Full maps the whole range of the sample type; Auto stretches the values present in the image.", "“完整”映射采样类型的整个取值范围；“自动”拉伸图像中实际出现的值。"));
            widgets::segmented(
                ui,
                132.0,
                &mut self.range,
                &[
                    (DisplayRange::Full, tr!("Full", "完整")),
                    (DisplayRange::Auto, tr!("Auto", "自动")),
                ],
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("1:1").clicked() {
                    self.fit = false;
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                }
                if ui.button(tr!("Fit", "适应视图")).clicked() {
                    self.fit = true;
                }
            });
        });
    }

    fn viewer(
        &mut self,
        ui: &mut Ui,
        image: &Image,
        annotations: &[ImageAnnotation],
        roi: Option<Roi>,
    ) -> RoiEdit {
        let mut roi_edit = RoiEdit::default();
        let Some(shown) = self.shown.as_mut() else {
            return roi_edit;
        };
        let (rect, response) = ui.allocate_exact_size(
            vec2(ui.available_width(), VIEWER_HEIGHT),
            Sense::click_and_drag(),
        );
        let response = if roi.is_some() {
            response.on_hover_cursor(CursorIcon::Crosshair)
        } else {
            response
        };
        let image_size = vec2(image.width() as f32, image.height() as f32);
        let fit_zoom = (rect.width() / image_size.x)
            .min(rect.height() / image_size.y)
            .min(8.0);
        if self.fit {
            self.zoom = fit_zoom;
            self.pan = Vec2::ZERO;
        }
        let pan_drag = if roi.is_some() {
            response.dragged_by(PointerButton::Secondary)
                || response.dragged_by(PointerButton::Middle)
        } else {
            response.dragged()
        };
        if pan_drag {
            self.pan += response.drag_delta();
            self.fit = false;
        }
        if response.double_clicked() {
            self.fit = true;
        }
        if let Some(pointer) = response.hover_pos() {
            let scroll = widgets::take_vertical_scroll(ui, &response);
            if scroll != 0.0 {
                let zoom = (self.zoom * (scroll * 0.002).exp())
                    .clamp(fit_zoom.min(1.0) * 0.5, MAX_VIEW_ZOOM);
                let ratio = zoom / self.zoom;
                let anchor = pointer - rect.center();
                self.pan = anchor - (anchor - self.pan) * ratio;
                self.zoom = zoom;
                self.fit = false;
            }
        }
        let nearest = self.zoom >= 1.5;
        if shown.nearest != nearest {
            shown.nearest = nearest;
            shown
                .texture
                .set(shown_image(image, self.range), texture_options(nearest));
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme::CANVAS);
        checker(&painter, rect);
        let image_rect = Rect::from_center_size(rect.center() + self.pan, image_size * self.zoom);
        painter.image(
            shown.texture.id(),
            image_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            theme::IMAGE_TINT,
        );
        let shown_roi = if let Some(roi) = roi {
            if response.dragged_by(PointerButton::Primary)
                && let (Some(end), Some(delta)) =
                    (response.interact_pointer_pos(), response.total_drag_delta())
            {
                roi_edit.roi = Some(roi_from_drag(
                    end - delta,
                    end,
                    image_rect,
                    self.zoom,
                    image_size,
                ));
            }
            roi_edit.history_started = response.drag_started_by(PointerButton::Primary);
            roi_edit.history_stopped = response.drag_stopped_by(PointerButton::Primary);
            roi_edit.roi.or(Some(roi))
        } else {
            None
        };
        if let Some(roi) = shown_roi {
            draw_roi(&painter, image_rect, self.zoom, roi);
        }
        if self.show_annotations {
            draw_annotations(&painter, image_rect, self.zoom, annotations);
        }
        let readout = response.hover_pos().and_then(|pointer| {
            let pixel = (pointer - image_rect.min) / self.zoom;
            let (x, y) = (pixel.x.floor(), pixel.y.floor());
            (x >= 0.0 && y >= 0.0 && x < image_size.x && y < image_size.y)
                .then_some((x as u32, y as u32))
        });
        ui.add_space(2.0);
        ui.label(
            RichText::new(match readout {
                Some((x, y)) => pixel_text(image, x, y),
                None => trf!(
                    "{0}% · scroll to zoom, drag to pan",
                    "{0}% · 滚轮缩放，拖拽平移",
                    &[&format!("{:.0}", self.zoom * 100.0)],
                ),
            })
            .monospace()
            .small()
            .color(theme::TEXT_DIM),
        );
        if roi.is_some() {
            ui.label(
                RichText::new(tr!(
                    "Drag on the input image to set the ROI. Right-drag to pan.",
                    "在输入图像上拖拽以设置 ROI；右键拖拽可平移。"
                ))
                .small()
                .color(theme::TEXT_DIM),
            );
        }
        roi_edit
    }
}

impl Roi {
    fn params(self, edit: ImageEdit) -> [(&'static str, u32); 4] {
        match edit {
            ImageEdit::Rectangle {
                x_param,
                y_param,
                width_param,
                height_param,
            } => [
                (x_param, self.x),
                (y_param, self.y),
                (width_param, self.width),
                (height_param, self.height),
            ],
        }
    }
}

fn roi_from_params(params: &Params, edit: ImageEdit) -> Roi {
    match edit {
        ImageEdit::Rectangle {
            x_param,
            y_param,
            width_param,
            height_param,
        } => Roi {
            x: params.int(x_param) as u32,
            y: params.int(y_param) as u32,
            width: params.int(width_param) as u32,
            height: params.int(height_param) as u32,
        },
    }
}

fn roi_from_drag(
    start: egui::Pos2,
    end: egui::Pos2,
    image_rect: Rect,
    zoom: f32,
    image_size: Vec2,
) -> Roi {
    let image_point = |point: egui::Pos2| {
        let point = (point - image_rect.min) / zoom;
        pos2(
            point.x.floor().clamp(0.0, image_size.x),
            point.y.floor().clamp(0.0, image_size.y),
        )
    };
    let start = image_point(start);
    let end = image_point(end);
    let left = start.x.min(end.x);
    let top = start.y.min(end.y);
    let right = start.x.max(end.x);
    let bottom = start.y.max(end.y);
    let max_x = (image_size.x as u32).saturating_sub(1);
    let max_y = (image_size.y as u32).saturating_sub(1);
    let x = (left as u32).min(max_x);
    let y = (top as u32).min(max_y);
    let width = ((right as u32).saturating_sub(x) + (right == left) as u32)
        .max(1)
        .min(image_size.x as u32 - x);
    let height = ((bottom as u32).saturating_sub(y) + (bottom == top) as u32)
        .max(1)
        .min(image_size.y as u32 - y);
    Roi {
        x,
        y,
        width,
        height,
    }
}

fn draw_roi(painter: &egui::Painter, image_rect: Rect, zoom: f32, roi: Roi) {
    let rect = Rect::from_min_size(
        image_rect.min + vec2(roi.x as f32, roi.y as f32) * zoom,
        vec2(roi.width as f32, roi.height as f32) * zoom,
    );
    painter.rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(97, 175, 239, 36));
    painter.rect_stroke(
        rect,
        0.0,
        Stroke::new(2.0, theme::ACCENT),
        egui::StrokeKind::Inside,
    );
}

fn draw_annotations(
    painter: &egui::Painter,
    image_rect: Rect,
    zoom: f32,
    annotations: &[ImageAnnotation],
) {
    let stroke = Stroke::new(2.0, theme::WARNING);
    for annotation in annotations {
        let screen =
            |point: [f64; 2]| image_rect.min + vec2(point[0] as f32 * zoom, point[1] as f32 * zoom);
        let (label_anchor, label_align) = match &annotation.shape {
            ImageAnnotationShape::Point(point) => {
                let point = screen(*point);
                painter.circle_filled(point, 3.0, theme::WARNING);
                (point + vec2(6.0, 6.0), Align2::LEFT_TOP)
            }
            ImageAnnotationShape::Line(points) => {
                let start = screen(points[0]);
                let end = screen(points[1]);
                painter.line_segment([start, end], stroke);
                (start + (end - start) * 0.5, Align2::CENTER_BOTTOM)
            }
            ImageAnnotationShape::Polyline(points) => {
                let points: Vec<_> = points.iter().copied().map(screen).collect();
                draw_polyline(painter, &points, stroke);
                (annotation_anchor(&points), Align2::CENTER_BOTTOM)
            }
            ImageAnnotationShape::Polygon(points) => {
                let points: Vec<_> = points.iter().copied().map(screen).collect();
                draw_polygon(painter, &points, stroke);
                (annotation_anchor(&points), Align2::CENTER_BOTTOM)
            }
            ImageAnnotationShape::Circle { center, radius } => {
                let center = screen(*center);
                painter.circle_stroke(center, (*radius as f32 * zoom).max(1.0), stroke);
                (center + vec2(5.0, -5.0), Align2::LEFT_BOTTOM)
            }
        };
        if let Some(label) = &annotation.label {
            painter.text(
                label_anchor,
                label_align,
                label,
                FontId::proportional(12.0),
                theme::WARNING,
            );
        }
    }
}

fn draw_polyline(painter: &egui::Painter, points: &[egui::Pos2], stroke: Stroke) {
    for segment in points.windows(2) {
        painter.line_segment([segment[0], segment[1]], stroke);
    }
}

fn draw_polygon(painter: &egui::Painter, points: &[egui::Pos2], stroke: Stroke) {
    draw_polyline(painter, points, stroke);
    if let (Some(first), Some(last)) = (points.first(), points.last()) {
        painter.line_segment([*last, *first], stroke);
    }
}

fn annotation_anchor(points: &[egui::Pos2]) -> egui::Pos2 {
    let Some(first) = points.first() else {
        return egui::Pos2::ZERO;
    };
    let center_x = points.iter().map(|point| point.x).sum::<f32>() / points.len() as f32;
    let top = points
        .iter()
        .map(|point| point.y)
        .reduce(f32::min)
        .unwrap_or(first.y);
    pos2(center_x, top - 5.0)
}

impl Default for Inspector {
    fn default() -> Self {
        Self::new()
    }
}

fn metrics_view(ui: &mut Ui, metrics: &Metrics) {
    if metrics.is_empty() {
        ui.label(RichText::new(tr!("No metrics.", "无指标。")).color(theme::TEXT_DIM));
        return;
    }
    ui.add_space(4.0);
    Grid::new("inspector-metrics")
        .num_columns(2)
        .striped(true)
        .spacing([16.0, 4.0])
        .show(ui, |ui| {
            for (name, value) in metrics.iter() {
                ui.label(RichText::new(name).color(theme::TEXT_DIM));
                ui.label(RichText::new(value.to_string()).monospace());
                ui.end_row();
            }
        });
}

fn table_view(ui: &mut Ui, table: &Table) {
    let rows = table.rows().len().to_string();
    let columns = table.columns().len().to_string();
    let row_plural = if table.rows().len() == 1 { "" } else { "s" };
    let column_plural = if table.columns().len() == 1 { "" } else { "s" };
    ui.label(
        RichText::new(trf!(
            "{0} row{2} · {1} column{3}",
            "{0} 行 · {1} 列",
            &[&rows, &columns, row_plural, column_plural],
        ))
        .color(theme::TEXT_DIM),
    );
    if table.columns().is_empty() {
        return;
    }
    ui.add_space(4.0);
    ScrollArea::horizontal().show(ui, |ui| {
        Grid::new("inspector-table")
            .num_columns(table.columns().len())
            .striped(true)
            .spacing([14.0, 4.0])
            .show(ui, |ui| {
                for col in table.columns() {
                    ui.label(RichText::new(col).small().strong().color(theme::TEXT_DIM));
                }
                ui.end_row();
                for row in table.rows().iter().take(200) {
                    for cell in row {
                        ui.label(RichText::new(cell.to_string()).monospace().small());
                    }
                    ui.end_row();
                }
            });
    });
    if table.rows().len() > 200 {
        ui.label(
            RichText::new(trf!(
                "Showing first 200 of {0} rows.",
                "仅显示前 200 行，共 {0} 行。",
                &[&table.rows().len().to_string()],
            ))
            .small()
            .color(theme::TEXT_FAINT),
        );
    }
}

fn texture_options(nearest: bool) -> TextureOptions {
    if nearest {
        TextureOptions::NEAREST
    } else {
        TextureOptions::LINEAR
    }
}

fn shown_image(image: &Image, range: DisplayRange) -> ColorImage {
    let pixels = preview::to_rgba(image, range);
    ColorImage::from_rgba_unmultiplied(
        [pixels.width as usize, pixels.height as usize],
        &pixels.pixels,
    )
}

/// A subtle checkerboard behind the image, so a black or transparent image is still visible.
fn checker(painter: &egui::Painter, rect: Rect) {
    let cell = 14.0;
    let columns = (rect.width() / cell).ceil() as i32;
    let rows = (rect.height() / cell).ceil() as i32;
    for row in 0..rows {
        for column in 0..columns {
            if (row + column) % 2 == 0 {
                painter.rect_filled(
                    Rect::from_min_size(
                        rect.min + vec2(column as f32 * cell, row as f32 * cell),
                        Vec2::splat(cell),
                    ),
                    0.0,
                    theme::CHECKER_TILE,
                );
            }
        }
    }
}

fn pixel_text(image: &Image, x: u32, y: u32) -> String {
    let values: Vec<String> = (0..image.channels())
        .map(|channel| number_text(image.get(x, y, channel)))
        .collect();
    format!("({x}, {y})  {}", values.join("  "))
}

fn number_text(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e9 {
        format!("{value:.0}")
    } else if value.abs() >= 1000.0 {
        format!("{value:.1}")
    } else {
        format!("{value:.3}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roi_drag_uses_image_pixels_and_normalizes_direction() {
        let image_rect = Rect::from_min_size(pos2(20.0, 30.0), vec2(200.0, 100.0));
        let forward = roi_from_drag(
            pos2(60.0, 50.0),
            pos2(140.0, 100.0),
            image_rect,
            2.0,
            vec2(100.0, 50.0),
        );
        let reverse = roi_from_drag(
            pos2(140.0, 100.0),
            pos2(60.0, 50.0),
            image_rect,
            2.0,
            vec2(100.0, 50.0),
        );

        assert_eq!(
            forward,
            Roi {
                x: 20,
                y: 10,
                width: 40,
                height: 25,
            }
        );
        assert_eq!(reverse, forward);
    }

    #[test]
    fn roi_drag_clamps_to_image_and_keeps_a_pixel() {
        let image_rect = Rect::from_min_size(pos2(10.0, 10.0), vec2(50.0, 40.0));

        assert_eq!(
            roi_from_drag(
                pos2(-20.0, -30.0),
                pos2(100.0, 100.0),
                image_rect,
                1.0,
                vec2(50.0, 40.0),
            ),
            Roi {
                x: 0,
                y: 0,
                width: 50,
                height: 40,
            }
        );
        assert_eq!(
            roi_from_drag(
                pos2(60.0, 50.0),
                pos2(60.0, 50.0),
                image_rect,
                1.0,
                vec2(50.0, 40.0),
            ),
            Roi {
                x: 49,
                y: 39,
                width: 1,
                height: 1,
            }
        );
    }
}
