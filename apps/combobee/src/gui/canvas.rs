//! The node canvas: an infinite, zoomable surface where operators are placed, wired together, and
//! edited.
//!
//! The canvas draws a [`Workbench`]'s workflow and edits it directly, so the agent and the user
//! always see the same graph. Each node is a card with a title, a thumbnail of its latest output,
//! and its parameters as live controls; a node that cannot run says why in place of the thumbnail.
//!
//! Nodes live in canvas units on their own egui layer, which egui scales and translates, so widgets
//! inside nodes zoom with the graph.

use std::collections::{BTreeSet, HashMap};

use combobee_utils::i18n::{LocalizedDynamicText, localized};
use combobee_workflow::{
    Connection, Node, NodeId, NodeReport, NodeStatus, ParamValue, Params, Report, Workbench,
    Workflow, WorkflowError,
};
use egui::emath::TSTransform;
use egui::epaint::{CubicBezierShape, PathStroke, RectShape};
use egui::text_selection::LabelSelectionState;
use egui::{
    Align, Color32, ColorImage, Context, CornerRadius, DragAndDrop, Event, Frame, Key, LayerId,
    Layout, Margin, Modifiers, PointerButton, Pos2, Rect, Response, RichText, Sense, Shape,
    StrokeKind, TextureHandle, TextureOptions, Ui, UiBuilder, Vec2, pos2, vec2,
};

use super::dialogs::Dialogs;
use super::palette::OperatorDrag;
use super::theme;
use super::widgets;

const NODE_WIDTH: f32 = 244.0;
const HEADER_HEIGHT: f32 = 36.0;
const PORT_RADIUS: f32 = 6.5;
const PORT_SPACING: f32 = 22.0;
const MAX_THUMBNAIL_HEIGHT: f32 = 150.0;
const MIN_ZOOM: f32 = 0.3;
const MAX_ZOOM: f32 = 1.5;
const GRID_SPACING: f32 = 28.0;
/// A wire dropped within this many canvas units of an input port connects to it.
const SNAP_DISTANCE: f32 = 26.0;
const NODE_CLIPBOARD_TEXT: &str = "\u{1}combobee:node";

struct Thumbnail {
    texture: TextureHandle,
}

#[derive(Clone)]
struct NodeTemplate {
    operator: &'static str,
    params: Params,
    enabled: bool,
}

#[derive(Clone)]
struct Marquee {
    start: Pos2,
    current: Pos2,
    base: BTreeSet<NodeId>,
    base_primary: Option<NodeId>,
    additive: bool,
}

/// What the user did in one frame. Collected while drawing and applied afterwards, because the
/// drawing borrows the workflow.
#[derive(Default)]
struct Actions {
    moves: Vec<(NodeId, Vec2)>,
    pressed: Option<(NodeId, Press)>,
    edits: Vec<(NodeId, &'static str, ParamValue)>,
    enabled: Vec<(NodeId, bool)>,
    deletes: Vec<NodeId>,
    disconnects: Vec<(NodeId, usize)>,
    connects: Vec<(Connection, NodeId, usize)>,
    adds: Vec<(&'static str, Pos2)>,
    templates: Vec<(NodeTemplate, Pos2)>,
    /// Image files dropped from the desktop, each with where it landed.
    files: Vec<(Pos2, String)>,
    history_started: bool,
    history_stopped: bool,
    history_ongoing: bool,
}

#[derive(Clone, Copy)]
enum Press {
    DragStart,
    Click { additive: bool },
}

/// The pan, zoom, selection, and in-progress interaction of one canvas.
pub struct Canvas {
    /// Where the canvas origin sits, relative to the top-left corner of the canvas rectangle.
    pan: Vec2,
    zoom: f32,
    fit_requested: bool,
    /// Draw order, back to front; a pressed node moves to the end.
    z_order: Vec<NodeId>,
    selection: BTreeSet<NodeId>,
    primary: Option<NodeId>,
    marquee: Option<Marquee>,
    /// The node and output port a wire being dragged started from.
    wire: Option<Connection>,
    clipboard: Option<NodeTemplate>,
    /// The size each node had last frame, used to hit-test before this frame's layout.
    sizes: HashMap<NodeId, Vec2>,
    thumbnails: HashMap<NodeId, Thumbnail>,
    thumbnails_sequence: u64,
    /// The canvas rectangle in screen points, as of the last frame.
    outer: Rect,
}

impl Canvas {
    pub fn new() -> Self {
        Self {
            pan: Vec2::ZERO,
            zoom: 1.0,
            fit_requested: true,
            z_order: Vec::new(),
            selection: BTreeSet::new(),
            primary: None,
            marquee: None,
            wire: None,
            clipboard: None,
            sizes: HashMap::new(),
            thumbnails: HashMap::new(),
            thumbnails_sequence: 0,
            outer: Rect::ZERO,
        }
    }

    /// The node the inspector shows: the one most recently selected, if it is still selected.
    pub fn primary(&self) -> Option<NodeId> {
        self.primary.filter(|id| self.selection.contains(id))
    }

    /// Fits the whole graph into the view at the next frame.
    pub fn request_fit(&mut self) {
        self.fit_requested = true;
    }

    /// Adds a node of `operator` at the center of the visible canvas and selects it.
    pub fn add_at_center(&mut self, bench: &mut Workbench, operator: &str) -> Option<String> {
        let center = self.to_scene(self.outer.center());
        self.add_node(bench, operator, center)
    }

    /// Draws the canvas into the rest of `ui` and applies what the user did to `bench`.
    ///
    /// Returns a short message when an action was refused, for the status bar.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        bench: &mut Workbench,
        dialogs: &mut Dialogs,
    ) -> Option<String> {
        let ctx = ui.ctx().clone();
        let (outer, background) =
            ui.allocate_exact_size(ui.available_size_before_wrap(), Sense::click_and_drag());
        self.outer = outer;
        self.sync_order(bench.workflow());
        if self.fit_requested && outer.width() > 1.0 {
            self.fit(bench.workflow(), outer);
        }
        self.view_input(ui, outer);
        let to_global = self.transform();

        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, 0.0, theme::CANVAS);
        self.paint_grid(&painter, outer);

        if let Some(report) = bench.report() {
            self.sync_thumbnails(&ctx, report);
        }

        let layer = LayerId::new(ui.layer_id().order, ui.scope_id().with("canvas-scene"));
        ctx.set_sublayer(ui.layer_id(), layer);
        let mut scene = ui.new_child(
            UiBuilder::new()
                .layer_id(layer)
                .max_rect(Rect::from_min_size(Pos2::ZERO, Vec2::splat(1.0))),
        );
        scene.set_clip_rect(to_global.inverse() * outer);
        ctx.set_transform_layer(layer, to_global);

        let mut actions = Actions::default();
        let mut notice = None;
        {
            let workflow = bench.workflow();
            self.update_marquee(&ctx, &background, workflow);
            let report = bench.report();
            let wires = scene.painter().add(Shape::Noop);
            for id in self.z_order.clone() {
                if let Some(node) = workflow.node(id) {
                    self.show_node(
                        &mut scene,
                        workflow,
                        node,
                        report.and_then(|report| report.nodes.get(&id)),
                        &mut actions,
                        dialogs,
                    );
                }
            }
            scene
                .painter()
                .set(wires, Shape::Vec(self.wire_shapes(workflow)));
            notice = notice.or(self.wire_drag(&ctx, &scene, to_global, workflow, &mut actions));
        }

        self.external_drops(&ctx, outer, to_global, &mut actions);
        if let Some(rect) = self.marquee_rect(to_global) {
            let overlay = ctx.debug_painter();
            overlay.rect_filled(rect, 0.0, theme::ACCENT_WASH);
            overlay.rect_stroke(
                rect,
                CornerRadius::ZERO,
                theme::stroke(1.5, theme::ACCENT),
                StrokeKind::Inside,
            );
        }
        if workflow_is_empty(bench.workflow()) {
            painter.text(
                outer.center(),
                egui::Align2::CENTER_CENTER,
                localized!(
                    "Drag an operator or image file here to add a node",
                    "将算子或图像文件拖到这里以添加节点"
                ),
                egui::FontId::proportional(15.0),
                theme::TEXT_FAINT,
            );
        }
        if background.clicked() {
            self.selection.clear();
            self.primary = None;
        }
        self.keyboard(&ctx, bench.workflow(), outer, &mut actions);
        notice.or(self.apply(bench, actions))
    }

    fn transform(&self) -> TSTransform {
        TSTransform::new(self.outer.min.to_vec2() + self.pan, self.zoom)
    }

    fn to_scene(&self, screen: Pos2) -> Pos2 {
        self.transform().inverse() * screen
    }

    fn sync_order(&mut self, workflow: &Workflow) {
        self.z_order.retain(|id| workflow.node(*id).is_some());
        self.sizes.retain(|id, _| workflow.node(*id).is_some());
        self.selection.retain(|id| workflow.node(*id).is_some());
        for node in workflow.nodes() {
            if !self.z_order.contains(&node.id()) {
                self.z_order.push(node.id());
            }
        }
    }

    fn fit(&mut self, workflow: &Workflow, outer: Rect) {
        // Nodes have not been laid out yet on the first frame, so their sizes are guesses; fit
        // again once they are known.
        self.fit_requested = self.sizes.is_empty() && !workflow.is_empty();
        let bounds = workflow
            .nodes()
            .map(|node| {
                let size = self
                    .sizes
                    .get(&node.id())
                    .copied()
                    .unwrap_or(vec2(NODE_WIDTH, 260.0));
                Rect::from_min_size(Pos2::from(node.position()), size)
            })
            .reduce(|a, b| a.union(b));
        let Some(bounds) = bounds else {
            self.zoom = 1.0;
            self.pan = outer.size() / 2.0;
            return;
        };
        let bounds = bounds.expand(48.0);
        self.zoom = (outer.width() / bounds.width())
            .min(outer.height() / bounds.height())
            .clamp(MIN_ZOOM, 1.0);
        self.pan = outer.size() / 2.0 - bounds.center().to_vec2() * self.zoom;
    }

    fn view_input(&mut self, ui: &Ui, outer: Rect) {
        let ctx = ui.ctx();
        let Some(pointer) = ctx.input(|input| input.pointer.latest_pos()) else {
            return;
        };
        let on_canvas = outer.contains(pointer)
            && ctx
                .layer_id_at(pointer)
                .is_none_or(|layer| layer.order == ui.layer_id().order);
        if !on_canvas {
            return;
        }
        let (middle, delta, scroll, pinch) = ctx.input(|input| {
            (
                input.pointer.button_down(PointerButton::Middle),
                input.pointer.delta(),
                input.smooth_scroll_delta.y,
                input.zoom_delta(),
            )
        });
        if middle {
            self.pan += delta;
        }
        let factor = pinch * (scroll * 0.0015).exp();
        if factor != 1.0 {
            let zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
            let ratio = zoom / self.zoom;
            let anchor = pointer - outer.min;
            self.pan = anchor - (anchor - self.pan) * ratio;
            self.zoom = zoom;
        }
    }

    fn update_marquee(&mut self, ctx: &Context, background: &Response, workflow: &Workflow) {
        if background.drag_started_by(PointerButton::Primary) {
            let start = background
                .interact_pointer_pos()
                .zip(background.total_drag_delta())
                .map(|(pointer, delta)| self.to_scene(pointer - delta));
            if let Some(start) = start {
                self.marquee = Some(Marquee {
                    start,
                    current: start,
                    base: self.selection.clone(),
                    base_primary: self.primary,
                    additive: ctx.input(|input| input.modifiers.command || input.modifiers.shift),
                });
            }
        }
        let Some(marquee) = self.marquee.clone() else {
            return;
        };
        if ctx.input(|input| input.key_pressed(Key::Escape)) {
            self.selection = marquee.base;
            self.primary = marquee.base_primary;
            self.marquee = None;
            return;
        }
        let Some(end) = ctx
            .input(|input| input.pointer.latest_pos())
            .map(|pointer| self.to_scene(pointer))
        else {
            return;
        };
        if let Some(active) = &mut self.marquee {
            active.current = end;
        }
        let area = Rect::from_two_pos(marquee.start, end);
        let covered = nodes_in_rect(workflow, &self.sizes, area);
        let covered_primary = self
            .z_order
            .iter()
            .rev()
            .find(|id| covered.contains(id))
            .copied();
        self.selection = if marquee.additive {
            marquee.base.union(&covered).copied().collect()
        } else {
            covered
        };
        self.primary = covered_primary
            .or(marquee.base_primary)
            .filter(|id| self.selection.contains(id));
        if ctx.input(|input| input.pointer.button_released(PointerButton::Primary)) {
            self.marquee = None;
        }
    }

    fn marquee_rect(&self, to_global: TSTransform) -> Option<Rect> {
        let marquee = self.marquee.as_ref()?;
        Some(to_global * Rect::from_two_pos(marquee.start, marquee.current))
    }

    fn paint_grid(&self, painter: &egui::Painter, outer: Rect) {
        let mut spacing = GRID_SPACING;
        while spacing * self.zoom < 14.0 {
            spacing *= 2.0;
        }
        let visible = self.transform().inverse() * outer;
        let first_x = (visible.min.x / spacing).floor() as i32;
        let last_x = (visible.max.x / spacing).ceil() as i32;
        let first_y = (visible.min.y / spacing).floor() as i32;
        let last_y = (visible.max.y / spacing).ceil() as i32;
        let transform = self.transform();
        let size = Vec2::splat((1.6 * self.zoom).max(1.0));
        for y in first_y..=last_y {
            for x in first_x..=last_x {
                let at = transform * pos2(x as f32 * spacing, y as f32 * spacing);
                painter.rect_filled(Rect::from_center_size(at, size), 0.0, theme::GRID);
            }
        }
    }

    fn sync_thumbnails(&mut self, ctx: &Context, report: &Report) {
        if report.sequence == self.thumbnails_sequence {
            return;
        }
        self.thumbnails_sequence = report.sequence;
        self.thumbnails
            .retain(|id, _| report.nodes.contains_key(id));
        for (id, node) in &report.nodes {
            let Some(pixels) = &node.thumbnail else {
                self.thumbnails.remove(id);
                continue;
            };
            let image = ColorImage::from_rgba_unmultiplied(
                [pixels.width as usize, pixels.height as usize],
                &pixels.pixels,
            );
            match self.thumbnails.get_mut(id) {
                Some(thumbnail) => thumbnail.texture.set(image, TextureOptions::LINEAR),
                None => {
                    let texture =
                        ctx.load_texture(format!("thumbnail-{id}"), image, TextureOptions::LINEAR);
                    self.thumbnails.insert(*id, Thumbnail { texture });
                }
            }
        }
    }

    fn show_node(
        &mut self,
        ui: &mut Ui,
        workflow: &Workflow,
        node: &Node,
        report: Option<&NodeReport>,
        actions: &mut Actions,
        dialogs: &mut Dialogs,
    ) {
        let id = node.id();
        let origin = Pos2::from(node.position());
        let previous = self
            .sizes
            .get(&id)
            .copied()
            .unwrap_or(vec2(NODE_WIDTH, 140.0));
        let selected = self.selection.contains(&id);

        let body = ui.interact(
            Rect::from_min_size(origin, previous),
            ui.scope_id().with(("node", id)),
            Sense::click_and_drag(),
        );
        if body.drag_started_by(PointerButton::Primary) {
            actions.pressed = Some((id, Press::DragStart));
            actions.history_started = true;
        }
        if body.dragged_by(PointerButton::Primary) {
            actions.moves.push((id, body.drag_delta()));
            actions.history_ongoing = true;
        }
        if body.drag_stopped_by(PointerButton::Primary) {
            actions.history_stopped = true;
        }
        if body.clicked() {
            let additive = ui.input(|input| input.modifiers.command || input.modifiers.shift);
            actions.pressed = Some((id, Press::Click { additive }));
        }
        if body.secondary_clicked() && !selected {
            actions.pressed = Some((id, Press::Click { additive: false }));
        }
        body.context_menu(|ui| {
            if ui.button(localized!("Duplicate", "创建副本")).clicked() {
                let [x, y] = node.position();
                let at = pos2(
                    x + NODE_WIDTH / 2.0 + GRID_SPACING,
                    y + HEADER_HEIGHT / 2.0 + GRID_SPACING,
                );
                actions.templates.push((NodeTemplate::from(node), at));
                ui.close();
            }
            if ui
                .button(localized!("Disconnect inputs", "断开输入"))
                .clicked()
            {
                actions
                    .disconnects
                    .extend((0..node.inputs().len()).map(|port| (id, port)));
                ui.close();
            }
            let enabled_label = if node.is_enabled() {
                localized!("Disable", "禁用")
            } else {
                localized!("Enable", "启用")
            };
            if ui.button(enabled_label).clicked() {
                actions.enabled.push((id, !node.is_enabled()));
                ui.close();
            }
            if ui.button(localized!("Delete", "删除")).clicked() {
                actions.deletes.push(id);
                ui.close();
            }
        });

        let background = ui.painter().add(Shape::Noop);
        let mut content = ui.new_child(
            UiBuilder::new()
                .id_salt(("node-content", id))
                .max_rect(Rect::from_min_size(origin, vec2(NODE_WIDTH, 4000.0)))
                .layout(Layout::top_down(Align::Min)),
        );
        content.set_width(NODE_WIDTH);
        content.add_space(HEADER_HEIGHT);
        Frame::NONE
            .inner_margin(Margin {
                left: 12,
                right: 12,
                top: 6,
                bottom: 12,
            })
            .show(&mut content, |ui| {
                ui.set_width(NODE_WIDTH - 24.0);
                // Without borders, fields are told apart by fill, and the node body is as light as
                // an ordinary field, so fields in a node are inset darker than the body.
                let inactive = &mut ui.visuals_mut().widgets.inactive;
                inactive.bg_fill = theme::CANVAS;
                inactive.weak_bg_fill = theme::CANVAS;
                self.node_body(ui, node, report, actions, dialogs);
            });
        let height = content.min_rect().height().max(HEADER_HEIGHT + 24.0);
        let rect = Rect::from_min_size(origin, vec2(NODE_WIDTH, height));
        self.sizes.insert(id, rect.size());

        let header = Rect::from_min_size(origin, vec2(NODE_WIDTH, HEADER_HEIGHT));
        let shadow = if selected {
            theme::SELECTED_NODE_SHADOW
        } else {
            theme::NODE_SHADOW
        };
        let mut shapes = vec![
            shadow.as_shape(rect, CornerRadius::ZERO).into(),
            RectShape::filled(rect, CornerRadius::ZERO, theme::NODE_BODY).into(),
            RectShape::filled(header, CornerRadius::ZERO, theme::NODE_HEADER).into(),
        ];
        // The outline marks the selection, so an unselected node has none.
        if selected {
            shapes.push(
                RectShape::stroke(
                    rect,
                    CornerRadius::ZERO,
                    theme::stroke(2.0, theme::ACCENT),
                    StrokeKind::Inside,
                )
                .into(),
            );
        }
        let painter = ui.painter();
        painter.set(background, Shape::Vec(shapes));
        painter.text(
            pos2(origin.x + 16.0, origin.y + HEADER_HEIGHT / 2.0),
            egui::Align2::LEFT_CENTER,
            (node.operator().title).render(),
            egui::FontId::proportional(14.5),
            if node.is_enabled() {
                theme::TEXT
            } else {
                theme::TEXT_FAINT
            },
        );

        for port in 0..node.inputs().len() {
            self.input_port(ui, workflow, node, port, actions);
        }
        for port in 0..node.operator().outputs.len() {
            self.output_port(ui, node, port, actions);
        }
    }

    fn node_body(
        &self,
        ui: &mut Ui,
        node: &Node,
        report: Option<&NodeReport>,
        actions: &mut Actions,
        dialogs: &mut Dialogs,
    ) {
        let id = node.id();
        let width = ui.available_width();
        if !node.is_enabled() {
            ui.label(
                RichText::new(localized!("Disabled", "已禁用"))
                    .small()
                    .color(theme::TEXT_FAINT),
            );
            self.node_parameters(ui, node, actions, dialogs);
            return;
        }
        match report {
            Some(report) => match (&report.status, self.thumbnails.get(&id)) {
                (NodeStatus::Done, Some(thumbnail)) => {
                    let [w, h] = thumbnail.texture.resolution();
                    let scale = (width / w as f32).min(MAX_THUMBNAIL_HEIGHT / h as f32);
                    let size = vec2(w as f32, h as f32) * scale;
                    let (rect, _) = ui.allocate_exact_size(vec2(width, size.y), Sense::hover());
                    let image_rect = Rect::from_center_size(rect.center(), size);
                    ui.painter().image(
                        thumbnail.texture.id(),
                        image_rect,
                        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                        theme::IMAGE_TINT,
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(output_summary(report))
                            .small()
                            .color(theme::TEXT_DIM),
                    );
                }
                (NodeStatus::Failed(message), _) => {
                    message_box(ui, message, theme::ERROR, theme::ERROR_WASH);
                }
                (NodeStatus::Blocked(message), _) => {
                    message_box(ui, message, theme::WARNING, theme::WARNING_WASH);
                }
                (NodeStatus::Skipped, _) => {
                    ui.label(
                        RichText::new(localized!("Skipped", "已跳过"))
                            .small()
                            .color(theme::TEXT_FAINT),
                    );
                }
                (NodeStatus::Ended, _) => {
                    message_box(
                        ui,
                        localized!("The source has no more frames.", "源已没有更多帧。"),
                        theme::WARNING,
                        theme::WARNING_WASH,
                    );
                }
                (NodeStatus::Done, None) => {
                    let summary = output_summary(report);
                    if !summary.is_empty() {
                        ui.label(RichText::new(summary).small().color(theme::TEXT_DIM));
                    }
                }
            },
            None => {
                let (rect, _) = ui.allocate_exact_size(vec2(width, 54.0), Sense::hover());
                ui.painter().rect_filled(rect, 0.0, theme::CANVAS);
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    localized!("No output yet", "暂无输出"),
                    egui::FontId::proportional(12.0),
                    theme::TEXT_FAINT,
                );
            }
        }
        self.node_parameters(ui, node, actions, dialogs);
    }

    fn node_parameters(
        &self,
        ui: &mut Ui,
        node: &Node,
        actions: &mut Actions,
        dialogs: &mut Dialogs,
    ) {
        let id = node.id();
        if !node.operator().params.is_empty() {
            ui.add_space(6.0);
            for definition in node.operator().params {
                let Some(value) = node.params().get(definition.name) else {
                    continue;
                };
                let edit = ui
                    .push_id((id, definition.name), |ui| {
                        widgets::param_row(ui, definition, value, dialogs.busy())
                    })
                    .inner;
                if let Some(edited) = edit.value {
                    actions.edits.push((id, definition.name, edited));
                }
                actions.history_started |= edit.history_started;
                actions.history_stopped |= edit.history_stopped;
                actions.history_ongoing |= edit.history_ongoing;
                if let Some((kind, initial)) = edit.browse {
                    dialogs.pick_parameter(
                        id,
                        definition.name,
                        kind,
                        &initial,
                        (definition.label).render(),
                    );
                }
            }
        }
    }

    fn input_port(
        &mut self,
        ui: &mut Ui,
        workflow: &Workflow,
        node: &Node,
        port: usize,
        actions: &mut Actions,
    ) {
        let center = input_position(node, port);
        let response = ui.interact(
            Rect::from_center_size(center, Vec2::splat(24.0)),
            ui.scope_id().with(("input", node.id(), port)),
            Sense::click_and_drag(),
        );
        let connected = node.inputs()[port];
        let port_def = node.operator().inputs[port];
        if response.drag_started_by(PointerButton::Primary)
            && let Some(upstream) = connected
        {
            actions.disconnects.push((node.id(), port));
            self.wire = Some(upstream);
            actions.history_started = true;
        }
        let candidate = self.wire.is_some_and(|from| {
            workflow
                .check_connect_ports(from.node, from.port, node.id(), port)
                .is_ok()
        });
        let colors = theme::port_colors(port_def.kind);
        paint_port(
            ui,
            center,
            colors,
            connected.is_some(),
            response.hovered(),
            candidate,
        );
        response.on_hover_text(
            LocalizedDynamicText::new(
                format!(
                    "Input: {} ({})",
                    port_def.label.english,
                    port_def.kind.title().english
                ),
                format!(
                    "输入：{} ({})",
                    port_def.label.chinese,
                    port_def.kind.title().chinese
                ),
            )
            .render()
            .to_owned(),
        );
    }

    fn output_port(&mut self, ui: &mut Ui, node: &Node, port: usize, actions: &mut Actions) {
        let center = output_position(node, port);
        let port_def = node.operator().outputs[port];
        let response = ui.interact(
            Rect::from_center_size(center, Vec2::splat(24.0)),
            ui.scope_id().with(("output", node.id(), port)),
            Sense::click_and_drag(),
        );
        if response.drag_started_by(PointerButton::Primary) {
            self.wire = Some(Connection::new(node.id(), port));
            actions.history_started = true;
        }
        paint_port(
            ui,
            center,
            theme::port_colors(port_def.kind),
            true,
            response.hovered(),
            false,
        );
        response.on_hover_text(
            LocalizedDynamicText::new(
                format!(
                    "Output: {} ({})",
                    port_def.label.english,
                    port_def.kind.title().english
                ),
                format!(
                    "输出：{} ({})",
                    port_def.label.chinese,
                    port_def.kind.title().chinese
                ),
            )
            .render()
            .to_owned(),
        );
    }

    fn wire_shapes(&self, workflow: &Workflow) -> Vec<Shape> {
        let mut shapes = Vec::new();
        for edge in workflow.edges() {
            let (Some(from), Some(to)) = (workflow.node(edge.from), workflow.node(edge.to)) else {
                continue;
            };
            let highlighted =
                self.selection.contains(&edge.from) || self.selection.contains(&edge.to);
            let port_kind = from
                .operator()
                .outputs
                .get(edge.from_port)
                .map(|port| port.kind)
                .unwrap_or(combobee_workflow::PortType::Any);
            let colors = theme::port_colors(port_kind);
            let from_at = output_position(from, edge.from_port);
            let to_at = input_position(to, edge.port);
            if highlighted {
                shapes.push(wire(from_at, to_at, colors.wire_glow, 8.0));
            }
            shapes.push(wire(
                from_at,
                to_at,
                if highlighted {
                    colors.normal
                } else {
                    theme::WIRE_MUTED
                },
                if highlighted { 3.0 } else { 2.4 },
            ));
        }
        shapes
    }

    /// Draws the wire being dragged and, on release, connects it to the input under the pointer.
    fn wire_drag(
        &mut self,
        ctx: &Context,
        scene: &Ui,
        to_global: TSTransform,
        workflow: &Workflow,
        actions: &mut Actions,
    ) -> Option<String> {
        let from = self.wire?;
        let Some(from_node) = workflow.node(from.node) else {
            self.wire = None;
            return None;
        };
        let pointer = ctx
            .input(|input| input.pointer.latest_pos())
            .map(|screen| to_global.inverse() * screen)?;
        let nearest = workflow
            .nodes()
            .flat_map(|node| {
                (0..node.inputs().len())
                    .map(move |port| (node.id(), port, input_position(node, port)))
            })
            .map(|(node, port, at)| (node, port, at.distance(pointer)))
            .filter(|(_, _, distance)| *distance <= SNAP_DISTANCE)
            .min_by(|a, b| a.2.total_cmp(&b.2));
        let accepted = nearest.map(|(node, port, _)| {
            (
                node,
                port,
                workflow.check_connect_ports(from.node, from.port, node, port),
            )
        });
        let end = match accepted {
            Some((node, port, Ok(()))) => input_position(workflow.node(node)?, port),
            _ => pointer,
        };
        let port_kind = from_node
            .operator()
            .outputs
            .get(from.port)
            .map(|port| port.kind)
            .unwrap_or(combobee_workflow::PortType::Any);
        let color = theme::port_colors(port_kind).normal;
        scene
            .painter()
            .add(wire(output_position(from_node, from.port), end, color, 2.6));

        if ctx.input(|input| input.key_pressed(Key::Escape)) {
            self.wire = None;
            actions.history_stopped = true;
            return None;
        }
        if ctx.input(|input| input.pointer.any_released()) {
            self.wire = None;
            actions.history_stopped = true;
            return match accepted {
                Some((to, port, Ok(()))) => {
                    actions.connects.push((from, to, port));
                    None
                }
                Some((_, _, Err(error))) => Some(error.to_string()),
                None => None,
            };
        }
        ctx.request_repaint();
        None
    }

    /// Handles operators dragged from the palette and files dragged from the desktop.
    fn external_drops(
        &mut self,
        ctx: &Context,
        outer: Rect,
        to_global: TSTransform,
        actions: &mut Actions,
    ) {
        let pointer = ctx.input(|input| input.pointer.latest_pos());
        let over = pointer.filter(|pointer| outer.contains(*pointer));
        if let Some(pointer) = over
            && ctx.input(|input| input.pointer.any_released())
            && let Some(operator) = DragAndDrop::take_payload::<OperatorDrag>(ctx)
        {
            actions
                .adds
                .push((operator.0, to_global.inverse() * pointer));
        }
        if over.is_some() && DragAndDrop::has_payload_of_type::<OperatorDrag>(ctx) {
            ctx.debug_painter().rect_stroke(
                outer.shrink(2.0),
                CornerRadius::ZERO,
                theme::stroke(2.0, theme::ACCENT_DIM),
                StrokeKind::Inside,
            );
        }
        if ctx.input(|input| !input.raw.hovered_files.is_empty()) {
            let painter = ctx.debug_painter();
            painter.rect_filled(outer, 0.0, theme::ACCENT_WASH);
            painter.rect_stroke(
                outer.shrink(8.0),
                CornerRadius::ZERO,
                theme::stroke(2.0, theme::ACCENT),
                StrokeKind::Inside,
            );
            painter.text(
                outer.center(),
                egui::Align2::CENTER_CENTER,
                localized!("Drop to add an image source", "松开以添加图像源"),
                egui::FontId::proportional(18.0),
                theme::ACCENT,
            );
        }
        let dropped = ctx.input(|input| input.raw.dropped_files.clone());
        let mut at = over.unwrap_or(outer.center());
        for file in dropped {
            let path = file.path();
            actions
                .files
                .push((to_global.inverse() * at, path.display().to_string()));
            at += vec2(28.0, 28.0) * self.zoom;
        }
    }

    fn keyboard(&mut self, ctx: &Context, workflow: &Workflow, outer: Rect, actions: &mut Actions) {
        let (copy, paste_node, delete, fit) = ctx.input_mut(|input| {
            (
                input
                    .events
                    .iter()
                    .any(|event| matches!(event, Event::Copy)),
                input.events.iter().any(
                    |event| matches!(event, Event::Paste(text) if text == NODE_CLIPBOARD_TEXT),
                ),
                input.key_pressed(Key::Delete) || input.key_pressed(Key::Backspace),
                input.key_pressed(Key::F) && input.modifiers == Modifiers::NONE,
            )
        });
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let has_label_selection = ctx.plugin::<LabelSelectionState>().lock().has_selection();
        if copy
            && !has_label_selection
            && let Some(node) = self.primary().and_then(|id| workflow.node(id))
        {
            self.clipboard = Some(NodeTemplate::from(node));
            ctx.copy_text(NODE_CLIPBOARD_TEXT.to_owned());
        }
        if paste_node
            && !has_label_selection
            && let Some(template) = self.clipboard.clone()
            && let Some(pointer) = ctx
                .input(|input| input.pointer.latest_pos())
                .filter(|pointer| outer.contains(*pointer))
        {
            actions.templates.push((template, self.to_scene(pointer)));
        }
        if delete {
            actions.deletes.extend(self.selection.iter().copied());
        }
        if fit && outer.width() > 1.0 {
            self.fit_requested = true;
        }
    }

    fn add_node(&mut self, bench: &mut Workbench, operator: &str, at: Pos2) -> Option<String> {
        let position = at - vec2(NODE_WIDTH / 2.0, HEADER_HEIGHT / 2.0);
        match bench
            .workflow_mut()
            .add_node(operator, [position.x, position.y])
        {
            Ok(id) => {
                self.selection = BTreeSet::from([id]);
                self.primary = Some(id);
                self.z_order.push(id);
                None
            }
            Err(error) => Some(error.to_string()),
        }
    }

    fn add_template(
        &mut self,
        bench: &mut Workbench,
        template: NodeTemplate,
        at: Pos2,
    ) -> Option<String> {
        match add_node_from_template(bench.workflow_mut(), &template, at) {
            Ok(id) => {
                self.selection = BTreeSet::from([id]);
                self.primary = Some(id);
                self.z_order.push(id);
                None
            }
            Err(error) => Some(error.to_string()),
        }
    }

    fn apply(&mut self, bench: &mut Workbench, actions: Actions) -> Option<String> {
        let mut errors = Vec::new();
        if let Some((id, press)) = actions.pressed {
            match press {
                Press::DragStart => {
                    if !self.selection.contains(&id) {
                        self.selection = BTreeSet::from([id]);
                    }
                    self.primary = Some(id);
                }
                Press::Click { additive: true } => {
                    if !self.selection.remove(&id) {
                        self.selection.insert(id);
                        self.primary = Some(id);
                    }
                }
                Press::Click { additive: false } => {
                    self.selection = BTreeSet::from([id]);
                    self.primary = Some(id);
                }
            }
            self.z_order.retain(|other| *other != id);
            self.z_order.push(id);
        }
        let has_graph_actions = !(actions.moves.is_empty()
            && actions.disconnects.is_empty()
            && actions.connects.is_empty()
            && actions.edits.is_empty()
            && actions.enabled.is_empty()
            && actions.deletes.is_empty()
            && actions.adds.is_empty()
            && actions.templates.is_empty()
            && actions.files.is_empty());
        let began_edit = (has_graph_actions
            || actions.history_started
            || actions.history_stopped
            || actions.history_ongoing)
            && bench.workflow_mut().begin_edit();
        let workflow = bench.workflow_mut();
        for (id, delta) in &actions.moves {
            let moving: Vec<NodeId> = if self.selection.contains(id) {
                self.selection.iter().copied().collect()
            } else {
                vec![*id]
            };
            for node in moving {
                if let Some(current) = workflow.node(node) {
                    let [x, y] = current.position();
                    note(
                        &mut errors,
                        workflow.set_position(node, [x + delta.x, y + delta.y]),
                    );
                }
            }
        }
        // A picked-up wire is disconnected before it is dropped on its new port.
        for (node, port) in actions.disconnects {
            note(&mut errors, workflow.disconnect(node, port));
        }
        for (from, to, port) in actions.connects {
            note(
                &mut errors,
                workflow.connect_ports(from.node, from.port, to, port),
            );
        }
        for (node, name, value) in actions.edits {
            note(&mut errors, workflow.set_param(node, name, value));
        }
        for (node, enabled) in actions.enabled {
            note(&mut errors, workflow.set_enabled(node, enabled));
        }
        for node in actions.deletes {
            note(&mut errors, workflow.remove_node(node));
        }
        for (operator, at) in actions.adds {
            errors.extend(self.add_node(bench, operator, at));
        }
        for (template, at) in actions.templates {
            errors.extend(self.add_template(bench, template, at));
        }
        for (at, path) in actions.files {
            errors.extend(self.add_node(bench, "source.file", at));
            if let Some(id) = self.primary {
                note(
                    &mut errors,
                    bench
                        .workflow_mut()
                        .set_param(id, "path", ParamValue::Text(path)),
                );
            }
        }
        if actions.history_stopped
            || (began_edit && !actions.history_started && !actions.history_ongoing)
        {
            bench.workflow_mut().end_edit();
        }
        errors.into_iter().next()
    }
}

impl From<&Node> for NodeTemplate {
    fn from(node: &Node) -> Self {
        Self {
            operator: node.operator().id,
            params: node.params().clone(),
            enabled: node.is_enabled(),
        }
    }
}

fn note(errors: &mut Vec<String>, result: Result<(), WorkflowError>) {
    if let Err(error) = result {
        errors.push(error.to_string());
    }
}

fn workflow_is_empty(workflow: &Workflow) -> bool {
    workflow.is_empty()
}

fn add_node_from_template(
    workflow: &mut Workflow,
    template: &NodeTemplate,
    at: Pos2,
) -> Result<NodeId, WorkflowError> {
    let position = at - vec2(NODE_WIDTH / 2.0, HEADER_HEIGHT / 2.0);
    let id = workflow.add_node(template.operator, [position.x, position.y])?;
    for (name, value) in template.params.iter() {
        workflow.set_param(id, name, value.clone())?;
    }
    workflow.set_enabled(id, template.enabled)?;
    Ok(id)
}

fn nodes_in_rect(
    workflow: &Workflow,
    sizes: &HashMap<NodeId, Vec2>,
    marquee: Rect,
) -> BTreeSet<NodeId> {
    workflow
        .nodes()
        .filter(|node| {
            let size = sizes
                .get(&node.id())
                .copied()
                .unwrap_or(vec2(NODE_WIDTH, 140.0));
            Rect::from_min_size(Pos2::from(node.position()), size).intersects(marquee)
        })
        .map(Node::id)
        .collect()
}

fn input_position(node: &Node, port: usize) -> Pos2 {
    let [x, y] = node.position();
    pos2(x, y + HEADER_HEIGHT / 2.0 + port as f32 * PORT_SPACING)
}

fn output_position(node: &Node, port: usize) -> Pos2 {
    let [x, y] = node.position();
    pos2(
        x + NODE_WIDTH,
        y + HEADER_HEIGHT / 2.0 + port as f32 * PORT_SPACING,
    )
}

fn wire(from: Pos2, to: Pos2, color: Color32, width: f32) -> Shape {
    let reach = ((to.x - from.x).abs() * 0.5).clamp(48.0, 220.0);
    Shape::CubicBezier(CubicBezierShape::from_points_stroke(
        [from, from + vec2(reach, 0.0), to - vec2(reach, 0.0), to],
        false,
        theme::TRANSPARENT,
        PathStroke::new(width, color),
    ))
}

fn paint_port(
    ui: &Ui,
    center: Pos2,
    colors: theme::PortColors,
    filled: bool,
    hovered: bool,
    candidate: bool,
) {
    let painter = ui.painter();
    if candidate {
        painter.circle_filled(center, PORT_RADIUS + 6.0, theme::OK_PORT_HALO);
        painter.circle_stroke(center, PORT_RADIUS + 4.0, theme::stroke(1.5, theme::OK));
    } else if hovered {
        painter.circle_filled(center, PORT_RADIUS + 5.0, colors.hover_halo);
    }
    let color = if filled {
        colors.normal
    } else {
        colors.disconnected
    };
    painter.circle_filled(center, PORT_RADIUS + 2.0, theme::NODE_BODY);
    painter.circle_stroke(center, PORT_RADIUS, theme::stroke(2.0, color));
    if filled {
        painter.circle_filled(center, PORT_RADIUS - 2.5, color);
    }
}

fn message_box(ui: &mut Ui, message: &str, color: Color32, fill: Color32) {
    Frame::NONE
        .fill(fill)
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(message).small().color(color));
        });
}

fn output_summary(report: &NodeReport) -> String {
    let mut parts = Vec::new();
    if let Some(first) = report.outputs.first() {
        parts.push(first.summary());
        if report.outputs.len() > 1 {
            let count = report.outputs.len() - 1;
            parts.push(
                LocalizedDynamicText::new(format!("+{count} more"), format!("另有 {count} 个"))
                    .render()
                    .to_owned(),
            );
        }
    } else if report.status == NodeStatus::Done {
        parts.push(localized!("Done", "完成").into());
    }
    parts.push(format_duration(report.duration));
    if let Some(frame) = report.frame {
        parts.push(
            LocalizedDynamicText::new(format!("frame {frame}"), format!("帧 {frame}"))
                .render()
                .to_owned(),
        );
    }
    parts.join(" · ")
}

/// The short lowercase name of a sample type, such as `u8` or `f32`.
pub fn sample_label(sample_type: combobee_vision::image::SampleType) -> String {
    format!("{sample_type:?}").to_lowercase()
}

/// A duration as milliseconds, or seconds from one second up.
pub fn format_duration(duration: std::time::Duration) -> String {
    let millis = duration.as_secs_f64() * 1000.0;
    if millis >= 1000.0 {
        format!("{:.2} s", millis / 1000.0)
    } else {
        format!("{millis:.1} ms")
    }
}

impl Default for Canvas {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marquee_selects_every_node_it_intersects() {
        let mut workflow = Workflow::new();
        let first = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let second = workflow
            .add_node("filter.gaussian", [300.0, 100.0])
            .unwrap();
        workflow.add_node("source.random", [700.0, 400.0]).unwrap();

        let selected = nodes_in_rect(
            &workflow,
            &HashMap::new(),
            Rect::from_two_pos(pos2(200.0, -20.0), pos2(380.0, 180.0)),
        );

        assert_eq!(selected, BTreeSet::from([first, second]));
    }

    #[test]
    fn marquee_selection_works_in_either_drag_direction() {
        let mut workflow = Workflow::new();
        let node = workflow.add_node("filter.gaussian", [100.0, 80.0]).unwrap();

        let selected = nodes_in_rect(
            &workflow,
            &HashMap::new(),
            Rect::from_two_pos(pos2(380.0, 260.0), pos2(90.0, 70.0)),
        );

        assert_eq!(selected, BTreeSet::from([node]));
    }

    #[test]
    fn a_node_template_copies_parameters_without_connections() {
        let mut workflow = Workflow::new();
        let source = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let filter = workflow.add_node("filter.gaussian", [100.0, 80.0]).unwrap();
        workflow
            .set_param(filter, "sigma", ParamValue::Float(4.0))
            .unwrap();
        workflow.connect_ports(source, 0, filter, 0).unwrap();
        workflow.set_enabled(filter, false).unwrap();
        let template = NodeTemplate::from(workflow.node(filter).unwrap());

        let duplicate =
            add_node_from_template(&mut workflow, &template, pos2(300.0, 200.0)).unwrap();
        let node = workflow.node(duplicate).unwrap();

        assert_eq!(node.operator().id, "filter.gaussian");
        assert_eq!(node.params().float("sigma"), 4.0);
        assert_eq!(node.position(), [178.0, 182.0]);
        assert!(node.inputs().iter().all(Option::is_none));
        assert!(!node.is_enabled());
    }
}
