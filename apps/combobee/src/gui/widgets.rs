//! Small widgets shared by the panels. Icons are painted rather than typeset, so they look the
//! same on every platform and scale with the canvas zoom.

use combobee_comm::serial::available_ports;
use combobee_utils::i18n::{LocalizedDynamicText, localized};
use combobee_workflow::{ParamDef, ParamKind, ParamValue, PathKind};
use egui::epaint::CubicBezierShape;
use egui::{
    Align, Color32, DragValue, FontId, Layout, Painter, Rect, Response, Sense, Shape, Stroke,
    TextEdit, Ui, Vec2, pos2, vec2,
};

use super::theme;

/// A vector icon.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Icon {
    Play,
    Stop,
    Live,
    Fit,
    Plus,
    Undo,
    Redo,
    New,
    Open,
    Save,
    SaveAs,
    Settings,
}

/// How a [`ToolButton`] is colored: `Primary` fills with the accent, `Live` tints with the live
/// color, and `Secondary` stays on a quiet surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ButtonKind {
    Primary,
    Secondary,
    Live,
}

/// A settled text change and/or a request to open a native path picker.
#[derive(Default)]
pub struct ParamEdit {
    pub value: Option<ParamValue>,
    pub browse: Option<(PathKind, String)>,
    pub history_started: bool,
    pub history_stopped: bool,
    pub history_ongoing: bool,
}

/// An icon button with an optional label.
pub struct ToolButton<'a> {
    icon: Icon,
    label: &'a str,
    kind: ButtonKind,
    enabled: bool,
    busy: bool,
}

impl<'a> ToolButton<'a> {
    pub fn new(icon: Icon, label: &'a str) -> Self {
        Self {
            icon,
            label,
            kind: ButtonKind::Secondary,
            enabled: true,
            busy: false,
        }
    }

    pub fn kind(mut self, kind: ButtonKind) -> Self {
        self.kind = kind;
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn busy(mut self, busy: bool) -> Self {
        self.busy = busy;
        self
    }

    pub fn show(self, ui: &mut Ui) -> Response {
        let font = FontId::proportional(14.0);
        let galley = (!self.label.is_empty()).then(|| {
            ui.painter()
                .layout_no_wrap(self.label.to_owned(), font, theme::MEASUREMENT_TEXT)
        });
        let icon_size = 14.0;
        let padding = 12.0;
        let gap = if galley.is_some() { 8.0 } else { 0.0 };
        let text_width = galley.as_ref().map_or(0.0, |galley| galley.size().x);
        let size = vec2(padding * 2.0 + icon_size + gap + text_width, 32.0);
        let sense = if self.enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let (rect, response) = ui.allocate_exact_size(size, sense);
        if ui.is_rect_visible(rect) {
            let hovered = self.enabled && response.hovered();
            let pressed = self.enabled && response.is_pointer_button_down_on();
            let (fill, text, border) = match (self.kind, self.enabled, self.busy) {
                (kind, _, true) => (
                    if kind == ButtonKind::Live {
                        theme::LIVE_FILL
                    } else {
                        theme::ACCENT
                    },
                    if kind == ButtonKind::Live {
                        theme::LIVE
                    } else {
                        theme::ON_ACCENT
                    },
                    Stroke::NONE,
                ),
                (_, false, false) => (
                    theme::CONTROL_DISABLED_FILL,
                    theme::ON_CONTROL_DISABLED,
                    Stroke::NONE,
                ),
                (ButtonKind::Primary, true, false) => {
                    let fill = if pressed {
                        theme::ACCENT_PRESSED
                    } else if hovered {
                        theme::ACCENT_HOVER
                    } else {
                        theme::ACCENT
                    };
                    (fill, theme::ON_ACCENT, Stroke::NONE)
                }
                (ButtonKind::Live, true, false) => {
                    let fill = if hovered {
                        theme::LIVE_FILL_HOVER
                    } else {
                        theme::LIVE_FILL
                    };
                    (fill, theme::LIVE, Stroke::NONE)
                }
                (ButtonKind::Secondary, true, false) => {
                    let fill = if pressed || hovered {
                        theme::SURFACE_HOVER
                    } else {
                        theme::SURFACE
                    };
                    let border_color = if response.has_focus() {
                        theme::ACCENT
                    } else if hovered {
                        theme::CONTROL_BORDER_HOVER
                    } else {
                        theme::CONTROL_BORDER
                    };
                    (fill, theme::TEXT, theme::stroke(1.0, border_color))
                }
            };
            let painter = ui.painter();
            painter.rect_filled(rect, 0.0, fill);
            if border != Stroke::NONE {
                painter.rect_stroke(rect, 0.0, border, egui::StrokeKind::Inside);
            }
            let icon_rect = Rect::from_center_size(
                pos2(rect.min.x + padding + icon_size / 2.0, rect.center().y),
                Vec2::splat(icon_size),
            );
            if self.busy {
                let spinner_rect = Rect::from_center_size(rect.center(), Vec2::splat(18.0));
                egui::Spinner::new()
                    .size(18.0)
                    .color(text)
                    .paint_at(ui, spinner_rect);
            } else {
                paint_icon(painter, icon_rect, self.icon, text);
                if let Some(galley) = galley {
                    let origin = pos2(
                        icon_rect.max.x + gap,
                        rect.center().y - galley.size().y / 2.0,
                    );
                    painter.galley_with_override_text_color(origin, galley, text);
                }
            }
        }
        response
    }
}

/// An on/off switch that flips `value` when clicked.
pub fn toggle(ui: &mut Ui, value: &mut bool) -> Response {
    let size = vec2(34.0, 18.0);
    let (rect, mut response) = ui.allocate_exact_size(size, Sense::click());
    if response.clicked() {
        *value = !*value;
        response.mark_changed();
    }
    let progress = ui.ctx().animate_bool_responsive(response.id, *value);
    let track = if *value {
        theme::ACCENT_TRACK
    } else {
        theme::SURFACE_HOVER
    };
    let painter = ui.painter();
    painter.rect_filled(rect, 0.0, track);
    let knob = 12.0;
    let x = egui::lerp(
        (rect.min.x + 3.0 + knob / 2.0)..=(rect.max.x - 3.0 - knob / 2.0),
        progress,
    );
    painter.rect_filled(
        Rect::from_center_size(pos2(x, rect.center().y), Vec2::splat(knob)),
        0.0,
        if *value {
            theme::ON_ACCENT
        } else {
            theme::TEXT_DIM
        },
    );
    response
}

/// Draws `icon` centered in `rect`; keep `rect` square so the icon is not distorted.
pub fn paint_icon(painter: &Painter, rect: Rect, icon: Icon, color: Color32) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) / 2.0;
    let stroke = theme::stroke(1.6, color);
    let point = |x, y| c + vec2(x, y) * r;
    match icon {
        Icon::Play => {
            painter.add(Shape::convex_polygon(
                vec![
                    pos2(c.x - r * 0.55, c.y - r * 0.8),
                    pos2(c.x + r * 0.85, c.y),
                    pos2(c.x - r * 0.55, c.y + r * 0.8),
                ],
                color,
                Stroke::NONE,
            ));
        }
        Icon::Stop => {
            painter.rect_filled(Rect::from_center_size(c, Vec2::splat(r * 1.4)), 0.0, color);
        }
        Icon::Live => {
            painter.circle_filled(c, r * 0.42, color);
            painter.circle_stroke(c, r * 0.9, stroke);
        }
        Icon::Fit => {
            let arm = r * 0.55;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let corner = pos2(c.x + sx * r * 0.85, c.y + sy * r * 0.85);
                painter.line_segment([corner, pos2(corner.x - sx * arm, corner.y)], stroke);
                painter.line_segment([corner, pos2(corner.x, corner.y - sy * arm)], stroke);
            }
        }
        Icon::Plus => paint_plus(painter, c, r * 0.8, stroke),
        Icon::Undo | Icon::Redo => {
            let direction = if icon == Icon::Undo { 1.0 } else { -1.0 };
            let point = |x, y| c + vec2(x, y) * vec2(direction, 1.0) * r;
            let tip = point(-0.83, -0.22);
            painter.add(Shape::CubicBezier(CubicBezierShape::from_points_stroke(
                [
                    tip,
                    point(1.48, -0.22),
                    point(0.98, 0.74),
                    point(-0.1, 0.74),
                ],
                false,
                Color32::TRANSPARENT,
                stroke,
            )));
            painter.add(Shape::line(
                vec![point(-0.34, -0.71), tip, point(-0.34, 0.27)],
                stroke,
            ));
        }
        Icon::New => {
            painter.add(Shape::closed_line(
                vec![
                    point(-0.66, -0.83),
                    point(0.13, -0.83),
                    point(0.66, -0.3),
                    point(0.66, 0.83),
                    point(-0.66, 0.83),
                ],
                stroke,
            ));
            painter.add(Shape::line(
                vec![point(0.13, -0.83), point(0.13, -0.3), point(0.66, -0.3)],
                stroke,
            ));
            paint_plus(painter, point(0.0, 0.23), r * 0.25, stroke);
        }
        Icon::Open => {
            let hinge = point(-0.83, 0.68);
            painter.add(Shape::line(
                vec![
                    hinge,
                    point(-0.83, -0.76),
                    point(-0.37, -0.76),
                    point(-0.07, -0.46),
                    point(0.62, -0.46),
                    point(0.62, -0.1),
                ],
                stroke,
            ));
            painter.add(Shape::closed_line(
                vec![
                    hinge,
                    point(-0.51, -0.1),
                    point(0.85, -0.1),
                    point(0.53, 0.68),
                ],
                stroke,
            ));
        }
        Icon::Save | Icon::SaveAs => {
            let save_as = icon == Icon::SaveAs;
            let mut outline = vec![
                point(0.82, if save_as { 0.02 } else { 0.82 }),
                point(0.82, -0.44),
                point(0.44, -0.82),
                point(-0.82, -0.82),
                point(-0.82, 0.82),
            ];
            if save_as {
                outline.push(point(-0.02, 0.82));
                painter.add(Shape::line(outline, stroke));
                paint_plus(painter, point(0.55, 0.55), r * 0.27, stroke);
            } else {
                painter.add(Shape::closed_line(outline, stroke));
                painter.add(Shape::line(
                    vec![
                        point(-0.43, 0.82),
                        point(-0.43, 0.17),
                        point(0.43, 0.17),
                        point(0.43, 0.82),
                    ],
                    stroke,
                ));
            }
            painter.add(Shape::line(
                vec![
                    point(-0.43, -0.82),
                    point(-0.43, -0.31),
                    point(0.23, -0.31),
                    point(0.23, -0.82),
                ],
                stroke,
            ));
        }
        Icon::Settings => {
            let tooth = r * 0.24;
            painter.circle_filled(c, r * 0.4, theme::PANEL);
            painter.circle_stroke(c, r * 0.4, stroke);
            painter.circle_stroke(c, r * 0.12, stroke);
            for index in 0..8 {
                let angle = index as f32 * std::f32::consts::TAU / 8.0;
                let direction = vec2(angle.cos(), angle.sin());
                painter.line_segment(
                    [c + direction * r * 0.62, c + direction * (r * 0.62 + tooth)],
                    stroke,
                );
            }
        }
    }
}

fn paint_plus(painter: &Painter, center: egui::Pos2, arm: f32, stroke: Stroke) {
    let horizontal = vec2(arm, 0.0);
    let vertical = vec2(0.0, arm);
    painter.line_segment([center - horizontal, center + horizontal], stroke);
    painter.line_segment([center - vertical, center + vertical], stroke);
}

/// A labelled editor for one parameter. Returns the new value once it settles: numbers apply
/// while dragging, a path when the field loses focus, so half-typed paths never reach the engine.
pub fn param_row(
    ui: &mut Ui,
    definition: &ParamDef,
    value: &ParamValue,
    picker_busy: bool,
) -> ParamEdit {
    let mut edit = ParamEdit::default();
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            vec2(86.0, 24.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                let label = (definition.label).render();
                let description = (definition.description).render();
                ui.add(
                    egui::Label::new(egui::RichText::new(label).color(theme::TEXT_DIM)).truncate(),
                )
                .on_hover_text(description);
            },
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            edit = param_control(ui, definition, value, picker_busy);
        });
    });
    edit
}

/// Consumes vertical wheel input while `response` owns the pointer.
///
/// Interactive viewports are nested inside scroll areas. Taking the delta prevents the viewport
/// and its parent panel from both reacting to the same wheel gesture.
pub fn take_vertical_scroll(ui: &Ui, response: &Response) -> f32 {
    if !response.contains_pointer() {
        return 0.0;
    }
    ui.input_mut(|input| {
        let delta = input.smooth_scroll_delta.y;
        input.smooth_scroll_delta.y = 0.0;
        delta
    })
}

fn param_control(
    ui: &mut Ui,
    definition: &ParamDef,
    value: &ParamValue,
    picker_busy: bool,
) -> ParamEdit {
    match (definition.kind, value) {
        (ParamKind::Int { min, max, .. }, ParamValue::Int(current)) => {
            let mut edited = *current;
            let speed = ((max - min) as f64 / 400.0).max(1.0);
            let response = ui.add_sized(
                [84.0, 24.0],
                DragValue::new(&mut edited).range(min..=max).speed(speed),
            );
            ParamEdit {
                value: (edited != *current).then_some(ParamValue::Int(edited)),
                browse: None,
                history_started: response.drag_started_by(egui::PointerButton::Primary),
                history_stopped: response.drag_stopped_by(egui::PointerButton::Primary),
                history_ongoing: response.dragged_by(egui::PointerButton::Primary),
            }
        }
        (ParamKind::Float { min, max, .. }, ParamValue::Float(current)) => {
            let mut edited = *current;
            let response = ui.add_sized(
                [84.0, 24.0],
                DragValue::new(&mut edited)
                    .range(min..=max)
                    .speed((max - min) / 400.0)
                    .max_decimals(2),
            );
            ParamEdit {
                value: (edited != *current).then_some(ParamValue::Float(edited)),
                browse: None,
                history_started: response.drag_started_by(egui::PointerButton::Primary),
                history_stopped: response.drag_stopped_by(egui::PointerButton::Primary),
                history_ongoing: response.dragged_by(egui::PointerButton::Primary),
            }
        }
        (ParamKind::Bool(_), ParamValue::Bool(current)) => {
            let mut edited = *current;
            toggle(ui, &mut edited);
            ParamEdit {
                value: (edited != *current).then_some(ParamValue::Bool(edited)),
                browse: None,
                ..Default::default()
            }
        }
        (ParamKind::Choice(options, _), ParamValue::Text(current)) => {
            let mut edited = current.clone();
            let selected = options
                .iter()
                .find(|option| option.id == current.as_str())
                .map(|option| (option.label).render());
            egui::ComboBox::from_id_salt(definition.name)
                .width(84.0)
                .selected_text(selected.unwrap_or(current))
                .show_ui(ui, |ui| {
                    for option in options {
                        ui.selectable_value(
                            &mut edited,
                            option.id.to_owned(),
                            (option.label).render(),
                        );
                    }
                });
            ParamEdit {
                value: (edited != *current).then_some(ParamValue::Text(edited)),
                browse: None,
                ..Default::default()
            }
        }
        (ParamKind::SerialPort, ParamValue::Text(current)) => {
            let (mut options, discovery_error) = match available_ports() {
                Ok(options) => (options, None),
                Err(error) => (Vec::new(), Some(error.to_string())),
            };
            if !current.is_empty() && !options.iter().any(|option| option == current) {
                options.insert(0, current.clone());
            }
            let mut edited = current.clone();
            egui::ComboBox::from_id_salt(definition.name)
                .width(104.0)
                .selected_text(if current.is_empty() {
                    localized!("Select port", "选择端口")
                } else {
                    current
                })
                .show_ui(ui, |ui| {
                    if let Some(error) = discovery_error {
                        ui.label(
                            egui::RichText::new(
                                LocalizedDynamicText::new(
                                    format!("Port discovery failed: {error}"),
                                    format!("端口枚举失败：{error}"),
                                )
                                .render()
                                .to_owned(),
                            )
                            .color(theme::ERROR),
                        );
                    } else if options.is_empty() {
                        ui.label(
                            egui::RichText::new(localized!(
                                "No serial ports detected.",
                                "未检测到串口。"
                            ))
                            .color(theme::ERROR),
                        );
                    }
                    if !options.is_empty() {
                        for option in options {
                            ui.selectable_value(&mut edited, option.clone(), option);
                        }
                    }
                });
            ParamEdit {
                value: (edited != *current).then_some(ParamValue::Text(edited)),
                browse: None,
                ..Default::default()
            }
        }
        (ParamKind::Path(kind), ParamValue::Text(current)) => {
            let mut browse = None;
            ui.add_enabled_ui(!picker_busy, |ui| match kind {
                PathKind::FileOrFolder => {
                    ui.menu_button("…", |ui| {
                        if ui.button(localized!("Choose file", "选择文件")).clicked() {
                            browse = Some(PathKind::File);
                            ui.close();
                        }
                        if ui
                            .button(localized!("Choose folder", "选择文件夹"))
                            .clicked()
                        {
                            browse = Some(PathKind::Folder);
                            ui.close();
                        }
                    });
                }
                _ => {
                    if ui.button("…").clicked() {
                        browse = Some(kind);
                    }
                }
            });
            let id = ui.scope_id().with(("path-draft", definition.name));
            let mut draft: String = ui
                .data_mut(|data| data.get_temp(id))
                .unwrap_or_else(|| current.clone());
            let response = ui.add(
                TextEdit::singleline(&mut draft)
                    .hint_text(path_hint(kind))
                    .desired_width(f32::INFINITY),
            );
            if response.changed() {
                ui.data_mut(|data| data.insert_temp(id, draft.clone()));
            }
            if response.lost_focus() {
                ui.data_mut(|data| data.remove_temp::<String>(id));
            }
            ParamEdit {
                value: response
                    .lost_focus()
                    .then_some(draft != *current)
                    .filter(|changed| *changed)
                    .map(|_| ParamValue::Text(draft.clone())),
                browse: browse.map(|kind| (kind, draft)),
                ..Default::default()
            }
        }
        (ParamKind::Text(_), ParamValue::Text(current)) => {
            let id = ui.scope_id().with(("text-draft", definition.name));
            let mut draft: String = ui
                .data_mut(|data| data.get_temp(id))
                .unwrap_or_else(|| current.clone());
            let response = ui.add(TextEdit::singleline(&mut draft).desired_width(f32::INFINITY));
            if response.changed() {
                ui.data_mut(|data| data.insert_temp(id, draft.clone()));
            }
            if response.lost_focus() {
                ui.data_mut(|data| data.remove_temp::<String>(id));
            }
            ParamEdit {
                value: response
                    .lost_focus()
                    .then_some(draft != *current)
                    .filter(|changed| *changed)
                    .map(|_| ParamValue::Text(draft)),
                browse: None,
                ..Default::default()
            }
        }
        _ => {
            ui.colored_label(theme::ERROR, localized!("unsupported", "不支持"));
            ParamEdit::default()
        }
    }
}

fn path_hint(kind: PathKind) -> &'static str {
    match kind {
        PathKind::File => localized!("file path", "文件路径"),
        PathKind::FileOrFolder => localized!("file or folder", "文件或文件夹"),
        PathKind::Folder => localized!("folder path", "文件夹路径"),
        PathKind::SaveFile => localized!("output file path", "输出文件路径"),
    }
}

/// A small uppercase heading above a group of controls.
pub fn section_title(ui: &mut Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(
        egui::RichText::new(title.to_uppercase())
            .small()
            .strong()
            .color(theme::TEXT_FAINT),
    );
    ui.add_space(2.0);
}

/// A row of mutually exclusive options, `width` points wide, returning whether the choice changed.
pub fn segmented<T: Copy + PartialEq>(
    ui: &mut Ui,
    width: f32,
    current: &mut T,
    options: &[(T, &str)],
) -> bool {
    let (rect, _) = ui.allocate_exact_size(vec2(width, 30.0), Sense::hover());
    ui.painter().rect_filled(rect, 0.0, theme::SURFACE);
    let segment = rect.width() / options.len() as f32;
    let mut changed = false;
    for (index, (value, label)) in options.iter().enumerate() {
        let cell = Rect::from_min_size(
            pos2(rect.min.x + segment * index as f32, rect.min.y),
            vec2(segment, rect.height()),
        );
        let response = ui.interact(cell, ui.scope_id().with(("segment", index)), Sense::click());
        if response.clicked() && *current != *value {
            *current = *value;
            changed = true;
        }
        let selected = *current == *value;
        if selected || response.hovered() {
            ui.painter().rect_filled(cell, 0.0, theme::SURFACE_HOVER);
        }
        if selected {
            ui.painter().rect_filled(
                Rect::from_min_max(pos2(cell.min.x, cell.max.y - 1.0), cell.max),
                0.0,
                theme::TEXT,
            );
        }
        ui.painter().text(
            cell.center(),
            egui::Align2::CENTER_CENTER,
            *label,
            FontId::proportional(14.0),
            if selected {
                theme::TEXT
            } else {
                theme::TEXT_DIM
            },
        );
    }
    changed
}
