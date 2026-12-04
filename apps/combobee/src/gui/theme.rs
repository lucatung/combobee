//! The look of the application: a OneDark palette and flat, square-cornered surfaces applied to
//! egui, plus the colors the canvas and panels draw with.
//!
//! Surfaces step from the deep canvas up through the panels to the cards that sit on them, so
//! depth reads from fill alone. Corners are square and borders are rare: an outline appears only
//! where it carries meaning, such as selection or keyboard focus. OneDark blue is the primary
//! accent, while green, yellow, and red distinguish successful, pending, and failed states.

use egui::{
    Color32, Context, CornerRadius, FontFamily, FontId, Margin, Stroke, TextStyle, Vec2,
    epaint::Shadow,
};

/// The normal and interaction colors for a workflow port type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortColors {
    pub normal: Color32,
    pub disconnected: Color32,
    pub hover_halo: Color32,
    pub wire_glow: Color32,
}

/// The canvas behind the nodes.
pub const CANVAS: Color32 = Color32::from_rgb(33, 37, 43);
/// Side panels, the toolbar, and the status bar.
pub const PANEL: Color32 = Color32::from_rgb(40, 44, 52);
/// Cards and inputs sitting on a panel.
pub const SURFACE: Color32 = Color32::from_rgb(44, 49, 60);
/// A surface under the pointer.
pub const SURFACE_HOVER: Color32 = Color32::from_rgb(62, 68, 81);
/// The recessed fill of a disabled control.
pub const CONTROL_DISABLED_FILL: Color32 = Color32::from_rgb(35, 39, 46);
/// The quiet outline of an enabled secondary control.
pub const CONTROL_BORDER: Color32 = Color32::from_rgb(69, 76, 89);
/// The outline of a hovered secondary control.
pub const CONTROL_BORDER_HOVER: Color32 = Color32::from_rgb(88, 96, 111);
/// Opacity used by egui when a native control is disabled.
pub const CONTROL_DISABLED_ALPHA: f32 = 0.45;
/// A node's header.
pub const NODE_HEADER: Color32 = Color32::from_rgb(49, 55, 66);
/// A node's body.
pub const NODE_BODY: Color32 = Color32::from_rgb(40, 44, 52);
/// Hairlines between surfaces.
pub const BORDER: Color32 = Color32::from_rgb(92, 99, 112);
/// The grid dots on the canvas.
pub const GRID: Color32 = Color32::from_rgb(62, 68, 81);

/// Primary text.
pub const TEXT: Color32 = Color32::from_rgb(171, 178, 191);
/// Secondary text.
pub const TEXT_DIM: Color32 = Color32::from_rgb(127, 132, 142);
/// Tertiary text.
pub const TEXT_FAINT: Color32 = Color32::from_rgb(92, 99, 112);
/// Text and icons on a disabled control.
pub const ON_CONTROL_DISABLED: Color32 = Color32::from_rgb(82, 88, 99);
/// Text color used where the result of an agent action is displayed.
pub const TEXT_RESULT: Color32 = Color32::from_rgb(127, 132, 142);
/// A color used only to calculate text width and never painted directly.
pub const MEASUREMENT_TEXT: Color32 = TEXT;

/// OneDark blue: the primary action, the selection, and the brand.
pub const ACCENT: Color32 = Color32::from_rgb(97, 175, 239);
/// [`ACCENT`] under the pointer.
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(120, 192, 245);
/// [`ACCENT`] while pressed, at 80% opacity.
pub const ACCENT_PRESSED: Color32 = Color32::from_rgba_unmultiplied_const(97, 175, 239, 204);
/// The track of a switch that is on, at 90% opacity.
pub const ACCENT_TRACK: Color32 = Color32::from_rgba_unmultiplied_const(97, 175, 239, 230);
/// A dimmed [`ACCENT`], for outlines that must not compete with the accent itself.
pub const ACCENT_DIM: Color32 = Color32::from_rgba_unmultiplied_const(97, 175, 239, 153);
/// The fill behind selected text and controls, at 35% opacity.
pub const ACCENT_SELECTION: Color32 = Color32::from_rgba_unmultiplied_const(97, 175, 239, 89);
/// A light [`ACCENT`] tint behind highlighted content, at 16% opacity.
pub const ACCENT_TINT: Color32 = Color32::from_rgba_unmultiplied_const(97, 175, 239, 41);
/// A faint wash of [`ACCENT`] over large areas that preview an accent action, at 8% opacity.
pub const ACCENT_WASH: Color32 = Color32::from_rgba_unmultiplied_const(97, 175, 239, 20);
/// Text and icons on top of [`ACCENT`].
pub const ON_ACCENT: Color32 = Color32::from_rgb(24, 26, 31);

/// A successful status.
pub const OK: Color32 = Color32::from_rgb(152, 195, 121);
/// A status that needs attention.
pub const WARNING: Color32 = Color32::from_rgb(229, 192, 123);
/// A failed status.
pub const ERROR: Color32 = Color32::from_rgb(224, 108, 117);
/// A running status.
pub const LIVE: Color32 = Color32::from_rgb(224, 108, 117);

/// A subdued background for warning statuses.
pub const WARNING_WASH: Color32 = Color32::from_rgba_unmultiplied_const(32, 27, 17, 36);
/// A subdued background for errors.
pub const ERROR_WASH: Color32 = Color32::from_rgba_unmultiplied_const(31, 15, 16, 36);
/// A subdued background for live actions.
pub const LIVE_FILL: Color32 = Color32::from_rgba_unmultiplied_const(54, 26, 28, 61);
/// A hovered background for live actions.
pub const LIVE_FILL_HOVER: Color32 = Color32::from_rgba_unmultiplied_const(76, 37, 40, 87);
/// The halo around a valid port candidate.
pub const OK_PORT_HALO: Color32 = Color32::from_rgba_unmultiplied_const(33, 43, 27, 56);

pub const PORT_IMAGE: Color32 = ACCENT;
pub const PORT_IMAGE_DISCONNECTED: Color32 =
    Color32::from_rgba_unmultiplied_const(58, 105, 143, 153);
pub const PORT_IMAGE_HOVER_HALO: Color32 = Color32::from_rgba_unmultiplied_const(21, 39, 53, 56);
pub const PORT_IMAGE_WIRE_GLOW: Color32 = Color32::from_rgba_unmultiplied_const(24, 44, 60, 64);

pub const PORT_POINT_CLOUD: Color32 = Color32::from_rgb(198, 120, 221);
pub const PORT_POINT_CLOUD_DISCONNECTED: Color32 =
    Color32::from_rgba_unmultiplied_const(119, 72, 133, 153);
pub const PORT_POINT_CLOUD_HOVER_HALO: Color32 =
    Color32::from_rgba_unmultiplied_const(44, 26, 49, 56);
pub const PORT_POINT_CLOUD_WIRE_GLOW: Color32 =
    Color32::from_rgba_unmultiplied_const(50, 30, 55, 64);

pub const PORT_TABLE: Color32 = Color32::from_rgb(86, 182, 194);
pub const PORT_TABLE_DISCONNECTED: Color32 =
    Color32::from_rgba_unmultiplied_const(52, 109, 116, 153);
pub const PORT_TABLE_HOVER_HALO: Color32 = Color32::from_rgba_unmultiplied_const(19, 40, 43, 56);
pub const PORT_TABLE_WIRE_GLOW: Color32 = Color32::from_rgba_unmultiplied_const(22, 46, 49, 64);

pub const PORT_METRICS: Color32 = OK;
pub const PORT_METRICS_DISCONNECTED: Color32 =
    Color32::from_rgba_unmultiplied_const(91, 117, 73, 153);
pub const PORT_METRICS_HOVER_HALO: Color32 = OK_PORT_HALO;
pub const PORT_METRICS_WIRE_GLOW: Color32 = Color32::from_rgba_unmultiplied_const(38, 49, 30, 64);

pub const PORT_ANY: Color32 = TEXT_DIM;
pub const PORT_ANY_DISCONNECTED: Color32 = Color32::from_rgba_unmultiplied_const(76, 79, 85, 153);
pub const PORT_ANY_HOVER_HALO: Color32 = Color32::from_rgba_unmultiplied_const(28, 29, 31, 56);
pub const PORT_ANY_WIRE_GLOW: Color32 = Color32::from_rgba_unmultiplied_const(32, 33, 36, 64);

/// The subdued stroke for wires unrelated to the current selection.
pub const WIRE_MUTED: Color32 = Color32::from_rgba_unmultiplied_const(102, 106, 114, 204);

/// The neutral tint used by image controls that should preserve source pixels.
pub const IMAGE_TINT: Color32 = Color32::WHITE;
/// A faint checkerboard tile used behind transparent image pixels.
pub const CHECKER_TILE: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 5);
/// A fully transparent fill used by open paths.
pub const TRANSPARENT: Color32 = Color32::TRANSPARENT;

pub const WINDOW_SHADOW: Shadow = Shadow {
    offset: [0, 6],
    blur: 24,
    spread: 0,
    color: Color32::from_rgba_unmultiplied_const(0, 0, 0, 80),
};
pub const POPUP_SHADOW: Shadow = Shadow {
    offset: [0, 6],
    blur: 16,
    spread: 0,
    color: Color32::from_rgba_unmultiplied_const(0, 0, 0, 90),
};
pub const NODE_SHADOW: Shadow = Shadow {
    offset: [0, 6],
    blur: 18,
    spread: 0,
    color: Color32::from_rgba_unmultiplied_const(0, 0, 0, 90),
};
pub const SELECTED_NODE_SHADOW: Shadow = Shadow {
    offset: [0, 6],
    blur: 28,
    spread: 0,
    color: Color32::from_rgba_unmultiplied_const(0, 0, 0, 120),
};

/// Port accent color by [`combobee_workflow::PortType`].
pub fn port_colors(kind: combobee_workflow::PortType) -> PortColors {
    match kind {
        combobee_workflow::PortType::Image => PortColors {
            normal: PORT_IMAGE,
            disconnected: PORT_IMAGE_DISCONNECTED,
            hover_halo: PORT_IMAGE_HOVER_HALO,
            wire_glow: PORT_IMAGE_WIRE_GLOW,
        },
        combobee_workflow::PortType::PointCloud => PortColors {
            normal: PORT_POINT_CLOUD,
            disconnected: PORT_POINT_CLOUD_DISCONNECTED,
            hover_halo: PORT_POINT_CLOUD_HOVER_HALO,
            wire_glow: PORT_POINT_CLOUD_WIRE_GLOW,
        },
        combobee_workflow::PortType::Table => PortColors {
            normal: PORT_TABLE,
            disconnected: PORT_TABLE_DISCONNECTED,
            hover_halo: PORT_TABLE_HOVER_HALO,
            wire_glow: PORT_TABLE_WIRE_GLOW,
        },
        combobee_workflow::PortType::Metrics => PortColors {
            normal: PORT_METRICS,
            disconnected: PORT_METRICS_DISCONNECTED,
            hover_halo: PORT_METRICS_HOVER_HALO,
            wire_glow: PORT_METRICS_WIRE_GLOW,
        },
        combobee_workflow::PortType::Any => PortColors {
            normal: PORT_ANY,
            disconnected: PORT_ANY_DISCONNECTED,
            hover_halo: PORT_ANY_HOVER_HALO,
            wire_glow: PORT_ANY_WIRE_GLOW,
        },
    }
}

/// Applies the theme to `context`. Call once when the context is created.
pub fn apply(context: &Context) {
    context.set_theme(egui::Theme::Dark);
    context.all_styles_mut(|style| {
        style.text_styles = [
            (
                TextStyle::Heading,
                FontId::new(18.0, FontFamily::Proportional),
            ),
            (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
            (
                TextStyle::Button,
                FontId::new(14.0, FontFamily::Proportional),
            ),
            (
                TextStyle::Small,
                FontId::new(12.0, FontFamily::Proportional),
            ),
            (
                TextStyle::Monospace,
                FontId::new(13.0, FontFamily::Monospace),
            ),
        ]
        .into();
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(12.0, 6.0);
        style.spacing.interact_size = Vec2::new(36.0, 28.0);
        style.spacing.window_margin = Margin::same(14);
        style.spacing.menu_margin = Margin::same(8);
        style.spacing.combo_width = 96.0;
        style.spacing.scroll.bar_width = 6.0;
        style.spacing.scroll.floating_width = 4.0;
        style.spacing.scroll.floating_allocated_width = 12.0;
        style.interaction.selectable_labels = true;

        let radius = CornerRadius::ZERO;
        let visuals = &mut style.visuals;
        visuals.dark_mode = true;
        visuals.override_text_color = Some(TEXT);
        visuals.weak_text_color = Some(TEXT_FAINT);
        visuals.panel_fill = PANEL;
        visuals.window_fill = SURFACE;
        visuals.extreme_bg_color = CANVAS;
        visuals.faint_bg_color = SURFACE;
        visuals.text_edit_bg_color = Some(CANVAS);
        visuals.code.bg_color = SURFACE;
        visuals.code.stroke = Stroke::NONE;
        visuals.code.text_color = None;
        visuals.code.corner_radius = radius;
        visuals.code.margin = Margin::ZERO;
        visuals.grid.striped = false;
        visuals.table.striped = false;
        visuals.warn_fg_color = WARNING;
        visuals.error_fg_color = ERROR;
        visuals.disabled_alpha = CONTROL_DISABLED_ALPHA;
        visuals.window_stroke = Stroke::NONE;
        visuals.window_corner_radius = radius;
        visuals.menu_corner_radius = radius;
        visuals.window_shadow = WINDOW_SHADOW;
        visuals.popup_shadow = POPUP_SHADOW;
        visuals.hyperlink_color = ACCENT;
        visuals.selection.bg_fill = ACCENT_SELECTION;
        visuals.selection.stroke = stroke(1.0, ACCENT);
        visuals.slider_trailing_fill = true;

        let widgets = &mut visuals.widgets;
        widgets.noninteractive.bg_fill = PANEL;
        widgets.noninteractive.weak_bg_fill = PANEL;
        widgets.noninteractive.bg_stroke = stroke(1.0, BORDER);
        widgets.noninteractive.fg_stroke = stroke(1.0, TEXT_DIM);
        widgets.noninteractive.corner_radius = radius;

        widgets.inactive.bg_fill = SURFACE;
        widgets.inactive.weak_bg_fill = SURFACE;
        widgets.inactive.bg_stroke = stroke(1.0, CONTROL_BORDER);
        widgets.inactive.fg_stroke = stroke(1.0, TEXT);
        widgets.inactive.corner_radius = radius;

        widgets.hovered.bg_fill = SURFACE_HOVER;
        widgets.hovered.weak_bg_fill = SURFACE_HOVER;
        widgets.hovered.bg_stroke = stroke(1.0, CONTROL_BORDER_HOVER);
        widgets.hovered.fg_stroke = stroke(1.5, TEXT);
        widgets.hovered.corner_radius = radius;
        widgets.hovered.expansion = 0.0;

        widgets.active.bg_fill = SURFACE_HOVER;
        widgets.active.weak_bg_fill = SURFACE_HOVER;
        widgets.active.bg_stroke = stroke(1.0, ACCENT);
        widgets.active.fg_stroke = stroke(1.5, TEXT);
        widgets.active.corner_radius = radius;
        widgets.active.expansion = 0.0;

        widgets.open.bg_fill = SURFACE_HOVER;
        widgets.open.weak_bg_fill = SURFACE_HOVER;
        widgets.open.bg_stroke = stroke(1.0, ACCENT);
        widgets.open.fg_stroke = stroke(1.0, TEXT);
        widgets.open.corner_radius = radius;
    });
}

/// A stroke `width` points wide. Takes an `f32` so a float literal at the call site is not
/// ambiguous.
pub fn stroke(width: f32, color: Color32) -> Stroke {
    Stroke::new(width, color)
}
