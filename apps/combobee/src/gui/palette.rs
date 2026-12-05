//! The operator palette: every operator in the catalogue as a card that can be dragged onto the
//! canvas or clicked to add at the center of the view.

use combobee_utils::i18n::localized;
use combobee_workflow::Category;
use combobee_workflow::data::PortDef;
use combobee_workflow::operator::{Operator, operators};
use egui::{
    Align, Align2, Button, FontId, Id, LayerId, Order, Popup, RichText, ScrollArea, Sense,
    TextEdit, Ui, pos2, vec2,
};
use nucleo_matcher::pattern::{CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher, Utf32Str};

use super::theme;
use super::widgets::{self, Icon};

/// The drag-and-drop payload that carries an operator identifier from the palette to the canvas.
pub struct OperatorDrag(pub &'static str);

/// The palette's search box.
pub struct Palette {
    search: String,
    pattern: Pattern,
    matcher: Matcher,
    utf32_scratch: Vec<char>,
    jump_to: Option<Category>,
}

impl Palette {
    pub fn new() -> Self {
        Self {
            search: String::new(),
            pattern: Pattern::default(),
            matcher: Matcher::new(Config::DEFAULT),
            utf32_scratch: Vec::new(),
            jump_to: None,
        }
    }

    /// Draws the palette. Returns the identifier of an operator the user clicked, which the caller
    /// adds to the workflow; drags are delivered to the canvas through [`OperatorDrag`].
    pub fn show(&mut self, ui: &mut Ui) -> Option<&'static str> {
        let mut clicked = None;
        ui.add_space(4.0);
        ui.label(RichText::new(localized!("Operators", "算子")).heading());
        ui.add_space(2.0);
        let search_response = ui.add(
            TextEdit::singleline(&mut self.search)
                .hint_text(localized!("Search operators", "搜索算子"))
                .desired_width(f32::INFINITY)
                .min_size(vec2(
                    0.0,
                    2.0 * ui.text_style_height(&egui::TextStyle::Body),
                ))
                .align(Align2::LEFT_CENTER),
        );
        if search_response.changed() {
            self.pattern.reparse(
                self.search.trim(),
                CaseMatching::Smart,
                Normalization::Smart,
            );
        }
        ui.add_space(4.0);
        let mut jump_to = self.jump_to.take();
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if self.search.trim().is_empty() {
                    for category in Category::ALL {
                        let matching: Vec<&Operator> = operators()
                            .iter()
                            .filter(|operator| operator.category == category)
                            .collect();
                        if matching.is_empty() {
                            continue;
                        }
                        ui.add_space(8.0);
                        let heading = ui
                            .add(
                                Button::new(
                                    RichText::new((category.title()).render().to_uppercase())
                                        .small()
                                        .strong()
                                        .color(theme::TEXT_DIM),
                                )
                                .frame(false),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text(localized!(
                                "Jump to another category",
                                "跳转到其他类别"
                            ));
                        Popup::menu(&heading).show(|ui| {
                            for destination in Category::ALL {
                                if operators()
                                    .iter()
                                    .all(|operator| operator.category != destination)
                                {
                                    continue;
                                }
                                if ui
                                    .selectable_label(
                                        destination == category,
                                        (destination.title()).render(),
                                    )
                                    .clicked()
                                {
                                    jump_to = Some(destination);
                                    ui.close();
                                }
                            }
                        });
                        if jump_to == Some(category) {
                            heading.scroll_to_me(Some(Align::TOP));
                            jump_to = None;
                        }
                        ui.add_space(2.0);
                        for operator in matching {
                            if card(ui, operator) {
                                clicked = Some(operator.id);
                            }
                        }
                    }
                } else {
                    let matching = matching_operators(
                        &self.pattern,
                        &mut self.matcher,
                        &mut self.utf32_scratch,
                    );
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(localized!("SEARCH RESULTS", "搜索结果"))
                            .small()
                            .strong()
                            .color(theme::TEXT_DIM),
                    );
                    ui.add_space(2.0);
                    if matching.is_empty() {
                        ui.label(
                            RichText::new(localized!(
                                "No operators match this search.",
                                "没有匹配此搜索的算子。"
                            ))
                            .color(theme::TEXT_FAINT),
                        );
                    }
                    for operator in matching {
                        if card(ui, operator) {
                            clicked = Some(operator.id);
                        }
                    }
                }
                ui.add_space(12.0);
                ui.label(
                    RichText::new(localized!(
                        "Drag an operator onto the canvas, or click to add it.",
                        "将算子拖到画布上，或点击添加。"
                    ))
                    .small()
                    .color(theme::TEXT_FAINT),
                );
            });
        self.jump_to = jump_to;
        clicked
    }
}

impl Default for Palette {
    fn default() -> Self {
        Self::new()
    }
}

fn matching_operators(
    pattern: &Pattern,
    matcher: &mut Matcher,
    utf32_scratch: &mut Vec<char>,
) -> Vec<&'static Operator> {
    let mut matching: Vec<_> = operators()
        .iter()
        .filter_map(|operator| {
            // The palette matches either language's title, so a search in Chinese works while
            // the interface is in English and the other way around.
            let english = pattern.score(
                Utf32Str::new(operator.title.english, utf32_scratch),
                matcher,
            );
            let chinese = pattern.score(
                Utf32Str::new(operator.title.chinese, utf32_scratch),
                matcher,
            );
            english.max(chinese).map(|score| (operator, score))
        })
        .collect();
    matching.sort_by_key(|(_, score)| std::cmp::Reverse(*score));
    matching.into_iter().map(|(operator, _)| operator).collect()
}

/// Draws one operator card and reports whether it was clicked. Dragging it starts an
/// [`OperatorDrag`]; hovering it shows the full description and port types.
fn card(ui: &mut Ui, operator: &Operator) -> bool {
    let size = vec2(ui.available_width(), 58.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    response.dnd_set_drag_payload(OperatorDrag(operator.id));
    let painter = ui.painter();
    painter.rect_filled(
        rect,
        0.0,
        if response.hovered() {
            theme::SURFACE_HOVER
        } else {
            theme::SURFACE
        },
    );
    painter.text(
        rect.min + vec2(16.0, 18.0),
        egui::Align2::LEFT_CENTER,
        (operator.title).render(),
        FontId::proportional(14.0),
        theme::TEXT,
    );
    let summary_font = FontId::proportional(12.0);
    let summary = fit_to_width(
        painter,
        (operator.description).render(),
        &summary_font,
        rect.width() - 48.0,
    );
    painter.text(
        rect.min + vec2(16.0, 38.0),
        egui::Align2::LEFT_CENTER,
        summary,
        summary_font,
        theme::TEXT_DIM,
    );
    if response.hovered() {
        widgets::paint_icon(
            painter,
            egui::Rect::from_center_size(
                pos2(rect.max.x - 18.0, rect.center().y),
                vec2(12.0, 12.0),
            ),
            Icon::Plus,
            theme::ACCENT,
        );
    }
    let response = response.on_hover_ui(|tooltip| {
        tooltip.label((operator.description).render());
        tooltip.label(
            RichText::new(operator_port_summary(operator))
                .small()
                .color(theme::TEXT_DIM),
        );
    });
    if response.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        if let Some(pointer) = ui.ctx().pointer_latest_pos() {
            let ghost = ui
                .ctx()
                .layer_painter(LayerId::new(Order::Tooltip, Id::unique("operator-ghost")));
            let ghost_rect =
                egui::Rect::from_min_size(pointer + vec2(10.0, 10.0), vec2(170.0, 34.0));
            ghost.rect_filled(ghost_rect, 0.0, theme::NODE_HEADER);
            ghost.text(
                ghost_rect.left_center() + vec2(12.0, 0.0),
                egui::Align2::LEFT_CENTER,
                (operator.title).render(),
                FontId::proportional(14.0),
                theme::TEXT,
            );
        }
    }
    response.clicked()
}

fn operator_port_summary(operator: &Operator) -> String {
    format!(
        "{} · {}",
        port_side_summary(
            operator.inputs,
            localized!("No input", "无输入"),
            localized!("Input", "输入")
        ),
        port_side_summary(
            operator.outputs,
            localized!("No output", "无输出"),
            localized!("Output", "输出")
        )
    )
}

fn port_side_summary(ports: &[PortDef], empty: &str, populated: &str) -> String {
    if ports.is_empty() {
        return empty.to_owned();
    }

    let mut types = Vec::new();
    for port in ports {
        if !types.contains(&port.kind) {
            types.push(port.kind);
        }
    }
    let types = types
        .into_iter()
        .map(|kind| (kind.title()).render())
        .collect::<Vec<_>>()
        .join(", ");
    format!("{populated} {types}")
}

/// Shortens `text` with a trailing ellipsis so it fits `max_width` when painted with `font`.
fn fit_to_width(painter: &egui::Painter, text: &str, font: &FontId, max_width: f32) -> String {
    let width = |text: &str| {
        painter
            .layout_no_wrap(text.to_owned(), font.clone(), theme::MEASUREMENT_TEXT)
            .size()
            .x
    };
    if width(text) <= max_width {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    let (mut fits, mut over) = (0, chars.len());
    while fits < over {
        let mid = (fits + over).div_ceil(2);
        let candidate = format!("{}…", chars[..mid].iter().collect::<String>());
        if width(&candidate) <= max_width {
            fits = mid;
        } else {
            over = mid - 1;
        }
    }
    let kept: String = chars[..fits].iter().collect();
    format!("{}…", kept.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzzy_search_ranks_title_matches() {
        let pattern = Pattern::parse("gssn fltr", CaseMatching::Smart, Normalization::Smart);
        let mut matcher = Matcher::new(Config::DEFAULT);
        let mut utf32_scratch = Vec::new();

        let results = matching_operators(&pattern, &mut matcher, &mut utf32_scratch);

        assert_eq!(
            results.first().map(|operator| operator.id),
            Some("filter.gaussian")
        );

        let description =
            Pattern::parse("edge preserving", CaseMatching::Smart, Normalization::Smart);
        assert!(matching_operators(&description, &mut matcher, &mut utf32_scratch).is_empty());
    }

    #[test]
    fn fuzzy_search_matches_the_chinese_title() {
        let pattern = Pattern::parse("高斯", CaseMatching::Smart, Normalization::Smart);
        let mut matcher = Matcher::new(Config::DEFAULT);
        let mut utf32_scratch = Vec::new();

        let results = matching_operators(&pattern, &mut matcher, &mut utf32_scratch);

        assert_eq!(
            results.first().map(|operator| operator.id),
            Some("filter.gaussian")
        );
    }

    #[test]
    fn a_card_summary_is_ellipsized_to_fit() {
        let context = egui::Context::default();
        theme::apply(&context);
        let font = FontId::proportional(12.0);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                vec2(400.0, 300.0),
            )),
            ..Default::default()
        };
        let mut output = context.run_ui(input, |ui| {
            let short = "Minimum blob area in pixels.";
            assert_eq!(fit_to_width(ui.painter(), short, &font, 300.0), short);

            let long = "Quantized gradient shape-based template matching over an angle range.";
            let fitted = fit_to_width(ui.painter(), long, &font, 120.0);
            assert!(fitted.ends_with('…'));
            assert!(fitted.len() < long.len() + '…'.len_utf8());
            let width = ui
                .painter()
                .layout_no_wrap(fitted, font.clone(), theme::MEASUREMENT_TEXT)
                .size()
                .x;
            assert!(width <= 120.0);
        });
        output.textures_delta.clear();
    }

    #[test]
    fn the_hover_summary_shows_only_port_types_and_empty_sides() {
        let source = combobee_workflow::operator::operator("source.random").unwrap();
        assert_eq!(operator_port_summary(source), "No input · Output Image");

        let sink = combobee_workflow::operator::operator("export.image").unwrap();
        assert_eq!(operator_port_summary(sink), "Input Image · No output");

        let multi_output = combobee_workflow::operator::operator("cloud.fit_plane").unwrap();
        assert_eq!(
            operator_port_summary(multi_output),
            "Input Point Cloud · Output Point Cloud, Metrics"
        );
    }
}
