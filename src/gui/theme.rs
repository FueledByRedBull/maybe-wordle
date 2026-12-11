use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, RichText,
    Stroke, StrokeKind, Vec2,
};

// Committed editorial palette (all text/surface pairs verified >= 4.5:1 WCAG AA;
// control borders verified >= 3.0:1 WCAG 1.4.11 non-text contrast).

/// Deep forest-slate header bar shell.
pub(super) const HEADER_BG: Color32 = Color32::from_rgb(26, 40, 34);
pub(super) const HEADER_TEXT: Color32 = Color32::from_rgb(247, 245, 240);
pub(super) const HEADER_MUTED: Color32 = Color32::from_rgb(195, 212, 201);
pub(super) const HEADER_TAB_HOVER: Color32 = Color32::from_rgb(39, 60, 51);
pub(super) const HEADER_TAB_ACTIVE_BG: Color32 = Color32::from_rgb(245, 244, 240);
pub(super) const HEADER_TAB_ACTIVE_INK: Color32 = Color32::from_rgb(26, 40, 34);
pub(super) const HEADER_DIVIDER: Color32 = Color32::from_rgb(50, 72, 62);

/// Restrained newsprint canvas & crisp elevated cards.
pub(super) const CANVAS_BG: Color32 = Color32::from_rgb(245, 244, 240);
pub(super) const SURFACE_BG: Color32 = Color32::from_rgb(255, 255, 255);
pub(super) const SURFACE_MUTED: Color32 = Color32::from_rgb(239, 236, 229);
pub(super) const SURFACE_HOVER: Color32 = Color32::from_rgb(230, 226, 216);
pub(super) const SURFACE_ACTIVE: Color32 = Color32::from_rgb(219, 213, 200);
pub(super) const BORDER_SUBTLE: Color32 = Color32::from_rgb(217, 212, 201);
pub(super) const BORDER_DIVIDER: Color32 = Color32::from_rgb(230, 225, 215);
pub(super) const BORDER_CONTROL: Color32 = Color32::from_rgb(132, 126, 117);

/// Typography ink scale.
pub(super) const INK_PRIMARY: Color32 = Color32::from_rgb(26, 28, 25);
pub(super) const INK_SECONDARY: Color32 = Color32::from_rgb(82, 80, 74);
pub(super) const INK_SUBTLE: Color32 = Color32::from_rgb(105, 102, 95);

/// Single restrained forest-emerald primary accent & semantic washes.
pub(super) const ACCENT: Color32 = Color32::from_rgb(30, 107, 71);
pub(super) const ACCENT_HOVER: Color32 = Color32::from_rgb(23, 88, 58);
pub(super) const ACCENT_SOFT: Color32 = Color32::from_rgb(227, 240, 233);
pub(super) const ACCENT_BORDER: Color32 = Color32::from_rgb(152, 198, 174);
pub(super) const ACCENT_INK: Color32 = Color32::from_rgb(22, 82, 54);

pub(super) const NOTICE_BG: Color32 = Color32::from_rgb(250, 240, 214);
pub(super) const NOTICE_BORDER: Color32 = Color32::from_rgb(201, 164, 73);
pub(super) const NOTICE_INK: Color32 = Color32::from_rgb(124, 77, 10);

pub(super) const DANGER: Color32 = Color32::from_rgb(166, 43, 43);
pub(super) const DANGER_BG: Color32 = Color32::from_rgb(251, 234, 234);
pub(super) const DANGER_BORDER: Color32 = Color32::from_rgb(217, 140, 140);

/// Accessible Wordle feedback tile colors.
pub(super) const TILE_ABSENT_BG: Color32 = Color32::from_rgb(88, 92, 96);
pub(super) const TILE_ABSENT_FG: Color32 = Color32::WHITE;
pub(super) const TILE_PRESENT_BG: Color32 = Color32::from_rgb(214, 179, 73);
pub(super) const TILE_PRESENT_FG: Color32 = INK_PRIMARY;
pub(super) const TILE_CORRECT_BG: Color32 = Color32::from_rgb(45, 122, 77);
pub(super) const TILE_CORRECT_FG: Color32 = Color32::WHITE;
pub(super) const TILE_EMPTY_FILL: Color32 = Color32::from_rgb(244, 241, 235);
pub(super) const TILE_EMPTY_BORDER: Color32 = Color32::from_rgb(208, 202, 191);
#[cfg(test)]
pub(super) const TILE_DRAFT_FILL: Color32 = Color32::from_rgb(233, 229, 220);

pub(super) const FONT_SEMIBOLD: &str = "semibold";
pub(super) const FONT_BOLD: &str = "bold";

pub(super) const CARD_RADIUS: u8 = 10;
pub(super) const CONTROL_RADIUS: u8 = 6;
pub(super) const WIDGET_RADIUS: u8 = 4;
pub(super) const TILE_RADIUS: u8 = 6;
pub(super) const PILL_RADIUS: u8 = 99;

pub(super) fn semibold_family() -> FontFamily {
    FontFamily::Name(Arc::from(FONT_SEMIBOLD))
}

pub(super) fn bold_family() -> FontFamily {
    FontFamily::Name(Arc::from(FONT_BOLD))
}

fn resolve_family(ctx: &egui::Context, family: FontFamily) -> FontFamily {
    let available = ctx.fonts(|fonts| fonts.families().contains(&family));
    if available {
        family
    } else {
        FontFamily::Proportional
    }
}

pub(super) fn semibold_text(
    ui: &egui::Ui,
    text: impl Into<String>,
    size: f32,
    color: Color32,
) -> RichText {
    let family = resolve_family(ui.ctx(), semibold_family());
    let mut rt = RichText::new(text)
        .font(FontId::new(size, family.clone()))
        .color(color);
    if family == FontFamily::Proportional {
        rt = rt.strong();
    }
    rt
}

pub(super) fn bold_text(
    ui: &egui::Ui,
    text: impl Into<String>,
    size: f32,
    color: Color32,
) -> RichText {
    let family = resolve_family(ui.ctx(), bold_family());
    let mut rt = RichText::new(text)
        .font(FontId::new(size, family.clone()))
        .color(color);
    if family == FontFamily::Proportional {
        rt = rt.strong();
    }
    rt
}

pub(super) fn mono_text(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text)
        .font(FontId::new(size, FontFamily::Monospace))
        .color(color)
}

pub(super) fn body_text(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text)
        .font(FontId::new(size, FontFamily::Proportional))
        .color(color)
}

fn load_first_existing_font(paths: &[&str]) -> Option<Vec<u8>> {
    for candidate in paths {
        let path = Path::new(candidate);
        if path.is_file()
            && let Ok(bytes) = std::fs::read(path)
        {
            return Some(bytes);
        }
    }
    None
}

fn cached_font_definitions() -> &'static FontDefinitions {
    static FONTS: OnceLock<FontDefinitions> = OnceLock::new();
    FONTS.get_or_init(|| {
        let mut fonts = FontDefinitions::default();

        let regular_candidates: &[&str] = if cfg!(target_os = "windows") {
            &[
                r"C:\Windows\Fonts\segoeui.ttf",
                r"C:\Windows\Fonts\arial.ttf",
            ]
        } else if cfg!(target_os = "macos") {
            &[
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/SFNS.ttf",
            ]
        } else {
            &[
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        };

        let semibold_candidates: &[&str] = if cfg!(target_os = "windows") {
            &[
                r"C:\Windows\Fonts\seguisb.ttf",
                r"C:\Windows\Fonts\segoeuib.ttf",
            ]
        } else if cfg!(target_os = "macos") {
            &[
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/SFNS.ttf",
            ]
        } else {
            &[
                "/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
        };

        let bold_candidates: &[&str] = if cfg!(target_os = "windows") {
            &[
                r"C:\Windows\Fonts\segoeuib.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
            ]
        } else if cfg!(target_os = "macos") {
            &["/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
        } else {
            &[
                "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
        };

        let mono_candidates: &[&str] = if cfg!(target_os = "windows") {
            &[r"C:\Windows\Fonts\consola.ttf"]
        } else if cfg!(target_os = "macos") {
            &[
                "/System/Library/Fonts/SFNSMono.ttf",
                "/System/Library/Fonts/Supplemental/Courier New.ttf",
            ]
        } else {
            &[
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            ]
        };

        let mut proportional_fallback = fonts
            .families
            .get(&FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();
        if let Some(bytes) = load_first_existing_font(regular_candidates) {
            fonts.font_data.insert(
                "ui-regular".to_owned(),
                Arc::new(FontData::from_owned(bytes)),
            );
            proportional_fallback.insert(0, "ui-regular".to_owned());
            fonts
                .families
                .insert(FontFamily::Proportional, proportional_fallback.clone());
        }

        let mut semibold_stack = proportional_fallback.clone();
        if let Some(bytes) = load_first_existing_font(semibold_candidates) {
            fonts.font_data.insert(
                "ui-semibold".to_owned(),
                Arc::new(FontData::from_owned(bytes)),
            );
            semibold_stack.insert(0, "ui-semibold".to_owned());
        }
        fonts.families.insert(semibold_family(), semibold_stack);

        let mut bold_stack = proportional_fallback;
        if let Some(bytes) = load_first_existing_font(bold_candidates) {
            fonts
                .font_data
                .insert("ui-bold".to_owned(), Arc::new(FontData::from_owned(bytes)));
            bold_stack.insert(0, "ui-bold".to_owned());
        }
        fonts.families.insert(bold_family(), bold_stack);

        if let Some(bytes) = load_first_existing_font(mono_candidates) {
            fonts
                .font_data
                .insert("ui-mono".to_owned(), Arc::new(FontData::from_owned(bytes)));
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .insert(0, "ui-mono".to_owned());
        }

        fonts
    })
}

pub(super) fn install_fonts_once(ctx: &egui::Context) {
    let key = egui::Id::new("maybe-wordle-fonts-installed");
    let already_installed = ctx.data(|data| data.get_temp::<bool>(key).unwrap_or(false));
    if !already_installed {
        ctx.set_fonts(cached_font_definitions().clone());
        ctx.data_mut(|data| data.insert_temp(key, true));
    }
}

pub(super) fn workspace_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::light();
    visuals.panel_fill = CANVAS_BG;
    visuals.window_fill = SURFACE_BG;
    visuals.faint_bg_color = SURFACE_MUTED;
    visuals.extreme_bg_color = SURFACE_BG;
    visuals.override_text_color = None;
    visuals.hyperlink_color = ACCENT;
    visuals.warn_fg_color = NOTICE_INK;
    visuals.error_fg_color = DANGER;

    visuals.selection.bg_fill = ACCENT;
    visuals.selection.stroke = Stroke::new(1.5, Color32::WHITE);

    visuals.widgets.noninteractive.bg_fill = SURFACE_BG;
    visuals.widgets.noninteractive.weak_bg_fill = SURFACE_MUTED;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, INK_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(WIDGET_RADIUS);

    visuals.widgets.inactive.bg_fill = SURFACE_MUTED;
    visuals.widgets.inactive.weak_bg_fill = SURFACE_MUTED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_CONTROL);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, INK_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(WIDGET_RADIUS);

    visuals.widgets.hovered.bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.weak_bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.25, ACCENT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.5, INK_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(WIDGET_RADIUS);

    visuals.widgets.active.bg_fill = SURFACE_ACTIVE;
    visuals.widgets.active.weak_bg_fill = SURFACE_ACTIVE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5, ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5, INK_PRIMARY);
    visuals.widgets.active.corner_radius = CornerRadius::same(WIDGET_RADIUS);

    visuals.widgets.open.bg_fill = SURFACE_MUTED;
    visuals.widgets.open.weak_bg_fill = SURFACE_MUTED;
    visuals.widgets.open.bg_stroke = Stroke::new(1.25, ACCENT);
    visuals.widgets.open.fg_stroke = Stroke::new(1.25, INK_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(WIDGET_RADIUS);

    visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.window_corner_radius = CornerRadius::same(CARD_RADIUS);
    visuals.popup_shadow = egui::Shadow {
        offset: [0, 4],
        blur: 14,
        spread: 0,
        color: Color32::from_black_alpha(26),
    };
    visuals
}

pub(super) fn apply_workspace_style(ui: &mut egui::Ui) {
    let ctx = ui.ctx().clone();
    install_fonts_once(&ctx);
    let visuals = workspace_visuals();
    ctx.set_visuals(visuals.clone());
    *ui.visuals_mut() = visuals;

    let heading_family = resolve_family(&ctx, semibold_family());
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(8.0, 8.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        style.spacing.interact_size = Vec2::new(36.0, 28.0);
        style.spacing.combo_height = 220.0;
        style.text_styles.insert(
            egui::TextStyle::Heading,
            FontId::new(18.0, heading_family.clone()),
        );
        style.text_styles.insert(
            egui::TextStyle::Body,
            FontId::new(13.5, FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Button,
            FontId::new(13.0, heading_family.clone()),
        );
        style.text_styles.insert(
            egui::TextStyle::Small,
            FontId::new(12.0, FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Monospace,
            FontId::new(12.5, FontFamily::Monospace),
        );
    });
    let current_style = ctx.global_style();
    *ui.style_mut() = (*current_style).clone();
}

pub(super) fn card_frame() -> egui::Frame {
    egui::Frame::default()
        .fill(SURFACE_BG)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(CARD_RADIUS))
        .inner_margin(Margin::same(18))
}

pub(super) fn hero_card_frame() -> egui::Frame {
    egui::Frame::default()
        .fill(SURFACE_BG)
        .stroke(Stroke::new(1.25, ACCENT_BORDER))
        .corner_radius(CornerRadius::same(CARD_RADIUS))
        .inner_margin(Margin::same(18))
}

pub(super) fn notice_banner_frame(is_error: bool) -> egui::Frame {
    let (fill, border) = if is_error {
        (DANGER_BG, DANGER_BORDER)
    } else {
        (NOTICE_BG, NOTICE_BORDER)
    };
    egui::Frame::default()
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(CONTROL_RADIUS + 2))
        .inner_margin(Margin::symmetric(14, 10))
}

pub(super) fn subtle_divider(ui: &mut egui::Ui) {
    let available = ui.available_width().max(1.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(available, 1.0), egui::Sense::hover());
    ui.painter().line_segment(
        [
            egui::pos2(rect.left(), rect.center().y),
            egui::pos2(rect.right(), rect.center().y),
        ],
        Stroke::new(1.0, BORDER_DIVIDER),
    );
}

pub(super) fn pill_badge(
    ui: &mut egui::Ui,
    text: &str,
    bg: Color32,
    fg: Color32,
    border: Option<Color32>,
) {
    let mut frame = egui::Frame::default()
        .fill(bg)
        .corner_radius(CornerRadius::same(PILL_RADIUS))
        .inner_margin(Margin::symmetric(9, 3));
    if let Some(border_color) = border {
        frame = frame.stroke(Stroke::new(1.0, border_color));
    }
    frame.show(ui, |ui| {
        ui.label(semibold_text(ui, text, 11.5, fg));
    });
}

pub(super) fn metric_chip(ui: &mut egui::Ui, label: &str, value: &str) {
    egui::Frame::default()
        .fill(SURFACE_MUTED)
        .corner_radius(CornerRadius::same(CONTROL_RADIUS))
        .inner_margin(Margin::symmetric(10, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(body_text(label, 12.0, INK_SECONDARY));
                ui.label(mono_text(value, 12.5, INK_PRIMARY).strong());
            });
        });
}

pub(super) fn primary_button(
    ui: &mut egui::Ui,
    label: &str,
    enabled: bool,
    min_size: Vec2,
) -> egui::Response {
    let button = egui::Button::new(semibold_text(
        ui,
        label,
        13.0,
        if enabled { Color32::WHITE } else { INK_PRIMARY },
    ))
    .fill(if enabled { ACCENT } else { SURFACE_MUTED })
    .stroke(Stroke::new(
        1.0,
        if enabled {
            ACCENT_HOVER
        } else {
            BORDER_CONTROL
        },
    ))
    .corner_radius(CornerRadius::same(CONTROL_RADIUS))
    .min_size(min_size);

    ui.scope(|ui| {
        if enabled {
            ui.visuals_mut().widgets.hovered.bg_fill = ACCENT_HOVER;
            ui.visuals_mut().widgets.hovered.bg_stroke = Stroke::new(1.5, HEADER_BG);
            ui.visuals_mut().widgets.active.bg_fill = HEADER_BG;
        }
        ui.add_enabled(enabled, button)
    })
    .inner
}

pub(super) fn secondary_button(
    ui: &mut egui::Ui,
    label: &str,
    enabled: bool,
    min_size: Vec2,
) -> egui::Response {
    let button = egui::Button::new(semibold_text(ui, label, 13.0, INK_PRIMARY))
        .fill(if enabled { SURFACE_BG } else { SURFACE_MUTED })
        .stroke(Stroke::new(
            1.0,
            if enabled {
                BORDER_CONTROL
            } else {
                BORDER_SUBTLE
            },
        ))
        .corner_radius(CornerRadius::same(CONTROL_RADIUS))
        .min_size(min_size);
    ui.add_enabled(enabled, button)
}

/// Paints the compact 3-tile brand mark in the dark top navigation bar.
pub(super) fn paint_brand_mark(ui: &mut egui::Ui) {
    let tile = 9.0;
    let gap = 2.5;
    let total_w = tile * 3.0 + gap * 2.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(total_w, tile), egui::Sense::hover());
    let painter = ui.painter();
    let colors = [
        Color32::from_rgb(130, 137, 142),
        TILE_PRESENT_BG,
        Color32::from_rgb(66, 158, 104),
    ];
    for (index, fill) in colors.into_iter().enumerate() {
        let min = egui::pos2(rect.left() + index as f32 * (tile + gap), rect.top());
        painter.rect_filled(
            egui::Rect::from_min_size(min, Vec2::splat(tile)),
            CornerRadius::same(2),
            fill,
        );
    }
}

/// Paints a slim horizontal bar used for solve/probability visual scanning.
pub(super) fn paint_inline_bar(ui: &mut egui::Ui, width: f32, fraction: f32, fill: Color32) {
    let clamped = fraction.clamp(0.0, 1.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 6.0), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(3), SURFACE_MUTED);
    if clamped > 0.005 {
        let filled_w = (rect.width() * clamped).max(3.0);
        let filled = egui::Rect::from_min_size(rect.min, Vec2::new(filled_w, rect.height()));
        painter.rect_filled(filled, CornerRadius::same(3), fill);
    }
}

/// Paints one non-interactive display tile on the Wordle board and registers
/// an AccessKit Label node when it contains a committed or draft letter.
#[allow(clippy::too_many_arguments)]
pub(super) fn paint_display_board_tile(
    ui: &mut egui::Ui,
    size: f32,
    letter: &str,
    marker: &str,
    fill: Color32,
    foreground: Color32,
    border: Option<Color32>,
    accessible_label: Option<&str>,
) {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(TILE_RADIUS), fill);
    if let Some(border_color) = border {
        painter.rect_stroke(
            rect,
            CornerRadius::same(TILE_RADIUS),
            Stroke::new(1.0, border_color),
            StrokeKind::Inside,
        );
    }
    let bold = resolve_family(ui.ctx(), bold_family());
    let semibold = resolve_family(ui.ctx(), semibold_family());
    let trimmed = letter.trim();
    if !trimmed.is_empty() {
        painter.text(
            rect.center() - Vec2::new(0.0, 1.0),
            egui::Align2::CENTER_CENTER,
            trimmed,
            FontId::new((size * 0.42).clamp(16.0, 24.0), bold),
            foreground,
        );
    }
    let trimmed_marker = marker.trim();
    if !trimmed_marker.is_empty() {
        painter.text(
            egui::pos2(rect.right() - 5.0, rect.bottom() - 4.0),
            egui::Align2::RIGHT_BOTTOM,
            trimmed_marker,
            FontId::new(9.5, semibold),
            foreground,
        );
    }
    if let Some(name) = accessible_label {
        response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Label, true, name));
    }
}

/// Paints one clickable tile on the active draft row of the Wordle board.
#[allow(clippy::too_many_arguments)]
pub(super) fn interactive_board_tile(
    ui: &mut egui::Ui,
    size: f32,
    letter: &str,
    marker: &str,
    fill: Color32,
    foreground: Color32,
    accessible_name: String,
    tooltip: &str,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::click());
    let response = response.on_hover_text(tooltip);
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, true, accessible_name.clone())
    });

    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(TILE_RADIUS), fill);

    if response.has_focus() {
        painter.rect_stroke(
            rect.expand(2.0),
            CornerRadius::same(TILE_RADIUS + 2),
            Stroke::new(2.0, HEADER_BG),
            StrokeKind::Outside,
        );
        painter.rect_stroke(
            rect,
            CornerRadius::same(TILE_RADIUS),
            Stroke::new(1.5, Color32::WHITE),
            StrokeKind::Inside,
        );
    } else if response.hovered() {
        painter.rect_stroke(
            rect,
            CornerRadius::same(TILE_RADIUS),
            Stroke::new(2.0, INK_PRIMARY),
            StrokeKind::Inside,
        );
    } else {
        painter.rect_stroke(
            rect,
            CornerRadius::same(TILE_RADIUS),
            Stroke::new(1.5, Color32::from_rgba_unmultiplied(26, 28, 25, 76)),
            StrokeKind::Inside,
        );
    }

    let bold = resolve_family(ui.ctx(), bold_family());
    let semibold = resolve_family(ui.ctx(), semibold_family());
    let trimmed = letter.trim();
    if !trimmed.is_empty() {
        painter.text(
            rect.center() - Vec2::new(0.0, 1.0),
            egui::Align2::CENTER_CENTER,
            trimmed,
            FontId::new((size * 0.42).clamp(16.0, 24.0), bold),
            foreground,
        );
    } else {
        // Quiet centered dot indicates an empty active tile without shouting placeholder text.
        painter.circle_filled(rect.center(), 2.5, foreground);
    }

    painter.text(
        egui::pos2(rect.right() - 5.0, rect.bottom() - 4.0),
        egui::Align2::RIGHT_BOTTOM,
        marker,
        FontId::new(9.5, semibold),
        foreground,
    );

    response
}

#[cfg(test)]
pub(super) fn contrast_ratio(a: Color32, b: Color32) -> f64 {
    let luminance = |color: Color32| {
        let channels = [color.r(), color.g(), color.b()].map(|value| {
            let channel = f64::from(value) / 255.0;
            if channel <= 0.04045 {
                channel / 12.92
            } else {
                ((channel + 0.055) / 1.055).powf(2.4)
            }
        });
        0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    };
    let la = luminance(a);
    let lb = luminance(b);
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}
