---
name: Maybe Wordle
description: Desktop Wordle solver interface built in eframe and egui with an editorial newsprint workspace, dark forest navigation shell, and WCAG 2.2 AA feedback tiles.
colors:
  header-bg: "#1a2822"
  header-text: "#f7f5f0"
  header-muted: "#c3d4c9"
  header-tab-hover: "#273c33"
  header-tab-active-bg: "#f5f4f0"
  header-tab-active-ink: "#1a2822"
  canvas-bg: "#f5f4f0"
  surface-bg: "#ffffff"
  surface-muted: "#efece5"
  surface-hover: "#e6e2d8"
  surface-active: "#dbd5c8"
  border-subtle: "#d9d4c9"
  border-divider: "#e6e1d7"
  border-control: "#847e75"
  ink-primary: "#1a1c19"
  ink-secondary: "#52504a"
  ink-subtle: "#69665f"
  accent: "#1e6b47"
  accent-hover: "#17583a"
  accent-soft: "#e3f0e9"
  accent-border: "#98c6ae"
  accent-ink: "#165236"
  notice-bg: "#faf0d6"
  notice-border: "#c9a449"
  notice-ink: "#7c4d0a"
  danger: "#a62b2b"
  danger-bg: "#fbeaea"
  danger-border: "#d98c8c"
  tile-absent-bg: "#585c60"
  tile-absent-fg: "#ffffff"
  tile-present-bg: "#d6b349"
  tile-present-fg: "#1a1c19"
  tile-correct-bg: "#2d7a4d"
  tile-correct-fg: "#ffffff"
  tile-empty-fill: "#f4f1eb"
  tile-empty-border: "#d0cabf"
typography:
  hero-word:
    fontFamily: "Segoe UI Bold, Noto Sans Bold, DejaVu Sans Bold, Arial Bold, Ubuntu-Light"
    fontSize: "26px"
    fontWeight: 700
  tile-letter:
    fontFamily: "Segoe UI Bold, Noto Sans Bold, DejaVu Sans Bold, Arial Bold, Ubuntu-Light"
    fontSize: "22px"
    fontWeight: 700
  heading:
    fontFamily: "Segoe UI Semibold, Noto Sans SemiBold, DejaVu Sans Bold, Arial Bold, Ubuntu-Light"
    fontSize: "16px"
    fontWeight: 600
  body:
    fontFamily: "Segoe UI, Noto Sans, DejaVu Sans, Arial, Ubuntu-Light"
    fontSize: "13.5px"
    fontWeight: 400
  tabular-metric:
    fontFamily: "Consolas, SFNSMono, DejaVu Sans Mono, Hack, monospace"
    fontSize: "12.5px"
    fontWeight: 400
rounded:
  widget: "4px"
  control: "6px"
  tile: "6px"
  card: "10px"
  pill: "99px"
spacing:
  tile-gap: "6px"
  tight: "8px"
  section: "12px"
  gutter: "16px"
  card-pad: "18px"
  canvas-pad: "20px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.surface-bg}"
    rounded: "{rounded.control}"
    height: "34px"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
    textColor: "{colors.surface-bg}"
  button-secondary:
    backgroundColor: "{colors.surface-bg}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.control}"
    height: "34px"
  card:
    backgroundColor: "{colors.surface-bg}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.card}"
    padding: "18px"
  tile-absent:
    backgroundColor: "{colors.tile-absent-bg}"
    textColor: "{colors.tile-absent-fg}"
    rounded: "{rounded.tile}"
    size: "54px"
  tile-present:
    backgroundColor: "{colors.tile-present-bg}"
    textColor: "{colors.tile-present-fg}"
    rounded: "{rounded.tile}"
    size: "54px"
  tile-correct:
    backgroundColor: "{colors.tile-correct-bg}"
    textColor: "{colors.tile-correct-fg}"
    rounded: "{rounded.tile}"
    size: "54px"
---

# Design System: Maybe Wordle

All tokens live in `src/gui/theme.rs` and apply uniformly across `Play`, `Policy`, `Diagnostics`, `Formal lab`, and `SetupApp`.

## Overview

**Creative North Star: "The Daily Editorial Desk"**

Maybe Wordle is a working Wordle companion, not a telemetry dashboard. The visual system pairs a deep botanical-slate top shell with a calm warm-alabaster canvas and crisp white cards so the 5x6 Wordle board and the #1 recommendation lead the viewport immediately. Power-user controls (bounded finite search profiles, move evidence, and the full surviving candidate list) sit one click away behind progressive disclosure rather than competing with daily play.

**Key Characteristics:**
- Dark forest navigation bar paired with a light newsprint canvas and single-layer white cards.
- One interactive 5x6 Wordle board where the active turn row accepts direct clicks and keyboard typing.
- WCAG 2.2 AA contrast enforced by unit tests (`theme_palette_meets_wcag_aa_text_and_control_contrast`).
- Native OS workhorse sans and monospace fonts loaded once per context with bundled egui fallbacks.

## Colors

Restrained warm-stone neutrals anchor the workspace, a deep forest shell frames navigation, and a single forest-emerald accent handles primary actions and selection.

### Primary
- **Editorial Forest** (`accent` / `accent-hover`): Primary buttons (`Apply row`, `Use guess`), active slider trails, inline split bars, and selection focus. White foreground text meets WCAG AA+ (6.46:1 at rest, 8.42:1 on hover).
- **Sage Wash** (`accent-soft`, `accent-border`, `accent-ink`): Soft tint for the #1 pick badge, selected suggestion row, and compact inline `Use` triggers (7.80:1 contrast).

### Semantic and Tile States
- **Absent Slate** (`tile-absent-bg` with white text): 6.74:1 contrast, marked `A`.
- **Present Gold** (`tile-present-bg` with deep charcoal ink): 8.50:1 contrast, marked `P`. The lighter value separates Present from Absent and Correct by luminance as well as hue.
- **Correct Emerald** (`tile-correct-bg` with white text): 5.25:1 contrast, marked `C`.
- **Amber Notice** (`notice-bg`, `notice-border`, `notice-ink`): Non-fatal history coverage, bounded-stop, and recovery banners (6.33:1 contrast).
- **Editorial Crimson** (`danger`, `danger-bg`, `danger-border`): Input validation and worker failure states (7.00:1 on white, 6.02:1 on wash).

### Neutral
- **Forest Header Shell** (`header-bg`, `header-text`, `header-muted`): Top bar container with canvas-matched active tab pill (`header-tab-active-bg`).
- **Alabaster Canvas and White Paper** (`canvas-bg`, `surface-bg`, `surface-muted`): Primary background hierarchy, divided by hairline rules (`border-subtle`, `border-divider`) and 4.02:1 interactive control strokes (`border-control`).
- **Ink Scale** (`ink-primary`, `ink-secondary`, `ink-subtle`): Body text (17.16:1), supporting copy (8.06:1), and captions (5.73:1 on white).

**The One Accent Rule.** Forest emerald carries primary actions and data emphasis across every tab. No second saturated brand hue competes with the Wordle feedback tiles.

## Typography

**Body and UI Font:** Platform sans (`Segoe UI` on Windows, `Arial`/`SFNS` on macOS, `Noto Sans`/`DejaVu Sans`/`Liberation Sans` on Linux) with bundled `Ubuntu-Light` fallback.
**Semibold and Bold Voices:** Platform Semibold (600) and Bold (700) registered as dedicated font families so headings, board letters, and the top pick carry real stroke weight instead of tinted light text.
**Tabular Monospace:** Platform monospace (`Consolas`, `SFNSMono`, `DejaVu Sans Mono`, `Hack` fallback) reserved for dates, feedback codes, numeric metrics, and provenance hashes.

### Hierarchy
- **Hero Pick** (Bold, 26px): Top recommended word in the companion card.
- **Board Letter** (Bold, ~22px scaled to tile size): Centered uppercase glyph on every filled tile.
- **Card Heading** (Semibold, 16px): Sentence/title case (`Game Board`, `Wordle Suggestions`, `Search allocation`), never paired with an all-caps kicker.
- **Body** (Regular, 13.5px): Plain-English explanations, status banners, and values.
- **Tabular Metric and Caption** (Monospace 12.5px / Regular 12px): Table numbers, chips, and helper cues.

**The Real-Data Monospace Rule.** Monospace renders only numeric metrics, dates, feedback trits, and hashes. Never use monospace as decoration for section headings or labels.

## Layout

- **Desktop (>= 860pt available width):** Asymmetric two-column split on `Play`. The left `Game Board` column clamps to 328–368pt (`34%` of width) so the 5x6 grid sits tight without dead horizontal slack, separated by a 16pt gutter from the flexible companion column (`Wordle Suggestions` + collapsible `Surviving candidates`). `Policy` and `Diagnostics` use balanced 50/50 columns.
- **Compact (< 860pt available width):** Every multi-column view stacks vertically into a single scroll flow, and below 680pt the top navigation bar places the `Text` zoom control cleanly on a second header row so tabs never overlap.
- **Minimum Window:** `560x620` logical points with user zoom from `85%` to `135%`.

## Elevation & Depth

Surfaces stay flat by tonal layering and crisp 1px borders (`border-subtle` on cards, `accent-border` on the primary companion card). Only floating combo-box popups cast a soft offset shadow (`0 4px 14px rgba(0, 0, 0, 0.10)`).

**The No-Nested-Card Rule.** Never place a bordered card inside another card. Separate internal sections with a 1px hairline divider (`subtle_divider`) and vertical spacing.

## Shapes

- **Cards:** Gentle 10px corners (`card`) with 18px internal padding.
- **Buttons, Inputs, and Board Tiles:** Crisp 6px corners (`control`, `tile`).
- **Checkboxes and Compact Controls:** Subtle 4px corners (`widget`) so 14px checkboxes remain unmistakably square rather than circular.
- **Status Badges:** Full capsule pills (`pill`, 99px radius).

## Components

### Top Navigation Bar
Full-width dark forest bar with a painted 3-tile brand mark, pill navigation tabs (`Play`, `Policy`, `Diagnostics`, `Formal lab`) exposing AccessKit selected state, and a trailing-fill `Text` zoom slider.

### Interactive 5x6 Wordle Board
Committed rows paint display-only tiles with AccessKit `Label` nodes (`Row R, Letter N X: State`) and subtle bottom-right `A`/`P`/`C` corner markers. The active draft row renders 5 clickable tiles (`46–54px` square, >= 44px target size) exposing AccessKit `Button` nodes (`Letter N X: State`). Focused tiles paint a dual high-contrast focus outline (dark outer ring on white card + white inner ring) so focus stays visible across every tile fill.

### Unified Recommendations Card
Combines the #1 pick (`Use guess` primary button, plain-English summary, 3 compact tabular metric chips), sortable ranked alternatives with inline split bars and per-row `Use` actions, and a collapsible `Move details & evidence` drawer in one bordered container.

### Buttons and Inputs
- **Primary Button:** Forest emerald fill, white semibold label, 34px minimum height.
- **Secondary Button:** White fill, 4.02:1 `border-control` stroke, primary charcoal ink.
- **Text Inputs:** Vertically centered single-line fields (`Date`, `Guess`, `Code`, `Filter`) paired via AccessKit `labelled_by`.

## Do's and Don'ts

### Do:
- **Do** keep `src/gui/theme.rs` as the single source of truth for all colors, radii, spacing, and typography.
- **Do** verify every new color pair in `theme_palette_meets_wcag_aa_text_and_control_contrast` (>= 4.5:1 text, >= 3.0:1 UI controls).
- **Do** pair every icon or state cue with painted geometry or plain ASCII/text rather than relying on Unicode arrow glyphs.
- **Do** keep diagnostic metadata, hashes, and experimental finite controls behind progressive disclosure or on `Policy`/`Diagnostics`.

### Don't:
- **Don't** place all-caps monospace kickers or eyebrows above headings.
- **Don't** duplicate feedback tiles outside the 5x6 board or paint two separate bordered cards when a hairline divider belongs inside one card.
- **Don't** use one-sided colored accent bars down the edge of a rounded container.
- **Don't** leave any input, slider, or combo box without an explicit AccessKit label.
