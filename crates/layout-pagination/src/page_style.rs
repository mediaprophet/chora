//! CSS Paged Media Level 3 (`@page`, margin boxes, `size`, `marks`, `bleed`) and
//! CSS Fragmentation / Multi-column property extraction (`10B-1`).

use browser_abi::dom::NodeId;
use browser_abi::layout::{BoxEdges, LayoutRect, LayoutSize};
use browser_abi::style::RgbaColor;
use css_cascade::ValueEvalContext;
use css_cascade::color::{CssColor, parse_color, resolve_color};
use css_selectors::{
    MatchContext, SelectorList, Specificity, compute_complex_specificity, matches_complex,
    parse_selector_from_component_values,
};
use css_syntax::{
    AtRule, BlockItem, ComponentValue, Declaration, Rule, TokenKind, parse_list_of_declarations,
    parse_stylesheet_from_str,
};
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind};
use layout_floats_tables::{BreakHint, ExtendedStyleMap};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Standard CSS Paged Media `@page` size presets in CSS pixels (`96 dpi`).
/// `1in = 96px`, `1mm = 96 / 25.4 px`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageSizePreset {
    A3,
    A4,
    A5,
    B4,
    B5,
    JisB4,
    JisB5,
    Letter,
    Legal,
    Ledger,
}

impl PageSizePreset {
    pub fn from_ident(ident: &str) -> Option<Self> {
        match ident.to_ascii_lowercase().as_str() {
            "a3" => Some(Self::A3),
            "a4" => Some(Self::A4),
            "a5" => Some(Self::A5),
            "b4" => Some(Self::B4),
            "b5" => Some(Self::B5),
            "jis-b4" => Some(Self::JisB4),
            "jis-b5" => Some(Self::JisB5),
            "letter" => Some(Self::Letter),
            "legal" => Some(Self::Legal),
            "ledger" => Some(Self::Ledger),
            _ => None,
        }
    }

    /// Portrait `(width, height)` in CSS pixels (`96px = 1in`).
    pub fn portrait_px(self) -> LayoutSize {
        const MM: f32 = 96.0 / 25.4;
        const IN: f32 = 96.0;
        match self {
            Self::A3 => LayoutSize {
                width: 297.0 * MM,
                height: 420.0 * MM,
            },
            Self::A4 => LayoutSize {
                width: 210.0 * MM,
                height: 297.0 * MM,
            },
            Self::A5 => LayoutSize {
                width: 148.0 * MM,
                height: 210.0 * MM,
            },
            Self::B4 => LayoutSize {
                width: 250.0 * MM,
                height: 353.0 * MM,
            },
            Self::B5 => LayoutSize {
                width: 176.0 * MM,
                height: 250.0 * MM,
            },
            Self::JisB4 => LayoutSize {
                width: 257.0 * MM,
                height: 364.0 * MM,
            },
            Self::JisB5 => LayoutSize {
                width: 182.0 * MM,
                height: 257.0 * MM,
            },
            Self::Letter => LayoutSize {
                width: 8.5 * IN,
                height: 11.0 * IN,
            },
            Self::Legal => LayoutSize {
                width: 8.5 * IN,
                height: 14.0 * IN,
            },
            Self::Ledger => LayoutSize {
                width: 11.0 * IN,
                height: 17.0 * IN,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageOrientation {
    Portrait,
    Landscape,
}

/// Specified `@page { size: ... }` value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum PageSizeSpec {
    #[default]
    Auto,
    OrientationOnly(PageOrientation),
    Preset(PageSizePreset, PageOrientation),
    Explicit(f32, f32),
}

/// Specified `@page` length/percentage edge value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum PageEdgeValue {
    #[default]
    Auto,
    Px(f32),
    Percent(f32),
}

impl PageEdgeValue {
    pub fn resolve(self, reference_px: f32) -> Option<f32> {
        match self {
            Self::Auto => None,
            Self::Px(px) => Some(px),
            Self::Percent(pct) => Some(reference_px * (pct / 100.0)),
        }
    }
}

/// Crop / registration marks specified on `@page { marks: ... }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PageMarks {
    pub crop: bool,
    pub cross: bool,
}

impl PageMarks {
    pub fn any(self) -> bool {
        self.crop || self.cross
    }
}

/// The 16 CSS Paged Media Level 3 page-margin boxes plus `@footnote`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MarginBoxKind {
    TopLeftCorner,
    TopLeft,
    TopCenter,
    TopRight,
    TopRightCorner,
    RightTop,
    RightMiddle,
    RightBottom,
    BottomRightCorner,
    BottomRight,
    BottomCenter,
    BottomLeft,
    BottomLeftCorner,
    LeftBottom,
    LeftMiddle,
    LeftTop,
    Footnote,
}

impl MarginBoxKind {
    pub fn from_at_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "top-left-corner" => Some(Self::TopLeftCorner),
            "top-left" => Some(Self::TopLeft),
            "top-center" => Some(Self::TopCenter),
            "top-right" => Some(Self::TopRight),
            "top-right-corner" => Some(Self::TopRightCorner),
            "right-top" => Some(Self::RightTop),
            "right-middle" => Some(Self::RightMiddle),
            "right-bottom" => Some(Self::RightBottom),
            "bottom-right-corner" => Some(Self::BottomRightCorner),
            "bottom-right" => Some(Self::BottomRight),
            "bottom-center" => Some(Self::BottomCenter),
            "bottom-left" => Some(Self::BottomLeft),
            "bottom-left-corner" => Some(Self::BottomLeftCorner),
            "left-bottom" => Some(Self::LeftBottom),
            "left-middle" => Some(Self::LeftMiddle),
            "left-top" => Some(Self::LeftTop),
            "footnote" => Some(Self::Footnote),
            _ => None,
        }
    }
}

/// Dynamic content item inside a `@page` margin box `content: ...` declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MarginContentItem {
    Literal(String),
    CounterPage,
    CounterPages,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarginBoxAlign {
    #[default]
    Auto,
    Left,
    Center,
    Right,
}

/// Style properties extracted for a single `@page` margin box (`@top-center`, `@bottom-right`, etc.).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageMarginBoxStyle {
    pub content: Option<Vec<MarginContentItem>>,
    pub font_size_px: f32,
    pub color: RgbaColor,
    pub background_color: RgbaColor,
    pub text_align: MarginBoxAlign,
    pub padding: BoxEdges,
    pub margin: BoxEdges,
    pub width: Option<f32>,
    pub height: Option<f32>,
}

impl Default for PageMarginBoxStyle {
    fn default() -> Self {
        Self {
            content: None,
            font_size_px: 12.0,
            color: RgbaColor::BLACK,
            background_color: RgbaColor::TRANSPARENT,
            text_align: MarginBoxAlign::Auto,
            padding: BoxEdges::default(),
            margin: BoxEdges::default(),
            width: None,
            height: None,
        }
    }
}

/// Single selector item inside `@page <selector-list> { ... }`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PageSelector {
    pub named: Option<String>,
    pub first: bool,
    pub left: bool,
    pub right: bool,
    pub blank: bool,
}

impl PageSelector {
    pub fn matches(
        &self,
        page_index: usize,
        page_name: Option<&str>,
        is_blank: bool,
        is_left: bool,
    ) -> bool {
        if self.left && self.right {
            return false;
        }
        if let Some(req_name) = &self.named
            && page_name != Some(req_name.as_str())
        {
            return false;
        }
        if self.first && page_index != 0 {
            return false;
        }
        if self.blank && !is_blank {
            return false;
        }
        if self.left && !is_left {
            return false;
        }
        if self.right && is_left {
            return false;
        }
        true
    }

    /// CSS Paged Media 3 §4.2 specificity: `(named, :first, :left/:right/:blank)`.
    pub fn specificity(&self) -> (u8, u8, u8) {
        let a = u8::from(self.named.is_some());
        let b = u8::from(self.first);
        let c = u8::from(self.left) + u8::from(self.right) + u8::from(self.blank);
        (a, b, c)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct PageDecl {
    important: bool,
    kind: PageDeclKind,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum PageDeclKind {
    Size(PageSizeSpec),
    MarginTop(PageEdgeValue),
    MarginRight(PageEdgeValue),
    MarginBottom(PageEdgeValue),
    MarginLeft(PageEdgeValue),
    PaddingTop(f32),
    PaddingRight(f32),
    PaddingBottom(f32),
    PaddingLeft(f32),
    BorderTopWidth(f32),
    BorderRightWidth(f32),
    BorderBottomWidth(f32),
    BorderLeftWidth(f32),
    BorderColor(RgbaColor),
    BackgroundColor(RgbaColor),
    Color(RgbaColor),
    FontSize(f32),
    Bleed(Option<f32>),
    Marks(PageMarks),
}

/// Parsed `@page` rule with selectors, declarations, and margin box rules.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParsedPageRule {
    pub selectors: Vec<PageSelector>,
    pub source_order: usize,
    declarations: Vec<PageDecl>,
    pub margin_boxes: BTreeMap<MarginBoxKind, PageMarginBoxStyle>,
}

/// Resolved concrete geometry and visual styles for a single physical page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPageBox {
    /// Physical page box size (without bleed) in CSS pixels.
    pub page_size: LayoutSize,
    /// Total output surface size including bleed on all 4 sides.
    pub bleed_size: LayoutSize,
    /// Bleed width on each side in CSS pixels.
    pub bleed_px: f32,
    /// Crop/cross marks flags.
    pub marks: PageMarks,
    /// Page box outer margins (distance from page edge to page border box).
    pub margin: BoxEdges,
    /// Page box borders.
    pub border: BoxEdges,
    /// Page box padding.
    pub padding: BoxEdges,
    /// Page area rect inside `page_size` (where document content flows).
    pub content_rect: LayoutRect,
    /// Background color of the page box (`RgbaColor::TRANSPARENT` if unspecified).
    pub background_color: RgbaColor,
    /// Border color of the page box.
    pub border_color: RgbaColor,
    /// Base color / font size for margin boxes.
    pub color: RgbaColor,
    pub font_size_px: f32,
    /// Resolved margin-box styles keyed by position.
    pub margin_boxes: BTreeMap<MarginBoxKind, PageMarginBoxStyle>,
}

/// Collection of `@page` rules parsed from document stylesheets.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PageStyleSheet {
    pub rules: Vec<ParsedPageRule>,
}

impl PageStyleSheet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Extracts `@page` rules from `<style>` elements in `tree`.
    pub fn extract(tree: &DocumentTree) -> Self {
        let css_list = tree.collect_style_elements_css();
        let refs: Vec<&str> = css_list.iter().map(String::as_str).collect();
        Self::parse_from_strs(&refs)
    }

    /// Parses `@page` rules from one or more CSS stylesheet strings.
    pub fn parse_from_strs(css_slices: &[&str]) -> Self {
        let mut sheet = Self::new();
        let mut source_order = 0usize;
        for css in css_slices {
            let parsed = parse_stylesheet_from_str(css, None);
            collect_page_rules(&parsed.rules, &mut sheet.rules, &mut source_order);
        }
        sheet
    }

    /// Resolves the page box for `page_index` (0-based), optional named page, and blank flag.
    pub fn resolve_page(
        &self,
        page_index: usize,
        page_name: Option<&str>,
        is_blank: bool,
        default_page_size: LayoutSize,
        is_rtl: bool,
    ) -> ResolvedPageBox {
        // In LTR, page 1 (index 0) is :right; page 2 (index 1) is :left.
        // In RTL, page 1 (index 0) is :left; page 2 (index 1) is :right.
        let is_left = if is_rtl {
            page_index.is_multiple_of(2)
        } else {
            page_index % 2 == 1
        };

        let mut matched: Vec<((u8, u8, u8), usize, &ParsedPageRule)> = Vec::new();
        for rule in &self.rules {
            let mut best_spec: Option<(u8, u8, u8)> = None;
            for sel in &rule.selectors {
                if sel.matches(page_index, page_name, is_blank, is_left) {
                    let sp = sel.specificity();
                    best_spec = Some(match best_spec {
                        Some(prev) => prev.max(sp),
                        None => sp,
                    });
                }
            }
            if let Some(sp) = best_spec {
                matched.push((sp, rule.source_order, rule));
            }
        }
        matched.sort_by_key(|(sp, order, _)| (*sp, *order));

        let mut size_spec = PageSizeSpec::Auto;
        let mut margin_top = PageEdgeValue::Px(48.0);
        let mut margin_right = PageEdgeValue::Px(48.0);
        let mut margin_bottom = PageEdgeValue::Px(48.0);
        let mut margin_left = PageEdgeValue::Px(48.0);
        let mut padding = BoxEdges::default();
        let mut border = BoxEdges::default();
        let mut border_color = RgbaColor::BLACK;
        let mut background_color = RgbaColor::TRANSPARENT;
        let mut color = RgbaColor::BLACK;
        let mut font_size_px = 16.0_f32;
        let mut bleed_opt: Option<f32> = None;
        let mut marks = PageMarks::default();
        let mut margin_boxes: BTreeMap<MarginBoxKind, PageMarginBoxStyle> = BTreeMap::new();

        // First pass: non-important declarations, second pass: !important declarations
        for pass_important in [false, true] {
            for (_, _, rule) in &matched {
                for decl in &rule.declarations {
                    if decl.important != pass_important {
                        continue;
                    }
                    match &decl.kind {
                        PageDeclKind::Size(s) => size_spec = *s,
                        PageDeclKind::MarginTop(v) => margin_top = *v,
                        PageDeclKind::MarginRight(v) => margin_right = *v,
                        PageDeclKind::MarginBottom(v) => margin_bottom = *v,
                        PageDeclKind::MarginLeft(v) => margin_left = *v,
                        PageDeclKind::PaddingTop(v) => padding.top = *v,
                        PageDeclKind::PaddingRight(v) => padding.right = *v,
                        PageDeclKind::PaddingBottom(v) => padding.bottom = *v,
                        PageDeclKind::PaddingLeft(v) => padding.left = *v,
                        PageDeclKind::BorderTopWidth(v) => border.top = *v,
                        PageDeclKind::BorderRightWidth(v) => border.right = *v,
                        PageDeclKind::BorderBottomWidth(v) => border.bottom = *v,
                        PageDeclKind::BorderLeftWidth(v) => border.left = *v,
                        PageDeclKind::BorderColor(c) => border_color = *c,
                        PageDeclKind::BackgroundColor(c) => background_color = *c,
                        PageDeclKind::Color(c) => color = *c,
                        PageDeclKind::FontSize(fs) => font_size_px = *fs,
                        PageDeclKind::Bleed(b) => bleed_opt = *b,
                        PageDeclKind::Marks(m) => marks = *m,
                    }
                }
                if !pass_important {
                    for (kind, mstyle) in &rule.margin_boxes {
                        let entry = margin_boxes.entry(*kind).or_default();
                        if mstyle.content.is_some() {
                            entry.content = mstyle.content.clone();
                        }
                        if mstyle.font_size_px > 0.0 {
                            entry.font_size_px = mstyle.font_size_px;
                        }
                        entry.color = mstyle.color;
                        if mstyle.background_color.a > 0 {
                            entry.background_color = mstyle.background_color;
                        }
                        if mstyle.text_align != MarginBoxAlign::Auto {
                            entry.text_align = mstyle.text_align;
                        }
                        entry.padding = mstyle.padding;
                        entry.margin = mstyle.margin;
                        if mstyle.width.is_some() {
                            entry.width = mstyle.width;
                        }
                        if mstyle.height.is_some() {
                            entry.height = mstyle.height;
                        }
                    }
                }
            }
        }

        let page_size = resolve_page_size(size_spec, default_page_size);
        let mt = margin_top.resolve(page_size.height).unwrap_or(0.0).max(0.0);
        let mr = margin_right
            .resolve(page_size.width)
            .unwrap_or(0.0)
            .max(0.0);
        let mb = margin_bottom
            .resolve(page_size.height)
            .unwrap_or(0.0)
            .max(0.0);
        let ml = margin_left.resolve(page_size.width).unwrap_or(0.0).max(0.0);
        let margin = BoxEdges {
            top: mt,
            right: mr,
            bottom: mb,
            left: ml,
        };

        let bleed_px = match bleed_opt {
            Some(b) => b.max(0.0),
            None => {
                if marks.any() {
                    8.0 // 6pt auto bleed when marks != none
                } else {
                    0.0
                }
            }
        };
        let bleed_size = LayoutSize {
            width: page_size.width + 2.0 * bleed_px,
            height: page_size.height + 2.0 * bleed_px,
        };

        let inset_left = margin.left + border.left + padding.left;
        let inset_top = margin.top + border.top + padding.top;
        let inset_right = margin.right + border.right + padding.right;
        let inset_bottom = margin.bottom + border.bottom + padding.bottom;

        let content_w = (page_size.width - inset_left - inset_right).max(1.0);
        let content_h = (page_size.height - inset_top - inset_bottom).max(1.0);

        ResolvedPageBox {
            page_size,
            bleed_size,
            bleed_px,
            marks,
            margin,
            border,
            padding,
            content_rect: LayoutRect::new(
                bleed_px + inset_left,
                bleed_px + inset_top,
                content_w,
                content_h,
            ),
            background_color,
            border_color,
            color,
            font_size_px,
            margin_boxes,
        }
    }
}

fn resolve_page_size(spec: PageSizeSpec, default_size: LayoutSize) -> LayoutSize {
    match spec {
        PageSizeSpec::Auto => default_size,
        PageSizeSpec::OrientationOnly(orient) => apply_orientation(default_size, orient),
        PageSizeSpec::Preset(preset, orient) => apply_orientation(preset.portrait_px(), orient),
        PageSizeSpec::Explicit(w, h) => LayoutSize {
            width: w.max(1.0),
            height: h.max(1.0),
        },
    }
}

fn apply_orientation(sz: LayoutSize, orient: PageOrientation) -> LayoutSize {
    let min_side = sz.width.min(sz.height).max(1.0);
    let max_side = sz.width.max(sz.height).max(1.0);
    match orient {
        PageOrientation::Portrait => LayoutSize {
            width: min_side,
            height: max_side,
        },
        PageOrientation::Landscape => LayoutSize {
            width: max_side,
            height: min_side,
        },
    }
}

fn collect_page_rules(rules: &[Rule<'_>], out: &mut Vec<ParsedPageRule>, source_order: &mut usize) {
    for rule in rules {
        match rule {
            Rule::AtRule(at) => {
                let name = at.name.to_ascii_lowercase();
                if name == "page" {
                    if let Some(parsed) = parse_single_page_rule(at, source_order) {
                        out.push(parsed);
                    }
                } else if matches!(name.as_str(), "media" | "supports" | "layer") {
                    if name == "media" && !media_prelude_applies_to_print(&at.prelude) {
                        continue;
                    }
                    if let Some(block) = &at.block {
                        let nested: Vec<Rule<'_>> = block
                            .iter()
                            .filter_map(|item| match item {
                                BlockItem::Rule(r) => Some(r.clone()),
                                BlockItem::Declarations(_) => None,
                            })
                            .collect();
                        collect_page_rules(&nested, out, source_order);
                    }
                }
            }
            Rule::QualifiedRule(_) | Rule::NestedDeclarations(_) => {}
        }
    }
}

fn media_prelude_applies_to_print(prelude: &[ComponentValue<'_>]) -> bool {
    let idents: Vec<String> = prelude
        .iter()
        .filter_map(|cv| match cv {
            ComponentValue::PreservedToken(st) => match &st.kind {
                TokenKind::Ident(s) => Some(s.to_ascii_lowercase()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    if idents.is_empty() {
        return true;
    }
    if idents.iter().any(|i| i == "print" || i == "all") {
        return true;
    }
    !idents.iter().any(|i| i == "screen" || i == "speech")
}

fn parse_single_page_rule(at: &AtRule<'_>, source_order: &mut usize) -> Option<ParsedPageRule> {
    let selectors = parse_page_selector_list(&at.prelude)?;
    let block = at.block.as_ref()?;
    *source_order += 1;

    let mut declarations = Vec::new();
    let mut margin_boxes = BTreeMap::new();

    for item in block {
        match item {
            BlockItem::Declarations(decls) => {
                for d in decls {
                    parse_page_declaration(d, &mut declarations);
                }
            }
            BlockItem::Rule(Rule::AtRule(nested_at)) => {
                if let Some(kind) = MarginBoxKind::from_at_name(&nested_at.name) {
                    let style = parse_margin_box_rule(nested_at);
                    margin_boxes.insert(kind, style);
                }
            }
            BlockItem::Rule(_) => {}
        }
    }

    Some(ParsedPageRule {
        selectors,
        source_order: *source_order,
        declarations,
        margin_boxes,
    })
}

fn parse_page_selector_list(prelude: &[ComponentValue<'_>]) -> Option<Vec<PageSelector>> {
    // Split on commas; empty prelude means universal `@page`.
    let non_ws: Vec<&ComponentValue<'_>> = prelude
        .iter()
        .filter(|cv| {
            !matches!(
                cv,
                ComponentValue::PreservedToken(st) if matches!(st.kind, TokenKind::Whitespace)
            )
        })
        .collect();
    if non_ws.is_empty() {
        return Some(vec![PageSelector::default()]);
    }

    let mut selectors = Vec::new();
    let mut current: Vec<&ComponentValue<'_>> = Vec::new();
    for cv in prelude {
        if matches!(
            cv,
            ComponentValue::PreservedToken(st) if matches!(st.kind, TokenKind::Comma)
        ) {
            let sel = parse_single_page_selector(&current)?;
            selectors.push(sel);
            current.clear();
        } else {
            current.push(cv);
        }
    }
    let last = parse_single_page_selector(&current)?;
    selectors.push(last);
    Some(selectors)
}

fn parse_single_page_selector(tokens: &[&ComponentValue<'_>]) -> Option<PageSelector> {
    let mut sel = PageSelector::default();
    let mut i = 0usize;
    let mut saw_any = false;
    while i < tokens.len() {
        let cv = tokens[i];
        match cv {
            ComponentValue::PreservedToken(st) => match &st.kind {
                TokenKind::Whitespace => {
                    i += 1;
                }
                TokenKind::Ident(name) => {
                    if sel.named.is_some() || saw_any {
                        return None;
                    }
                    sel.named = Some(name.to_string());
                    saw_any = true;
                    i += 1;
                }
                TokenKind::Colon => {
                    i += 1;
                    let Some(ComponentValue::PreservedToken(next)) = tokens.get(i) else {
                        return None;
                    };
                    let TokenKind::Ident(pseudo) = &next.kind else {
                        return None;
                    };
                    match pseudo.to_ascii_lowercase().as_str() {
                        "first" => sel.first = true,
                        "left" => sel.left = true,
                        "right" => sel.right = true,
                        "blank" => sel.blank = true,
                        _ => return None,
                    }
                    saw_any = true;
                    i += 1;
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    if saw_any { Some(sel) } else { None }
}

fn parse_page_declaration(decl: &Declaration<'_>, out: &mut Vec<PageDecl>) {
    let name = decl.name.to_ascii_lowercase();
    let imp = decl.important;
    let cvs = &decl.value;

    match name.as_str() {
        "size" => {
            if let Some(sz) = parse_size_value(cvs) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::Size(sz),
                });
            }
        }
        "margin" => {
            let vals: Vec<PageEdgeValue> = cvs.iter().filter_map(cv_to_page_edge).collect();
            if let Some((t, r, b, l)) = expand_4_sides(&vals) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::MarginTop(t),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::MarginRight(r),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::MarginBottom(b),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::MarginLeft(l),
                });
            }
        }
        "margin-top" => {
            if let Some(v) = cvs.iter().find_map(cv_to_page_edge) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::MarginTop(v),
                });
            }
        }
        "margin-right" => {
            if let Some(v) = cvs.iter().find_map(cv_to_page_edge) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::MarginRight(v),
                });
            }
        }
        "margin-bottom" => {
            if let Some(v) = cvs.iter().find_map(cv_to_page_edge) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::MarginBottom(v),
                });
            }
        }
        "margin-left" => {
            if let Some(v) = cvs.iter().find_map(cv_to_page_edge) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::MarginLeft(v),
                });
            }
        }
        "padding" => {
            let vals: Vec<f32> = cvs.iter().filter_map(|cv| cv_to_px(cv, 16.0)).collect();
            if let Some((t, r, b, l)) = expand_4_sides(&vals) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::PaddingTop(t.max(0.0)),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::PaddingRight(r.max(0.0)),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::PaddingBottom(b.max(0.0)),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::PaddingLeft(l.max(0.0)),
                });
            }
        }
        "padding-top" => {
            if let Some(v) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0)) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::PaddingTop(v.max(0.0)),
                });
            }
        }
        "padding-right" => {
            if let Some(v) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0)) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::PaddingRight(v.max(0.0)),
                });
            }
        }
        "padding-bottom" => {
            if let Some(v) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0)) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::PaddingBottom(v.max(0.0)),
                });
            }
        }
        "padding-left" => {
            if let Some(v) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0)) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::PaddingLeft(v.max(0.0)),
                });
            }
        }
        "border-width" => {
            let vals: Vec<f32> = cvs
                .iter()
                .filter_map(|cv| cv_to_border_px(cv, 16.0))
                .collect();
            if let Some((t, r, b, l)) = expand_4_sides(&vals) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderTopWidth(t.max(0.0)),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderRightWidth(r.max(0.0)),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderBottomWidth(b.max(0.0)),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderLeftWidth(l.max(0.0)),
                });
            }
        }
        "border" => {
            let mut bw = None;
            let mut col = None;
            for cv in cvs {
                if bw.is_none()
                    && let Some(w) = cv_to_border_px(cv, 16.0)
                {
                    bw = Some(w.max(0.0));
                }
                if col.is_none()
                    && let Some(c) = parse_css_color_single(cv)
                {
                    col = Some(c);
                }
            }
            if let Some(w) = bw {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderTopWidth(w),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderRightWidth(w),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderBottomWidth(w),
                });
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderLeftWidth(w),
                });
            }
            if let Some(c) = col {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderColor(c),
                });
            }
        }
        "border-color" => {
            if let Some(c) = cvs.iter().find_map(parse_css_color_single) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BorderColor(c),
                });
            }
        }
        "background-color" | "background" => {
            if let Ok(cc) = parse_color(cvs) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BackgroundColor(css_color_to_rgba(cc)),
                });
            } else if let Some(c) = cvs.iter().find_map(parse_css_color_single) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::BackgroundColor(c),
                });
            }
        }
        "color" => {
            if let Ok(cc) = parse_color(cvs) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::Color(css_color_to_rgba(cc)),
                });
            }
        }
        "font-size" => {
            if let Some(fs) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0))
                && fs > 0.0
            {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::FontSize(fs),
                });
            }
        }
        "bleed" => {
            let ident = first_ident(cvs);
            if ident.as_deref() == Some("auto") {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::Bleed(None),
                });
            } else if let Some(len) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0)) {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::Bleed(Some(len.max(0.0))),
                });
            }
        }
        "marks" => {
            let mut m = PageMarks::default();
            let mut valid = false;
            for cv in cvs {
                if let ComponentValue::PreservedToken(st) = cv
                    && let TokenKind::Ident(id) = &st.kind
                {
                    match id.to_ascii_lowercase().as_str() {
                        "none" => {
                            m = PageMarks::default();
                            valid = true;
                        }
                        "crop" => {
                            m.crop = true;
                            valid = true;
                        }
                        "cross" => {
                            m.cross = true;
                            valid = true;
                        }
                        _ => {}
                    }
                }
            }
            if valid {
                out.push(PageDecl {
                    important: imp,
                    kind: PageDeclKind::Marks(m),
                });
            }
        }
        _ => {}
    }
}

fn parse_size_value(cvs: &[ComponentValue<'_>]) -> Option<PageSizeSpec> {
    let mut lengths: Vec<f32> = Vec::new();
    let mut preset: Option<PageSizePreset> = None;
    let mut orient: Option<PageOrientation> = None;
    let mut is_auto = false;

    for cv in cvs {
        match cv {
            ComponentValue::PreservedToken(st) => match &st.kind {
                TokenKind::Whitespace => {}
                TokenKind::Ident(id) => {
                    let lower = id.to_ascii_lowercase();
                    if lower == "auto" {
                        is_auto = true;
                    } else if lower == "portrait" {
                        orient = Some(PageOrientation::Portrait);
                    } else if lower == "landscape" {
                        orient = Some(PageOrientation::Landscape);
                    } else {
                        preset = Some(PageSizePreset::from_ident(&lower)?);
                    }
                }
                _ => {
                    let len = cv_to_px(cv, 16.0)?;
                    if len <= 0.0 {
                        return None;
                    }
                    lengths.push(len);
                }
            },
            _ => return None,
        }
    }

    if is_auto && lengths.is_empty() && preset.is_none() && orient.is_none() {
        return Some(PageSizeSpec::Auto);
    }
    if let Some(p) = preset {
        if !lengths.is_empty() {
            return None;
        }
        return Some(PageSizeSpec::Preset(
            p,
            orient.unwrap_or(PageOrientation::Portrait),
        ));
    }
    if let Some(o) = orient
        && lengths.is_empty()
    {
        return Some(PageSizeSpec::OrientationOnly(o));
    }
    if lengths.len() == 1 {
        return Some(PageSizeSpec::Explicit(lengths[0], lengths[0]));
    }
    if lengths.len() == 2 {
        return Some(PageSizeSpec::Explicit(lengths[0], lengths[1]));
    }
    None
}

fn parse_margin_box_rule(at: &AtRule<'_>) -> PageMarginBoxStyle {
    let mut style = PageMarginBoxStyle::default();
    let Some(block) = &at.block else {
        return style;
    };
    for item in block {
        if let BlockItem::Declarations(decls) = item {
            for d in decls {
                let name = d.name.to_ascii_lowercase();
                let cvs = &d.value;
                match name.as_str() {
                    "content" => {
                        style.content = parse_margin_content(cvs);
                    }
                    "font-size" => {
                        if let Some(fs) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0))
                            && fs > 0.0
                        {
                            style.font_size_px = fs;
                        }
                    }
                    "color" => {
                        if let Ok(cc) = parse_color(cvs) {
                            style.color = css_color_to_rgba(cc);
                        }
                    }
                    "background-color" | "background" => {
                        if let Ok(cc) = parse_color(cvs) {
                            style.background_color = css_color_to_rgba(cc);
                        }
                    }
                    "text-align" => {
                        if let Some(id) = first_ident(cvs) {
                            style.text_align = match id.as_str() {
                                "left" | "start" => MarginBoxAlign::Left,
                                "center" => MarginBoxAlign::Center,
                                "right" | "end" => MarginBoxAlign::Right,
                                _ => MarginBoxAlign::Auto,
                            };
                        }
                    }
                    "width" => {
                        if let Some(w) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0)) {
                            style.width = Some(w.max(0.0));
                        }
                    }
                    "height" => {
                        if let Some(h) = cvs.iter().find_map(|cv| cv_to_px(cv, 16.0)) {
                            style.height = Some(h.max(0.0));
                        }
                    }
                    "padding" => {
                        let vals: Vec<f32> =
                            cvs.iter().filter_map(|cv| cv_to_px(cv, 16.0)).collect();
                        if let Some((t, r, b, l)) = expand_4_sides(&vals) {
                            style.padding = BoxEdges {
                                top: t.max(0.0),
                                right: r.max(0.0),
                                bottom: b.max(0.0),
                                left: l.max(0.0),
                            };
                        }
                    }
                    "margin" => {
                        let vals: Vec<f32> =
                            cvs.iter().filter_map(|cv| cv_to_px(cv, 16.0)).collect();
                        if let Some((t, r, b, l)) = expand_4_sides(&vals) {
                            style.margin = BoxEdges {
                                top: t.max(0.0),
                                right: r.max(0.0),
                                bottom: b.max(0.0),
                                left: l.max(0.0),
                            };
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    style
}

fn parse_margin_content(cvs: &[ComponentValue<'_>]) -> Option<Vec<MarginContentItem>> {
    let mut items = Vec::new();
    for cv in cvs {
        match cv {
            ComponentValue::PreservedToken(st) => match &st.kind {
                TokenKind::Whitespace => {}
                TokenKind::Ident(id) => {
                    let lower = id.to_ascii_lowercase();
                    if lower == "none" || lower == "normal" {
                        return None;
                    }
                }
                TokenKind::String(s) => {
                    items.push(MarginContentItem::Literal(s.to_string()));
                }
                _ => {}
            },
            ComponentValue::Function(func) => {
                if func.name.eq_ignore_ascii_case("counter") {
                    let arg = first_ident(&func.value);
                    match arg.as_deref() {
                        Some("page") => items.push(MarginContentItem::CounterPage),
                        Some("pages") => items.push(MarginContentItem::CounterPages),
                        _ => {}
                    }
                }
            }
            ComponentValue::SimpleBlock(_) => {}
        }
    }
    if items.is_empty() { None } else { Some(items) }
}

fn cv_to_page_edge(cv: &ComponentValue<'_>) -> Option<PageEdgeValue> {
    match cv {
        ComponentValue::PreservedToken(st) => match &st.kind {
            TokenKind::Ident(id) if id.eq_ignore_ascii_case("auto") => Some(PageEdgeValue::Auto),
            TokenKind::Percentage(p) => Some(PageEdgeValue::Percent(p.value as f32)),
            _ => cv_to_px(cv, 16.0).map(PageEdgeValue::Px),
        },
        _ => None,
    }
}

fn cv_to_border_px(cv: &ComponentValue<'_>, font_size_px: f32) -> Option<f32> {
    if let ComponentValue::PreservedToken(st) = cv
        && let TokenKind::Ident(id) = &st.kind
    {
        return match id.to_ascii_lowercase().as_str() {
            "thin" => Some(1.0),
            "medium" => Some(3.0),
            "thick" => Some(5.0),
            _ => None,
        };
    }
    cv_to_px(cv, font_size_px)
}

pub(crate) fn cv_to_px(cv: &ComponentValue<'_>, font_size_px: f32) -> Option<f32> {
    let ComponentValue::PreservedToken(st) = cv else {
        return None;
    };
    match &st.kind {
        TokenKind::Number(n) if n.value == 0.0 => Some(0.0),
        TokenKind::Dimension { num, unit } => {
            let v = num.value as f32;
            match unit.to_ascii_lowercase().as_str() {
                "px" => Some(v),
                "pt" => Some(v * (96.0 / 72.0)),
                "pc" => Some(v * 16.0),
                "in" => Some(v * 96.0),
                "cm" => Some(v * (96.0 / 2.54)),
                "mm" => Some(v * (96.0 / 25.4)),
                "q" => Some(v * (96.0 / (25.4 * 4.0))),
                "em" | "rem" => Some(v * font_size_px),
                _ => None,
            }
        }
        _ => None,
    }
}

fn parse_css_color_single(cv: &ComponentValue<'_>) -> Option<RgbaColor> {
    parse_color(std::slice::from_ref(cv))
        .ok()
        .map(css_color_to_rgba)
}

fn css_color_to_rgba(c: CssColor) -> RgbaColor {
    let ctx = ValueEvalContext::default();
    resolve_color(&c, &ctx)
}

fn first_ident(cvs: &[ComponentValue<'_>]) -> Option<String> {
    cvs.iter().find_map(|cv| match cv {
        ComponentValue::PreservedToken(st) => match &st.kind {
            TokenKind::Ident(id) => Some(id.to_ascii_lowercase()),
            _ => None,
        },
        _ => None,
    })
}

fn expand_4_sides<T: Copy>(vals: &[T]) -> Option<(T, T, T, T)> {
    match vals.len() {
        1 => Some((vals[0], vals[0], vals[0], vals[0])),
        2 => Some((vals[0], vals[1], vals[0], vals[1])),
        3 => Some((vals[0], vals[1], vals[2], vals[1])),
        4 => Some((vals[0], vals[1], vals[2], vals[3])),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Node-level Fragmentation, Multi-Column, Named Page & Footnote Style Map
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColumnFillMode {
    #[default]
    Balance,
    Auto,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColumnSpanMode {
    #[default]
    None,
    All,
}

/// Per-node pagination, fragmentation, and multi-column properties.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeFragmentationProps {
    pub break_before: BreakHint,
    pub break_after: BreakHint,
    pub break_inside: BreakHint,
    pub widows: u16,
    pub orphans: u16,
    pub column_count: Option<u16>,
    pub column_width: Option<f32>,
    pub column_gap: Option<f32>,
    pub column_fill: ColumnFillMode,
    pub column_span: ColumnSpanMode,
    pub column_rule_width: f32,
    pub column_rule_color: RgbaColor,
    pub column_rule_visible: bool,
    pub page: Option<String>,
    pub is_footnote: bool,
}

impl Default for NodeFragmentationProps {
    fn default() -> Self {
        Self {
            break_before: BreakHint::Auto,
            break_after: BreakHint::Auto,
            break_inside: BreakHint::Auto,
            widows: 2,
            orphans: 2,
            column_count: None,
            column_width: None,
            column_gap: None,
            column_fill: ColumnFillMode::Balance,
            column_span: ColumnSpanMode::None,
            column_rule_width: 0.0,
            column_rule_color: RgbaColor::BLACK,
            column_rule_visible: false,
            page: None,
            is_footnote: false,
        }
    }
}

#[derive(Clone, Debug)]
struct FragAuthorRule {
    selectors: SelectorList,
    declarations: Vec<FragDecl>,
    source_order: usize,
}

#[derive(Clone, Debug)]
struct FragDecl {
    name: String,
    important: bool,
    raw: Vec<OwnedToken>,
}

#[derive(Clone, Debug)]
enum OwnedToken {
    Ident(String),
    Number(f32),
    Dimension(f32, String),
    Color(RgbaColor),
}

/// Extracted per-node pagination, fragmentation, and multi-column styles.
#[derive(Clone, Debug, Default)]
pub struct FragmentationStyleMap {
    nodes: BTreeMap<NodeId, NodeFragmentationProps>,
}

impl FragmentationStyleMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, node: NodeId, props: NodeFragmentationProps) {
        self.nodes.insert(node, props);
    }

    pub fn get(&self, node: NodeId) -> Option<&NodeFragmentationProps> {
        self.nodes.get(&node)
    }

    pub fn get_or_default(&self, node: NodeId) -> NodeFragmentationProps {
        self.nodes.get(&node).cloned().unwrap_or_default()
    }

    /// Extracts fragmentation, multi-column, `page`, and `float: footnote` properties
    /// from `<style>` elements, inline `style=`, and `ExtendedStyleMap`.
    pub fn extract(
        tree: &DocumentTree,
        styles: &DocumentStyleHost,
        ext: &ExtendedStyleMap,
    ) -> Self {
        let mut out = Self::new();
        let author_css = tree.collect_style_elements_css();
        let mut rules = Vec::new();
        let mut source_order = 0usize;
        for css in &author_css {
            let sheet = parse_stylesheet_from_str(css, None);
            collect_frag_rules(&sheet.rules, &mut rules, &mut source_order);
        }

        let Some(root_el) = tree.document_element() else {
            return out;
        };

        let mut stack: Vec<(NodeId, NodeFragmentationProps)> =
            vec![(root_el, NodeFragmentationProps::default())];
        let match_ctx = MatchContext::new();

        while let Some((nid, inherited)) = stack.pop() {
            let Some(dom_node) = tree.node(nid) else {
                continue;
            };
            let NodeKind::Element(el) = &dom_node.kind else {
                continue;
            };

            let ext_props = ext.props_ref(nid);
            let mut props = NodeFragmentationProps {
                widows: ext_props.widows,
                orphans: ext_props.orphans,
                break_before: ext_props.break_before,
                break_after: ext_props.break_after,
                break_inside: ext_props.break_inside,
                page: inherited.page.clone(),
                ..NodeFragmentationProps::default()
            };

            let mut matched: Vec<(bool, Specificity, usize, &FragDecl)> = Vec::new();
            for rule in &rules {
                let mut best_spec: Option<Specificity> = None;
                for complex in &rule.selectors.selectors {
                    if matches_complex(tree, nid, complex, &match_ctx) {
                        let sp = compute_complex_specificity(complex);
                        best_spec = Some(match best_spec {
                            Some(prev) => prev.max(sp),
                            None => sp,
                        });
                    }
                }
                if let Some(sp) = best_spec {
                    for d in &rule.declarations {
                        matched.push((d.important, sp, rule.source_order, d));
                    }
                }
            }
            matched.sort_by_key(|a| (a.0, a.1, a.2));

            let font_size_px = styles
                .resolved_style(nid)
                .map_or(16.0, |s| s.base.font_size_px);

            for &(imp, _, _, decl) in &matched {
                if !imp {
                    apply_frag_decl(&mut props, decl, font_size_px);
                }
            }

            let inline_decls = el
                .attr("style")
                .map(parse_inline_frag_decls)
                .unwrap_or_default();
            for decl in &inline_decls {
                if !decl.important {
                    apply_frag_decl(&mut props, decl, font_size_px);
                }
            }
            for &(imp, _, _, decl) in &matched {
                if imp {
                    apply_frag_decl(&mut props, decl, font_size_px);
                }
            }
            for decl in &inline_decls {
                if decl.important {
                    apply_frag_decl(&mut props, decl, font_size_px);
                }
            }

            for &cid in tree.children(nid).iter().rev() {
                stack.push((cid, props.clone()));
            }
            out.nodes.insert(nid, props);
        }

        out
    }
}

fn collect_frag_rules(rules: &[Rule<'_>], out: &mut Vec<FragAuthorRule>, source_order: &mut usize) {
    for rule in rules {
        match rule {
            Rule::QualifiedRule(qr) => {
                if let Ok(selectors) = parse_selector_from_component_values(&qr.prelude) {
                    let decls: Vec<FragDecl> = qr
                        .declarations
                        .iter()
                        .filter_map(convert_frag_decl)
                        .collect();
                    if !decls.is_empty() {
                        *source_order += 1;
                        out.push(FragAuthorRule {
                            selectors,
                            declarations: decls,
                            source_order: *source_order,
                        });
                    }
                }
                if !qr.child_rules.is_empty() {
                    collect_frag_rules(&qr.child_rules, out, source_order);
                }
            }
            Rule::AtRule(at) => {
                if matches!(
                    at.name.to_ascii_lowercase().as_str(),
                    "media" | "supports" | "layer"
                ) && let Some(block) = &at.block
                {
                    let nested: Vec<Rule<'_>> = block
                        .iter()
                        .filter_map(|item| match item {
                            BlockItem::Rule(r) => Some(r.clone()),
                            BlockItem::Declarations(_) => None,
                        })
                        .collect();
                    collect_frag_rules(&nested, out, source_order);
                }
            }
            Rule::NestedDeclarations(_) => {}
        }
    }
}

fn parse_inline_frag_decls(inline: &str) -> Vec<FragDecl> {
    parse_list_of_declarations(inline)
        .iter()
        .filter_map(convert_frag_decl)
        .collect()
}

fn is_frag_property(name: &str) -> bool {
    matches!(
        name,
        "break-before"
            | "break-after"
            | "break-inside"
            | "page-break-before"
            | "page-break-after"
            | "page-break-inside"
            | "widows"
            | "orphans"
            | "columns"
            | "column-count"
            | "column-width"
            | "column-gap"
            | "column-fill"
            | "column-span"
            | "column-rule"
            | "column-rule-width"
            | "column-rule-style"
            | "column-rule-color"
            | "page"
            | "float"
    )
}

fn convert_frag_decl(decl: &Declaration<'_>) -> Option<FragDecl> {
    let name = decl.name.to_ascii_lowercase();
    if !is_frag_property(&name) {
        return None;
    }
    let mut raw = Vec::new();
    for cv in &decl.value {
        if let Some(c) = parse_css_color_single(cv) {
            raw.push(OwnedToken::Color(c));
        }
        if let ComponentValue::PreservedToken(st) = cv {
            match &st.kind {
                TokenKind::Ident(s) => raw.push(OwnedToken::Ident(s.to_ascii_lowercase())),
                TokenKind::Number(n) => raw.push(OwnedToken::Number(n.value as f32)),
                TokenKind::Dimension { num, unit } => raw.push(OwnedToken::Dimension(
                    num.value as f32,
                    unit.to_ascii_lowercase(),
                )),
                _ => {}
            }
        }
    }
    Some(FragDecl {
        name,
        important: decl.important,
        raw,
    })
}

fn owned_token_to_px(tok: &OwnedToken, font_size_px: f32) -> Option<f32> {
    match tok {
        OwnedToken::Number(v) if *v == 0.0 => Some(0.0),
        OwnedToken::Dimension(v, unit) => match unit.as_str() {
            "px" => Some(*v),
            "pt" => Some(*v * (96.0 / 72.0)),
            "pc" => Some(*v * 16.0),
            "in" => Some(*v * 96.0),
            "cm" => Some(*v * (96.0 / 2.54)),
            "mm" => Some(*v * (96.0 / 25.4)),
            "em" | "rem" => Some(*v * font_size_px),
            _ => None,
        },
        _ => None,
    }
}

fn parse_break_kw(ident: &str) -> Option<BreakHint> {
    match ident {
        "auto" => Some(BreakHint::Auto),
        "avoid" | "avoid-page" | "avoid-column" => Some(BreakHint::Avoid),
        "always" => Some(BreakHint::Always),
        "page" => Some(BreakHint::Page),
        "left" => Some(BreakHint::Left),
        "right" => Some(BreakHint::Right),
        "column" => Some(BreakHint::Column),
        _ => None,
    }
}

fn apply_frag_decl(props: &mut NodeFragmentationProps, decl: &FragDecl, font_size_px: f32) {
    let first_id = decl.raw.iter().find_map(|t| match t {
        OwnedToken::Ident(s) => Some(s.as_str()),
        _ => None,
    });
    match decl.name.as_str() {
        "break-before" | "page-break-before" => {
            if let Some(id) = first_id
                && let Some(h) = parse_break_kw(id)
            {
                props.break_before = h;
            }
        }
        "break-after" | "page-break-after" => {
            if let Some(id) = first_id
                && let Some(h) = parse_break_kw(id)
            {
                props.break_after = h;
            }
        }
        "break-inside" | "page-break-inside" => {
            if let Some(id) = first_id
                && let Some(h) = parse_break_kw(id)
            {
                props.break_inside = h;
            }
        }
        "widows" => {
            if let Some(OwnedToken::Number(n)) = decl.raw.first()
                && *n >= 1.0
            {
                props.widows = n.round() as u16;
            }
        }
        "orphans" => {
            if let Some(OwnedToken::Number(n)) = decl.raw.first()
                && *n >= 1.0
            {
                props.orphans = n.round() as u16;
            }
        }
        "column-count" => {
            if first_id == Some("auto") {
                props.column_count = None;
            } else if let Some(OwnedToken::Number(n)) = decl.raw.first()
                && *n >= 1.0
            {
                props.column_count = Some(n.round() as u16);
            }
        }
        "column-width" => {
            if first_id == Some("auto") {
                props.column_width = None;
            } else if let Some(px) = decl
                .raw
                .iter()
                .find_map(|t| owned_token_to_px(t, font_size_px))
                && px > 0.0
            {
                props.column_width = Some(px);
            }
        }
        "columns" => {
            props.column_count = None;
            props.column_width = None;
            for tok in &decl.raw {
                match tok {
                    OwnedToken::Number(n) if *n >= 1.0 => {
                        props.column_count = Some(n.round() as u16);
                    }
                    _ => {
                        if let Some(px) = owned_token_to_px(tok, font_size_px)
                            && px > 0.0
                        {
                            props.column_width = Some(px);
                        }
                    }
                }
            }
        }
        "column-gap" => {
            if first_id == Some("normal") {
                props.column_gap = None;
            } else if let Some(px) = decl
                .raw
                .iter()
                .find_map(|t| owned_token_to_px(t, font_size_px))
                && px >= 0.0
            {
                props.column_gap = Some(px);
            }
        }
        "column-fill" => match first_id {
            Some("balance") | Some("balance-all") => props.column_fill = ColumnFillMode::Balance,
            Some("auto") => props.column_fill = ColumnFillMode::Auto,
            _ => {}
        },
        "column-span" => match first_id {
            Some("all") => props.column_span = ColumnSpanMode::All,
            Some("none") => props.column_span = ColumnSpanMode::None,
            _ => {}
        },
        "column-rule" => {
            for tok in &decl.raw {
                match tok {
                    OwnedToken::Color(c) => props.column_rule_color = *c,
                    OwnedToken::Ident(s) => {
                        if matches!(s.as_str(), "solid" | "dashed" | "dotted" | "double") {
                            props.column_rule_visible = true;
                            if props.column_rule_width == 0.0 {
                                props.column_rule_width = 1.0;
                            }
                        } else if matches!(s.as_str(), "none" | "hidden") {
                            props.column_rule_visible = false;
                        }
                    }
                    _ => {
                        if let Some(px) = owned_token_to_px(tok, font_size_px) {
                            props.column_rule_width = px.max(0.0);
                        }
                    }
                }
            }
        }
        "column-rule-width" => {
            if let Some(px) = decl
                .raw
                .iter()
                .find_map(|t| owned_token_to_px(t, font_size_px))
            {
                props.column_rule_width = px.max(0.0);
            }
        }
        "column-rule-style" => {
            if let Some(s) = first_id {
                props.column_rule_visible = !matches!(s, "none" | "hidden");
                if props.column_rule_visible && props.column_rule_width == 0.0 {
                    props.column_rule_width = 1.0;
                }
            }
        }
        "column-rule-color" => {
            if let Some(c) = decl.raw.iter().find_map(|t| match t {
                OwnedToken::Color(c) => Some(*c),
                _ => None,
            }) {
                props.column_rule_color = c;
            }
        }
        "page" => {
            if let Some(id) = first_id {
                if id == "auto" {
                    props.page = None;
                } else {
                    props.page = Some(id.to_string());
                }
            }
        }
        "float" => {
            props.is_footnote = first_id == Some("footnote");
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_selectors::{parse_selector_list, query_selector_all_document};
    use dom_core::parse_html_document;

    #[test]
    fn parses_at_page_first_a4_landscape_and_margins() {
        let css = r#"
            @page {
                size: Letter;
                margin: 1in;
            }
            @page :first {
                size: A4 landscape;
                margin: 20mm;
                bleed: 3mm;
                marks: crop cross;
                @top-center {
                    content: "Chapter " counter(page) " of " counter(pages);
                    font-size: 10pt;
                    color: #333333;
                }
                @bottom-right {
                    content: counter(page);
                }
            }
        "#;
        let sheet = PageStyleSheet::parse_from_strs(&[css]);
        assert_eq!(sheet.rules.len(), 2);

        let default_sz = LayoutSize {
            width: 800.0,
            height: 600.0,
        };
        let first = sheet.resolve_page(0, None, false, default_sz, false);
        let mm = 96.0 / 25.4;
        assert!((first.page_size.width - 297.0 * mm).abs() < 0.05);
        assert!((first.page_size.height - 210.0 * mm).abs() < 0.05);
        assert!((first.margin.top - 20.0 * mm).abs() < 0.05);
        assert!((first.bleed_px - 3.0 * mm).abs() < 0.05);
        assert!(first.marks.crop && first.marks.cross);
        let top_center = first.margin_boxes.get(&MarginBoxKind::TopCenter).unwrap();
        assert_eq!(
            top_center.content.as_deref(),
            Some(
                [
                    MarginContentItem::Literal("Chapter ".to_string()),
                    MarginContentItem::CounterPage,
                    MarginContentItem::Literal(" of ".to_string()),
                    MarginContentItem::CounterPages,
                ]
                .as_slice()
            )
        );

        let second = sheet.resolve_page(1, None, false, default_sz, false);
        assert!((second.page_size.width - 8.5 * 96.0).abs() < 0.05);
        assert!((second.page_size.height - 11.0 * 96.0).abs() < 0.05);
        assert!((second.margin.left - 96.0).abs() < 0.05);
    }

    #[test]
    fn parses_named_pages_left_right_and_invalid_nested_at_rules() {
        let css = r#"
            @page {
                @import "support/import-red";
                margin-left: 50%;
                @media print { }
                margin-top: 50%;
                size: 400px 200px;
            }
            @page chapter:left {
                margin-left: 40px;
            }
            @page chapter:right {
                margin-left: 20px;
            }
        "#;
        let sheet = PageStyleSheet::parse_from_strs(&[css]);
        let default_sz = LayoutSize {
            width: 800.0,
            height: 600.0,
        };
        let p1 = sheet.resolve_page(0, Some("chapter"), false, default_sz, false);
        assert!((p1.margin.top - 100.0).abs() < 0.01);
        assert!((p1.margin.left - 20.0).abs() < 0.01);

        let p2 = sheet.resolve_page(1, Some("chapter"), false, default_sz, false);
        assert!((p2.margin.left - 40.0).abs() < 0.01);
    }

    #[test]
    fn extracts_fragmentation_and_multicol_properties_per_node() {
        let html = r#"<!DOCTYPE html>
        <html>
        <head><style>
            .cols { column-count: 3; column-gap: 20px; column-fill: balance; page: landscape-sec; }
            .cols h2 { column-span: all; break-after: avoid; }
            p { widows: 3; orphans: 4; break-inside: avoid; }
            .fn { float: footnote; }
        </style></head>
        <body>
            <div class="cols">
                <h2>Title</h2>
                <p id="p1">Text</p>
                <span class="fn">Note 1</span>
            </div>
        </body>
        </html>"#;
        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::new();
        styles.resolve_styles(&mut tree, &[]);
        let ext = ExtendedStyleMap::extract(&tree, &styles);
        let frag = FragmentationStyleMap::extract(&tree, &styles, &ext);

        let cols = query_selector_all_document(
            &tree,
            &parse_selector_list(".cols").unwrap(),
            &MatchContext::new(),
        )[0];
        let h2 = query_selector_all_document(
            &tree,
            &parse_selector_list("h2").unwrap(),
            &MatchContext::new(),
        )[0];
        let p1 = query_selector_all_document(
            &tree,
            &parse_selector_list("#p1").unwrap(),
            &MatchContext::new(),
        )[0];
        let fn_el = query_selector_all_document(
            &tree,
            &parse_selector_list(".fn").unwrap(),
            &MatchContext::new(),
        )[0];

        let cols_p = frag.get_or_default(cols);
        assert_eq!(cols_p.column_count, Some(3));
        assert_eq!(cols_p.column_gap, Some(20.0));
        assert_eq!(cols_p.column_fill, ColumnFillMode::Balance);
        assert_eq!(cols_p.page.as_deref(), Some("landscape-sec"));

        let h2_p = frag.get_or_default(h2);
        assert_eq!(h2_p.column_span, ColumnSpanMode::All);
        assert_eq!(h2_p.break_after, BreakHint::Avoid);

        let p1_p = frag.get_or_default(p1);
        assert_eq!(p1_p.widows, 3);
        assert_eq!(p1_p.orphans, 4);
        assert_eq!(p1_p.break_inside, BreakHint::Avoid);
        // `page` inherits from `.cols`
        assert_eq!(p1_p.page.as_deref(), Some("landscape-sec"));

        assert!(frag.get_or_default(fn_el).is_footnote);
    }
}
