//! Extended style & HTML attribute extractor (`10A-1`).
//!
//! Extracts CSS properties and HTML attributes not represented in frozen `browser_abi::style::ComputedStyle`:
//! `table-layout`, `border-collapse`, `border-spacing`, `caption-side`, `vertical-align`,
//! `isolation`, `backdrop-filter`, `unicode-bidi`, `hyphens`, `word-break`, `line-break`,
//! `break-before`/`break-after`/`break-inside`, `widows`/`orphans`, `display: table-*`,
//! plus HTML `dir`, `colspan`, `rowspan`, `border`, `cellspacing`, `cellpadding`, and `<math>`.

use crate::math::{MathElement, extract_math_from_dom};
use crate::types::{
    BorderCollapseMode, BreakHint, CaptionSide, ExtendedNodeProps, LineBreakRule,
    StickyConstraints, TableLayoutMode, TableSpanMeta, UnicodeBidiMode, VerticalAlignMode,
    WordBreakMode,
};
use browser_abi::dom::NodeId;
use browser_abi::style::{EdgeSizes, LengthPercentageAuto, PositionMode, TextDirection};
use css_cascade::ValueEvalContext;
use css_cascade::computed::ResolvedStyle;
use css_cascade::values::{
    AlignContent as CAlignContent, AlignItems as CAlignItems, BorderStyle,
    FlexDirection as CFlexDirection, FlexWrap as CFlexWrap, FontStyleMode as CFontStyleMode,
    GridAutoFlow as CGridAutoFlow, GridLine as CGridLine, GridRepeatCount as CGridRepeatCount,
    GridTrackEntry as CGridTrackEntry, GridTrackList, GridTrackSize as CGridTrackSize,
    JustifyContent as CJustifyContent, SpecifiedLengthPercentage, TextAlignMode as CTextAlignMode,
    VisibilityMode, WhiteSpaceMode as CWhiteSpaceMode, resolve_length,
};
use css_selectors::{
    MatchContext, SelectorList, Specificity, compute_complex_specificity, matches_complex,
    parse_selector_from_component_values,
};
use css_syntax::{
    BlockItem, ComponentValue, Declaration, Rule, TokenKind, parse_list_of_declarations,
    parse_stylesheet_from_str,
};
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind};
use layout_fc::types::{
    AlignContent, AlignItems, CalcLinear, FlexDirection, FlexLayoutInput, FlexWrap, FontStyleMode,
    GridAutoFlow, GridLayoutInput, GridLine, GridRepeatCount, GridTrackEntry, GridTrackSize,
    JustifyContent, LayoutStyleInput, TextAlignMode, TextLayoutStyle, WhiteSpaceMode,
};
use std::collections::{BTreeMap, BTreeSet};

const DEFAULT_EXTENDED_PROPS: ExtendedNodeProps = ExtendedNodeProps {
    table_layout: TableLayoutMode::Auto,
    border_collapse: BorderCollapseMode::Separate,
    border_spacing: (0.0, 0.0),
    caption_side: CaptionSide::Top,
    vertical_align: VerticalAlignMode::Baseline,
    isolation_isolate: false,
    has_backdrop_filter: false,
    unicode_bidi: UnicodeBidiMode::Normal,
    hyphens: false,
    line_break: LineBreakRule::Auto,
    word_break: WordBreakMode::Normal,
    sticky: StickyConstraints {
        top: None,
        right: None,
        bottom: None,
        left: None,
    },
    table_span: TableSpanMeta {
        colspan: 1,
        rowspan: 1,
        is_header: false,
    },
    is_math_root: false,
    dir_attr: None,
    border_attr_px: None,
    cellspacing_attr_px: None,
    cellpadding_attr_px: None,
    break_before: BreakHint::Auto,
    break_after: BreakHint::Auto,
    break_inside: BreakHint::Auto,
    widows: 2,
    orphans: 2,
    is_table_caption: false,
    is_table_header_group: false,
    is_table_footer_group: false,
    is_table_row_group: false,
    is_table_column: false,
    is_table_column_group: false,
};

#[derive(Clone, Debug)]
struct AuthorExtRule {
    selectors: SelectorList,
    declarations: Vec<ExtDecl>,
    source_order: usize,
}

#[derive(Clone, Debug)]
struct ExtDecl {
    name: String,
    value_tokens: Vec<ExtToken>,
    important: bool,
}

#[derive(Clone, Debug)]
enum ExtToken {
    Ident(String),
    Number(f32),
    Dimension(f32, String),
    Percentage(f32),
    Function,
}

/// Per-node extended CSS & HTML attribute map extracted without modifying `css-cascade`.
#[derive(Clone, Debug, Default)]
pub struct ExtendedStyleMap {
    nodes: BTreeMap<NodeId, ExtendedNodeProps>,
    br_nodes: BTreeSet<NodeId>,
    flow_root_nodes: BTreeSet<NodeId>,
    inline_table_nodes: BTreeSet<NodeId>,
    border_styles: BTreeMap<NodeId, EdgeSizes<BorderStyle>>,
    math_asts: BTreeMap<NodeId, MathElement>,
}

impl ExtendedStyleMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_br(&self, node: NodeId) -> bool {
        self.br_nodes.contains(&node)
    }

    pub fn is_flow_root(&self, node: NodeId) -> bool {
        self.flow_root_nodes.contains(&node)
    }

    pub fn is_inline_table(&self, node: NodeId) -> bool {
        self.inline_table_nodes.contains(&node)
    }

    pub fn math_ast(&self, node: NodeId) -> Option<&MathElement> {
        self.math_asts.get(&node)
    }

    pub fn border_style(&self, node: NodeId) -> EdgeSizes<BorderStyle> {
        self.border_styles
            .get(&node)
            .copied()
            .unwrap_or(EdgeSizes::all(BorderStyle::None))
    }

    pub fn get(&self, node: NodeId) -> Option<&ExtendedNodeProps> {
        self.nodes.get(&node)
    }

    pub fn get_or_default(&self, node: NodeId) -> ExtendedNodeProps {
        self.nodes.get(&node).cloned().unwrap_or_default()
    }

    pub fn props_ref(&self, node: NodeId) -> &ExtendedNodeProps {
        self.nodes.get(&node).unwrap_or(&DEFAULT_EXTENDED_PROPS)
    }

    pub fn insert(&mut self, node: NodeId, props: ExtendedNodeProps) {
        self.nodes.insert(node, props);
    }

    pub fn iter(&self) -> impl Iterator<Item = (&NodeId, &ExtendedNodeProps)> {
        self.nodes.iter()
    }

    /// Extracts extended properties from `<style>` elements, inline `style=` attributes,
    /// HTML attributes (`dir`, `colspan`, `rowspan`, `border`, `cellspacing`, `cellpadding`),
    /// tag defaults (`caption`, `thead`, `tbody`, `tfoot`, `col`, `colgroup`, `th`, `math`),
    /// and `DocumentStyleHost` resolved styles (`position: sticky` insets).
    pub fn extract(tree: &DocumentTree, styles: &DocumentStyleHost) -> Self {
        let mut out = Self::new();
        let author_css = tree.collect_style_elements_css();
        let mut rules: Vec<AuthorExtRule> = Vec::new();
        let mut source_order = 0usize;

        for css in &author_css {
            let sheet = parse_stylesheet_from_str(css, None);
            collect_rules_from_slice(&sheet.rules, &mut rules, &mut source_order);
        }

        let Some(root_el) = tree.document_element() else {
            return out;
        };

        // Pre-order traversal for CSS inheritance of inherited extended properties
        // (`border-collapse`, `border-spacing`, `caption-side`, `hyphens`, `word-break`, `line-break`, `widows`, `orphans`).
        let mut stack: Vec<(NodeId, ExtendedNodeProps)> =
            vec![(root_el, ExtendedNodeProps::default())];
        let match_ctx = MatchContext::new();

        while let Some((nid, inherited_parent)) = stack.pop() {
            let Some(dom_node) = tree.node(nid) else {
                continue;
            };
            let NodeKind::Element(el) = &dom_node.kind else {
                continue;
            };

            let mut props = ExtendedNodeProps {
                border_collapse: inherited_parent.border_collapse,
                border_spacing: inherited_parent.border_spacing,
                caption_side: inherited_parent.caption_side,
                hyphens: inherited_parent.hyphens,
                word_break: inherited_parent.word_break,
                line_break: inherited_parent.line_break,
                widows: inherited_parent.widows,
                orphans: inherited_parent.orphans,
                ..ExtendedNodeProps::default()
            };

            let tag = el.tag_name.to_ascii_lowercase();
            match tag.as_str() {
                "br" => {
                    out.br_nodes.insert(nid);
                }
                "caption" => props.is_table_caption = true,
                "thead" => props.is_table_header_group = true,
                "tfoot" => props.is_table_footer_group = true,
                "tbody" => props.is_table_row_group = true,
                "col" => props.is_table_column = true,
                "colgroup" => props.is_table_column_group = true,
                "th" => {
                    props.table_span.is_header = true;
                    props.vertical_align = VerticalAlignMode::Middle;
                }
                "td" => {
                    props.vertical_align = VerticalAlignMode::Middle;
                }
                "math" => {
                    props.is_math_root = true;
                    out.math_asts.insert(nid, extract_math_from_dom(tree, nid));
                }
                _ => {}
            }

            if let Some(dir_val) = el.attr("dir") {
                if dir_val.eq_ignore_ascii_case("rtl") {
                    props.dir_attr = Some(TextDirection::Rtl);
                } else if dir_val.eq_ignore_ascii_case("ltr") {
                    props.dir_attr = Some(TextDirection::Ltr);
                }
            }
            if let Some(cs) = el
                .attr("colspan")
                .and_then(|v| v.trim().parse::<u16>().ok())
            {
                props.table_span.colspan = cs.max(1);
            }
            if let Some(rs) = el
                .attr("rowspan")
                .and_then(|v| v.trim().parse::<u16>().ok())
            {
                props.table_span.rowspan = rs.max(1);
            }
            if let Some(b) = el.attr("border").and_then(parse_html_number_attr) {
                props.border_attr_px = Some(b.max(0.0));
            }
            if let Some(sp) = el.attr("cellspacing").and_then(parse_html_number_attr) {
                let v = sp.max(0.0);
                props.cellspacing_attr_px = Some(v);
                props.border_spacing = (v, v);
            }
            if let Some(cp) = el.attr("cellpadding").and_then(parse_html_number_attr) {
                props.cellpadding_attr_px = Some(cp.max(0.0));
            }

            // Cascade matching author `<style>` declarations by `(important, specificity, source_order)`
            let mut matched_decls: Vec<(bool, Specificity, usize, &ExtDecl)> = Vec::new();
            for rule in &rules {
                let mut best_spec: Option<Specificity> = None;
                for complex in &rule.selectors.selectors {
                    if matches_complex(tree, nid, complex, &match_ctx) {
                        let spec = compute_complex_specificity(complex);
                        best_spec = Some(match best_spec {
                            Some(prev) => prev.max(spec),
                            None => spec,
                        });
                    }
                }
                if let Some(spec) = best_spec {
                    for decl in &rule.declarations {
                        matched_decls.push((decl.important, spec, rule.source_order, decl));
                    }
                }
            }
            matched_decls.sort_by_key(|a| (a.0, a.1, a.2));

            let (font_size_px, line_height_px) =
                styles.resolved_style(nid).map_or((16.0, 19.2), |s| {
                    (s.base.font_size_px, s.base.line_height_px)
                });

            let mut last_display_buf: Option<String> = None;
            let track_display = |decl: &ExtDecl, slot: &mut Option<String>| {
                if decl.name == "display"
                    && let Some(ExtToken::Ident(id)) = decl.value_tokens.first()
                {
                    *slot = Some(id.clone());
                }
            };

            // Apply non-important author rules, then inline non-important, then important rules, then inline important
            for &(important, _, _, decl) in &matched_decls {
                if !important {
                    apply_ext_decl(&mut props, decl, font_size_px, line_height_px);
                    track_display(decl, &mut last_display_buf);
                }
            }

            let inline_decls = el
                .attr("style")
                .map(parse_inline_ext_decls)
                .unwrap_or_default();
            for decl in &inline_decls {
                if !decl.important {
                    apply_ext_decl(&mut props, decl, font_size_px, line_height_px);
                    track_display(decl, &mut last_display_buf);
                }
            }
            for &(important, _, _, decl) in &matched_decls {
                if important {
                    apply_ext_decl(&mut props, decl, font_size_px, line_height_px);
                    track_display(decl, &mut last_display_buf);
                }
            }
            for decl in &inline_decls {
                if decl.important {
                    apply_ext_decl(&mut props, decl, font_size_px, line_height_px);
                    track_display(decl, &mut last_display_buf);
                }
            }
            if last_display_buf.as_deref() == Some("flow-root") {
                out.flow_root_nodes.insert(nid);
            } else if last_display_buf.as_deref() == Some("inline-table") {
                out.inline_table_nodes.insert(nid);
            }

            // Populate sticky inset constraints and border styles from `ResolvedStyle`
            if let Some(rs) = styles.resolved_style(nid) {
                out.border_styles.insert(nid, rs.border_style);
                if rs.base.position == PositionMode::Sticky {
                    let to_opt = |lpa: LengthPercentageAuto| match lpa {
                        LengthPercentageAuto::Px(px) => Some(px),
                        _ => None,
                    };
                    props.sticky = StickyConstraints {
                        top: to_opt(rs.base.inset.top),
                        right: to_opt(rs.base.inset.right),
                        bottom: to_opt(rs.base.inset.bottom),
                        left: to_opt(rs.base.inset.left),
                    };
                }
            }

            let children = tree.children(nid);
            for &cid in children.iter().rev() {
                stack.push((cid, props.clone()));
            }
            out.nodes.insert(nid, props);
        }

        out
    }
}

fn collect_rules_from_slice(
    rules: &[Rule<'_>],
    out: &mut Vec<AuthorExtRule>,
    source_order: &mut usize,
) {
    for rule in rules {
        match rule {
            Rule::QualifiedRule(qr) => {
                if let Ok(selectors) = parse_selector_from_component_values(&qr.prelude) {
                    let decls: Vec<ExtDecl> = qr
                        .declarations
                        .iter()
                        .filter_map(convert_declaration)
                        .collect();
                    if !decls.is_empty() {
                        *source_order += 1;
                        out.push(AuthorExtRule {
                            selectors,
                            declarations: decls,
                            source_order: *source_order,
                        });
                    }
                }
                if !qr.child_rules.is_empty() {
                    collect_rules_from_slice(&qr.child_rules, out, source_order);
                }
            }
            Rule::AtRule(at) => {
                // Skip @page / @keyframes; recurse into conditional @media/@supports/@layer blocks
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
                    collect_rules_from_slice(&nested, out, source_order);
                }
            }
            Rule::NestedDeclarations(_) => {}
        }
    }
}

fn parse_inline_ext_decls(inline_css: &str) -> Vec<ExtDecl> {
    parse_list_of_declarations(inline_css)
        .iter()
        .filter_map(convert_declaration)
        .collect()
}

fn convert_declaration(decl: &Declaration<'_>) -> Option<ExtDecl> {
    let name = decl.name.to_ascii_lowercase();
    if !is_relevant_ext_property(&name) {
        return None;
    }
    let mut tokens = Vec::new();
    for cv in &decl.value {
        match cv {
            ComponentValue::PreservedToken(st) => match &st.kind {
                TokenKind::Ident(s) => tokens.push(ExtToken::Ident(s.to_ascii_lowercase())),
                TokenKind::Number(n) => tokens.push(ExtToken::Number(n.value as f32)),
                TokenKind::Percentage(n) => tokens.push(ExtToken::Percentage(n.value as f32)),
                TokenKind::Dimension { num, unit } => {
                    tokens.push(ExtToken::Dimension(
                        num.value as f32,
                        unit.to_ascii_lowercase(),
                    ));
                }
                _ => {}
            },
            ComponentValue::Function(_) => {
                tokens.push(ExtToken::Function);
            }
            ComponentValue::SimpleBlock(_) => {}
        }
    }
    Some(ExtDecl {
        name,
        value_tokens: tokens,
        important: decl.important,
    })
}

fn is_relevant_ext_property(name: &str) -> bool {
    matches!(
        name,
        "table-layout"
            | "border-collapse"
            | "border-spacing"
            | "caption-side"
            | "vertical-align"
            | "isolation"
            | "backdrop-filter"
            | "-webkit-backdrop-filter"
            | "unicode-bidi"
            | "hyphens"
            | "word-break"
            | "line-break"
            | "break-before"
            | "break-after"
            | "break-inside"
            | "page-break-before"
            | "page-break-after"
            | "page-break-inside"
            | "widows"
            | "orphans"
            | "display"
    )
}

fn token_to_px(tok: &ExtToken, font_size_px: f32) -> Option<f32> {
    match tok {
        ExtToken::Number(v) if *v == 0.0 => Some(0.0),
        ExtToken::Dimension(v, unit) => match unit.as_str() {
            "px" => Some(*v),
            "pt" => Some(*v * (96.0 / 72.0)),
            "pc" => Some(*v * 16.0),
            "in" => Some(*v * 96.0),
            "cm" => Some(*v * (96.0 / 2.54)),
            "mm" => Some(*v * (96.0 / 25.4)),
            "em" | "rem" => Some(*v * font_size_px),
            _ => Some(*v),
        },
        _ => None,
    }
}

fn parse_break_hint(ident: &str) -> Option<BreakHint> {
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

fn apply_ext_decl(
    props: &mut ExtendedNodeProps,
    decl: &ExtDecl,
    font_size_px: f32,
    line_height_px: f32,
) {
    let first_ident = decl.value_tokens.iter().find_map(|t| match t {
        ExtToken::Ident(s) => Some(s.as_str()),
        _ => None,
    });

    match decl.name.as_str() {
        "table-layout" => match first_ident {
            Some("fixed") => props.table_layout = TableLayoutMode::Fixed,
            Some("auto") => props.table_layout = TableLayoutMode::Auto,
            _ => {}
        },
        "border-collapse" => match first_ident {
            Some("collapse") => props.border_collapse = BorderCollapseMode::Collapse,
            Some("separate") => props.border_collapse = BorderCollapseMode::Separate,
            _ => {}
        },
        "border-spacing" => {
            let lengths: Vec<f32> = decl
                .value_tokens
                .iter()
                .filter_map(|t| token_to_px(t, font_size_px))
                .collect();
            if lengths.len() == 1 {
                let v = lengths[0].max(0.0);
                props.border_spacing = (v, v);
            } else if lengths.len() >= 2 {
                props.border_spacing = (lengths[0].max(0.0), lengths[1].max(0.0));
            }
        }
        "caption-side" => match first_ident {
            Some("top") => props.caption_side = CaptionSide::Top,
            Some("bottom") => props.caption_side = CaptionSide::Bottom,
            _ => {}
        },
        "vertical-align" => {
            if let Some(id) = first_ident {
                props.vertical_align = match id {
                    "baseline" => VerticalAlignMode::Baseline,
                    "sub" => VerticalAlignMode::Sub,
                    "super" => VerticalAlignMode::Super,
                    "text-top" => VerticalAlignMode::TextTop,
                    "text-bottom" => VerticalAlignMode::TextBottom,
                    "middle" => VerticalAlignMode::Middle,
                    "top" => VerticalAlignMode::Top,
                    "bottom" => VerticalAlignMode::Bottom,
                    _ => props.vertical_align,
                };
            } else if let Some(px) = decl.value_tokens.iter().find_map(|t| match t {
                ExtToken::Percentage(pct) => Some((pct / 100.0) * line_height_px),
                other => token_to_px(other, font_size_px),
            }) {
                props.vertical_align = VerticalAlignMode::LengthPx(px);
            }
        }
        "isolation" => match first_ident {
            Some("isolate") => props.isolation_isolate = true,
            Some("auto") => props.isolation_isolate = false,
            _ => {}
        },
        "backdrop-filter" | "-webkit-backdrop-filter" => {
            let has_fn = decl
                .value_tokens
                .iter()
                .any(|t| matches!(t, ExtToken::Function));
            props.has_backdrop_filter =
                has_fn || (!matches!(first_ident, Some("none")) && !decl.value_tokens.is_empty());
        }
        "unicode-bidi" => match first_ident {
            Some("normal") => props.unicode_bidi = UnicodeBidiMode::Normal,
            Some("embed") => props.unicode_bidi = UnicodeBidiMode::Embed,
            Some("isolate") => props.unicode_bidi = UnicodeBidiMode::Isolate,
            Some("bidi-override") => props.unicode_bidi = UnicodeBidiMode::BidiOverride,
            Some("isolate-override") => props.unicode_bidi = UnicodeBidiMode::IsolateOverride,
            Some("plaintext") => props.unicode_bidi = UnicodeBidiMode::Plaintext,
            _ => {}
        },
        "hyphens" => match first_ident {
            Some("auto") | Some("manual") => props.hyphens = first_ident == Some("auto"),
            Some("none") => props.hyphens = false,
            _ => {}
        },
        "word-break" => match first_ident {
            Some("normal") => props.word_break = WordBreakMode::Normal,
            Some("break-all") => props.word_break = WordBreakMode::BreakAll,
            Some("keep-all") => props.word_break = WordBreakMode::KeepAll,
            Some("break-word") => props.word_break = WordBreakMode::BreakWord,
            _ => {}
        },
        "line-break" => match first_ident {
            Some("auto") => props.line_break = LineBreakRule::Auto,
            Some("loose") => props.line_break = LineBreakRule::Loose,
            Some("normal") => props.line_break = LineBreakRule::Normal,
            Some("strict") => props.line_break = LineBreakRule::Strict,
            Some("anywhere") => props.line_break = LineBreakRule::Anywhere,
            _ => {}
        },
        "break-before" | "page-break-before" => {
            if let Some(id) = first_ident
                && let Some(h) = parse_break_hint(id)
            {
                props.break_before = h;
            }
        }
        "break-after" | "page-break-after" => {
            if let Some(id) = first_ident
                && let Some(h) = parse_break_hint(id)
            {
                props.break_after = h;
            }
        }
        "break-inside" | "page-break-inside" => {
            if let Some(id) = first_ident
                && let Some(h) = parse_break_hint(id)
            {
                props.break_inside = h;
            }
        }
        "widows" => {
            if let Some(ExtToken::Number(v)) = decl.value_tokens.first()
                && *v >= 1.0
            {
                props.widows = v.round() as u16;
            }
        }
        "orphans" => {
            if let Some(ExtToken::Number(v)) = decl.value_tokens.first()
                && *v >= 1.0
            {
                props.orphans = v.round() as u16;
            }
        }
        "display" => match first_ident {
            Some("table-caption") => props.is_table_caption = true,
            Some("table-header-group") => props.is_table_header_group = true,
            Some("table-footer-group") => props.is_table_footer_group = true,
            Some("table-row-group") => props.is_table_row_group = true,
            Some("table-column") => props.is_table_column = true,
            Some("table-column-group") => props.is_table_column_group = true,
            _ => {}
        },
        _ => {}
    }
}

fn parse_html_number_attr(raw: &str) -> Option<f32> {
    let trimmed = raw.trim().trim_end_matches("px");
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<f32>().ok()
}

/// Converts a `css-cascade` [`ResolvedStyle`] into a `layout_fc::types::LayoutStyleInput`
/// without depending on `css-layout-bridge`.
pub fn resolved_style_to_layout(style: &ResolvedStyle) -> LayoutStyleInput {
    let base = &style.base;
    let eval_ctx = ValueEvalContext {
        element_font_size_px: base.font_size_px,
        element_line_height_px: base.line_height_px,
        writing_mode: base.writing_mode,
        direction: base.direction,
        current_color: base.color,
        ..ValueEvalContext::default()
    };

    let deferred = |pid| {
        style
            .deferred_calc_lengths
            .get(&pid)
            .map(|&(px, percent)| CalcLinear::new(px, percent))
    };

    let flex = FlexLayoutInput {
        direction: match style.flex.direction {
            CFlexDirection::Row => FlexDirection::Row,
            CFlexDirection::RowReverse => FlexDirection::RowReverse,
            CFlexDirection::Column => FlexDirection::Column,
            CFlexDirection::ColumnReverse => FlexDirection::ColumnReverse,
        },
        wrap: match style.flex.wrap {
            CFlexWrap::Nowrap => FlexWrap::Nowrap,
            CFlexWrap::Wrap => FlexWrap::Wrap,
            CFlexWrap::WrapReverse => FlexWrap::WrapReverse,
        },
        grow: style.flex.grow,
        shrink: style.flex.shrink,
        basis: style.flex.basis,
        basis_is_content: style.flex.basis_is_content,
        justify_content: match style.flex.justify_content {
            CJustifyContent::Normal => JustifyContent::Normal,
            CJustifyContent::FlexStart => JustifyContent::FlexStart,
            CJustifyContent::FlexEnd => JustifyContent::FlexEnd,
            CJustifyContent::Center => JustifyContent::Center,
            CJustifyContent::SpaceBetween => JustifyContent::SpaceBetween,
            CJustifyContent::SpaceAround => JustifyContent::SpaceAround,
            CJustifyContent::SpaceEvenly => JustifyContent::SpaceEvenly,
            CJustifyContent::Start => JustifyContent::Start,
            CJustifyContent::End => JustifyContent::End,
            CJustifyContent::Left => JustifyContent::Left,
            CJustifyContent::Right => JustifyContent::Right,
            CJustifyContent::Stretch => JustifyContent::Stretch,
        },
        align_items: map_align_items(style.flex.align_items),
        align_self: style.flex.align_self.map(map_align_items),
        align_content: match style.flex.align_content {
            CAlignContent::Normal => AlignContent::Normal,
            CAlignContent::Stretch => AlignContent::Stretch,
            CAlignContent::Center => AlignContent::Center,
            CAlignContent::Start => AlignContent::Start,
            CAlignContent::End => AlignContent::End,
            CAlignContent::FlexStart => AlignContent::FlexStart,
            CAlignContent::FlexEnd => AlignContent::FlexEnd,
            CAlignContent::SpaceBetween => AlignContent::SpaceBetween,
            CAlignContent::SpaceAround => AlignContent::SpaceAround,
            CAlignContent::SpaceEvenly => AlignContent::SpaceEvenly,
            CAlignContent::Baseline => AlignContent::Baseline,
        },
        row_gap: style.flex.row_gap,
        column_gap: style.flex.column_gap,
        order: style.flex.order,
    };

    let grid = GridLayoutInput {
        template_columns: map_track_list(&style.grid.template_columns, &eval_ctx),
        template_rows: map_track_list(&style.grid.template_rows, &eval_ctx),
        auto_flow: match style.grid.auto_flow {
            CGridAutoFlow::Row => GridAutoFlow::Row,
            CGridAutoFlow::Column => GridAutoFlow::Column,
            CGridAutoFlow::RowDense => GridAutoFlow::RowDense,
            CGridAutoFlow::ColumnDense => GridAutoFlow::ColumnDense,
        },
        auto_columns: map_auto_tracks(&style.grid.auto_columns, &eval_ctx),
        auto_rows: map_auto_tracks(&style.grid.auto_rows, &eval_ctx),
        column_start: map_grid_line(&style.grid.column_start),
        column_end: map_grid_line(&style.grid.column_end),
        row_start: map_grid_line(&style.grid.row_start),
        row_end: map_grid_line(&style.grid.row_end),
    };

    let text = TextLayoutStyle {
        font_family: style.typography.font_family.clone(),
        font_size_px: base.font_size_px,
        line_height_px: base.line_height_px,
        font_weight: style.typography.font_weight,
        font_style: match style.typography.font_style {
            CFontStyleMode::Normal => FontStyleMode::Normal,
            CFontStyleMode::Italic => FontStyleMode::Italic,
            CFontStyleMode::Oblique(deg) => FontStyleMode::Oblique(deg),
        },
        text_align: match style.typography.text_align {
            CTextAlignMode::Start => TextAlignMode::Start,
            CTextAlignMode::End => TextAlignMode::End,
            CTextAlignMode::Left => TextAlignMode::Left,
            CTextAlignMode::Right => TextAlignMode::Right,
            CTextAlignMode::Center => TextAlignMode::Center,
            CTextAlignMode::Justify => TextAlignMode::Justify,
            CTextAlignMode::MatchParent => TextAlignMode::MatchParent,
        },
        white_space: match style.typography.white_space {
            CWhiteSpaceMode::Normal => WhiteSpaceMode::Normal,
            CWhiteSpaceMode::Nowrap => WhiteSpaceMode::Nowrap,
            CWhiteSpaceMode::Pre => WhiteSpaceMode::Pre,
            CWhiteSpaceMode::PreWrap => WhiteSpaceMode::PreWrap,
            CWhiteSpaceMode::PreLine => WhiteSpaceMode::PreLine,
            CWhiteSpaceMode::BreakSpaces => WhiteSpaceMode::BreakSpaces,
        },
        direction: base.direction,
    };

    use browser_abi::style::PropertyId;
    LayoutStyleInput {
        display: base.display,
        position: base.position,
        float: base.float,
        clear: base.clear,
        box_sizing: base.box_sizing,
        overflow_x: base.overflow_x,
        overflow_y: base.overflow_y,
        writing_mode: base.writing_mode,
        direction: base.direction,
        width: base.width,
        height: base.height,
        min_width: base.min_width,
        min_height: base.min_height,
        max_width: base.max_width,
        max_height: base.max_height,
        inset: base.inset,
        margin: base.margin,
        padding: base.padding,
        border_width: base.border_width,
        deferred_width: deferred(PropertyId::Width),
        deferred_height: deferred(PropertyId::Height),
        deferred_min_width: deferred(PropertyId::MinWidth),
        deferred_max_width: deferred(PropertyId::MaxWidth),
        deferred_min_height: deferred(PropertyId::MinHeight),
        deferred_max_height: deferred(PropertyId::MaxHeight),
        z_index: base.z_index,
        opacity: base.opacity,
        visible: style.visibility == VisibilityMode::Visible,
        flex,
        grid,
        text,
    }
}

fn map_align_items(a: CAlignItems) -> AlignItems {
    match a {
        CAlignItems::Normal => AlignItems::Normal,
        CAlignItems::Stretch => AlignItems::Stretch,
        CAlignItems::Center => AlignItems::Center,
        CAlignItems::Start => AlignItems::Start,
        CAlignItems::End => AlignItems::End,
        CAlignItems::FlexStart => AlignItems::FlexStart,
        CAlignItems::FlexEnd => AlignItems::FlexEnd,
        CAlignItems::SelfStart => AlignItems::SelfStart,
        CAlignItems::SelfEnd => AlignItems::SelfEnd,
        CAlignItems::Baseline => AlignItems::Baseline,
    }
}

fn map_track_list(list: &GridTrackList, ctx: &ValueEvalContext) -> Vec<GridTrackEntry> {
    match list {
        GridTrackList::None => Vec::new(),
        GridTrackList::Tracks(entries) => entries
            .iter()
            .map(|e| match e {
                CGridTrackEntry::Single(ts) => GridTrackEntry::Single(map_track_size(ts, ctx)),
                CGridTrackEntry::Repeat(cnt, tracks) => {
                    let count = match cnt {
                        CGridRepeatCount::Count(n) => GridRepeatCount::Count(*n),
                        CGridRepeatCount::AutoFill => GridRepeatCount::AutoFill,
                        CGridRepeatCount::AutoFit => GridRepeatCount::AutoFit,
                    };
                    GridTrackEntry::Repeat(
                        count,
                        tracks.iter().map(|t| map_track_size(t, ctx)).collect(),
                    )
                }
            })
            .collect(),
    }
}

fn map_auto_tracks(list: &GridTrackList, ctx: &ValueEvalContext) -> Vec<GridTrackSize> {
    match list {
        GridTrackList::None => Vec::new(),
        GridTrackList::Tracks(entries) => entries
            .iter()
            .filter_map(|e| match e {
                CGridTrackEntry::Single(ts) => Some(map_track_size(ts, ctx)),
                CGridTrackEntry::Repeat(_, tracks) => {
                    tracks.first().map(|t| map_track_size(t, ctx))
                }
            })
            .collect(),
    }
}

fn map_track_size(ts: &CGridTrackSize, ctx: &ValueEvalContext) -> GridTrackSize {
    match ts {
        CGridTrackSize::LengthPercentage(lp) => match lp {
            SpecifiedLengthPercentage::Length(len) => GridTrackSize::Px(resolve_length(len, ctx)),
            SpecifiedLengthPercentage::Percentage(p) => GridTrackSize::Percent(*p),
            SpecifiedLengthPercentage::Calc(_) => GridTrackSize::Auto,
        },
        CGridTrackSize::Fr(fr) => GridTrackSize::Fr(*fr),
        CGridTrackSize::MinContent => GridTrackSize::MinContent,
        CGridTrackSize::MaxContent => GridTrackSize::MaxContent,
        CGridTrackSize::Auto => GridTrackSize::Auto,
        CGridTrackSize::MinMax(a, b) => GridTrackSize::MinMax(
            Box::new(map_track_size(a, ctx)),
            Box::new(map_track_size(b, ctx)),
        ),
        CGridTrackSize::FitContent(lp) => match lp {
            SpecifiedLengthPercentage::Length(len) => {
                GridTrackSize::FitContentPx(resolve_length(len, ctx))
            }
            SpecifiedLengthPercentage::Percentage(p) => GridTrackSize::FitContentPercent(*p),
            SpecifiedLengthPercentage::Calc(_) => GridTrackSize::Auto,
        },
    }
}

fn map_grid_line(line: &CGridLine) -> GridLine {
    match line {
        CGridLine::Auto => GridLine::Auto,
        CGridLine::Span(n, name) => GridLine::Span(*n, name.clone()),
        CGridLine::Line(n, name) => GridLine::Line(*n, name.clone()),
        CGridLine::Ident(name) => GridLine::Ident(name.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_selectors::{MatchContext, parse_selector_list, query_selector_all_document};
    use dom_core::parse_html_document;

    #[test]
    fn extracts_author_rules_inline_styles_and_html_attributes() {
        let html = r#"<!DOCTYPE html>
<html>
<head>
<style>
  table.grid { table-layout: fixed; border-collapse: collapse; border-spacing: 6px 10px; caption-side: bottom; }
  td.top { vertical-align: top; }
  .iso { isolation: isolate; backdrop-filter: blur(8px); }
  .rtl { unicode-bidi: isolate-override; hyphens: auto; word-break: break-all; line-break: strict; }
  .sticky { position: sticky; top: 12px; left: 4px; }
  .paged { break-before: page; break-inside: avoid; widows: 3; orphans: 4; }
</style>
</head>
<body>
  <table id="tbl" class="grid" border="1" cellspacing="4" cellpadding="5">
    <caption>Title</caption>
    <thead><tr><th colspan="2" rowspan="3">Header</th></tr></thead>
    <tbody><tr><td id="c1" class="top" style="vertical-align: 8px;">A</td></tr></tbody>
  </table>
  <div id="iso" class="iso"></div>
  <p id="rtl" class="rtl" dir="rtl">שלום<br/>world</p>
  <div id="st" class="sticky"></div>
  <div id="pg" class="paged"></div>
  <math id="m"><mfrac><mi>a</mi><mi>b</mi></mfrac></math>
</body>
</html>"#;

        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::new();
        styles.resolve_styles(&mut tree, &[]);
        let ext = ExtendedStyleMap::extract(&tree, &styles);

        let q = |sel: &str| {
            query_selector_all_document(
                &tree,
                &parse_selector_list(sel).unwrap(),
                &MatchContext::new(),
            )[0]
        };

        let tbl = ext.get(q("#tbl")).unwrap();
        assert_eq!(tbl.table_layout, TableLayoutMode::Fixed);
        assert_eq!(tbl.border_collapse, BorderCollapseMode::Collapse);
        assert_eq!(tbl.border_spacing, (6.0, 10.0));
        assert_eq!(tbl.caption_side, CaptionSide::Bottom);
        assert_eq!(tbl.border_attr_px, Some(1.0));
        assert_eq!(tbl.cellspacing_attr_px, Some(4.0));
        assert_eq!(tbl.cellpadding_attr_px, Some(5.0));

        let cap = ext.get(q("caption")).unwrap();
        assert!(cap.is_table_caption);
        assert_eq!(cap.caption_side, CaptionSide::Bottom); // inherited

        let thead = ext.get(q("thead")).unwrap();
        assert!(thead.is_table_header_group);

        let th = ext.get(q("th")).unwrap();
        assert!(th.table_span.is_header);
        assert_eq!(th.table_span.colspan, 2);
        assert_eq!(th.table_span.rowspan, 3);
        assert_eq!(th.vertical_align, VerticalAlignMode::Middle);

        // Inline style overrides class rule `vertical-align: top`
        let c1 = ext.get(q("#c1")).unwrap();
        assert_eq!(c1.vertical_align, VerticalAlignMode::LengthPx(8.0));

        let iso = ext.get(q("#iso")).unwrap();
        assert!(iso.isolation_isolate);
        assert!(iso.has_backdrop_filter);

        let rtl = ext.get(q("#rtl")).unwrap();
        assert_eq!(rtl.dir_attr, Some(TextDirection::Rtl));
        assert_eq!(rtl.unicode_bidi, UnicodeBidiMode::IsolateOverride);
        assert!(rtl.hyphens);
        assert_eq!(rtl.word_break, WordBreakMode::BreakAll);
        assert_eq!(rtl.line_break, LineBreakRule::Strict);

        let br = q("br");
        assert!(ext.is_br(br));

        let st = ext.get(q("#st")).unwrap();
        assert_eq!(st.sticky.top, Some(12.0));
        assert_eq!(st.sticky.left, Some(4.0));

        let pg = ext.get(q("#pg")).unwrap();
        assert_eq!(pg.break_before, BreakHint::Page);
        assert_eq!(pg.break_inside, BreakHint::Avoid);
        assert_eq!(pg.widows, 3);
        assert_eq!(pg.orphans, 4);

        let m = ext.get(q("#m")).unwrap();
        assert!(m.is_math_root);
    }
}
