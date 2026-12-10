//! CSS Fragmentation Level 3 layout tree splitter, multi-column balancer,
//! vertical float slicer, repeating `<thead>`/`<tfoot>` table splitter, and
//! footnote area reserver (`10B-2` & `10B-3`).

use crate::page_style::{
    ColumnFillMode, ColumnSpanMode, FragmentationStyleMap, NodeFragmentationProps, PageStyleSheet,
    ResolvedPageBox,
};
use browser_abi::dom::NodeId;
use browser_abi::layout::{
    BoxEdges, FormattingContextKind, LayoutBox, LayoutPoint, LayoutRect, LayoutSize,
};
use browser_abi::style::{FloatMode, RgbaColor};
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind};
use layout_floats_tables::{
    BreakHint, ExtendedLayoutOutput, ExtendedRunPlacement, ExtendedStyleMap, MathDrawPrimitive,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Options controlling document pagination.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PaginateOptions {
    /// Fallback page box size when `@page` does not specify `size` (defaults to A4 portrait at 96 dpi).
    pub default_page_size: LayoutSize,
    /// Document root writing direction for `:left` / `:right` page parity.
    pub is_rtl: bool,
    /// Height reserved above page-bottom footnotes (separator + gap).
    pub footnote_separator_gap: f32,
}

impl Default for PaginateOptions {
    fn default() -> Self {
        const MM: f32 = 96.0 / 25.4;
        Self {
            default_page_size: LayoutSize {
                width: 210.0 * MM,
                height: 297.0 * MM,
            },
            is_rtl: false,
            footnote_separator_gap: 10.0,
        }
    }
}

/// One paginated physical page containing its resolved `@page` box, fragmented `LayoutBox` tree,
/// page-local inline runs, math items, column rules, and bottom-reserved footnotes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageLayout {
    pub page_index: usize,
    pub total_pages: usize,
    pub page_name: Option<String>,
    pub is_blank: bool,
    pub page_box: ResolvedPageBox,
    pub root_fragment: LayoutBox,
    pub runs_by_container: BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    pub math_items: Vec<(NodeId, LayoutRect, Vec<MathDrawPrimitive>)>,
    pub column_rules: Vec<(LayoutRect, RgbaColor)>,
    pub footnote_boxes: Vec<LayoutBox>,
    pub footnote_runs: BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    pub footnote_separator_y: Option<f32>,
}

/// Complete paginated document output ready for `page_display` and `pdf_export`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PaginatedDocument {
    pub pages: Vec<PageLayout>,
}

/// A horizontal visual line grouping one or more inline runs sharing a vertical band.
#[derive(Clone, Debug, PartialEq)]
struct LineGroup {
    y_rel: f32,
    height: f32,
    runs: Vec<ExtendedRunPlacement>,
}

/// Internal fragmentable box representation built from `ExtendedLayoutOutput` + styles.
#[derive(Clone, Debug)]
struct FragNode {
    node: NodeId,
    fc_kind: FormattingContextKind,
    origin: LayoutPoint,
    size: LayoutSize,
    padding: BoxEdges,
    border: BoxEdges,
    margin: BoxEdges,
    content_size: LayoutSize,
    baseline: Option<f32>,
    lines: Vec<LineGroup>,
    math: Vec<(LayoutRect, Vec<MathDrawPrimitive>)>,
    children: Vec<FragNode>,
    is_float: bool,
    is_table_caption: bool,
    is_table_header_group: bool,
    is_table_footer_group: bool,
    is_table_row_group: bool,
    is_table_row: bool,
    props: NodeFragmentationProps,
}

impl FragNode {
    fn from_layout_output(
        lbox: &LayoutBox,
        output: &ExtendedLayoutOutput,
        tree: Option<&DocumentTree>,
        styles: Option<&DocumentStyleHost>,
        ext: &ExtendedStyleMap,
        frag_map: &FragmentationStyleMap,
    ) -> Self {
        let ext_props = ext.props_ref(lbox.node);
        let mut props = frag_map.get_or_default(lbox.node);
        // Merge `ExtendedNodeProps` break/widow/orphan values if `frag_map` was left default.
        if frag_map.get(lbox.node).is_none() {
            props.break_before = ext_props.break_before;
            props.break_after = ext_props.break_after;
            props.break_inside = ext_props.break_inside;
            props.widows = ext_props.widows;
            props.orphans = ext_props.orphans;
        }

        let resolved_st = styles.and_then(|s| s.resolved_style(lbox.node));
        let is_float =
            resolved_st.is_some_and(|s| s.base.float != FloatMode::None) && !props.is_footnote;

        let tag_lower = tree
            .and_then(|t| t.node(lbox.node))
            .and_then(|n| match &n.kind {
                NodeKind::Element(el) => Some(el.tag_name.to_ascii_lowercase()),
                _ => None,
            });

        let is_table_caption =
            ext_props.is_table_caption || tag_lower.as_deref() == Some("caption");
        let is_table_header_group =
            ext_props.is_table_header_group || tag_lower.as_deref() == Some("thead");
        let is_table_footer_group =
            ext_props.is_table_footer_group || tag_lower.as_deref() == Some("tfoot");
        let is_table_row_group =
            ext_props.is_table_row_group || tag_lower.as_deref() == Some("tbody");
        let is_table_row = resolved_st
            .is_some_and(|s| s.base.display == browser_abi::style::DisplayMode::TableRow)
            || tag_lower.as_deref() == Some("tr");

        let lines = output
            .runs_by_container
            .get(&lbox.node)
            .map(|runs| group_runs_into_lines(runs))
            .unwrap_or_default();

        let math: Vec<(LayoutRect, Vec<MathDrawPrimitive>)> = output
            .math_items
            .iter()
            .filter(|(nid, _, _)| *nid == lbox.node)
            .map(|(_, r, p)| (*r, p.clone()))
            .collect();

        let children = lbox
            .children
            .iter()
            .map(|c| Self::from_layout_output(c, output, tree, styles, ext, frag_map))
            .collect();

        Self {
            node: lbox.node,
            fc_kind: lbox.fc_kind,
            origin: lbox.border_box.origin,
            size: lbox.border_box.size,
            padding: lbox.padding,
            border: lbox.border,
            margin: lbox.margin,
            content_size: lbox.content_size,
            baseline: lbox.baseline,
            lines,
            math,
            children,
            is_float,
            is_table_caption,
            is_table_header_group,
            is_table_footer_group,
            is_table_row_group,
            is_table_row,
            props,
        }
    }

    fn total_height(&self) -> f32 {
        let mut h = self.size.height.max(0.0);
        for l in &self.lines {
            h = h.max(l.y_rel + l.height);
        }
        for c in &self.children {
            h = h.max(c.origin.y + c.total_height());
        }
        h
    }

    fn collect_footnotes(&mut self, out: &mut Vec<FragNode>) {
        let mut kept = Vec::with_capacity(self.children.len());
        for mut child in std::mem::take(&mut self.children) {
            if child.props.is_footnote {
                child.origin = LayoutPoint::default();
                out.push(child);
            } else {
                child.collect_footnotes(out);
                kept.push(child);
            }
        }
        self.children = kept;
    }

    fn to_layout_box(
        &self,
        runs_out: &mut BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
        math_out: &mut Vec<(NodeId, LayoutRect, Vec<MathDrawPrimitive>)>,
    ) -> LayoutBox {
        if !self.lines.is_empty() {
            let entry = runs_out.entry(self.node).or_default();
            for line in &self.lines {
                entry.extend(line.runs.iter().cloned());
            }
        }
        for (rect, prims) in &self.math {
            math_out.push((self.node, *rect, prims.clone()));
        }
        let children = self
            .children
            .iter()
            .map(|c| c.to_layout_box(runs_out, math_out))
            .collect();
        LayoutBox {
            node: self.node,
            fc_kind: self.fc_kind,
            border_box: LayoutRect {
                origin: self.origin,
                size: self.size,
            },
            padding: self.padding,
            border: self.border,
            margin: self.margin,
            content_size: self.content_size,
            baseline: self.baseline,
            children,
        }
    }
}

fn group_runs_into_lines(runs: &[ExtendedRunPlacement]) -> Vec<LineGroup> {
    if runs.is_empty() {
        return Vec::new();
    }
    let mut sorted = runs.to_vec();
    sorted.sort_by(|a, b| {
        a.origin
            .y
            .total_cmp(&b.origin.y)
            .then_with(|| a.origin.x.total_cmp(&b.origin.x))
    });

    let mut groups: Vec<LineGroup> = Vec::new();
    for run in sorted {
        let h = run.size.height.max(run.font_size_px * 1.15).max(1.0);
        if let Some(last) = groups.last_mut()
            && (run.origin.y - last.y_rel).abs() < (last.height * 0.45).max(2.0)
        {
            last.height = last.height.max(run.origin.y + h - last.y_rel);
            last.runs.push(run);
            continue;
        }
        groups.push(LineGroup {
            y_rel: run.origin.y,
            height: h,
            runs: vec![run],
        });
    }
    groups
}

/// Paginates an `ExtendedLayoutOutput` using `@page` rules and CSS Fragmentation Level 3.
pub fn paginate_layout(
    output: &ExtendedLayoutOutput,
    tree: Option<&DocumentTree>,
    styles: Option<&DocumentStyleHost>,
    ext: &ExtendedStyleMap,
    frag_map: &FragmentationStyleMap,
    page_sheet: &PageStyleSheet,
    options: &PaginateOptions,
) -> PaginatedDocument {
    let mut root_frag =
        FragNode::from_layout_output(&output.root_box, output, tree, styles, ext, frag_map);

    // Separate footnotes out into a pool; we attach them to the page where their anchor appears,
    // or if extracted from the tree, match them to pages dynamically. For direct `collect_footnotes`
    // inside each page fragment, we extract footnotes from the *placed* fragment on each page!
    let mut pending_opt = Some(std::mem::replace(
        &mut root_frag,
        FragNode {
            node: output.root_box.node,
            fc_kind: output.root_box.fc_kind,
            origin: LayoutPoint::default(),
            size: LayoutSize::default(),
            padding: BoxEdges::default(),
            border: BoxEdges::default(),
            margin: BoxEdges::default(),
            content_size: LayoutSize::default(),
            baseline: None,
            lines: Vec::new(),
            math: Vec::new(),
            children: Vec::new(),
            is_float: false,
            is_table_caption: false,
            is_table_header_group: false,
            is_table_footer_group: false,
            is_table_row_group: false,
            is_table_row: false,
            props: NodeFragmentationProps::default(),
        },
    ));

    let mut pages: Vec<PageLayout> = Vec::new();
    let mut page_index = 0usize;
    let mut active_page_name: Option<String> = pending_opt.as_ref().and_then(find_first_named_page);
    let mut pending_forced_parity: Option<PageParity> = None;

    const MAX_PAGES: usize = 2048;
    while let Some(mut current) = pending_opt.take() {
        if page_index >= MAX_PAGES {
            break;
        }

        // Check if we must emit a blank page first to satisfy `:left` or `:right` parity.
        if let Some(req_parity) = pending_forced_parity.take() {
            let cur_is_left = is_left_page(page_index, options.is_rtl);
            let matches = match req_parity {
                PageParity::Left => cur_is_left,
                PageParity::Right => !cur_is_left,
            };
            if !matches {
                let blank_box = page_sheet.resolve_page(
                    page_index,
                    active_page_name.as_deref(),
                    true,
                    options.default_page_size,
                    options.is_rtl,
                );
                pages.push(PageLayout {
                    page_index,
                    total_pages: 0,
                    page_name: active_page_name.clone(),
                    is_blank: true,
                    root_fragment: empty_layout_box(current.node, blank_box.content_rect.size),
                    page_box: blank_box,
                    runs_by_container: BTreeMap::new(),
                    math_items: Vec::new(),
                    column_rules: Vec::new(),
                    footnote_boxes: Vec::new(),
                    footnote_runs: BTreeMap::new(),
                    footnote_separator_y: None,
                });
                page_index += 1;
            }
        }

        let page_box = page_sheet.resolve_page(
            page_index,
            active_page_name.as_deref(),
            false,
            options.default_page_size,
            options.is_rtl,
        );
        let page_avail_h = page_box.content_rect.size.height.max(1.0);
        let page_avail_w = page_box.content_rect.size.width.max(1.0);

        // Estimate footnote height if any footnotes sit within the candidate slice, reserving bottom area.
        let footnote_reserve =
            estimate_footnote_reservation(&current, page_avail_h, options.footnote_separator_gap);
        let body_avail_h = (page_avail_h - footnote_reserve).max(1.0);

        let mut ctx = SplitCtx {
            at_top_of_empty_page: true,
            forced_break_after: None,
            column_rules: Vec::new(),
            next_page_name: active_page_name.clone(),
        };
        current.origin = LayoutPoint::default();

        let (placed_opt, remainder_opt) =
            split_frag_node(current, body_avail_h, page_avail_w, &mut ctx);

        pending_forced_parity = ctx.forced_break_after.and_then(|b| match b {
            BreakHint::Left => Some(PageParity::Left),
            BreakHint::Right => Some(PageParity::Right),
            _ => None,
        });
        if ctx.next_page_name.is_some() {
            active_page_name = ctx.next_page_name;
        }

        let mut placed = placed_opt.unwrap_or_else(|| FragNode {
            node: output.root_box.node,
            fc_kind: output.root_box.fc_kind,
            origin: LayoutPoint::default(),
            size: LayoutSize {
                width: page_avail_w,
                height: 0.0,
            },
            padding: BoxEdges::default(),
            border: BoxEdges::default(),
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: page_avail_w,
                height: 0.0,
            },
            baseline: None,
            lines: Vec::new(),
            math: Vec::new(),
            children: Vec::new(),
            is_float: false,
            is_table_caption: false,
            is_table_header_group: false,
            is_table_footer_group: false,
            is_table_row_group: false,
            is_table_row: false,
            props: NodeFragmentationProps::default(),
        });

        // Extract footnotes belonging to this page and stack them at the bottom of `content_rect`.
        let mut footnotes_on_page = Vec::new();
        placed.collect_footnotes(&mut footnotes_on_page);

        let mut footnote_boxes = Vec::new();
        let mut footnote_runs = BTreeMap::new();
        let mut footnote_separator_y = None;
        if !footnotes_on_page.is_empty() {
            let total_fn_h: f32 = footnotes_on_page.iter().map(|f| f.total_height()).sum();
            let mut fn_y = (page_avail_h - total_fn_h).max(0.0);
            footnote_separator_y = Some((fn_y - options.footnote_separator_gap * 0.5).max(0.0));
            let mut dummy_math = Vec::new();
            for mut fn_node in footnotes_on_page {
                let fh = fn_node.total_height();
                fn_node.origin = LayoutPoint { x: 0.0, y: fn_y };
                fn_y += fh;
                footnote_boxes.push(fn_node.to_layout_box(&mut footnote_runs, &mut dummy_math));
            }
        }

        let mut runs_by_container = BTreeMap::new();
        let mut math_items = Vec::new();
        let root_fragment = placed.to_layout_box(&mut runs_by_container, &mut math_items);

        pages.push(PageLayout {
            page_index,
            total_pages: 0,
            page_name: active_page_name.clone(),
            is_blank: false,
            page_box,
            root_fragment,
            runs_by_container,
            math_items,
            column_rules: ctx.column_rules,
            footnote_boxes,
            footnote_runs,
            footnote_separator_y,
        });

        pending_opt = remainder_opt;
        page_index += 1;
    }

    if pages.is_empty() {
        let page_box = page_sheet.resolve_page(
            0,
            active_page_name.as_deref(),
            false,
            options.default_page_size,
            options.is_rtl,
        );
        pages.push(PageLayout {
            page_index: 0,
            total_pages: 1,
            page_name: active_page_name,
            is_blank: false,
            root_fragment: empty_layout_box(output.root_box.node, page_box.content_rect.size),
            page_box,
            runs_by_container: BTreeMap::new(),
            math_items: Vec::new(),
            column_rules: Vec::new(),
            footnote_boxes: Vec::new(),
            footnote_runs: BTreeMap::new(),
            footnote_separator_y: None,
        });
    }

    let total = pages.len();
    for p in &mut pages {
        p.total_pages = total;
    }

    PaginatedDocument { pages }
}

fn empty_layout_box(node: NodeId, size: LayoutSize) -> LayoutBox {
    LayoutBox {
        node,
        fc_kind: FormattingContextKind::Block,
        border_box: LayoutRect::new(0.0, 0.0, size.width, 0.0),
        padding: BoxEdges::default(),
        border: BoxEdges::default(),
        margin: BoxEdges::default(),
        content_size: LayoutSize {
            width: size.width,
            height: 0.0,
        },
        baseline: None,
        children: Vec::new(),
    }
}

fn is_left_page(page_index: usize, is_rtl: bool) -> bool {
    if is_rtl {
        page_index.is_multiple_of(2)
    } else {
        page_index % 2 == 1
    }
}

fn find_first_named_page(node: &FragNode) -> Option<String> {
    if let Some(p) = &node.props.page {
        return Some(p.clone());
    }
    for c in &node.children {
        if let Some(p) = find_first_named_page(c) {
            return Some(p);
        }
    }
    None
}

fn estimate_footnote_reservation(node: &FragNode, page_avail_h: f32, sep_gap: f32) -> f32 {
    let mut sum = 0.0_f32;
    collect_candidate_footnotes(node, 0.0, page_avail_h, &mut sum);
    if sum > 0.0 {
        (sum + sep_gap).min(page_avail_h * 0.5)
    } else {
        0.0
    }
}

fn collect_candidate_footnotes(node: &FragNode, abs_y: f32, limit_y: f32, sum: &mut f32) {
    if node.props.is_footnote {
        if abs_y < limit_y {
            *sum += node.total_height().max(12.0);
        }
        return;
    }
    for c in &node.children {
        collect_candidate_footnotes(c, abs_y + c.origin.y, limit_y, sum);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageParity {
    Left,
    Right,
}

struct SplitCtx {
    at_top_of_empty_page: bool,
    forced_break_after: Option<BreakHint>,
    column_rules: Vec<(LayoutRect, RgbaColor)>,
    next_page_name: Option<String>,
}

fn is_forced_page_break(hint: BreakHint) -> bool {
    matches!(
        hint,
        BreakHint::Always | BreakHint::Page | BreakHint::Left | BreakHint::Right
    )
}

/// Core recursive CSS Fragmentation Level 3 splitter.
/// Returns `(placed_on_current_page, continuation_for_next_page)`.
fn split_frag_node(
    node: FragNode,
    avail_h: f32,
    avail_w: f32,
    ctx: &mut SplitCtx,
) -> (Option<FragNode>, Option<FragNode>) {
    // Check `break-before` forced page break when page already has content.
    if is_forced_page_break(node.props.break_before) && !ctx.at_top_of_empty_page {
        if let Some(p) = &node.props.page {
            ctx.next_page_name = Some(p.clone());
        }
        ctx.forced_break_after = Some(node.props.break_before);
        return (None, Some(node));
    }

    // Check `break-inside: avoid` atomic pushing.
    let node_h = node.total_height();
    if node.props.break_inside == BreakHint::Avoid
        && node_h > avail_h + 0.01
        && !ctx.at_top_of_empty_page
    {
        return (None, Some(node));
    }

    // Multi-column container check (`column-count` or `column-width`).
    if node.props.column_count.is_some() || node.props.column_width.is_some() {
        return split_multicol_node(node, avail_h, avail_w, ctx);
    }

    // Table splitting with repeating `<thead>` and `<tfoot>`.
    if node.fc_kind == FormattingContextKind::Table {
        return split_table_node(node, avail_h, ctx);
    }

    // Whole box fits within `avail_h` and contains no internal forced break or multi-column container?
    if node_h <= avail_h + 0.01 && !subtree_needs_recursive_split(&node) {
        ctx.at_top_of_empty_page = false;
        if is_forced_page_break(node.props.break_after) {
            ctx.forced_break_after = Some(node.props.break_after);
        }
        return (Some(node), None);
    }

    // Floated box vertical slicing across page boundaries.
    if node.is_float && node.children.is_empty() && !node.lines.is_empty() {
        return split_line_container(node, avail_h, ctx);
    }
    if node.is_float && node.lines.is_empty() && node.children.is_empty() {
        return slice_atomic_float(node, avail_h, ctx);
    }

    // Leaf container with lines (e.g. `<p>`): enforce `widows` and `orphans`.
    if node.children.is_empty() && !node.lines.is_empty() {
        return split_line_container(node, avail_h, ctx);
    }

    // Empty leaf block taller than `avail_h`: slice or push.
    if node.children.is_empty() && node.lines.is_empty() {
        return slice_atomic_float(node, avail_h, ctx);
    }

    // Container with children (and possibly direct inline lines).
    split_block_container(node, avail_h, avail_w, ctx)
}

fn subtree_needs_recursive_split(node: &FragNode) -> bool {
    for c in &node.children {
        if is_forced_page_break(c.props.break_before)
            || is_forced_page_break(c.props.break_after)
            || c.props.column_count.is_some()
            || c.props.column_width.is_some()
            || subtree_needs_recursive_split(c)
        {
            return true;
        }
    }
    false
}

fn slice_atomic_float(
    mut node: FragNode,
    avail_h: f32,
    ctx: &mut SplitCtx,
) -> (Option<FragNode>, Option<FragNode>) {
    let total_h = node.size.height;
    if total_h <= avail_h + 0.01 {
        ctx.at_top_of_empty_page = false;
        return (Some(node), None);
    }
    if node.props.break_inside == BreakHint::Avoid && !ctx.at_top_of_empty_page {
        return (None, Some(node));
    }
    if avail_h <= 1.0 && !ctx.at_top_of_empty_page {
        return (None, Some(node));
    }
    let slice_h = avail_h.max(1.0).min(total_h);
    let rem_h = (total_h - slice_h).max(0.0);

    let mut cont = node.clone();
    node.size.height = slice_h;
    node.content_size.height =
        (slice_h - node.border.top - node.padding.top - node.border.bottom - node.padding.bottom)
            .max(0.0);
    ctx.at_top_of_empty_page = false;

    if rem_h > 0.5 {
        cont.origin.y = 0.0;
        cont.size.height = rem_h;
        cont.content_size.height =
            (rem_h - cont.border.top - cont.padding.top - cont.border.bottom - cont.padding.bottom)
                .max(0.0);
        cont.props.break_before = BreakHint::Auto;
        (Some(node), Some(cont))
    } else {
        (Some(node), None)
    }
}

fn split_line_container(
    mut node: FragNode,
    avail_h: f32,
    ctx: &mut SplitCtx,
) -> (Option<FragNode>, Option<FragNode>) {
    let n = node.lines.len();
    if n == 0 {
        return (Some(node), None);
    }

    let top_chrome = node.border.top + node.padding.top;
    let bottom_chrome = node.border.bottom + node.padding.bottom;
    let first_line_y = node.lines[0].y_rel;
    let base_offset = first_line_y.min(top_chrome);

    // Count how many lines fit within `avail_h`.
    let mut fit_count = 0usize;
    for line in &node.lines {
        let line_bottom = (line.y_rel - first_line_y + top_chrome) + line.height;
        if line_bottom <= avail_h + 0.01 {
            fit_count += 1;
        } else {
            break;
        }
    }

    if fit_count == n {
        ctx.at_top_of_empty_page = false;
        if is_forced_page_break(node.props.break_after) {
            ctx.forced_break_after = Some(node.props.break_after);
        }
        return (Some(node), None);
    }

    if fit_count == 0 {
        if !ctx.at_top_of_empty_page {
            return (None, Some(node));
        }
        // Forced minimum progress on an empty page: at least 1 line.
        fit_count = 1;
    }

    let orphans = usize::from(node.props.orphans.max(1));
    let widows = usize::from(node.props.widows.max(1));

    let mut split_at = fit_count;
    let rem = n - split_at;
    if rem < widows {
        // Pull split point earlier so at least `widows` lines move to the next page.
        let desired_split = n.saturating_sub(widows);
        if desired_split >= orphans {
            split_at = desired_split;
        } else if !ctx.at_top_of_empty_page {
            // Cannot satisfy both orphans and widows on this page -> push whole block!
            return (None, Some(node));
        } else {
            // At top of empty page: keep as many as fit (`fit_count.max(1)`).
            split_at = fit_count.max(1);
        }
    } else if split_at < orphans {
        if !ctx.at_top_of_empty_page {
            return (None, Some(node));
        }
        split_at = fit_count.max(1);
    }

    if split_at >= n {
        ctx.at_top_of_empty_page = false;
        return (Some(node), None);
    }

    let tail_lines = node.lines.split_off(split_at);
    let placed_last_bottom = node.lines.last().map_or(top_chrome, |l| l.y_rel + l.height);
    let placed_h = (placed_last_bottom + bottom_chrome).min(avail_h.max(placed_last_bottom));
    node.size.height = placed_h;
    node.content_size.height = (placed_h - top_chrome - bottom_chrome).max(0.0);

    let cont_first_y = tail_lines[0].y_rel;
    let shift = cont_first_y - base_offset.max(top_chrome);
    let mut shifted_tail = Vec::with_capacity(tail_lines.len());
    let mut max_bottom = top_chrome;
    for mut line in tail_lines {
        line.y_rel -= shift;
        for r in &mut line.runs {
            r.origin.y -= shift;
            r.baseline_y -= shift;
        }
        max_bottom = max_bottom.max(line.y_rel + line.height);
        shifted_tail.push(line);
    }

    let cont = FragNode {
        node: node.node,
        fc_kind: node.fc_kind,
        origin: LayoutPoint {
            x: node.origin.x,
            y: 0.0,
        },
        size: LayoutSize {
            width: node.size.width,
            height: max_bottom + bottom_chrome,
        },
        padding: BoxEdges {
            top: top_chrome.min(node.padding.top),
            bottom: node.padding.bottom,
            ..node.padding
        },
        border: node.border,
        margin: BoxEdges {
            top: 0.0,
            ..node.margin
        },
        content_size: LayoutSize {
            width: node.content_size.width,
            height: (max_bottom - top_chrome).max(0.0),
        },
        baseline: node.baseline,
        lines: shifted_tail,
        math: Vec::new(),
        children: Vec::new(),
        is_float: node.is_float,
        is_table_caption: node.is_table_caption,
        is_table_header_group: node.is_table_header_group,
        is_table_footer_group: node.is_table_footer_group,
        is_table_row_group: node.is_table_row_group,
        is_table_row: node.is_table_row,
        props: NodeFragmentationProps {
            break_before: BreakHint::Auto,
            ..node.props.clone()
        },
    };

    ctx.at_top_of_empty_page = false;
    (Some(node), Some(cont))
}

fn split_block_container(
    mut node: FragNode,
    avail_h: f32,
    avail_w: f32,
    ctx: &mut SplitCtx,
) -> (Option<FragNode>, Option<FragNode>) {
    let top_chrome = node.border.top + node.padding.top;
    let bottom_chrome = node.border.bottom + node.padding.bottom;

    let orig_children = std::mem::take(&mut node.children);
    let mut placed_children: Vec<FragNode> = Vec::new();
    let mut rem_children: Vec<FragNode> = Vec::new();

    // Sort children by `origin.y` while preserving original order for equal Y.
    let mut indexed: Vec<(usize, FragNode)> = orig_children.into_iter().enumerate().collect();
    indexed.sort_by(|(ia, a), (ib, b)| a.origin.y.total_cmp(&b.origin.y).then(ia.cmp(ib)));
    let ordered: Vec<FragNode> = indexed.into_iter().map(|(_, c)| c).collect();

    let mut cursor_y = top_chrome;
    let mut page_full = false;
    let mut idx = 0usize;

    // Also include direct inline lines on this container if any.
    let mut placed_lines = Vec::new();
    let mut rem_lines = Vec::new();
    for line in std::mem::take(&mut node.lines) {
        if line.y_rel + line.height <= avail_h + 0.01 {
            cursor_y = cursor_y.max(line.y_rel + line.height);
            placed_lines.push(line);
        } else {
            rem_lines.push(line);
        }
    }

    while idx < ordered.len() {
        let child = ordered[idx].clone();
        if page_full {
            rem_children.push(child);
            idx += 1;
            continue;
        }

        if child.props.is_footnote {
            if child.origin.y <= avail_h + 0.01 {
                placed_children.push(child);
            } else {
                let mut rem_fn = child;
                rem_fn.origin.y = (rem_fn.origin.y - avail_h).max(0.0);
                rem_children.push(rem_fn);
            }
            idx += 1;
            continue;
        }

        if child.is_float {
            let child_y = child.origin.y.max(0.0);
            let remaining_for_float = (avail_h - child_y).max(0.0);
            let (p_float, r_float) = split_frag_node(child, remaining_for_float, avail_w, ctx);
            if let Some(mut pf) = p_float {
                pf.origin.y = child_y;
                placed_children.push(pf);
            }
            if let Some(mut rf) = r_float {
                rf.origin.y = 0.0;
                rem_children.push(rf);
                page_full = true;
            }
            idx += 1;
            continue;
        }

        let natural_y = child.origin.y.max(cursor_y);
        let child_avail_h = (avail_h - natural_y).max(0.0);

        // `keep-with-next` (`break-after: avoid` on `child` or `break-before: avoid` on next sibling):
        let keep_with_next = is_keep_with_next(&child, ordered.get(idx + 1));
        if keep_with_next && !ctx.at_top_of_empty_page {
            let child_h = child.total_height();
            let next_sib = &ordered[idx + 1];
            let next_min_h = min_unbreakable_head_height(next_sib);
            if natural_y + child_h + next_min_h > avail_h + 0.01 {
                // Push both `child` and subsequent siblings to next page!
                rem_children.push(child);
                page_full = true;
                idx += 1;
                continue;
            }
        }

        let had_content_before = !ctx.at_top_of_empty_page;
        let orig_child_y = child.origin.y;
        let (p_opt, r_opt) = split_frag_node(child, child_avail_h, avail_w, ctx);

        if let Some(mut placed_c) = p_opt {
            placed_c.origin.y = natural_y;
            let end_y = natural_y + placed_c.total_height();
            cursor_y = cursor_y.max(end_y);
            placed_children.push(placed_c);
        }

        if let Some(mut rem_c) = r_opt {
            // Adjust remainder's Y relative to `0.0` at top of next page.
            rem_c.origin.y = (orig_child_y - avail_h).max(0.0);
            rem_children.push(rem_c);
            page_full = true;
        } else if ctx.forced_break_after.is_some() {
            page_full = true;
        } else if !had_content_before && placed_children.is_empty() && rem_children.is_empty() {
            // No-op safeguard
        }
        idx += 1;
    }

    if placed_children.is_empty() && placed_lines.is_empty() && !rem_children.is_empty() {
        // Nothing placed on this page -> return whole node as remainder.
        node.children = rem_children;
        node.lines = rem_lines;
        return (None, Some(node));
    }

    let placed_max_y = placed_children
        .iter()
        .map(|c| c.origin.y + c.total_height())
        .chain(placed_lines.iter().map(|l| l.y_rel + l.height))
        .fold(top_chrome, f32::max);
    let placed_h = (placed_max_y + bottom_chrome).min(avail_h.max(placed_max_y));

    let placed_node = FragNode {
        node: node.node,
        fc_kind: node.fc_kind,
        origin: node.origin,
        size: LayoutSize {
            width: node.size.width,
            height: placed_h,
        },
        padding: node.padding,
        border: node.border,
        margin: node.margin,
        content_size: LayoutSize {
            width: node.content_size.width,
            height: (placed_h - top_chrome - bottom_chrome).max(0.0),
        },
        baseline: node.baseline,
        lines: placed_lines,
        math: std::mem::take(&mut node.math),
        children: placed_children,
        is_float: node.is_float,
        is_table_caption: node.is_table_caption,
        is_table_header_group: node.is_table_header_group,
        is_table_footer_group: node.is_table_footer_group,
        is_table_row_group: node.is_table_row_group,
        is_table_row: node.is_table_row,
        props: node.props.clone(),
    };

    if rem_children.is_empty() && rem_lines.is_empty() {
        (Some(placed_node), None)
    } else {
        // Re-pack remainder children starting from `top_chrome` without gaps.
        let mut cur_rem_y = 0.0_f32;
        for rc in &mut rem_children {
            if !rc.is_float {
                rc.origin.y = cur_rem_y;
                cur_rem_y += rc.total_height();
            }
        }
        let shift_lines_y = rem_lines.first().map_or(0.0, |l| l.y_rel);
        for rl in &mut rem_lines {
            rl.y_rel -= shift_lines_y;
            for r in &mut rl.runs {
                r.origin.y -= shift_lines_y;
                r.baseline_y -= shift_lines_y;
            }
            cur_rem_y = cur_rem_y.max(rl.y_rel + rl.height);
        }
        let rem_node = FragNode {
            node: node.node,
            fc_kind: node.fc_kind,
            origin: LayoutPoint {
                x: node.origin.x,
                y: 0.0,
            },
            size: LayoutSize {
                width: node.size.width,
                height: cur_rem_y + bottom_chrome,
            },
            padding: BoxEdges {
                top: 0.0,
                ..node.padding
            },
            border: node.border,
            margin: BoxEdges {
                top: 0.0,
                ..node.margin
            },
            content_size: LayoutSize {
                width: node.content_size.width,
                height: cur_rem_y,
            },
            baseline: node.baseline,
            lines: rem_lines,
            math: Vec::new(),
            children: rem_children,
            is_float: node.is_float,
            is_table_caption: node.is_table_caption,
            is_table_header_group: node.is_table_header_group,
            is_table_footer_group: node.is_table_footer_group,
            is_table_row_group: node.is_table_row_group,
            is_table_row: node.is_table_row,
            props: NodeFragmentationProps {
                break_before: BreakHint::Auto,
                ..node.props
            },
        };
        (Some(placed_node), Some(rem_node))
    }
}

fn is_keep_with_next(cur: &FragNode, next: Option<&FragNode>) -> bool {
    let Some(nxt) = next else {
        return false;
    };
    if is_forced_page_break(cur.props.break_after) || is_forced_page_break(nxt.props.break_before) {
        return false;
    }
    cur.props.break_after == BreakHint::Avoid || nxt.props.break_before == BreakHint::Avoid
}

fn min_unbreakable_head_height(node: &FragNode) -> f32 {
    if node.props.break_inside == BreakHint::Avoid {
        return node.total_height();
    }
    if !node.lines.is_empty() {
        let orphans = usize::from(node.props.orphans.max(1)).min(node.lines.len());
        let first_y = node.lines[0].y_rel;
        let last_end = node.lines[orphans - 1].y_rel + node.lines[orphans - 1].height;
        return (last_end - first_y) + node.border.top + node.padding.top;
    }
    if let Some(first_c) = node.children.first() {
        return min_unbreakable_head_height(first_c) + node.border.top + node.padding.top;
    }
    node.total_height().min(20.0)
}

/// Splits a `<table>` across pages, repeating `<thead>` at the top and `<tfoot>` at the bottom
/// of every page fragment.
fn split_table_node(
    mut table: FragNode,
    avail_h: f32,
    ctx: &mut SplitCtx,
) -> (Option<FragNode>, Option<FragNode>) {
    let total_h = table.total_height();
    if total_h <= avail_h + 0.01 && !subtree_needs_recursive_split(&table) {
        ctx.at_top_of_empty_page = false;
        return (Some(table), None);
    }

    let mut captions = Vec::new();
    let mut header_groups = Vec::new();
    let mut footer_groups = Vec::new();
    let mut body_rows: Vec<FragNode> = Vec::new();

    for c in std::mem::take(&mut table.children) {
        if c.is_table_caption {
            captions.push(c);
        } else if c.is_table_header_group {
            header_groups.push(c);
        } else if c.is_table_footer_group {
            footer_groups.push(c);
        } else if c.is_table_row_group {
            let group_y = c.origin.y;
            for mut r in c.children {
                r.origin.y += group_y;
                body_rows.push(r);
            }
        } else {
            body_rows.push(c);
        }
    }
    body_rows.sort_by(|a, b| a.origin.y.total_cmp(&b.origin.y));

    let header_h: f32 = header_groups.iter().map(|h| h.total_height()).sum();
    let footer_h: f32 = footer_groups.iter().map(|f| f.total_height()).sum();
    let caption_h: f32 = captions.iter().map(|c| c.total_height()).sum();
    let top_chrome = table.border.top + table.padding.top;
    let bottom_chrome = table.border.bottom + table.padding.bottom;

    let overhead = top_chrome + bottom_chrome + header_h + footer_h + caption_h;
    if body_rows.is_empty() {
        table.children = captions
            .into_iter()
            .chain(header_groups)
            .chain(footer_groups)
            .collect();
        return slice_atomic_float(table, avail_h, ctx);
    }

    let first_row_h = body_rows[0].total_height();
    if overhead + first_row_h > avail_h + 0.01 && !ctx.at_top_of_empty_page {
        // Put original structure back and push the whole table to the next page.
        table.children = captions
            .into_iter()
            .chain(header_groups)
            .chain(body_rows)
            .chain(footer_groups)
            .collect();
        return (None, Some(table));
    }

    let body_budget = (avail_h - overhead).max(first_row_h);
    let mut placed_rows = Vec::new();
    let mut rem_rows = Vec::new();
    let mut used_body_h = 0.0_f32;
    let mut full = false;

    for mut row in body_rows {
        let rh = row.total_height().max(1.0);
        if !full
            && ((used_body_h + rh <= body_budget + 0.01) || placed_rows.is_empty())
            && !(is_forced_page_break(row.props.break_before) && !placed_rows.is_empty())
        {
            row.origin.y = top_chrome + caption_h + header_h + used_body_h;
            used_body_h += rh;
            let force_after = is_forced_page_break(row.props.break_after);
            placed_rows.push(row);
            if force_after {
                full = true;
            }
        } else {
            full = true;
            rem_rows.push(row);
        }
    }

    // Assemble placed table fragment for current page.
    let mut cur_y = top_chrome;
    let mut placed_children = Vec::new();
    for mut cap in captions {
        cap.origin.y = cur_y;
        cur_y += cap.total_height();
        placed_children.push(cap);
    }
    for mut hg in header_groups.clone() {
        hg.origin.y = cur_y;
        cur_y += hg.total_height();
        placed_children.push(hg);
    }
    for mut r in placed_rows {
        r.origin.y = cur_y;
        cur_y += r.total_height();
        placed_children.push(r);
    }
    for mut fg in footer_groups.clone() {
        fg.origin.y = cur_y;
        cur_y += fg.total_height();
        placed_children.push(fg);
    }
    let placed_h = cur_y + bottom_chrome;

    let placed_table = FragNode {
        node: table.node,
        fc_kind: FormattingContextKind::Table,
        origin: table.origin,
        size: LayoutSize {
            width: table.size.width,
            height: placed_h,
        },
        padding: table.padding,
        border: table.border,
        margin: table.margin,
        content_size: LayoutSize {
            width: table.content_size.width,
            height: (placed_h - top_chrome - bottom_chrome).max(0.0),
        },
        baseline: table.baseline,
        lines: Vec::new(),
        math: Vec::new(),
        children: placed_children,
        is_float: table.is_float,
        is_table_caption: false,
        is_table_header_group: false,
        is_table_footer_group: false,
        is_table_row_group: false,
        is_table_row: false,
        props: table.props.clone(),
    };

    ctx.at_top_of_empty_page = false;

    if rem_rows.is_empty() {
        return (Some(placed_table), None);
    }

    // Build continuation table with repeated `<thead>` + remaining rows + repeated `<tfoot>`.
    let mut rem_y = top_chrome;
    let mut rem_children = Vec::new();
    for mut hg in header_groups {
        hg.origin.y = rem_y;
        rem_y += hg.total_height();
        rem_children.push(hg);
    }
    for mut r in rem_rows {
        r.origin.y = rem_y;
        rem_y += r.total_height();
        rem_children.push(r);
    }
    for mut fg in footer_groups {
        fg.origin.y = rem_y;
        rem_y += fg.total_height();
        rem_children.push(fg);
    }
    let rem_h = rem_y + bottom_chrome;

    let cont_table = FragNode {
        node: table.node,
        fc_kind: FormattingContextKind::Table,
        origin: LayoutPoint {
            x: table.origin.x,
            y: 0.0,
        },
        size: LayoutSize {
            width: table.size.width,
            height: rem_h,
        },
        padding: table.padding,
        border: table.border,
        margin: BoxEdges {
            top: 0.0,
            ..table.margin
        },
        content_size: LayoutSize {
            width: table.content_size.width,
            height: (rem_h - top_chrome - bottom_chrome).max(0.0),
        },
        baseline: table.baseline,
        lines: Vec::new(),
        math: Vec::new(),
        children: rem_children,
        is_float: table.is_float,
        is_table_caption: false,
        is_table_header_group: false,
        is_table_footer_group: false,
        is_table_row_group: false,
        is_table_row: false,
        props: NodeFragmentationProps {
            break_before: BreakHint::Auto,
            ..table.props
        },
    };

    (Some(placed_table), Some(cont_table))
}

/// Multi-column balanced flow & `column-span: all` splitter (`10B-3`).
fn split_multicol_node(
    mut container: FragNode,
    avail_h: f32,
    _avail_w: f32,
    ctx: &mut SplitCtx,
) -> (Option<FragNode>, Option<FragNode>) {
    let content_w = container.content_size.width.max(1.0);
    let top_chrome = container.border.top + container.padding.top;
    let left_chrome = container.border.left + container.padding.left;
    let bottom_chrome = container.border.bottom + container.padding.bottom;

    let gap = container.props.column_gap.unwrap_or(16.0).max(0.0);
    let (col_count, col_width) = resolve_multicol_geometry(
        content_w,
        container.props.column_count,
        container.props.column_width,
        gap,
    );

    // Flatten container's flow into atomic column items (either `SpanAll` or flow `Item`).
    // Direct lines become individual line items; child blocks stay children (with width clamped to `col_width`).
    let mut flow_items: Vec<MultiColFlowEntry> = Vec::new();
    for line in std::mem::take(&mut container.lines) {
        let mut wrapped = wrap_line_for_col_width(&line, col_width);
        for wl in wrapped.drain(..) {
            flow_items.push(MultiColFlowEntry::Line(wl));
        }
    }
    let mut orig_children = std::mem::take(&mut container.children);
    orig_children.sort_by(|a, b| a.origin.y.total_cmp(&b.origin.y));
    for mut child in orig_children {
        if child.props.column_span == ColumnSpanMode::All {
            flow_items.push(MultiColFlowEntry::SpanAll(child));
        } else {
            // Reflow child lines to `col_width` if wider.
            reflow_frag_for_col_width(&mut child, col_width);
            if !child.lines.is_empty() && child.children.is_empty() {
                // Split into individual wrapped lines or keep as block items
                flow_items.push(MultiColFlowEntry::Block(child));
            } else {
                flow_items.push(MultiColFlowEntry::Block(child));
            }
        }
    }

    if flow_items.is_empty() {
        ctx.at_top_of_empty_page = false;
        return (Some(container), None);
    }

    // Group contiguous flow items between `SpanAll` interruptions.
    let mut cur_y = top_chrome;
    let mut placed_children = Vec::new();
    let mut placed_lines = Vec::new();
    let mut rem_children = Vec::new();
    let mut i = 0usize;
    let mut overflowed = false;

    while i < flow_items.len() {
        if overflowed {
            push_remaining_entry(flow_items[i].clone(), &mut rem_children, container.node);
            i += 1;
            continue;
        }

        match &flow_items[i] {
            MultiColFlowEntry::SpanAll(span_node) => {
                let sh = span_node.total_height();
                if cur_y + sh > avail_h + 0.01 && !ctx.at_top_of_empty_page {
                    overflowed = true;
                    continue;
                }
                let mut placed_span = span_node.clone();
                placed_span.origin = LayoutPoint {
                    x: left_chrome,
                    y: cur_y,
                };
                placed_span.size.width = content_w;
                placed_span.content_size.width = content_w;
                cur_y += sh;
                ctx.at_top_of_empty_page = false;
                placed_children.push(placed_span);
                i += 1;
            }
            _ => {
                // Collect segment up to next `SpanAll`
                let seg_start = i;
                while i < flow_items.len()
                    && !matches!(flow_items[i], MultiColFlowEntry::SpanAll(_))
                {
                    i += 1;
                }
                let segment = &flow_items[seg_start..i];
                let seg_avail_h = (avail_h - cur_y).max(1.0);

                // Expand `Block`s with lines into atomic column units if splittable, else keep intact.
                let units = expand_segment_to_units(segment);
                let balance = container.props.column_fill == ColumnFillMode::Balance;
                let (placed_cols, rem_units, used_seg_h) = layout_multicol_segment(
                    &units,
                    col_count,
                    col_width,
                    gap,
                    seg_avail_h,
                    balance,
                    container.node,
                );

                // Emit placed column contents
                for (col_idx, col_units) in placed_cols.iter().enumerate() {
                    let col_x = left_chrome + (col_idx as f32) * (col_width + gap);
                    let mut col_y = cur_y;
                    for unit in col_units {
                        match unit.clone() {
                            ColUnit::Line(mut line) => {
                                let shift_y = col_y - line.y_rel;
                                line.y_rel = col_y;
                                for r in &mut line.runs {
                                    r.origin.x += col_x;
                                    r.origin.y += shift_y;
                                    r.baseline_y += shift_y;
                                }
                                col_y += line.height;
                                placed_lines.push(line);
                            }
                            ColUnit::Block(mut b) => {
                                b.origin = LayoutPoint { x: col_x, y: col_y };
                                col_y += b.total_height();
                                placed_children.push(b);
                            }
                        }
                    }
                }

                // Emit `column-rule` bars between populated columns
                let populated_cols = placed_cols.iter().filter(|c| !c.is_empty()).count();
                if container.props.column_rule_visible
                    && container.props.column_rule_width > 0.0
                    && populated_cols > 1
                    && used_seg_h > 0.0
                {
                    let rw = container.props.column_rule_width;
                    for c_idx in 0..(populated_cols - 1) {
                        let rule_x = container.origin.x
                            + left_chrome
                            + ((c_idx + 1) as f32) * col_width
                            + (c_idx as f32) * gap
                            + (gap - rw) * 0.5;
                        ctx.column_rules.push((
                            LayoutRect::new(rule_x, container.origin.y + cur_y, rw, used_seg_h),
                            container.props.column_rule_color,
                        ));
                    }
                }

                cur_y += used_seg_h;
                ctx.at_top_of_empty_page = false;

                if !rem_units.is_empty() {
                    overflowed = true;
                    for u in rem_units {
                        match u {
                            ColUnit::Line(l) => {
                                rem_children.push(wrap_line_as_block(container.node, l, col_width));
                            }
                            ColUnit::Block(b) => rem_children.push(b),
                        }
                    }
                }
            }
        }
    }

    let placed_h = cur_y + bottom_chrome;
    let placed_container = FragNode {
        node: container.node,
        fc_kind: container.fc_kind,
        origin: container.origin,
        size: LayoutSize {
            width: container.size.width,
            height: placed_h,
        },
        padding: container.padding,
        border: container.border,
        margin: container.margin,
        content_size: LayoutSize {
            width: container.content_size.width,
            height: (placed_h - top_chrome - bottom_chrome).max(0.0),
        },
        baseline: container.baseline,
        lines: placed_lines,
        math: std::mem::take(&mut container.math),
        children: placed_children,
        is_float: false,
        is_table_caption: false,
        is_table_header_group: false,
        is_table_footer_group: false,
        is_table_row_group: false,
        is_table_row: false,
        props: container.props.clone(),
    };

    if rem_children.is_empty() {
        (Some(placed_container), None)
    } else {
        let mut ry = top_chrome;
        for rc in &mut rem_children {
            rc.origin.y = ry;
            ry += rc.total_height();
        }
        let rem_container = FragNode {
            node: container.node,
            fc_kind: container.fc_kind,
            origin: LayoutPoint {
                x: container.origin.x,
                y: 0.0,
            },
            size: LayoutSize {
                width: container.size.width,
                height: ry + bottom_chrome,
            },
            padding: container.padding,
            border: container.border,
            margin: BoxEdges {
                top: 0.0,
                ..container.margin
            },
            content_size: LayoutSize {
                width: container.content_size.width,
                height: ry,
            },
            baseline: container.baseline,
            lines: Vec::new(),
            math: Vec::new(),
            children: rem_children,
            is_float: false,
            is_table_caption: false,
            is_table_header_group: false,
            is_table_footer_group: false,
            is_table_row_group: false,
            is_table_row: false,
            props: NodeFragmentationProps {
                break_before: BreakHint::Auto,
                ..container.props
            },
        };
        (Some(placed_container), Some(rem_container))
    }
}

pub(crate) fn resolve_multicol_geometry(
    avail_w: f32,
    column_count: Option<u16>,
    column_width: Option<f32>,
    gap: f32,
) -> (usize, f32) {
    let n = match (column_count, column_width) {
        (Some(c), None) => usize::from(c.max(1)),
        (None, Some(w)) => (((avail_w + gap) / (w.max(1.0) + gap)).floor() as usize).max(1),
        (Some(c), Some(w)) => {
            let max_fit = (((avail_w + gap) / (w.max(1.0) + gap)).floor() as usize).max(1);
            usize::from(c.max(1)).min(max_fit)
        }
        (None, None) => 1,
    };
    let w = ((avail_w - (n.saturating_sub(1) as f32) * gap) / (n as f32)).max(1.0);
    (n, w)
}

#[derive(Clone, Debug)]
enum MultiColFlowEntry {
    Line(LineGroup),
    Block(FragNode),
    SpanAll(FragNode),
}

#[derive(Clone, Debug)]
enum ColUnit {
    Line(LineGroup),
    Block(FragNode),
}

impl ColUnit {
    fn height(&self) -> f32 {
        match self {
            Self::Line(l) => l.height,
            Self::Block(b) => b.total_height(),
        }
    }

    fn force_col_break_before(&self) -> bool {
        match self {
            Self::Block(b) => matches!(
                b.props.break_before,
                BreakHint::Column | BreakHint::Always | BreakHint::Page
            ),
            Self::Line(_) => false,
        }
    }

    fn force_col_break_after(&self) -> bool {
        match self {
            Self::Block(b) => matches!(
                b.props.break_after,
                BreakHint::Column | BreakHint::Always | BreakHint::Page
            ),
            Self::Line(_) => false,
        }
    }
}

fn expand_segment_to_units(segment: &[MultiColFlowEntry]) -> Vec<ColUnit> {
    let mut out = Vec::new();
    for entry in segment {
        match entry {
            MultiColFlowEntry::Line(l) => out.push(ColUnit::Line(l.clone())),
            MultiColFlowEntry::Block(b) => {
                if !b.lines.is_empty()
                    && b.children.is_empty()
                    && b.props.break_inside != BreakHint::Avoid
                    && b.lines.len() > 1
                {
                    // Keep individual lines grouped as blocks preserving node id when small,
                    // or break per line respecting `orphans`/`widows` via block units.
                    for (idx, l) in b.lines.iter().enumerate() {
                        let mut single = b.clone();
                        single.lines = vec![LineGroup {
                            y_rel: b.border.top + b.padding.top,
                            height: l.height,
                            runs: l
                                .runs
                                .iter()
                                .map(|r| {
                                    let mut nr = r.clone();
                                    let dy = (b.border.top + b.padding.top) - l.y_rel;
                                    nr.origin.y += dy;
                                    nr.baseline_y += dy;
                                    nr
                                })
                                .collect(),
                        }];
                        if idx > 0 {
                            single.padding.top = 0.0;
                            single.border.top = 0.0;
                            single.props.break_before = BreakHint::Auto;
                        }
                        if idx + 1 < b.lines.len() {
                            single.padding.bottom = 0.0;
                            single.border.bottom = 0.0;
                            single.props.break_after = BreakHint::Auto;
                        }
                        single.size.height = l.height
                            + single.border.top
                            + single.padding.top
                            + single.border.bottom
                            + single.padding.bottom;
                        out.push(ColUnit::Block(single));
                    }
                } else {
                    out.push(ColUnit::Block(b.clone()));
                }
            }
            MultiColFlowEntry::SpanAll(_) => {}
        }
    }
    out
}

fn layout_multicol_segment(
    units: &[ColUnit],
    col_count: usize,
    _col_width: f32,
    _gap: f32,
    max_col_h: f32,
    balance: bool,
    _container_node: NodeId,
) -> (Vec<Vec<ColUnit>>, Vec<ColUnit>, f32) {
    if units.is_empty() {
        return (vec![Vec::new(); col_count], Vec::new(), 0.0);
    }

    let total_h: f32 = units.iter().map(|u| u.height()).sum();
    let max_unit_h: f32 = units.iter().map(|u| u.height()).fold(0.0, f32::max);

    let target_h = if balance {
        // Binary search for minimal balanced column height `<= max_col_h` that fits all units
        // into `<= col_count` columns.
        let mut lo = (total_h / (col_count as f32)).max(max_unit_h);
        let mut hi = total_h.max(lo);
        if pack_into_columns(units, col_count, hi).1.is_empty() {
            for _ in 0..24 {
                let mid = (lo + hi) * 0.5;
                if pack_into_columns(units, col_count, mid).1.is_empty() {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            hi.min(max_col_h)
        } else {
            max_col_h
        }
    } else {
        max_col_h
    };

    let (cols, rem) = pack_into_columns(units, col_count, target_h.max(max_unit_h.min(max_col_h)));
    let used_h = cols
        .iter()
        .map(|col| col.iter().map(|u| u.height()).sum::<f32>())
        .fold(0.0_f32, f32::max);
    (cols, rem, used_h)
}

fn pack_into_columns(
    units: &[ColUnit],
    col_count: usize,
    col_height: f32,
) -> (Vec<Vec<ColUnit>>, Vec<ColUnit>) {
    let mut cols: Vec<Vec<ColUnit>> = vec![Vec::new(); col_count];
    let mut col_heights = vec![0.0_f32; col_count];
    let mut c = 0usize;
    let mut rem = Vec::new();
    let mut overflow = false;

    for u in units {
        if overflow {
            rem.push(u.clone());
            continue;
        }
        if u.force_col_break_before() && !cols[c].is_empty() {
            c += 1;
            if c >= col_count {
                overflow = true;
                rem.push(u.clone());
                continue;
            }
        }
        let uh = u.height();
        while c < col_count && !cols[c].is_empty() && col_heights[c] + uh > col_height + 0.05 {
            c += 1;
        }
        if c >= col_count {
            overflow = true;
            rem.push(u.clone());
            continue;
        }
        col_heights[c] += uh;
        let break_after = u.force_col_break_after();
        cols[c].push(u.clone());
        if break_after {
            c += 1;
        }
    }

    (cols, rem)
}

fn wrap_line_for_col_width(line: &LineGroup, col_width: f32) -> Vec<LineGroup> {
    let total_w: f32 = line.runs.iter().map(|r| r.size.width).sum();
    if total_w <= col_width + 0.5 || line.runs.len() != 1 {
        return vec![line.clone()];
    }
    let r = &line.runs[0];
    let char_count = r.text.chars().count().max(1);
    let char_w = (r.size.width / char_count as f32)
        .max(r.font_size_px * 0.5)
        .max(1.0);
    let max_chars = ((col_width / char_w).floor() as usize).max(1);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_chars = 0usize;
    let mut y = line.y_rel;
    for word in r.text.split_inclusive(' ') {
        let wc = word.chars().count();
        if !cur.is_empty() && cur_chars + wc > max_chars {
            let trimmed = cur.trim_end().to_string();
            let w = trimmed.chars().count() as f32 * char_w;
            out.push(LineGroup {
                y_rel: y,
                height: line.height,
                runs: vec![ExtendedRunPlacement {
                    origin: LayoutPoint { x: r.origin.x, y },
                    size: LayoutSize {
                        width: w,
                        height: line.height,
                    },
                    baseline_y: y + (r.baseline_y - line.y_rel),
                    text: trimmed,
                    ..r.clone()
                }],
            });
            y += line.height;
            cur.clear();
            cur_chars = 0;
        }
        cur.push_str(word);
        cur_chars += wc;
    }
    if !cur.is_empty() {
        let trimmed = cur.trim_end().to_string();
        let w = trimmed.chars().count() as f32 * char_w;
        out.push(LineGroup {
            y_rel: y,
            height: line.height,
            runs: vec![ExtendedRunPlacement {
                origin: LayoutPoint { x: r.origin.x, y },
                size: LayoutSize {
                    width: w,
                    height: line.height,
                },
                baseline_y: y + (r.baseline_y - line.y_rel),
                text: trimmed,
                ..r.clone()
            }],
        });
    }
    if out.is_empty() {
        vec![line.clone()]
    } else {
        out
    }
}

fn reflow_frag_for_col_width(node: &mut FragNode, col_width: f32) {
    if node.size.width > col_width {
        node.size.width = col_width;
        node.content_size.width = (col_width
            - node.border.left
            - node.padding.left
            - node.border.right
            - node.padding.right)
            .max(1.0);
    }
    if !node.lines.is_empty() {
        let mut new_lines = Vec::new();
        let mut cur_y = node.lines[0].y_rel;
        for l in &node.lines {
            for mut wl in wrap_line_for_col_width(l, node.content_size.width.max(1.0)) {
                let dy = cur_y - wl.y_rel;
                wl.y_rel = cur_y;
                for r in &mut wl.runs {
                    r.origin.y += dy;
                    r.baseline_y += dy;
                }
                cur_y += wl.height;
                new_lines.push(wl);
            }
        }
        node.lines = new_lines;
        if let Some(last) = node.lines.last() {
            node.size.height = node.size.height.max(last.y_rel + last.height);
        }
    }
    for c in &mut node.children {
        reflow_frag_for_col_width(c, node.content_size.width.max(1.0));
    }
}

fn wrap_line_as_block(node: NodeId, mut line: LineGroup, width: f32) -> FragNode {
    let shift = line.y_rel;
    line.y_rel = 0.0;
    for r in &mut line.runs {
        r.origin.y -= shift;
        r.baseline_y -= shift;
    }
    let h = line.height;
    FragNode {
        node,
        fc_kind: FormattingContextKind::Block,
        origin: LayoutPoint::default(),
        size: LayoutSize { width, height: h },
        padding: BoxEdges::default(),
        border: BoxEdges::default(),
        margin: BoxEdges::default(),
        content_size: LayoutSize { width, height: h },
        baseline: None,
        lines: vec![line],
        math: Vec::new(),
        children: Vec::new(),
        is_float: false,
        is_table_caption: false,
        is_table_header_group: false,
        is_table_footer_group: false,
        is_table_row_group: false,
        is_table_row: false,
        props: NodeFragmentationProps::default(),
    }
}

fn push_remaining_entry(entry: MultiColFlowEntry, out: &mut Vec<FragNode>, owner: NodeId) {
    match entry {
        MultiColFlowEntry::Line(l) => out.push(wrap_line_as_block(owner, l, 100.0)),
        MultiColFlowEntry::Block(b) | MultiColFlowEntry::SpanAll(b) => out.push(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::DisplayList;

    fn make_box(id: u64, x: f32, y: f32, w: f32, h: f32, fc: FormattingContextKind) -> LayoutBox {
        LayoutBox {
            node: NodeId(id),
            fc_kind: fc,
            border_box: LayoutRect::new(x, y, w, h),
            padding: BoxEdges::default(),
            border: BoxEdges::default(),
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: w,
                height: h,
            },
            baseline: None,
            children: Vec::new(),
        }
    }

    fn make_lines(node: u64, count: usize, line_h: f32) -> Vec<ExtendedRunPlacement> {
        (0..count)
            .map(|i| ExtendedRunPlacement {
                node: NodeId(node),
                origin: LayoutPoint {
                    x: 0.0,
                    y: (i as f32) * line_h,
                },
                size: LayoutSize {
                    width: 120.0,
                    height: line_h,
                },
                baseline_y: (i as f32) * line_h + 12.0,
                text: format!("Line {}", i + 1),
                font_size_px: 14.0,
                color: RgbaColor::BLACK,
                bidi_level: 0,
                vertical: false,
            })
            .collect()
    }

    #[test]
    fn widow_and_orphan_redistribution_across_pages() {
        // Page content height = 100px.
        // Block 1 takes 60px. Block 2 has 4 lines * 20px = 80px.
        // Remaining on page 1 is 40px (2 lines fit, 2 lines left -> satisfies orphans=2, widows=2).
        // Now set widows=3 on Block 2: 2 lines left < 3, so desired_split = 4 - 3 = 1 < orphans=2 -> pushes entire Block 2 to page 2!
        let mut root = make_box(1, 0.0, 0.0, 400.0, 140.0, FormattingContextKind::Block);
        let b1 = make_box(2, 0.0, 0.0, 400.0, 60.0, FormattingContextKind::Block);
        let b2 = make_box(3, 0.0, 60.0, 400.0, 80.0, FormattingContextKind::Block);
        root.children = vec![b1, b2];

        let mut runs_by_container = BTreeMap::new();
        runs_by_container.insert(NodeId(3), make_lines(3, 4, 20.0));

        let output = ExtendedLayoutOutput {
            root_box: root,
            runs_by_container,
            math_items: Vec::new(),
            display_list: DisplayList::default(),
        };

        let mut frag_map = FragmentationStyleMap::new();
        frag_map.insert(
            NodeId(3),
            NodeFragmentationProps {
                widows: 3,
                orphans: 2,
                ..Default::default()
            },
        );
        let sheet = PageStyleSheet::parse_from_strs(&["@page { size: 400px 100px; margin: 0; }"]);
        let paginated = paginate_layout(
            &output,
            None,
            None,
            &ExtendedStyleMap::new(),
            &frag_map,
            &sheet,
            &PaginateOptions::default(),
        );
        assert_eq!(paginated.pages.len(), 2);
        // Page 1 should only have Block 1 (NodeId(2)), NOT Block 2!
        assert_eq!(paginated.pages[0].root_fragment.children.len(), 1);
        assert_eq!(paginated.pages[0].root_fragment.children[0].node, NodeId(2));
        // Page 2 has all 4 lines of Block 2
        assert_eq!(
            paginated.pages[1]
                .runs_by_container
                .get(&NodeId(3))
                .map_or(0, Vec::len),
            4
        );

        // Now test widows=2, orphans=2 with 5 lines (total 100px), Block 1 = 20px -> 4 lines fit (80px), 1 line left (< widows=2).
        // Pull split back to 5 - 2 = 3 lines on page 1, 2 lines on page 2!
        let mut output2 = output;
        output2.root_box.children[0].border_box.size.height = 20.0;
        output2.root_box.children[1].border_box.origin.y = 20.0;
        output2.root_box.children[1].border_box.size.height = 100.0;
        output2
            .runs_by_container
            .insert(NodeId(3), make_lines(3, 5, 20.0));
        frag_map.get(NodeId(3));
        let mut frag_map2 = FragmentationStyleMap::new();
        frag_map2.insert(
            NodeId(3),
            NodeFragmentationProps {
                widows: 2,
                orphans: 2,
                ..Default::default()
            },
        );
        let paginated2 = paginate_layout(
            &output2,
            None,
            None,
            &ExtendedStyleMap::new(),
            &frag_map2,
            &sheet,
            &PaginateOptions::default(),
        );
        assert_eq!(paginated2.pages.len(), 2);
        assert_eq!(paginated2.pages[0].runs_by_container[&NodeId(3)].len(), 3);
        assert_eq!(paginated2.pages[1].runs_by_container[&NodeId(3)].len(), 2);
    }

    #[test]
    fn break_inside_avoid_and_keep_with_next_push_blocks() {
        let mut root = make_box(1, 0.0, 0.0, 300.0, 150.0, FormattingContextKind::Block);
        let b1 = make_box(2, 0.0, 0.0, 300.0, 60.0, FormattingContextKind::Block);
        let heading = make_box(3, 0.0, 60.0, 300.0, 30.0, FormattingContextKind::Block);
        let para = make_box(4, 0.0, 90.0, 300.0, 60.0, FormattingContextKind::Block);
        root.children = vec![b1, heading, para];

        let mut runs = BTreeMap::new();
        runs.insert(NodeId(4), make_lines(4, 3, 20.0));
        let output = ExtendedLayoutOutput {
            root_box: root,
            runs_by_container: runs,
            math_items: Vec::new(),
            display_list: DisplayList::default(),
        };

        let mut frag_map = FragmentationStyleMap::new();
        // `heading` has `break-after: avoid` (`keep-with-next`); `para` has `orphans: 2` (40px min head).
        // After `b1` (60px), only 40px remains on a 100px page -> `heading` (30px) + `para` head (40px) = 70px > 40px,
        // so both `heading` and `para` must move to page 2!
        frag_map.insert(
            NodeId(3),
            NodeFragmentationProps {
                break_after: BreakHint::Avoid,
                ..Default::default()
            },
        );
        frag_map.insert(
            NodeId(4),
            NodeFragmentationProps {
                break_inside: BreakHint::Avoid,
                ..Default::default()
            },
        );

        let sheet = PageStyleSheet::parse_from_strs(&["@page { size: 300px 100px; margin: 0; }"]);
        let paginated = paginate_layout(
            &output,
            None,
            None,
            &ExtendedStyleMap::new(),
            &frag_map,
            &sheet,
            &PaginateOptions::default(),
        );
        assert_eq!(paginated.pages.len(), 2);
        assert_eq!(paginated.pages[0].root_fragment.children.len(), 1);
        assert_eq!(paginated.pages[1].root_fragment.children.len(), 2);
        assert_eq!(paginated.pages[1].root_fragment.children[0].node, NodeId(3));
        assert_eq!(paginated.pages[1].root_fragment.children[1].node, NodeId(4));
    }

    #[test]
    fn table_splits_with_repeating_thead_and_tfoot() {
        let mut root = make_box(1, 0.0, 0.0, 400.0, 200.0, FormattingContextKind::Block);
        let mut table = make_box(10, 0.0, 0.0, 400.0, 200.0, FormattingContextKind::Table);
        let thead = make_box(11, 0.0, 0.0, 400.0, 20.0, FormattingContextKind::Block);
        let r1 = make_box(12, 0.0, 20.0, 400.0, 35.0, FormattingContextKind::Block);
        let r2 = make_box(13, 0.0, 55.0, 400.0, 35.0, FormattingContextKind::Block);
        let r3 = make_box(14, 0.0, 90.0, 400.0, 35.0, FormattingContextKind::Block);
        let tfoot = make_box(15, 0.0, 125.0, 400.0, 20.0, FormattingContextKind::Block);
        table.children = vec![thead, r1, r2, r3, tfoot];
        root.children = vec![table];

        let mut runs = BTreeMap::new();
        runs.insert(NodeId(11), make_lines(11, 1, 20.0));
        runs.insert(NodeId(15), make_lines(15, 1, 20.0));

        let output = ExtendedLayoutOutput {
            root_box: root,
            runs_by_container: runs,
            math_items: Vec::new(),
            display_list: DisplayList::default(),
        };

        let mut ext = ExtendedStyleMap::new();
        let p_head = layout_floats_tables::ExtendedNodeProps {
            is_table_header_group: true,
            ..Default::default()
        };
        ext.insert(NodeId(11), p_head);
        let p_foot = layout_floats_tables::ExtendedNodeProps {
            is_table_footer_group: true,
            ..Default::default()
        };
        ext.insert(NodeId(15), p_foot);

        // Page height = 110px: overhead = 20 (thead) + 20 (tfoot) = 40px -> 70px for body rows -> fits r1 + r2 (70px), pushes r3 to page 2!
        let sheet = PageStyleSheet::parse_from_strs(&["@page { size: 400px 110px; margin: 0; }"]);
        let paginated = paginate_layout(
            &output,
            None,
            None,
            &ext,
            &FragmentationStyleMap::new(),
            &sheet,
            &PaginateOptions::default(),
        );
        assert_eq!(paginated.pages.len(), 2);

        let t_p1 = &paginated.pages[0].root_fragment.children[0];
        let t_p2 = &paginated.pages[1].root_fragment.children[0];
        // Page 1 table: thead (11), r1 (12), r2 (13), tfoot (15)
        let ids_p1: Vec<u64> = t_p1.children.iter().map(|c| c.node.0).collect();
        assert_eq!(ids_p1, vec![11, 12, 13, 15]);
        // Page 2 table: thead (11), r3 (14), tfoot (15)
        let ids_p2: Vec<u64> = t_p2.children.iter().map(|c| c.node.0).collect();
        assert_eq!(ids_p2, vec![11, 14, 15]);
    }

    #[test]
    fn multicol_balancing_column_span_all_and_float_slicing() {
        // Test 1: 3-column balancing + column-span: all interruption
        let mut root = make_box(1, 0.0, 0.0, 640.0, 400.0, FormattingContextKind::Block);
        let mut cols = make_box(20, 0.0, 0.0, 640.0, 300.0, FormattingContextKind::Block);
        let span_title = make_box(21, 0.0, 0.0, 640.0, 30.0, FormattingContextKind::Block);
        let b1 = make_box(22, 0.0, 30.0, 200.0, 40.0, FormattingContextKind::Block);
        let b2 = make_box(23, 0.0, 70.0, 200.0, 40.0, FormattingContextKind::Block);
        let b3 = make_box(24, 0.0, 110.0, 200.0, 40.0, FormattingContextKind::Block);
        let b4 = make_box(25, 0.0, 150.0, 200.0, 40.0, FormattingContextKind::Block);
        let b5 = make_box(26, 0.0, 190.0, 200.0, 40.0, FormattingContextKind::Block);
        let b6 = make_box(27, 0.0, 230.0, 200.0, 40.0, FormattingContextKind::Block);
        cols.children = vec![span_title, b1, b2, b3, b4, b5, b6];
        root.children = vec![cols];

        let output = ExtendedLayoutOutput {
            root_box: root,
            runs_by_container: BTreeMap::new(),
            math_items: Vec::new(),
            display_list: DisplayList::default(),
        };

        let mut frag_map = FragmentationStyleMap::new();
        frag_map.insert(
            NodeId(20),
            NodeFragmentationProps {
                column_count: Some(3),
                column_gap: Some(20.0),
                column_fill: ColumnFillMode::Balance,
                column_rule_visible: true,
                column_rule_width: 2.0,
                ..Default::default()
            },
        );
        frag_map.insert(
            NodeId(21),
            NodeFragmentationProps {
                column_span: ColumnSpanMode::All,
                ..Default::default()
            },
        );

        let sheet = PageStyleSheet::parse_from_strs(&["@page { size: 640px 400px; margin: 0; }"]);
        let paginated = paginate_layout(
            &output,
            None,
            None,
            &ExtendedStyleMap::new(),
            &frag_map,
            &sheet,
            &PaginateOptions::default(),
        );
        assert_eq!(paginated.pages.len(), 1);
        let cols_frag = &paginated.pages[0].root_fragment.children[0];
        // Span-all title at (0, 0), width 640; then 6 blocks of 40px balanced across 3 cols -> 80px tall (2 blocks per column)!
        assert_eq!(cols_frag.children[0].border_box.size.width, 640.0);
        assert_eq!(cols_frag.children[1].border_box.origin.x, 0.0);
        assert_eq!(cols_frag.children[1].border_box.origin.y, 30.0);
        assert_eq!(cols_frag.children[3].border_box.origin.x, 220.0);
        assert_eq!(cols_frag.children[3].border_box.origin.y, 30.0);
        assert_eq!(cols_frag.children[5].border_box.origin.x, 440.0);
        assert_eq!(cols_frag.children[5].border_box.origin.y, 30.0);
        // 2 column rules between 3 populated columns
        assert_eq!(paginated.pages[0].column_rules.len(), 2);

        // Test 2: Vertical float slicing + footnote reservation
        let mut tree = dom_core::parse_html_document(
            "<!doctype html><html><head><style>.fl{float:right;}</style></head><body><div class='fl'></div></body></html>",
        );
        let mut host = DocumentStyleHost::new();
        host.resolve_styles(&mut tree, &[]);
        let fl_id = css_selectors::query_selector_all_document(
            &tree,
            &css_selectors::parse_selector_list(".fl").unwrap(),
            &css_selectors::MatchContext::new(),
        )[0];

        let mut root2 = make_box(1, 0.0, 0.0, 400.0, 200.0, FormattingContextKind::Block);
        let float_box = make_box(
            fl_id.0,
            250.0,
            20.0,
            120.0,
            130.0,
            FormattingContextKind::Block,
        );
        let footnote = make_box(999, 0.0, 10.0, 400.0, 20.0, FormattingContextKind::Block);
        root2.children = vec![float_box, footnote];
        let output2 = ExtendedLayoutOutput {
            root_box: root2,
            runs_by_container: BTreeMap::new(),
            math_items: Vec::new(),
            display_list: DisplayList::default(),
        };
        let mut frag_map2 = FragmentationStyleMap::new();
        frag_map2.insert(
            NodeId(999),
            NodeFragmentationProps {
                is_footnote: true,
                ..Default::default()
            },
        );
        let sheet2 = PageStyleSheet::parse_from_strs(&["@page { size: 400px 100px; margin: 0; }"]);
        let paginated2 = paginate_layout(
            &output2,
            Some(&tree),
            Some(&host),
            &ExtendedStyleMap::new(),
            &frag_map2,
            &sheet2,
            &PaginateOptions::default(),
        );
        // Footnote (20px) + separator gap (10px) reserves 30px at bottom -> body avail = 70px -> float (starts at y=20, height=130) slices at height=50px on page 1 and 80px on page 2!
        assert_eq!(paginated2.pages.len(), 2);
        assert_eq!(paginated2.pages[0].footnote_boxes.len(), 1);
        assert!(paginated2.pages[0].footnote_separator_y.is_some());
        let f_p1 = &paginated2.pages[0].root_fragment.children[0];
        let f_p2 = &paginated2.pages[1].root_fragment.children[0];
        assert!((f_p1.border_box.size.height - 50.0).abs() < 0.01);
        assert!((f_p2.border_box.size.height - 80.0).abs() < 0.01);
    }

    #[test]
    fn break_before_left_inserts_blank_page_and_switches_named_page() {
        let mut root = make_box(1, 0.0, 0.0, 300.0, 120.0, FormattingContextKind::Block);
        let b1 = make_box(2, 0.0, 0.0, 300.0, 40.0, FormattingContextKind::Block);
        let b2 = make_box(3, 0.0, 40.0, 300.0, 40.0, FormattingContextKind::Block);
        root.children = vec![b1, b2];

        let output = ExtendedLayoutOutput {
            root_box: root,
            runs_by_container: BTreeMap::new(),
            math_items: Vec::new(),
            display_list: DisplayList::default(),
        };
        let mut frag_map = FragmentationStyleMap::new();
        // Page 0 is `:right` in LTR. `break-before: right` on `b2` forces page 1 (`:left`)
        // to be emitted as a blank page so `b2` lands on page 2 (`:right`) with named page `appendix`!
        frag_map.insert(
            NodeId(3),
            NodeFragmentationProps {
                break_before: BreakHint::Right,
                page: Some("appendix".to_string()),
                ..Default::default()
            },
        );
        let sheet = PageStyleSheet::parse_from_strs(&[
            "@page { size: 300px 200px; margin: 10px; }",
            "@page appendix { size: 420px 200px; margin: 10px; }",
        ]);
        let paginated = paginate_layout(
            &output,
            None,
            None,
            &ExtendedStyleMap::new(),
            &frag_map,
            &sheet,
            &PaginateOptions::default(),
        );
        assert_eq!(paginated.pages.len(), 3);
        assert!(!paginated.pages[0].is_blank);
        assert!(paginated.pages[1].is_blank);
        assert!(!paginated.pages[2].is_blank);
        assert_eq!(paginated.pages[2].page_name.as_deref(), Some("appendix"));
        assert!((paginated.pages[2].page_box.page_size.width - 420.0).abs() < 0.01);
    }
}
