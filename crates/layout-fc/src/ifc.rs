use crate::text::{TextMeasurer, normalize_whitespace};
use crate::types::{
    AvailableSpace, BoxEdges, DisplayMode, ExclusionSpace, FormattingContextKind,
    InlineRunPlacement, LayoutBox, LayoutPoint, LayoutRect, LayoutSize, LayoutTreeModel,
    PositionMode, TextAlignMode, TextDirection, TextLayoutStyle, WhiteSpaceMode,
    box_edges_from_f32, edges_horizontal_sum, edges_vertical_sum,
};
use browser_abi::dom::NodeId;

/// Result of laying out an Inline Formatting Context (IFC) sequence.
#[derive(Clone, Debug, Default)]
pub struct IfcLayoutResult {
    pub size: LayoutSize,
    pub first_baseline: Option<f32>,
    pub child_boxes: Vec<LayoutBox>,
    pub inline_runs: Vec<InlineRunPlacement>,
}

/// Callback for laying out atomic inline-level boxes (`inline-block`, `inline-flex`, `inline-grid`, replaced).
pub trait InlineBoxLayouter {
    fn layout_inline_atomic(&mut self, node: NodeId, available_width: f32) -> LayoutBox;
}

enum InlineAtom {
    TextToken {
        node: NodeId,
        text: String,
        is_whitespace: bool,
        is_newline: bool,
        width: f32,
        line_height: f32,
        ascent: f32,
        font_size_px: f32,
        can_wrap: bool,
    },
    InlineBox {
        layout_box: LayoutBox,
        margin_left: f32,
        margin_right: f32,
        margin_top: f32,
        margin_bottom: f32,
    },
}

enum LineSlot {
    Text {
        node: NodeId,
        text: String,
        width: f32,
        line_height: f32,
        ascent: f32,
        font_size_px: f32,
    },
    Box {
        layout_box: LayoutBox,
        margin_left: f32,
        margin_right: f32,
        margin_top: f32,
        margin_bottom: f32,
    },
}

fn collect_inline_atoms<M: LayoutTreeModel, T: TextMeasurer, B: InlineBoxLayouter>(
    model: &M,
    measurer: &mut T,
    box_layouter: &mut B,
    nodes: &[NodeId],
    inherited_text: &TextLayoutStyle,
    containing_width: f32,
    out: &mut Vec<InlineAtom>,
) {
    for &node in nodes {
        if let Some(raw_text) = model.text_content(node) {
            push_text_atoms(node, raw_text, inherited_text, measurer, out);
            continue;
        }

        let style = model.layout_style(node);
        if style.display == DisplayMode::None
            || matches!(style.position, PositionMode::Absolute | PositionMode::Fixed)
        {
            continue;
        }

        if matches!(
            style.display,
            DisplayMode::InlineBlock | DisplayMode::InlineFlex | DisplayMode::InlineGrid
        ) || model.intrinsic_replaced_size(node).is_some()
        {
            let layout_box = box_layouter.layout_inline_atomic(node, containing_width);
            let m = layout_box.margin;
            out.push(InlineAtom::InlineBox {
                layout_box,
                margin_left: m.left,
                margin_right: m.right,
                margin_top: m.top,
                margin_bottom: m.bottom,
            });
            continue;
        }

        // `DisplayMode::Inline` or `DisplayMode::Contents`: recurse with this element's text style
        let children = model.children(node);
        collect_inline_atoms(
            model,
            measurer,
            box_layouter,
            children,
            &style.text,
            containing_width,
            out,
        );
    }
}

fn push_text_atoms<T: TextMeasurer>(
    node: NodeId,
    raw_text: &str,
    style: &TextLayoutStyle,
    measurer: &mut T,
    out: &mut Vec<InlineAtom>,
) {
    let normalized = normalize_whitespace(raw_text, style.white_space);
    if normalized.is_empty() {
        return;
    }

    let font_size_px = style.font_size_px.max(1.0);
    let line_height = style.line_height_px.max(font_size_px);
    let ascent = font_size_px * 0.8;
    let can_wrap = !matches!(
        style.white_space,
        WhiteSpaceMode::Nowrap | WhiteSpaceMode::Pre
    );

    // Split into lines on '\n', then into word / space tokens.
    let segments: Vec<&str> = normalized.split('\n').collect();
    for (seg_idx, seg) in segments.iter().enumerate() {
        if seg_idx > 0 {
            out.push(InlineAtom::TextToken {
                node,
                text: String::new(),
                is_whitespace: true,
                is_newline: true,
                width: 0.0,
                line_height,
                ascent,
                font_size_px,
                can_wrap,
            });
        }
        for tok in split_tokens(seg) {
            let is_ws = tok.chars().all(|c| c == ' ' || c == '\t');
            let width = measurer.measure_advance(tok, style);
            out.push(InlineAtom::TextToken {
                node,
                text: tok.to_string(),
                is_whitespace: is_ws,
                is_newline: false,
                width,
                line_height,
                ascent,
                font_size_px,
                can_wrap,
            });
        }
    }
}

fn split_tokens(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut prev_ws: Option<bool> = None;
    for (idx, ch) in s.char_indices() {
        let is_ws = ch == ' ' || ch == '\t';
        if let Some(pw) = prev_ws
            && pw != is_ws
        {
            out.push(&s[start..idx]);
            start = idx;
        }
        prev_ws = Some(is_ws);
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Lays out an inline formatting context across `nodes` starting at `start_y` inside `containing_width`,
/// wrapping lines around floats recorded in `exclusions`.
#[allow(clippy::too_many_arguments)]
pub fn layout_ifc_sequence<M: LayoutTreeModel, T: TextMeasurer, B: InlineBoxLayouter>(
    model: &M,
    measurer: &mut T,
    box_layouter: &mut B,
    container_style: &TextLayoutStyle,
    nodes: &[NodeId],
    containing_width: f32,
    start_y: f32,
    exclusions: &dyn ExclusionSpace,
) -> IfcLayoutResult {
    let mut atoms = Vec::new();
    collect_inline_atoms(
        model,
        measurer,
        box_layouter,
        nodes,
        container_style,
        containing_width,
        &mut atoms,
    );

    if atoms.is_empty() {
        return IfcLayoutResult::default();
    }

    let default_line_h = container_style
        .line_height_px
        .max(container_style.font_size_px.max(1.0));
    let mut cursor_y = start_y;
    let mut line_slots: Vec<LineSlot> = Vec::new();
    let mut cur_line_w = 0.0_f32;
    let mut max_extent_w = 0.0_f32;
    let mut first_baseline: Option<f32> = None;
    let mut child_boxes: Vec<LayoutBox> = Vec::new();
    let mut inline_runs: Vec<InlineRunPlacement> = Vec::new();

    let (mut band_x, mut band_w) =
        exclusions.available_band(cursor_y, default_line_h, containing_width);

    let flush_line = |slots: &mut Vec<LineSlot>,
                      y: f32,
                      bx: f32,
                      bw: f32,
                      first_base: &mut Option<f32>,
                      out_boxes: &mut Vec<LayoutBox>,
                      out_runs: &mut Vec<InlineRunPlacement>,
                      max_w: &mut f32|
     -> f32 {
        // Trim trailing whitespace-only text tokens from line end
        while let Some(LineSlot::Text { text, .. }) = slots.last() {
            if text.chars().all(|c| c == ' ' || c == '\t') {
                slots.pop();
            } else {
                break;
            }
        }
        if slots.is_empty() {
            return default_line_h;
        }

        let mut total_w = 0.0_f32;
        let mut max_ascent = 0.0_f32;
        let mut max_descent = 0.0_f32;
        let mut line_h = default_line_h;

        for slot in slots.iter() {
            match slot {
                LineSlot::Text {
                    width,
                    line_height,
                    ascent,
                    ..
                } => {
                    total_w += *width;
                    line_h = line_h.max(*line_height);
                    let half_leading = ((*line_height - *ascent * 1.25) * 0.5).max(0.0);
                    max_ascent = max_ascent.max(*ascent + half_leading);
                    max_descent = max_descent.max((*line_height - *ascent - half_leading).max(0.0));
                }
                LineSlot::Box {
                    layout_box,
                    margin_left,
                    margin_right,
                    margin_top,
                    margin_bottom,
                } => {
                    total_w += layout_box.border_box.size.width + *margin_left + *margin_right;
                    let outer_h = layout_box.border_box.size.height + *margin_top + *margin_bottom;
                    let box_base = layout_box
                        .baseline
                        .map(|b| b + *margin_top)
                        .unwrap_or(outer_h);
                    max_ascent = max_ascent.max(box_base);
                    max_descent = max_descent.max((outer_h - box_base).max(0.0));
                    line_h = line_h.max(outer_h);
                }
            }
        }

        line_h = line_h.max(max_ascent + max_descent);
        let line_baseline = max_ascent.max(line_h * 0.8).min(line_h);
        if first_base.is_none() {
            *first_base = Some((y - start_y) + line_baseline);
        }

        *max_w = max_w.max(total_w);

        let extra = (bw - total_w).max(0.0);
        let align_offset = match (container_style.text_align, container_style.direction) {
            (TextAlignMode::Center, _) => extra * 0.5,
            (TextAlignMode::Right, _)
            | (TextAlignMode::End, TextDirection::Ltr)
            | (TextAlignMode::Start | TextAlignMode::MatchParent, TextDirection::Rtl) => extra,
            _ => 0.0,
        };

        let mut x = bx + align_offset;
        for slot in slots.drain(..) {
            match slot {
                LineSlot::Text {
                    node,
                    text,
                    width,
                    font_size_px,
                    ..
                } => {
                    let baseline_y = y + line_baseline;
                    // Coalesce consecutive runs for the same node on the same line
                    if let Some(prev) = out_runs.last_mut()
                        && prev.node == node
                        && (prev.origin.y - baseline_y).abs() < 0.01
                    {
                        prev.text.push_str(&text);
                    } else if !text.is_empty() {
                        out_runs.push(InlineRunPlacement {
                            node,
                            origin: LayoutPoint { x, y: baseline_y },
                            text,
                            font_size_px,
                        });
                    }
                    x += width;
                }
                LineSlot::Box {
                    mut layout_box,
                    margin_left,
                    margin_right,
                    margin_top,
                    ..
                } => {
                    let box_ascent = layout_box
                        .baseline
                        .unwrap_or(layout_box.border_box.size.height);
                    layout_box.border_box.origin = LayoutPoint {
                        x: x + margin_left,
                        y: y + line_baseline - box_ascent + margin_top,
                    };
                    x += layout_box.border_box.size.width + margin_left + margin_right;
                    out_boxes.push(layout_box);
                }
            }
        }
        line_h
    };

    for atom in atoms {
        match atom {
            InlineAtom::TextToken {
                node,
                text,
                is_whitespace,
                is_newline,
                width,
                line_height,
                ascent,
                font_size_px,
                can_wrap,
            } => {
                if is_newline {
                    let h = flush_line(
                        &mut line_slots,
                        cursor_y,
                        band_x,
                        band_w,
                        &mut first_baseline,
                        &mut child_boxes,
                        &mut inline_runs,
                        &mut max_extent_w,
                    );
                    cursor_y += h;
                    cur_line_w = 0.0;
                    (band_x, band_w) =
                        exclusions.available_band(cursor_y, default_line_h, containing_width);
                    continue;
                }

                // Skip leading collapsible space at start of line
                if line_slots.is_empty() && is_whitespace && can_wrap {
                    continue;
                }

                if can_wrap
                    && !is_whitespace
                    && !line_slots.is_empty()
                    && cur_line_w + width > band_w + 0.01
                {
                    let h = flush_line(
                        &mut line_slots,
                        cursor_y,
                        band_x,
                        band_w,
                        &mut first_baseline,
                        &mut child_boxes,
                        &mut inline_runs,
                        &mut max_extent_w,
                    );
                    cursor_y += h;
                    cur_line_w = 0.0;
                    (band_x, band_w) =
                        exclusions.available_band(cursor_y, line_height, containing_width);
                }

                // If line is empty and item doesn't fit in narrowed float band, step down past floats
                if can_wrap
                    && line_slots.is_empty()
                    && width > band_w + 0.01
                    && band_w + 0.01 < containing_width
                {
                    let mut steps = 0usize;
                    while width > band_w + 0.01 && band_w + 0.01 < containing_width && steps < 256 {
                        cursor_y += default_line_h.max(1.0);
                        (band_x, band_w) =
                            exclusions.available_band(cursor_y, line_height, containing_width);
                        steps += 1;
                    }
                }

                cur_line_w += width;
                line_slots.push(LineSlot::Text {
                    node,
                    text,
                    width,
                    line_height,
                    ascent,
                    font_size_px,
                });
            }
            InlineAtom::InlineBox {
                layout_box,
                margin_left,
                margin_right,
                margin_top,
                margin_bottom,
            } => {
                let outer_w = layout_box.border_box.size.width + margin_left + margin_right;
                let outer_h = layout_box.border_box.size.height + margin_top + margin_bottom;
                if !line_slots.is_empty() && cur_line_w + outer_w > band_w + 0.01 {
                    let h = flush_line(
                        &mut line_slots,
                        cursor_y,
                        band_x,
                        band_w,
                        &mut first_baseline,
                        &mut child_boxes,
                        &mut inline_runs,
                        &mut max_extent_w,
                    );
                    cursor_y += h;
                    cur_line_w = 0.0;
                    (band_x, band_w) = exclusions.available_band(
                        cursor_y,
                        outer_h.max(default_line_h),
                        containing_width,
                    );
                }
                if line_slots.is_empty()
                    && outer_w > band_w + 0.01
                    && band_w + 0.01 < containing_width
                {
                    let mut steps = 0usize;
                    while outer_w > band_w + 0.01 && band_w + 0.01 < containing_width && steps < 256
                    {
                        cursor_y += default_line_h.max(1.0);
                        (band_x, band_w) = exclusions.available_band(
                            cursor_y,
                            outer_h.max(default_line_h),
                            containing_width,
                        );
                        steps += 1;
                    }
                }
                cur_line_w += outer_w;
                line_slots.push(LineSlot::Box {
                    layout_box,
                    margin_left,
                    margin_right,
                    margin_top,
                    margin_bottom,
                });
            }
        }
    }

    if !line_slots.is_empty() {
        let h = flush_line(
            &mut line_slots,
            cursor_y,
            band_x,
            band_w,
            &mut first_baseline,
            &mut child_boxes,
            &mut inline_runs,
            &mut max_extent_w,
        );
        cursor_y += h;
    }

    IfcLayoutResult {
        size: LayoutSize {
            width: max_extent_w,
            height: (cursor_y - start_y).max(0.0),
        },
        first_baseline,
        child_boxes,
        inline_runs,
    }
}

/// Standalone `FormattingContext::layout_ifc` helper for a node acting as an IFC container.
pub fn layout_ifc_container<M: LayoutTreeModel, T: TextMeasurer, B: InlineBoxLayouter>(
    model: &M,
    measurer: &mut T,
    box_layouter: &mut B,
    node: NodeId,
    available: (AvailableSpace, AvailableSpace),
    exclusions: &dyn ExclusionSpace,
) -> (LayoutBox, Vec<InlineRunPlacement>) {
    let style = model.layout_style(node);
    let padding = box_edges_from_f32(style.padding);
    let border = box_edges_from_f32(style.border_width);
    let avail_w = match available.0 {
        AvailableSpace::Definite(w) => {
            (w - edges_horizontal_sum(padding) - edges_horizontal_sum(border)).max(0.0)
        }
        AvailableSpace::MinContent => 0.0,
        AvailableSpace::MaxContent => f32::MAX / 4.0,
    };

    let children = model.children(node);
    let res = if children.is_empty() && model.text_content(node).is_some() {
        layout_ifc_sequence(
            model,
            measurer,
            box_layouter,
            &style.text,
            &[node],
            avail_w,
            0.0,
            exclusions,
        )
    } else {
        layout_ifc_sequence(
            model,
            measurer,
            box_layouter,
            &style.text,
            children,
            avail_w,
            0.0,
            exclusions,
        )
    };

    let content_w = match available.0 {
        AvailableSpace::Definite(w) => {
            (w - edges_horizontal_sum(padding) - edges_horizontal_sum(border)).max(0.0)
        }
        AvailableSpace::MinContent | AvailableSpace::MaxContent => res.size.width,
    };
    let content_h = match available.1 {
        AvailableSpace::Definite(h) => {
            (h - edges_vertical_sum(padding) - edges_vertical_sum(border)).max(0.0)
        }
        AvailableSpace::MinContent | AvailableSpace::MaxContent => res.size.height,
    };

    let border_w = content_w + edges_horizontal_sum(padding) + edges_horizontal_sum(border);
    let border_h = content_h + edges_vertical_sum(padding) + edges_vertical_sum(border);
    let off_x = padding.left + border.left;
    let off_y = padding.top + border.top;

    let mut runs = res.inline_runs;
    for r in &mut runs {
        r.origin.x += off_x;
        r.origin.y += off_y;
    }
    let mut boxes = res.child_boxes;
    for b in &mut boxes {
        b.border_box.origin.x += off_x;
        b.border_box.origin.y += off_y;
    }

    (
        LayoutBox {
            node,
            fc_kind: FormattingContextKind::Inline,
            border_box: LayoutRect::new(0.0, 0.0, border_w, border_h),
            padding,
            border,
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: content_w,
                height: content_h,
            },
            baseline: res.first_baseline.map(|b| b + off_y),
            children: boxes,
        },
        runs,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bfc::BfcExclusionSpace;
    use crate::text::DeterministicTestMeasurer;
    use crate::types::{FloatExclusion, FloatMode, LayoutStyleInput, LengthPercentageAuto};
    use std::collections::BTreeMap;

    struct InlineTestTree {
        children: BTreeMap<NodeId, Vec<NodeId>>,
        styles: BTreeMap<NodeId, LayoutStyleInput>,
        texts: BTreeMap<NodeId, String>,
        default_style: LayoutStyleInput,
    }

    impl InlineTestTree {
        fn new() -> Self {
            Self {
                children: BTreeMap::new(),
                styles: BTreeMap::new(),
                texts: BTreeMap::new(),
                default_style: LayoutStyleInput::default(),
            }
        }
    }

    impl LayoutTreeModel for InlineTestTree {
        fn children(&self, node: NodeId) -> &[NodeId] {
            self.children.get(&node).map(Vec::as_slice).unwrap_or(&[])
        }

        fn layout_style(&self, node: NodeId) -> &LayoutStyleInput {
            self.styles.get(&node).unwrap_or(&self.default_style)
        }

        fn text_content(&self, node: NodeId) -> Option<&str> {
            self.texts.get(&node).map(String::as_str)
        }

        fn intrinsic_replaced_size(&self, _node: NodeId) -> Option<LayoutSize> {
            None
        }
    }

    struct DummyBoxLayouter<'a>(&'a InlineTestTree);

    impl<'a> InlineBoxLayouter for DummyBoxLayouter<'a> {
        fn layout_inline_atomic(&mut self, node: NodeId, _available_width: f32) -> LayoutBox {
            let st = self.0.layout_style(node);
            let w = match st.width {
                LengthPercentageAuto::Px(px) => px,
                _ => 40.0,
            };
            let h = match st.height {
                LengthPercentageAuto::Px(px) => px,
                _ => 24.0,
            };
            LayoutBox {
                node,
                fc_kind: FormattingContextKind::Block,
                border_box: LayoutRect::new(0.0, 0.0, w, h),
                padding: BoxEdges::default(),
                border: BoxEdges::default(),
                margin: BoxEdges::default(),
                content_size: LayoutSize {
                    width: w,
                    height: h,
                },
                baseline: Some(h),
                children: Vec::new(),
            }
        }
    }

    #[test]
    fn ifc_wraps_around_float_exclusion_band() {
        let mut tree = InlineTestTree::new();
        let para = NodeId(1);
        let text = NodeId(2);
        tree.children.insert(para, vec![text]);
        tree.texts
            .insert(text, "alpha beta gamma delta".to_string());

        let mut p_style = LayoutStyleInput::default();
        p_style.text.font_size_px = 10.0; // char = 6px
        p_style.text.line_height_px = 15.0;
        tree.styles.insert(para, p_style);

        let mut excl = BfcExclusionSpace::new();
        // Left float occupying x=[0..100], y=[0..15] -> line 1 at y=0 has band x=100, w=100
        // Line 2 at y=15 has full width x=0, w=200
        excl.insert_float(FloatExclusion {
            side: FloatMode::Left,
            rect: LayoutRect::new(0.0, 0.0, 100.0, 15.0),
            margin_box: LayoutRect::new(0.0, 0.0, 100.0, 15.0),
        });

        let mut measurer = DeterministicTestMeasurer::new();
        let mut box_layouter = DummyBoxLayouter(&tree);
        let (lbox, runs) = layout_ifc_container(
            &tree,
            &mut measurer,
            &mut box_layouter,
            para,
            (AvailableSpace::Definite(200.0), AvailableSpace::MaxContent),
            &excl,
        );

        assert_eq!(runs.len(), 2);
        // Line 1 starts at x=100 (to the right of float)
        assert_eq!(runs[0].origin.x, 100.0);
        // Line 2 starts at x=0 (below float)
        assert_eq!(runs[1].origin.x, 0.0);
        assert!(lbox.content_size.height >= 30.0);
    }

    #[test]
    fn ifc_inline_block_baseline_alignment() {
        let mut tree = InlineTestTree::new();
        let para = NodeId(1);
        let t1 = NodeId(2);
        let ib = NodeId(3);
        tree.children.insert(para, vec![t1, ib]);
        tree.texts.insert(t1, "Hi".to_string());

        let mut p_style = LayoutStyleInput::default();
        p_style.text.font_size_px = 10.0;
        p_style.text.line_height_px = 16.0;
        tree.styles.insert(para, p_style);

        let ib_style = LayoutStyleInput {
            display: DisplayMode::InlineBlock,
            width: LengthPercentageAuto::Px(30.0),
            height: LengthPercentageAuto::Px(40.0),
            ..Default::default()
        };
        tree.styles.insert(ib, ib_style);

        let excl = BfcExclusionSpace::new();
        let mut measurer = DeterministicTestMeasurer::new();
        let mut box_layouter = DummyBoxLayouter(&tree);
        let (lbox, runs) = layout_ifc_container(
            &tree,
            &mut measurer,
            &mut box_layouter,
            para,
            (AvailableSpace::Definite(200.0), AvailableSpace::MaxContent),
            &excl,
        );

        assert_eq!(runs.len(), 1);
        assert_eq!(lbox.children.len(), 1);
        // InlineBlock height 40 defines baseline at y=40; text baseline aligns with it!
        assert_eq!(lbox.children[0].border_box.origin.y, 0.0);
        assert_eq!(runs[0].origin.y, 40.0);
    }
}
