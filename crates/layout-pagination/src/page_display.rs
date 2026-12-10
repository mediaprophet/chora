//! Per-page `DisplayList` emitter with `@page` margins, running headers/footers,
//! `counter(page)` / `counter(pages)`, crop/registration marks, column rules, and footnotes (`10B-4`).

use crate::fragmenter::{PageLayout, PaginatedDocument};
use crate::page_style::{MarginBoxAlign, MarginBoxKind, MarginContentItem, ResolvedPageBox};
use browser_abi::dom::NodeId;
use browser_abi::layout::{DisplayItem, DisplayList, LayoutBox, LayoutPoint, LayoutRect};
use browser_abi::style::RgbaColor;
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind};
use layout_floats_tables::{
    ExtendedRunPlacement, ExtendedStyleMap, MathDrawPrimitive, build_display_list_css2,
};
use std::collections::BTreeMap;

/// Options for converting [`PaginatedDocument`] pages into [`DisplayList`]s.
#[derive(Clone, Debug, PartialEq)]
pub struct PageDisplayOptions {
    /// Whether to emit an opaque white page background behind each physical page sheet.
    pub paint_white_page_background: bool,
    /// Color used for crop/registration marks when `@page { marks: crop | cross; }`.
    pub marks_color: RgbaColor,
    /// Color used for the horizontal rule above footnotes.
    pub footnote_rule_color: RgbaColor,
}

impl Default for PageDisplayOptions {
    fn default() -> Self {
        Self {
            paint_white_page_background: true,
            marks_color: RgbaColor::BLACK,
            footnote_rule_color: RgbaColor::new(100, 100, 100, 255),
        }
    }
}

/// Emits one normalized [`DisplayList`] per page in `paginated`.
pub fn render_page_display_lists(
    paginated: &PaginatedDocument,
    tree: Option<&DocumentTree>,
    styles: Option<&DocumentStyleHost>,
    ext: &ExtendedStyleMap,
    options: &PageDisplayOptions,
) -> Vec<DisplayList> {
    paginated
        .pages
        .iter()
        .map(|page| build_page_display_list(page, tree, styles, ext, options))
        .collect()
}

/// Emits a single normalized [`DisplayList`] for `page`.
pub fn build_page_display_list(
    page: &PageLayout,
    tree: Option<&DocumentTree>,
    styles: Option<&DocumentStyleHost>,
    ext: &ExtendedStyleMap,
    options: &PageDisplayOptions,
) -> DisplayList {
    let pb = &page.page_box;
    let mut items: Vec<DisplayItem> = Vec::new();
    let trim_rect = LayoutRect::new(
        pb.bleed_px,
        pb.bleed_px,
        pb.page_size.width,
        pb.page_size.height,
    );

    // 1. Page sheet background & @page background / border.
    if options.paint_white_page_background {
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(0.0, 0.0, pb.bleed_size.width, pb.bleed_size.height),
            color: RgbaColor::WHITE,
        });
    }
    if pb.background_color.a > 0 {
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(0.0, 0.0, pb.bleed_size.width, pb.bleed_size.height),
            color: pb.background_color,
        });
    }
    let page_border_rect = LayoutRect::new(
        pb.bleed_px + pb.margin.left,
        pb.bleed_px + pb.margin.top,
        (pb.page_size.width - pb.margin.left - pb.margin.right).max(0.0),
        (pb.page_size.height - pb.margin.top - pb.margin.bottom).max(0.0),
    );
    if (pb.border.top > 0.0
        || pb.border.right > 0.0
        || pb.border.bottom > 0.0
        || pb.border.left > 0.0)
        && pb.border_color.a > 0
    {
        items.push(DisplayItem::Border {
            rect: page_border_rect,
            widths: pb.border,
            color: pb.border_color,
        });
    }

    // 2. Crop / cross registration marks in bleed margin.
    if pb.marks.any() && pb.bleed_px > 0.0 {
        emit_page_marks(pb, trim_rect, options.marks_color, &mut items);
    }

    // 3. @page margin boxes (running headers/footers, page counters).
    if !page.is_blank {
        emit_margin_boxes(pb, page.page_index + 1, page.total_pages.max(1), &mut items);
    }

    // 4. Document content clipped to `page_box.content_rect` and translated to `content_rect.origin`.
    if !page.is_blank {
        let content_rect = pb.content_rect;
        items.push(DisplayItem::ClipPush { rect: content_rect });

        if let (Some(t), Some(s)) = (tree, styles)
            && let Some(canvas_bg) = resolve_document_canvas_bg(t, s)
        {
            items.push(DisplayItem::SolidRect {
                rect: content_rect,
                color: canvas_bg,
            });
        }

        let content_items = if let (Some(t), Some(s)) = (tree, styles) {
            build_display_list_css2(
                &page.root_fragment,
                t,
                s,
                ext,
                &page.runs_by_container,
                &page.math_items,
                content_rect.size,
            )
            .items
        } else {
            build_synthetic_display_items(
                &page.root_fragment,
                &page.runs_by_container,
                &page.math_items,
            )
        };

        for item in content_items {
            items.push(translate_display_item(item, content_rect.origin));
        }

        // Column rules.
        for (rule_rect, color) in &page.column_rules {
            if color.a > 0 && rule_rect.size.width > 0.0 && rule_rect.size.height > 0.0 {
                items.push(DisplayItem::SolidRect {
                    rect: LayoutRect::new(
                        content_rect.origin.x + rule_rect.origin.x,
                        content_rect.origin.y + rule_rect.origin.y,
                        rule_rect.size.width,
                        rule_rect.size.height,
                    ),
                    color: *color,
                });
            }
        }

        // Footnotes + separator rule at page bottom.
        if !page.footnote_boxes.is_empty() {
            if let Some(sep_y) = page.footnote_separator_y {
                items.push(DisplayItem::SolidRect {
                    rect: LayoutRect::new(
                        content_rect.origin.x,
                        content_rect.origin.y + sep_y,
                        (content_rect.size.width * 0.35).max(40.0),
                        1.0,
                    ),
                    color: options.footnote_rule_color,
                });
            }
            for fn_box in &page.footnote_boxes {
                let fn_items = if let (Some(t), Some(s)) = (tree, styles) {
                    build_display_list_css2(
                        fn_box,
                        t,
                        s,
                        ext,
                        &page.footnote_runs,
                        &[],
                        content_rect.size,
                    )
                    .items
                } else {
                    build_synthetic_display_items(fn_box, &page.footnote_runs, &[])
                };
                for item in fn_items {
                    items.push(translate_display_item(item, content_rect.origin));
                }
            }
        }

        items.push(DisplayItem::ClipPop);
    }

    DisplayList {
        items,
        viewport: pb.bleed_size,
    }
}

fn emit_page_marks(
    pb: &ResolvedPageBox,
    trim: LayoutRect,
    color: RgbaColor,
    items: &mut Vec<DisplayItem>,
) {
    let b = pb.bleed_px.max(4.0);
    let len = (b * 0.75).max(4.0);
    let t = 0.75_f32;
    if pb.marks.crop {
        // Top-left corner crop ticks
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(trim.origin.x - len, trim.origin.y, len, t),
            color,
        });
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(trim.origin.x, trim.origin.y - len, t, len),
            color,
        });
        // Top-right
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(trim.right(), trim.origin.y, len, t),
            color,
        });
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(trim.right(), trim.origin.y - len, t, len),
            color,
        });
        // Bottom-left
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(trim.origin.x - len, trim.bottom(), len, t),
            color,
        });
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(trim.origin.x, trim.bottom(), t, len),
            color,
        });
        // Bottom-right
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(trim.right(), trim.bottom(), len, t),
            color,
        });
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(trim.right(), trim.bottom(), t, len),
            color,
        });
    }
    if pb.marks.cross {
        let mid_x = trim.origin.x + trim.size.width * 0.5;
        let mid_y = trim.origin.y + trim.size.height * 0.5;
        let r = (b * 0.4).max(3.0);
        // Top & bottom center registration crosses
        for cy in [trim.origin.y * 0.5, trim.bottom() + pb.bleed_px * 0.5] {
            items.push(DisplayItem::SolidRect {
                rect: LayoutRect::new(mid_x - r, cy, 2.0 * r, t),
                color,
            });
            items.push(DisplayItem::SolidRect {
                rect: LayoutRect::new(mid_x, cy - r, t, 2.0 * r),
                color,
            });
        }
        // Left & right center registration crosses
        for cx in [trim.origin.x * 0.5, trim.right() + pb.bleed_px * 0.5] {
            items.push(DisplayItem::SolidRect {
                rect: LayoutRect::new(cx - r, mid_y, 2.0 * r, t),
                color,
            });
            items.push(DisplayItem::SolidRect {
                rect: LayoutRect::new(cx, mid_y - r, t, 2.0 * r),
                color,
            });
        }
    }
}

fn emit_margin_boxes(
    pb: &ResolvedPageBox,
    page_num: usize,
    total_pages: usize,
    items: &mut Vec<DisplayItem>,
) {
    for (kind, mstyle) in &pb.margin_boxes {
        let Some(content_items) = &mstyle.content else {
            continue;
        };
        let text = evaluate_margin_content(content_items, page_num, total_pages);
        if text.is_empty() && mstyle.background_color.a == 0 {
            continue;
        }
        let rect = margin_box_rect(pb, *kind);
        if rect.size.width <= 0.0 || rect.size.height <= 0.0 {
            continue;
        }
        if mstyle.background_color.a > 0 {
            items.push(DisplayItem::SolidRect {
                rect,
                color: mstyle.background_color,
            });
        }
        if !text.is_empty() && mstyle.color.a > 0 {
            let fs = mstyle.font_size_px.max(6.0);
            let approx_w = text.chars().count() as f32 * fs * 0.55;
            let align = match mstyle.text_align {
                MarginBoxAlign::Auto => default_margin_align(*kind),
                other => other,
            };
            let tx = match align {
                MarginBoxAlign::Left | MarginBoxAlign::Auto => rect.origin.x + mstyle.padding.left,
                MarginBoxAlign::Center => {
                    rect.origin.x + ((rect.size.width - approx_w) * 0.5).max(0.0)
                }
                MarginBoxAlign::Right => {
                    (rect.right() - mstyle.padding.right - approx_w).max(rect.origin.x)
                }
            };
            let ty = rect.origin.y + ((rect.size.height - fs) * 0.5).max(0.0);
            items.push(DisplayItem::GlyphRun {
                origin: LayoutPoint { x: tx, y: ty },
                text,
                font_size_px: fs,
                color: mstyle.color,
            });
        }
    }
}

pub fn evaluate_margin_content(
    items: &[MarginContentItem],
    page_num: usize,
    total_pages: usize,
) -> String {
    let mut out = String::new();
    for item in items {
        match item {
            MarginContentItem::Literal(s) => out.push_str(s),
            MarginContentItem::CounterPage => out.push_str(&page_num.to_string()),
            MarginContentItem::CounterPages => out.push_str(&total_pages.to_string()),
        }
    }
    out
}

fn default_margin_align(kind: MarginBoxKind) -> MarginBoxAlign {
    match kind {
        MarginBoxKind::TopLeft
        | MarginBoxKind::BottomLeft
        | MarginBoxKind::TopLeftCorner
        | MarginBoxKind::BottomLeftCorner
        | MarginBoxKind::LeftTop
        | MarginBoxKind::LeftMiddle
        | MarginBoxKind::LeftBottom => MarginBoxAlign::Left,
        MarginBoxKind::TopCenter | MarginBoxKind::BottomCenter => MarginBoxAlign::Center,
        MarginBoxKind::TopRight
        | MarginBoxKind::BottomRight
        | MarginBoxKind::TopRightCorner
        | MarginBoxKind::BottomRightCorner
        | MarginBoxKind::RightTop
        | MarginBoxKind::RightMiddle
        | MarginBoxKind::RightBottom => MarginBoxAlign::Right,
        MarginBoxKind::Footnote => MarginBoxAlign::Left,
    }
}

fn margin_box_rect(pb: &ResolvedPageBox, kind: MarginBoxKind) -> LayoutRect {
    let bx = pb.bleed_px;
    let by = pb.bleed_px;
    let pw = pb.page_size.width;
    let ph = pb.page_size.height;
    let ml = pb.margin.left;
    let mr = pb.margin.right;
    let mt = pb.margin.top;
    let mb = pb.margin.bottom;
    let inner_w = (pw - ml - mr).max(0.0);
    let inner_h = (ph - mt - mb).max(0.0);
    let third_w = inner_w / 3.0;
    let third_h = inner_h / 3.0;

    match kind {
        MarginBoxKind::TopLeftCorner => LayoutRect::new(bx, by, ml, mt),
        MarginBoxKind::TopLeft => LayoutRect::new(bx + ml, by, third_w, mt),
        MarginBoxKind::TopCenter => LayoutRect::new(bx + ml + third_w, by, third_w, mt),
        MarginBoxKind::TopRight => LayoutRect::new(bx + ml + 2.0 * third_w, by, third_w, mt),
        MarginBoxKind::TopRightCorner => LayoutRect::new(bx + pw - mr, by, mr, mt),
        MarginBoxKind::BottomLeftCorner => LayoutRect::new(bx, by + ph - mb, ml, mb),
        MarginBoxKind::BottomLeft => LayoutRect::new(bx + ml, by + ph - mb, third_w, mb),
        MarginBoxKind::BottomCenter => {
            LayoutRect::new(bx + ml + third_w, by + ph - mb, third_w, mb)
        }
        MarginBoxKind::BottomRight => {
            LayoutRect::new(bx + ml + 2.0 * third_w, by + ph - mb, third_w, mb)
        }
        MarginBoxKind::BottomRightCorner => LayoutRect::new(bx + pw - mr, by + ph - mb, mr, mb),
        MarginBoxKind::LeftTop => LayoutRect::new(bx, by + mt, ml, third_h),
        MarginBoxKind::LeftMiddle => LayoutRect::new(bx, by + mt + third_h, ml, third_h),
        MarginBoxKind::LeftBottom => LayoutRect::new(bx, by + mt + 2.0 * third_h, ml, third_h),
        MarginBoxKind::RightTop => LayoutRect::new(bx + pw - mr, by + mt, mr, third_h),
        MarginBoxKind::RightMiddle => LayoutRect::new(bx + pw - mr, by + mt + third_h, mr, third_h),
        MarginBoxKind::RightBottom => {
            LayoutRect::new(bx + pw - mr, by + mt + 2.0 * third_h, mr, third_h)
        }
        MarginBoxKind::Footnote => pb.content_rect,
    }
}

fn resolve_document_canvas_bg(
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
) -> Option<RgbaColor> {
    let root_el = tree.document_element()?;
    if let Some(st) = styles.resolved_style(root_el)
        && st.base.background_color.a > 0
    {
        return Some(st.base.background_color);
    }
    for &cid in tree.children(root_el) {
        if let Some(node) = tree.node(cid)
            && let NodeKind::Element(el) = &node.kind
            && el.tag_name.eq_ignore_ascii_case("body")
            && let Some(st) = styles.resolved_style(cid)
            && st.base.background_color.a > 0
        {
            return Some(st.base.background_color);
        }
    }
    None
}

fn translate_display_item(item: DisplayItem, offset: LayoutPoint) -> DisplayItem {
    match item {
        DisplayItem::SolidRect { mut rect, color } => {
            rect.origin.x += offset.x;
            rect.origin.y += offset.y;
            DisplayItem::SolidRect { rect, color }
        }
        DisplayItem::Border {
            mut rect,
            widths,
            color,
        } => {
            rect.origin.x += offset.x;
            rect.origin.y += offset.y;
            DisplayItem::Border {
                rect,
                widths,
                color,
            }
        }
        DisplayItem::GlyphRun {
            mut origin,
            text,
            font_size_px,
            color,
        } => {
            origin.x += offset.x;
            origin.y += offset.y;
            DisplayItem::GlyphRun {
                origin,
                text,
                font_size_px,
                color,
            }
        }
        DisplayItem::ClipPush { mut rect } => {
            rect.origin.x += offset.x;
            rect.origin.y += offset.y;
            DisplayItem::ClipPush { rect }
        }
        DisplayItem::StackingContextPush {
            z_index,
            mut bounds,
            opacity,
        } => {
            bounds.origin.x += offset.x;
            bounds.origin.y += offset.y;
            DisplayItem::StackingContextPush {
                z_index,
                bounds,
                opacity,
            }
        }
        DisplayItem::GpuCanvasLayer {
            mut rect,
            surface_id,
        } => {
            rect.origin.x += offset.x;
            rect.origin.y += offset.y;
            DisplayItem::GpuCanvasLayer { rect, surface_id }
        }
        other => other,
    }
}

fn build_synthetic_display_items(
    root: &LayoutBox,
    runs: &BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    math_items: &[(NodeId, LayoutRect, Vec<MathDrawPrimitive>)],
) -> Vec<DisplayItem> {
    let mut items = Vec::new();
    emit_synthetic_box(root, LayoutPoint::default(), runs, math_items, &mut items);
    items
}

fn emit_synthetic_box(
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
    runs: &BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    math_items: &[(NodeId, LayoutRect, Vec<MathDrawPrimitive>)],
    items: &mut Vec<DisplayItem>,
) {
    let abs_origin = LayoutPoint {
        x: parent_abs.x + lbox.border_box.origin.x,
        y: parent_abs.y + lbox.border_box.origin.y,
    };
    let abs_rect = LayoutRect {
        origin: abs_origin,
        size: lbox.border_box.size,
    };
    if lbox.border.top > 0.0
        || lbox.border.right > 0.0
        || lbox.border.bottom > 0.0
        || lbox.border.left > 0.0
    {
        items.push(DisplayItem::Border {
            rect: abs_rect,
            widths: lbox.border,
            color: RgbaColor::BLACK,
        });
    }
    if let Some(node_runs) = runs.get(&lbox.node) {
        for r in node_runs {
            items.push(DisplayItem::GlyphRun {
                origin: LayoutPoint {
                    x: abs_origin.x + r.origin.x,
                    y: abs_origin.y + r.origin.y,
                },
                text: r.text.clone(),
                font_size_px: r.font_size_px,
                color: r.color,
            });
        }
    }
    for (mid, _, prims) in math_items {
        if *mid == lbox.node {
            for p in prims {
                match p {
                    MathDrawPrimitive::Text {
                        origin,
                        text,
                        font_size_px,
                        color,
                    } => items.push(DisplayItem::GlyphRun {
                        origin: LayoutPoint {
                            x: abs_origin.x + origin.x,
                            y: abs_origin.y + origin.y,
                        },
                        text: text.clone(),
                        font_size_px: *font_size_px,
                        color: *color,
                    }),
                    MathDrawPrimitive::Line {
                        start,
                        end,
                        thickness,
                        color,
                    } => items.push(DisplayItem::SolidRect {
                        rect: LayoutRect::new(
                            abs_origin.x + start.x.min(end.x),
                            abs_origin.y + start.y.min(end.y),
                            (end.x - start.x).abs().max(*thickness),
                            (end.y - start.y).abs().max(*thickness),
                        ),
                        color: *color,
                    }),
                    MathDrawPrimitive::Rect { rect, color } => items.push(DisplayItem::SolidRect {
                        rect: LayoutRect::new(
                            abs_origin.x + rect.origin.x,
                            abs_origin.y + rect.origin.y,
                            rect.size.width,
                            rect.size.height,
                        ),
                        color: *color,
                    }),
                }
            }
        }
    }
    for c in &lbox.children {
        emit_synthetic_box(c, abs_origin, runs, math_items, items);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fragmenter::{PaginateOptions, paginate_layout};
    use crate::page_style::{FragmentationStyleMap, PageStyleSheet};
    use browser_abi::layout::{BoxEdges, FormattingContextKind, LayoutSize};
    use layout_floats_tables::ExtendedLayoutOutput;

    #[test]
    fn emits_page_display_list_with_evaluated_page_counters() {
        let mut root = LayoutBox {
            node: NodeId(1),
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(0.0, 0.0, 400.0, 300.0),
            padding: BoxEdges::default(),
            border: BoxEdges::default(),
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: 400.0,
                height: 300.0,
            },
            baseline: None,
            children: Vec::new(),
        };
        let mut runs = BTreeMap::new();
        runs.insert(
            NodeId(1),
            vec![
                ExtendedRunPlacement {
                    node: NodeId(1),
                    origin: LayoutPoint { x: 0.0, y: 0.0 },
                    size: LayoutSize {
                        width: 100.0,
                        height: 60.0,
                    },
                    baseline_y: 14.0,
                    text: "First page line".to_string(),
                    font_size_px: 14.0,
                    color: RgbaColor::BLACK,
                    bidi_level: 0,
                    vertical: false,
                },
                ExtendedRunPlacement {
                    node: NodeId(1),
                    origin: LayoutPoint { x: 0.0, y: 120.0 },
                    size: LayoutSize {
                        width: 100.0,
                        height: 60.0,
                    },
                    baseline_y: 134.0,
                    text: "Second page line".to_string(),
                    font_size_px: 14.0,
                    color: RgbaColor::BLACK,
                    bidi_level: 0,
                    vertical: false,
                },
            ],
        );
        root.border_box.size.height = 180.0;

        let output = ExtendedLayoutOutput {
            root_box: root,
            runs_by_container: runs,
            math_items: Vec::new(),
            display_list: DisplayList::default(),
        };

        let sheet = PageStyleSheet::parse_from_strs(&[r#"@page {
                size: 300px 200px;
                margin: 40px;
                @top-center {
                    content: "Page " counter(page) " / " counter(pages);
                    font-size: 10px;
                }
            }"#]);
        let mut frag_map = FragmentationStyleMap::new();
        frag_map.insert(
            NodeId(1),
            crate::page_style::NodeFragmentationProps {
                widows: 1,
                orphans: 1,
                ..Default::default()
            },
        );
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

        let dls = render_page_display_lists(
            &paginated,
            None,
            None,
            &ExtendedStyleMap::new(),
            &PageDisplayOptions::default(),
        );
        assert_eq!(dls.len(), 2);
        assert!(dls[0].items.iter().any(|it| matches!(
            it,
            DisplayItem::GlyphRun { text, .. } if text == "Page 1 / 2"
        )));
        assert!(dls[1].items.iter().any(|it| matches!(
            it,
            DisplayItem::GlyphRun { text, .. } if text == "Page 2 / 2"
        )));
    }
}
