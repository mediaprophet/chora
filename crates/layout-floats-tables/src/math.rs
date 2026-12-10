//! MathML 2D layout engine (`10A-6`) supporting `<math>`, `<mrow>`, `<mi>`, `<mn>`, `<mo>`,
//! `<mtext>`, `<mspace>`, `<mfrac>`, `<msqrt>`, `<mroot>`, `<msup>`, `<msub>`, `<msubsup>`,
//! `<munder>`, `<mover>`, `<munderover>`, `<mtable>`, `<mtr>`, `<mtd>`, `<mfenced>`.
//!
//! Adapts the 2D spatial equation box rules from `layout-paged-typesetter` onto
//! `layout_fc::text::TextMeasurer`, `dom-core`, and `roxmltree 0.21.2`.

use crate::types::MathDrawPrimitive;
use browser_abi::dom::NodeId;
use browser_abi::layout::{LayoutPoint, LayoutSize};
use browser_abi::style::RgbaColor;
use dom_core::{DocumentTree, NodeKind};
use layout_fc::text::TextMeasurer;
use layout_fc::types::TextLayoutStyle;

/// Clean-room MathML AST node extracted from `dom-core` or `roxmltree`.
#[derive(Clone, Debug, PartialEq)]
pub enum MathElement {
    Row(Vec<MathElement>),
    Token {
        text: String,
        italic: bool,
    },
    Space(f32),
    Frac {
        num: Box<MathElement>,
        den: Box<MathElement>,
        linethickness: Option<f32>,
    },
    Sqrt(Vec<MathElement>),
    Root {
        base: Box<MathElement>,
        index: Box<MathElement>,
    },
    Sub {
        base: Box<MathElement>,
        sub: Box<MathElement>,
    },
    Sup {
        base: Box<MathElement>,
        sup: Box<MathElement>,
    },
    SubSup {
        base: Box<MathElement>,
        sub: Box<MathElement>,
        sup: Box<MathElement>,
    },
    Under {
        base: Box<MathElement>,
        under: Box<MathElement>,
    },
    Over {
        base: Box<MathElement>,
        over: Box<MathElement>,
    },
    UnderOver {
        base: Box<MathElement>,
        under: Box<MathElement>,
        over: Box<MathElement>,
    },
    Table(Vec<Vec<MathElement>>),
    Fenced {
        open: String,
        close: String,
        children: Vec<MathElement>,
    },
}

/// Result of laying out a MathML element box in 2D space.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MathLayoutBox {
    pub size: LayoutSize,
    pub ascent: f32,
    pub descent: f32,
    pub primitives: Vec<MathDrawPrimitive>,
}

impl MathLayoutBox {
    fn shift(&mut self, dx: f32, dy: f32) {
        for p in &mut self.primitives {
            match p {
                MathDrawPrimitive::Text { origin, .. } => {
                    origin.x += dx;
                    origin.y += dy;
                }
                MathDrawPrimitive::Line { start, end, .. } => {
                    start.x += dx;
                    start.y += dy;
                    end.x += dx;
                    end.y += dy;
                }
                MathDrawPrimitive::Rect { rect, .. } => {
                    rect.origin.x += dx;
                    rect.origin.y += dy;
                }
            }
        }
    }
}

/// Extracts a [`MathElement`] tree from a `dom-core::DocumentTree` node (`<math>`).
pub fn extract_math_from_dom(tree: &DocumentTree, node: NodeId) -> MathElement {
    let Some(dom_node) = tree.node(node) else {
        return MathElement::Row(Vec::new());
    };
    let NodeKind::Element(el) = &dom_node.kind else {
        let txt = tree.text_content(node).unwrap_or("").trim().to_string();
        return MathElement::Token {
            text: txt,
            italic: false,
        };
    };

    let tag = el.tag_name.to_ascii_lowercase();
    let child_elems: Vec<NodeId> = tree
        .children(node)
        .iter()
        .copied()
        .filter(|&cid| {
            tree.node(cid)
                .is_some_and(|n| matches!(n.kind, NodeKind::Element(_)))
        })
        .collect();

    let collect_text = || -> String {
        let mut s = String::new();
        for &cid in tree.children(node) {
            if let Some(t) = tree.text_content(cid) {
                s.push_str(t);
            }
        }
        s.trim().to_string()
    };

    match tag.as_str() {
        "mi" => MathElement::Token {
            text: collect_text(),
            italic: true,
        },
        "mn" | "mo" | "mtext" | "ms" => MathElement::Token {
            text: collect_text(),
            italic: false,
        },
        "mspace" => {
            let w = el
                .attr("width")
                .and_then(|v| v.trim().trim_end_matches("px").parse::<f32>().ok())
                .unwrap_or(6.0);
            MathElement::Space(w.max(0.0))
        }
        "mfrac" => {
            let num = child_elems
                .first()
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let den = child_elems
                .get(1)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let lt = el
                .attr("linethickness")
                .and_then(|v| v.trim().trim_end_matches("px").parse::<f32>().ok());
            MathElement::Frac {
                num: Box::new(num),
                den: Box::new(den),
                linethickness: lt,
            }
        }
        "msqrt" => MathElement::Sqrt(
            child_elems
                .into_iter()
                .map(|id| extract_math_from_dom(tree, id))
                .collect(),
        ),
        "mroot" => {
            let base = child_elems
                .first()
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let index = child_elems
                .get(1)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            MathElement::Root {
                base: Box::new(base),
                index: Box::new(index),
            }
        }
        "msub" => {
            let base = child_elems
                .first()
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let sub = child_elems
                .get(1)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            MathElement::Sub {
                base: Box::new(base),
                sub: Box::new(sub),
            }
        }
        "msup" => {
            let base = child_elems
                .first()
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let sup = child_elems
                .get(1)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            MathElement::Sup {
                base: Box::new(base),
                sup: Box::new(sup),
            }
        }
        "msubsup" => {
            let base = child_elems
                .first()
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let sub = child_elems
                .get(1)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let sup = child_elems
                .get(2)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            MathElement::SubSup {
                base: Box::new(base),
                sub: Box::new(sub),
                sup: Box::new(sup),
            }
        }
        "munder" => {
            let base = child_elems
                .first()
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let under = child_elems
                .get(1)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            MathElement::Under {
                base: Box::new(base),
                under: Box::new(under),
            }
        }
        "mover" => {
            let base = child_elems
                .first()
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let over = child_elems
                .get(1)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            MathElement::Over {
                base: Box::new(base),
                over: Box::new(over),
            }
        }
        "munderover" => {
            let base = child_elems
                .first()
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let under = child_elems
                .get(1)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            let over = child_elems
                .get(2)
                .map(|&id| extract_math_from_dom(tree, id))
                .unwrap_or_else(|| MathElement::Row(Vec::new()));
            MathElement::UnderOver {
                base: Box::new(base),
                under: Box::new(under),
                over: Box::new(over),
            }
        }
        "mtable" => {
            let mut rows = Vec::new();
            for row_id in child_elems {
                let mut cells = Vec::new();
                for &cell_id in tree.children(row_id) {
                    if tree
                        .node(cell_id)
                        .is_some_and(|n| matches!(n.kind, NodeKind::Element(_)))
                    {
                        cells.push(extract_math_from_dom(tree, cell_id));
                    }
                }
                if !cells.is_empty() {
                    rows.push(cells);
                }
            }
            MathElement::Table(rows)
        }
        "mfenced" => {
            let open = el.attr("open").unwrap_or("(").to_string();
            let close = el.attr("close").unwrap_or(")").to_string();
            MathElement::Fenced {
                open,
                close,
                children: child_elems
                    .into_iter()
                    .map(|id| extract_math_from_dom(tree, id))
                    .collect(),
            }
        }
        _ => MathElement::Row(
            child_elems
                .into_iter()
                .map(|id| extract_math_from_dom(tree, id))
                .collect(),
        ),
    }
}

/// Parses a MathML XML snippet using `roxmltree 0.21.2` into a [`MathElement`].
pub fn parse_mathml_xml(xml: &str) -> Result<MathElement, roxmltree::Error> {
    let doc = roxmltree::Document::parse(xml)?;
    Ok(extract_math_from_roxml(doc.root_element()))
}

fn extract_math_from_roxml(node: roxmltree::Node<'_, '_>) -> MathElement {
    let tag = node.tag_name().name().to_ascii_lowercase();
    let child_elems: Vec<roxmltree::Node<'_, '_>> =
        node.children().filter(|c| c.is_element()).collect();
    let text_joined = || -> String {
        node.children()
            .filter_map(|c| c.text())
            .collect::<Vec<_>>()
            .join("")
            .trim()
            .to_string()
    };

    match tag.as_str() {
        "mi" => MathElement::Token {
            text: text_joined(),
            italic: true,
        },
        "mn" | "mo" | "mtext" | "ms" => MathElement::Token {
            text: text_joined(),
            italic: false,
        },
        "mspace" => {
            let w = node
                .attribute("width")
                .and_then(|v| v.trim().trim_end_matches("px").parse::<f32>().ok())
                .unwrap_or(6.0);
            MathElement::Space(w.max(0.0))
        }
        "mfrac" => MathElement::Frac {
            num: Box::new(
                child_elems
                    .first()
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            den: Box::new(
                child_elems
                    .get(1)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            linethickness: node
                .attribute("linethickness")
                .and_then(|v| v.trim().trim_end_matches("px").parse::<f32>().ok()),
        },
        "msqrt" => MathElement::Sqrt(
            child_elems
                .into_iter()
                .map(extract_math_from_roxml)
                .collect(),
        ),
        "mroot" => MathElement::Root {
            base: Box::new(
                child_elems
                    .first()
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            index: Box::new(
                child_elems
                    .get(1)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
        },
        "msub" => MathElement::Sub {
            base: Box::new(
                child_elems
                    .first()
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            sub: Box::new(
                child_elems
                    .get(1)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
        },
        "msup" => MathElement::Sup {
            base: Box::new(
                child_elems
                    .first()
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            sup: Box::new(
                child_elems
                    .get(1)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
        },
        "msubsup" => MathElement::SubSup {
            base: Box::new(
                child_elems
                    .first()
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            sub: Box::new(
                child_elems
                    .get(1)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            sup: Box::new(
                child_elems
                    .get(2)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
        },
        "munder" => MathElement::Under {
            base: Box::new(
                child_elems
                    .first()
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            under: Box::new(
                child_elems
                    .get(1)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
        },
        "mover" => MathElement::Over {
            base: Box::new(
                child_elems
                    .first()
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            over: Box::new(
                child_elems
                    .get(1)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
        },
        "munderover" => MathElement::UnderOver {
            base: Box::new(
                child_elems
                    .first()
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            under: Box::new(
                child_elems
                    .get(1)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
            over: Box::new(
                child_elems
                    .get(2)
                    .map(|&n| extract_math_from_roxml(n))
                    .unwrap_or_else(|| MathElement::Row(Vec::new())),
            ),
        },
        "mtable" => {
            let rows = child_elems
                .into_iter()
                .map(|r| {
                    r.children()
                        .filter(|c| c.is_element())
                        .map(extract_math_from_roxml)
                        .collect()
                })
                .collect();
            MathElement::Table(rows)
        }
        "mfenced" => MathElement::Fenced {
            open: node.attribute("open").unwrap_or("(").to_string(),
            close: node.attribute("close").unwrap_or(")").to_string(),
            children: child_elems
                .into_iter()
                .map(extract_math_from_roxml)
                .collect(),
        },
        _ => MathElement::Row(
            child_elems
                .into_iter()
                .map(extract_math_from_roxml)
                .collect(),
        ),
    }
}

/// Lays out a [`MathElement`] tree into 2D coordinates (origin at top-left `(0, 0)` of the
/// bounding box, y increasing downward) and returns draw primitives + `(width, height)` + baseline.
pub fn layout_math_element<T: TextMeasurer>(
    elem: &MathElement,
    font_size: f32,
    color: RgbaColor,
    measurer: &mut T,
) -> MathLayoutBox {
    let mut box_rel = layout_math_rel(elem, font_size, color, measurer);
    // Shift from baseline-relative (y=0 at baseline, +ascent above, +descent below)
    // into top-left box coordinates (`y = 0` at top, `baseline = ascent`).
    let asc = box_rel.ascent;
    let total_h = (box_rel.ascent + box_rel.descent).max(font_size);
    let mut shifted = MathLayoutBox {
        size: LayoutSize {
            width: box_rel.size.width,
            height: total_h,
        },
        ascent: asc,
        descent: box_rel.descent,
        primitives: core::mem::take(&mut box_rel.primitives),
    };
    shifted.shift(0.0, asc);
    shifted
}

fn layout_math_rel<T: TextMeasurer>(
    elem: &MathElement,
    font_size: f32,
    color: RgbaColor,
    measurer: &mut T,
) -> MathLayoutBox {
    let em = font_size.max(4.0);
    let mut style = TextLayoutStyle {
        font_size_px: em,
        line_height_px: em * 1.2,
        ..Default::default()
    };

    match elem {
        MathElement::Row(children) => {
            let mut x = 0.0_f32;
            let mut asc = em * 0.8;
            let mut desc = em * 0.2;
            let mut prims = Vec::new();
            for c in children {
                let mut child_l = layout_math_rel(c, em, color, measurer);
                child_l.shift(x, 0.0);
                x += child_l.size.width;
                asc = asc.max(child_l.ascent);
                desc = desc.max(child_l.descent);
                prims.extend(child_l.primitives);
            }
            MathLayoutBox {
                size: LayoutSize {
                    width: x,
                    height: asc + desc,
                },
                ascent: asc,
                descent: desc,
                primitives: prims,
            }
        }
        MathElement::Token { text, italic } => {
            if *italic {
                style.font_style = layout_fc::types::FontStyleMode::Italic;
            }
            let w = measurer.measure_advance(text, &style);
            let asc = em * 0.8;
            let desc = em * 0.2;
            MathLayoutBox {
                size: LayoutSize {
                    width: w,
                    height: asc + desc,
                },
                ascent: asc,
                descent: desc,
                primitives: vec![MathDrawPrimitive::Text {
                    origin: LayoutPoint { x: 0.0, y: 0.0 },
                    text: text.clone(),
                    font_size_px: em,
                    color,
                }],
            }
        }
        MathElement::Space(w) => MathLayoutBox {
            size: LayoutSize {
                width: *w,
                height: em,
            },
            ascent: em * 0.8,
            descent: em * 0.2,
            primitives: Vec::new(),
        },
        MathElement::Frac {
            num,
            den,
            linethickness,
        } => {
            let sub_em = (em * 0.75).max(4.0);
            let mut num_l = layout_math_rel(num, sub_em, color, measurer);
            let mut den_l = layout_math_rel(den, sub_em, color, measurer);
            let frac_w = num_l.size.width.max(den_l.size.width) + em * 0.2;

            // In y-down baseline-relative coordinates: math axis is at `-em * 0.25` (above baseline)
            let axis_y = -em * 0.25;
            let gap = em * 0.15;
            let thickness = linethickness.unwrap_or_else(|| (em * 0.06).max(1.0));

            let num_x = (frac_w - num_l.size.width) * 0.5;
            let num_baseline_y = axis_y - gap - num_l.descent;
            num_l.shift(num_x, num_baseline_y);

            let den_x = (frac_w - den_l.size.width) * 0.5;
            let den_baseline_y = axis_y + gap + den_l.ascent;
            den_l.shift(den_x, den_baseline_y);

            let mut prims = Vec::new();
            prims.extend(num_l.primitives);
            prims.extend(den_l.primitives);
            if thickness > 0.0 {
                prims.push(MathDrawPrimitive::Line {
                    start: LayoutPoint { x: 0.0, y: axis_y },
                    end: LayoutPoint {
                        x: frac_w,
                        y: axis_y,
                    },
                    thickness,
                    color,
                });
            }

            let asc = (-num_baseline_y + num_l.ascent).max(em * 0.8);
            let desc = (den_baseline_y + den_l.descent).max(em * 0.2);
            MathLayoutBox {
                size: LayoutSize {
                    width: frac_w + em * 0.1,
                    height: asc + desc,
                },
                ascent: asc,
                descent: desc,
                primitives: prims,
            }
        }
        MathElement::Sqrt(children) => {
            let inner = MathElement::Row(children.clone());
            layout_radical(&inner, None, em, color, measurer)
        }
        MathElement::Root { base, index } => layout_radical(base, Some(index), em, color, measurer),
        MathElement::Sub { base, sub } => {
            layout_scripts(base, Some(sub), None, em, color, measurer)
        }
        MathElement::Sup { base, sup } => {
            layout_scripts(base, None, Some(sup), em, color, measurer)
        }
        MathElement::SubSup { base, sub, sup } => {
            layout_scripts(base, Some(sub), Some(sup), em, color, measurer)
        }
        MathElement::Under { base, under } => {
            layout_under_over(base, Some(under), None, em, color, measurer)
        }
        MathElement::Over { base, over } => {
            layout_under_over(base, None, Some(over), em, color, measurer)
        }
        MathElement::UnderOver { base, under, over } => {
            layout_under_over(base, Some(under), Some(over), em, color, measurer)
        }
        MathElement::Table(rows) => {
            let col_gap = em * 0.4;
            let row_gap = em * 0.25;
            let num_cols = rows.iter().map(Vec::len).max().unwrap_or(0);
            let mut col_w = vec![0.0_f32; num_cols];
            let mut cell_layouts: Vec<Vec<MathLayoutBox>> = Vec::with_capacity(rows.len());
            let mut row_asc = vec![em * 0.8; rows.len()];
            let mut row_desc = vec![em * 0.2; rows.len()];

            for (ri, row) in rows.iter().enumerate() {
                let mut rl = Vec::with_capacity(row.len());
                for (ci, cell) in row.iter().enumerate() {
                    let cl = layout_math_rel(cell, em, color, measurer);
                    col_w[ci] = col_w[ci].max(cl.size.width);
                    row_asc[ri] = row_asc[ri].max(cl.ascent);
                    row_desc[ri] = row_desc[ri].max(cl.descent);
                    rl.push(cl);
                }
                cell_layouts.push(rl);
            }

            let total_w: f32 =
                col_w.iter().sum::<f32>() + col_gap * num_cols.saturating_sub(1) as f32;
            let total_h: f32 = row_asc.iter().sum::<f32>()
                + row_desc.iter().sum::<f32>()
                + row_gap * rows.len().saturating_sub(1) as f32;

            let mut prims = Vec::new();
            let mut y = -total_h * 0.5;
            for (ri, rl) in cell_layouts.into_iter().enumerate() {
                let base_y = y + row_asc[ri];
                let mut x = 0.0_f32;
                for (ci, mut cl) in rl.into_iter().enumerate() {
                    let cw = col_w[ci];
                    cl.shift(x + (cw - cl.size.width) * 0.5, base_y);
                    prims.extend(cl.primitives);
                    x += cw + col_gap;
                }
                y += row_asc[ri] + row_desc[ri] + row_gap;
            }

            MathLayoutBox {
                size: LayoutSize {
                    width: total_w,
                    height: total_h,
                },
                ascent: total_h * 0.5,
                descent: total_h * 0.5,
                primitives: prims,
            }
        }
        MathElement::Fenced {
            open,
            close,
            children,
        } => {
            let inner = MathElement::Row(children.clone());
            let mut inner_l = layout_math_rel(&inner, em, color, measurer);
            let open_w = if open.is_empty() {
                0.0
            } else {
                measurer.measure_advance(open, &style)
            };
            let close_w = if close.is_empty() {
                0.0
            } else {
                measurer.measure_advance(close, &style)
            };
            let mut prims = Vec::new();
            if !open.is_empty() {
                prims.push(MathDrawPrimitive::Text {
                    origin: LayoutPoint { x: 0.0, y: 0.0 },
                    text: open.clone(),
                    font_size_px: em * 1.1,
                    color,
                });
            }
            inner_l.shift(open_w, 0.0);
            prims.extend(inner_l.primitives);
            if !close.is_empty() {
                prims.push(MathDrawPrimitive::Text {
                    origin: LayoutPoint {
                        x: open_w + inner_l.size.width,
                        y: 0.0,
                    },
                    text: close.clone(),
                    font_size_px: em * 1.1,
                    color,
                });
            }
            MathLayoutBox {
                size: LayoutSize {
                    width: open_w + inner_l.size.width + close_w,
                    height: inner_l.size.height,
                },
                ascent: inner_l.ascent,
                descent: inner_l.descent,
                primitives: prims,
            }
        }
    }
}

fn layout_radical<T: TextMeasurer>(
    base: &MathElement,
    index: Option<&MathElement>,
    em: f32,
    color: RgbaColor,
    measurer: &mut T,
) -> MathLayoutBox {
    let mut base_l = layout_math_rel(base, em, color, measurer);
    let mut deg_w = 0.0_f32;
    let mut prims = Vec::new();
    let mut asc = base_l.ascent + em * 0.2;

    if let Some(idx_el) = index {
        let mut idx_l = layout_math_rel(idx_el, (em * 0.65).max(4.0), color, measurer);
        deg_w = idx_l.size.width;
        let deg_y = -em * 0.55;
        idx_l.shift(0.0, deg_y);
        asc = asc.max(-deg_y + idx_l.ascent);
        prims.extend(idx_l.primitives);
    }

    let surd_w = em * 0.6 + deg_w;
    let bar_y = -(base_l.ascent + em * 0.12);
    prims.push(MathDrawPrimitive::Text {
        origin: LayoutPoint { x: deg_w, y: 0.0 },
        text: "√".to_string(),
        font_size_px: em * 1.15,
        color,
    });
    prims.push(MathDrawPrimitive::Line {
        start: LayoutPoint {
            x: surd_w,
            y: bar_y,
        },
        end: LayoutPoint {
            x: surd_w + base_l.size.width,
            y: bar_y,
        },
        thickness: (em * 0.06).max(1.0),
        color,
    });
    base_l.shift(surd_w, 0.0);
    prims.extend(base_l.primitives);

    MathLayoutBox {
        size: LayoutSize {
            width: surd_w + base_l.size.width + em * 0.1,
            height: asc + base_l.descent,
        },
        ascent: asc,
        descent: base_l.descent,
        primitives: prims,
    }
}

fn layout_scripts<T: TextMeasurer>(
    base: &MathElement,
    sub: Option<&MathElement>,
    sup: Option<&MathElement>,
    em: f32,
    color: RgbaColor,
    measurer: &mut T,
) -> MathLayoutBox {
    let base_l = layout_math_rel(base, em, color, measurer);
    let mut prims = base_l.primitives;
    let mut asc = base_l.ascent;
    let mut desc = base_l.descent;
    let mut script_w = 0.0_f32;
    let script_em = (em * 0.7).max(4.0);

    if let Some(sub_el) = sub {
        let mut sub_l = layout_math_rel(sub_el, script_em, color, measurer);
        let sub_y = em * 0.25;
        sub_l.shift(base_l.size.width, sub_y);
        script_w = script_w.max(sub_l.size.width);
        desc = desc.max(sub_y + sub_l.descent);
        prims.extend(sub_l.primitives);
    }
    if let Some(sup_el) = sup {
        let mut sup_l = layout_math_rel(sup_el, script_em, color, measurer);
        let sup_y = -em * 0.45;
        sup_l.shift(base_l.size.width, sup_y);
        script_w = script_w.max(sup_l.size.width);
        asc = asc.max(-sup_y + sup_l.ascent);
        prims.extend(sup_l.primitives);
    }

    MathLayoutBox {
        size: LayoutSize {
            width: base_l.size.width + script_w,
            height: asc + desc,
        },
        ascent: asc,
        descent: desc,
        primitives: prims,
    }
}

fn layout_under_over<T: TextMeasurer>(
    base: &MathElement,
    under: Option<&MathElement>,
    over: Option<&MathElement>,
    em: f32,
    color: RgbaColor,
    measurer: &mut T,
) -> MathLayoutBox {
    let mut base_l = layout_math_rel(base, em, color, measurer);
    let script_em = (em * 0.7).max(4.0);
    let under_l = under.map(|u| layout_math_rel(u, script_em, color, measurer));
    let over_l = over.map(|o| layout_math_rel(o, script_em, color, measurer));

    let total_w = base_l
        .size
        .width
        .max(under_l.as_ref().map_or(0.0, |l| l.size.width))
        .max(over_l.as_ref().map_or(0.0, |l| l.size.width));

    let mut prims = Vec::new();
    let mut asc = base_l.ascent;
    let mut desc = base_l.descent;
    let gap = em * 0.1;

    base_l.shift((total_w - base_l.size.width) * 0.5, 0.0);
    prims.extend(base_l.primitives);

    if let Some(mut ol) = over_l {
        let oy = -(base_l.ascent + gap + ol.descent);
        ol.shift((total_w - ol.size.width) * 0.5, oy);
        asc = asc.max(-oy + ol.ascent);
        prims.extend(ol.primitives);
    }
    if let Some(mut ul) = under_l {
        let uy = base_l.descent + gap + ul.ascent;
        ul.shift((total_w - ul.size.width) * 0.5, uy);
        desc = desc.max(uy + ul.descent);
        prims.extend(ul.primitives);
    }

    MathLayoutBox {
        size: LayoutSize {
            width: total_w,
            height: asc + desc,
        },
        ascent: asc,
        descent: desc,
        primitives: prims,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use layout_fc::text::DeterministicTestMeasurer;

    #[test]
    fn mathml_fraction_radical_script_and_matrix_layout() {
        let mut measurer = DeterministicTestMeasurer::new();
        let xml = r#"
        <math>
          <mfrac>
            <msup><mi>x</mi><mn>2</mn></msup>
            <msqrt><mrow><mi>a</mi><mo>+</mo><mi>b</mi></mrow></msqrt>
          </mfrac>
          <mtable>
            <mtr><mtd><mn>1</mn></mtd><mtd><mn>0</mn></mtd></mtr>
            <mtr><mtd><mn>0</mn></mtd><mtd><mn>1</mn></mtd></mtr>
          </mtable>
        </math>"#;

        let ast = parse_mathml_xml(xml).unwrap();
        let lbox = layout_math_element(&ast, 16.0, RgbaColor::BLACK, &mut measurer);
        assert!(lbox.size.width > 40.0);
        assert!(lbox.size.height > 30.0);
        assert!(lbox.ascent > 0.0);
        // Should contain fraction bar + radical overbar lines and multiple text primitives
        let line_count = lbox
            .primitives
            .iter()
            .filter(|p| matches!(p, MathDrawPrimitive::Line { .. }))
            .count();
        assert_eq!(line_count, 2);
        let text_count = lbox
            .primitives
            .iter()
            .filter(|p| matches!(p, MathDrawPrimitive::Text { .. }))
            .count();
        assert!(text_count >= 9);
    }
}
