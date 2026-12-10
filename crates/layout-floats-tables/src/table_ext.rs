//! Full CSS 2.2 §17 Table solver (`10A-5`):
//! - `table-layout: fixed` & `table-layout: auto` (`min-content`/`max-content` + excess distribution)
//! - `colspan` & `rowspan` 2D grid occupancy matrix
//! - `border-collapse: collapse` (CSS 2.2 §17.6.2 conflict resolution) & `separate` (`border-spacing`)
//! - `thead` / `tbody` / `tfoot` row-group ordering & `caption-side: top | bottom`
//! - Cell `vertical-align` (`top`, `middle`, `bottom`, `baseline`).

use crate::style_ext::ExtendedStyleMap;
use crate::types::{BorderCollapseMode, CaptionSide, TableLayoutMode, VerticalAlignMode};
use browser_abi::dom::NodeId;
use browser_abi::layout::{
    AvailableSpace, BoxEdges, FormattingContextKind, LayoutBox, LayoutPoint, LayoutRect, LayoutSize,
};
use browser_abi::style::{DisplayMode, PositionMode};
use css_cascade::values::BorderStyle;
use layout_fc::bfc::{collect_flow_children, resolve_box_sizing_constraints};
use layout_fc::types::{
    LayoutTreeModel, box_edges_from_f32, edges_horizontal_sum, edges_vertical_sum, resolve_lpa,
    resolve_lpa_or_zero,
};

/// Callback interface allowing `layout_table_ext` to measure/lay out cell & caption contents
/// and adjust cell inline runs for `vertical-align`.
pub trait TableExtCallbacks {
    fn layout_table_cell_ext(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        perform_layout: bool,
    ) -> LayoutBox;

    fn layout_table_caption(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        perform_layout: bool,
    ) -> LayoutBox;

    fn shift_cell_runs(&mut self, cell_node: NodeId, dy: f32);
}

/// Origin of a table border edge for CSS 2.2 §17.6.2.1 conflict resolution (higher = wins).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum BorderOrigin {
    Table = 0,
    ColGroup = 1,
    Col = 2,
    RowGroup = 3,
    Row = 4,
    Cell = 5,
}

/// Candidate border edge participating in collapsed-border conflict resolution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BorderCandidate {
    pub width: f32,
    pub style: BorderStyle,
    pub origin: BorderOrigin,
}

impl Default for BorderCandidate {
    fn default() -> Self {
        Self {
            width: 0.0,
            style: BorderStyle::None,
            origin: BorderOrigin::Table,
        }
    }
}

fn border_style_rank(style: BorderStyle) -> u8 {
    match style {
        BorderStyle::Hidden => 10,
        BorderStyle::Double => 9,
        BorderStyle::Solid => 8,
        BorderStyle::Dashed => 7,
        BorderStyle::Dotted => 6,
        BorderStyle::Ridge => 5,
        BorderStyle::Outset => 4,
        BorderStyle::Groove => 3,
        BorderStyle::Inset => 2,
        BorderStyle::None => 0,
    }
}

/// CSS 2.2 §17.6.2.1 exact collapsed-border conflict resolution:
/// 1. `hidden` suppresses all borders at that edge.
/// 2. `none` loses to any visible border.
/// 3. Larger `width` wins.
/// 4. Style tie-breaker: `double > solid > dashed > dotted > ridge > outset > groove > inset`.
/// 5. Origin tie-breaker: `cell > row > row-group > col > col-group > table`.
pub fn resolve_collapsed_border(a: BorderCandidate, b: BorderCandidate) -> BorderCandidate {
    if a.style == BorderStyle::Hidden || b.style == BorderStyle::Hidden {
        return BorderCandidate {
            width: 0.0,
            style: BorderStyle::Hidden,
            origin: a.origin.max(b.origin),
        };
    }
    let a_none = a.style == BorderStyle::None || a.width <= 0.0;
    let b_none = b.style == BorderStyle::None || b.width <= 0.0;
    match (a_none, b_none) {
        (true, true) => {
            return BorderCandidate {
                width: 0.0,
                style: BorderStyle::None,
                origin: a.origin.max(b.origin),
            };
        }
        (true, false) => return b,
        (false, true) => return a,
        (false, false) => {}
    }

    if (a.width - b.width).abs() > 0.01 {
        return if a.width > b.width { a } else { b };
    }
    let ra = border_style_rank(a.style);
    let rb = border_style_rank(b.style);
    if ra != rb {
        return if ra > rb { a } else { b };
    }
    if a.origin >= b.origin { a } else { b }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowGroupKind {
    Header,
    Body,
    Footer,
}

struct ParsedRow {
    row_node: Option<NodeId>,
    row_group_node: Option<NodeId>,
    cells: Vec<NodeId>,
}

struct PlacedCell {
    cell_id: NodeId,
    row_start: usize,
    col_start: usize,
    colspan: usize,
    rowspan: usize,
    row_node: Option<NodeId>,
    row_group_node: Option<NodeId>,
    min_w: f32,
    max_w: f32,
    explicit_w: Option<f32>,
}

fn collect_table_children<M: LayoutTreeModel>(model: &M, parent: NodeId) -> Vec<NodeId> {
    collect_flow_children(model, parent)
        .into_iter()
        .filter(|&cid| {
            !model
                .text_content(cid)
                .is_some_and(|t| t.chars().all(char::is_whitespace))
        })
        .collect()
}

/// Full CSS 2.2 §17 Table layout entry point.
pub fn layout_table_ext<M: LayoutTreeModel, C: TableExtCallbacks>(
    model: &M,
    ext: &ExtendedStyleMap,
    callbacks: &mut C,
    node: NodeId,
    available: (AvailableSpace, AvailableSpace),
    perform_layout: bool,
) -> LayoutBox {
    let style = model.layout_style(node);
    let table_props = ext.props_ref(node);
    let padding = box_edges_from_f32(style.padding);
    let table_border = box_edges_from_f32(style.border_width);

    let avail_w_opt = match available.0 {
        AvailableSpace::Definite(w) => Some(w),
        _ => None,
    };
    let avail_h_opt = match available.1 {
        AvailableSpace::Definite(h) => Some(h),
        _ => None,
    };
    let constraints =
        resolve_box_sizing_constraints(style, padding, table_border, avail_w_opt, avail_h_opt);
    let margin = BoxEdges {
        top: resolve_lpa_or_zero(style.margin.top, avail_w_opt),
        right: resolve_lpa_or_zero(style.margin.right, avail_w_opt),
        bottom: resolve_lpa_or_zero(style.margin.bottom, avail_w_opt),
        left: resolve_lpa_or_zero(style.margin.left, avail_w_opt),
    };

    // Collect captions, columns, and row-groups (`thead`, `tbody`, `tfoot`, bare `tr`, loose cells)
    let flow_children = collect_table_children(model, node);
    let mut captions: Vec<NodeId> = Vec::new();
    let mut col_nodes: Vec<(NodeId, Option<NodeId>)> = Vec::new(); // (col_node, optional colgroup_node)
    let mut header_rows: Vec<ParsedRow> = Vec::new();
    let mut body_rows: Vec<ParsedRow> = Vec::new();
    let mut footer_rows: Vec<ParsedRow> = Vec::new();
    let mut loose_cells: Vec<NodeId> = Vec::new();

    let flush_loose = |loose: &mut Vec<NodeId>, target: &mut Vec<ParsedRow>| {
        if !loose.is_empty() {
            target.push(ParsedRow {
                row_node: None,
                row_group_node: None,
                cells: core::mem::take(loose),
            });
        }
    };

    for child in flow_children {
        let cs = model.layout_style(child);
        if matches!(cs.position, PositionMode::Absolute | PositionMode::Fixed) {
            continue;
        }
        let cp = ext.props_ref(child);
        if cp.is_table_caption {
            captions.push(child);
            continue;
        }
        if cp.is_table_column {
            col_nodes.push((child, None));
            continue;
        }
        if cp.is_table_column_group {
            for &col_child in model.children(child) {
                if ext.props_ref(col_child).is_table_column {
                    col_nodes.push((col_child, Some(child)));
                }
            }
            continue;
        }
        if cp.is_table_header_group || cp.is_table_footer_group || cp.is_table_row_group {
            flush_loose(&mut loose_cells, &mut body_rows);
            let kind = if cp.is_table_header_group {
                RowGroupKind::Header
            } else if cp.is_table_footer_group {
                RowGroupKind::Footer
            } else {
                RowGroupKind::Body
            };
            let target = match kind {
                RowGroupKind::Header => &mut header_rows,
                RowGroupKind::Body => &mut body_rows,
                RowGroupKind::Footer => &mut footer_rows,
            };
            collect_rows_inside_group(model, child, Some(child), target);
            continue;
        }
        if cs.display == DisplayMode::TableRow {
            flush_loose(&mut loose_cells, &mut body_rows);
            let cells = collect_table_children(model, child)
                .into_iter()
                .filter(|&c| {
                    let st = model.layout_style(c);
                    !matches!(st.position, PositionMode::Absolute | PositionMode::Fixed)
                })
                .collect();
            body_rows.push(ParsedRow {
                row_node: Some(child),
                row_group_node: None,
                cells,
            });
        } else {
            loose_cells.push(child);
        }
    }
    flush_loose(&mut loose_cells, &mut body_rows);

    let mut ordered_rows: Vec<ParsedRow> =
        Vec::with_capacity(header_rows.len() + body_rows.len() + footer_rows.len());
    ordered_rows.extend(header_rows);
    ordered_rows.extend(body_rows);
    ordered_rows.extend(footer_rows);

    // Build 2D occupancy grid for `colspan` + `rowspan`
    let num_rows = ordered_rows.len();
    let mut occupied: Vec<Vec<bool>> = vec![Vec::new(); num_rows];
    let mut placed_cells: Vec<PlacedCell> = Vec::new();
    let mut num_cols = col_nodes.len();

    for (r_idx, row) in ordered_rows.iter().enumerate() {
        let mut col_cursor = 0usize;
        for &cell_id in &row.cells {
            while occupied[r_idx].get(col_cursor).copied().unwrap_or(false) {
                col_cursor += 1;
            }
            let cp = ext.props_ref(cell_id);
            let colspan = (cp.table_span.colspan as usize).max(1);
            let rowspan = (cp.table_span.rowspan as usize).max(1);
            let end_col = col_cursor + colspan;
            let end_row = (r_idx + rowspan).min(num_rows);
            num_cols = num_cols.max(end_col);

            for row_occ in occupied.iter_mut().take(end_row).skip(r_idx) {
                if row_occ.len() < end_col {
                    row_occ.resize(end_col, false);
                }
                for slot in &mut row_occ[col_cursor..end_col] {
                    *slot = true;
                }
            }

            let cs = model.layout_style(cell_id);
            let explicit_w = resolve_lpa(
                cs.width,
                cs.deferred_width,
                constraints.width.or(avail_w_opt),
            );
            let probe_min = callbacks.layout_table_cell_ext(
                cell_id,
                (AvailableSpace::MinContent, AvailableSpace::MaxContent),
                false,
            );
            let probe_max = callbacks.layout_table_cell_ext(
                cell_id,
                (AvailableSpace::MaxContent, AvailableSpace::MaxContent),
                false,
            );

            placed_cells.push(PlacedCell {
                cell_id,
                row_start: r_idx,
                col_start: col_cursor,
                colspan,
                rowspan: end_row - r_idx,
                row_node: row.row_node,
                row_group_node: row.row_group_node,
                min_w: probe_min.border_box.size.width,
                max_w: probe_max
                    .border_box
                    .size
                    .width
                    .max(probe_min.border_box.size.width),
                explicit_w,
            });
            col_cursor = end_col;
        }
    }

    if num_cols == 0 || num_rows == 0 {
        let cw = constraints.clamp_content_width(constraints.width.unwrap_or(0.0));
        let ch = constraints.clamp_content_height(constraints.height.unwrap_or(0.0));
        return LayoutBox {
            node,
            fc_kind: FormattingContextKind::Table,
            border_box: LayoutRect::new(
                0.0,
                0.0,
                cw + edges_horizontal_sum(padding) + edges_horizontal_sum(table_border),
                ch + edges_vertical_sum(padding) + edges_vertical_sum(table_border),
            ),
            padding,
            border: table_border,
            margin,
            content_size: LayoutSize {
                width: cw,
                height: ch,
            },
            baseline: None,
            children: Vec::new(),
        };
    }

    let is_collapse = table_props.border_collapse == BorderCollapseMode::Collapse;
    let (h_space, v_space) = if is_collapse {
        (0.0_f32, 0.0_f32)
    } else {
        (
            table_props.border_spacing.0.max(0.0),
            table_props.border_spacing.1.max(0.0),
        )
    };

    // Border-collapse conflict resolution grid for outer table half-borders & cell borders
    let mut resolved_h_borders = vec![vec![BorderCandidate::default(); num_cols]; num_rows + 1];
    let mut resolved_v_borders = vec![vec![BorderCandidate::default(); num_cols + 1]; num_rows];

    if is_collapse {
        let t_style = ext.border_style(node);
        let t_w = table_border;
        for slot in &mut resolved_h_borders[0][..num_cols] {
            *slot = BorderCandidate {
                width: t_w.top,
                style: t_style.top,
                origin: BorderOrigin::Table,
            };
        }
        for slot in &mut resolved_h_borders[num_rows][..num_cols] {
            *slot = BorderCandidate {
                width: t_w.bottom,
                style: t_style.bottom,
                origin: BorderOrigin::Table,
            };
        }
        for row_b in &mut resolved_v_borders {
            row_b[0] = BorderCandidate {
                width: t_w.left,
                style: t_style.left,
                origin: BorderOrigin::Table,
            };
            row_b[num_cols] = BorderCandidate {
                width: t_w.right,
                style: t_style.right,
                origin: BorderOrigin::Table,
            };
        }

        // Apply ColGroup / Col borders
        for (c_idx, &(col_id, cg_id)) in col_nodes.iter().enumerate() {
            if c_idx >= num_cols {
                break;
            }
            if let Some(cg) = cg_id {
                let st = model.layout_style(cg);
                let bs = ext.border_style(cg);
                for row_v in resolved_v_borders.iter_mut().take(num_rows) {
                    row_v[c_idx] = resolve_collapsed_border(
                        row_v[c_idx],
                        BorderCandidate {
                            width: st.border_width.left,
                            style: bs.left,
                            origin: BorderOrigin::ColGroup,
                        },
                    );
                    row_v[c_idx + 1] = resolve_collapsed_border(
                        row_v[c_idx + 1],
                        BorderCandidate {
                            width: st.border_width.right,
                            style: bs.right,
                            origin: BorderOrigin::ColGroup,
                        },
                    );
                }
            }
            let st = model.layout_style(col_id);
            let bs = ext.border_style(col_id);
            for row_v in resolved_v_borders.iter_mut().take(num_rows) {
                row_v[c_idx] = resolve_collapsed_border(
                    row_v[c_idx],
                    BorderCandidate {
                        width: st.border_width.left,
                        style: bs.left,
                        origin: BorderOrigin::Col,
                    },
                );
                row_v[c_idx + 1] = resolve_collapsed_border(
                    row_v[c_idx + 1],
                    BorderCandidate {
                        width: st.border_width.right,
                        style: bs.right,
                        origin: BorderOrigin::Col,
                    },
                );
            }
        }

        // Apply RowGroup, Row, and Cell borders
        for cell in &placed_cells {
            let end_col = cell.col_start + cell.colspan;
            if let Some(rg) = cell.row_group_node {
                let st = model.layout_style(rg);
                let bs = ext.border_style(rg);
                for slot in &mut resolved_h_borders[cell.row_start][cell.col_start..end_col] {
                    *slot = resolve_collapsed_border(
                        *slot,
                        BorderCandidate {
                            width: st.border_width.top,
                            style: bs.top,
                            origin: BorderOrigin::RowGroup,
                        },
                    );
                }
                for slot in
                    &mut resolved_h_borders[cell.row_start + cell.rowspan][cell.col_start..end_col]
                {
                    *slot = resolve_collapsed_border(
                        *slot,
                        BorderCandidate {
                            width: st.border_width.bottom,
                            style: bs.bottom,
                            origin: BorderOrigin::RowGroup,
                        },
                    );
                }
            }
            if let Some(rn) = cell.row_node {
                let st = model.layout_style(rn);
                let bs = ext.border_style(rn);
                for slot in &mut resolved_h_borders[cell.row_start][cell.col_start..end_col] {
                    *slot = resolve_collapsed_border(
                        *slot,
                        BorderCandidate {
                            width: st.border_width.top,
                            style: bs.top,
                            origin: BorderOrigin::Row,
                        },
                    );
                }
                for slot in
                    &mut resolved_h_borders[cell.row_start + cell.rowspan][cell.col_start..end_col]
                {
                    *slot = resolve_collapsed_border(
                        *slot,
                        BorderCandidate {
                            width: st.border_width.bottom,
                            style: bs.bottom,
                            origin: BorderOrigin::Row,
                        },
                    );
                }
            }
            let st = model.layout_style(cell.cell_id);
            let bs = ext.border_style(cell.cell_id);
            for slot in &mut resolved_h_borders[cell.row_start][cell.col_start..end_col] {
                *slot = resolve_collapsed_border(
                    *slot,
                    BorderCandidate {
                        width: st.border_width.top,
                        style: bs.top,
                        origin: BorderOrigin::Cell,
                    },
                );
            }
            for slot in
                &mut resolved_h_borders[cell.row_start + cell.rowspan][cell.col_start..end_col]
            {
                *slot = resolve_collapsed_border(
                    *slot,
                    BorderCandidate {
                        width: st.border_width.bottom,
                        style: bs.bottom,
                        origin: BorderOrigin::Cell,
                    },
                );
            }
            for row_v in resolved_v_borders
                .iter_mut()
                .skip(cell.row_start)
                .take(cell.rowspan)
            {
                row_v[cell.col_start] = resolve_collapsed_border(
                    row_v[cell.col_start],
                    BorderCandidate {
                        width: st.border_width.left,
                        style: bs.left,
                        origin: BorderOrigin::Cell,
                    },
                );
                row_v[cell.col_start + cell.colspan] = resolve_collapsed_border(
                    row_v[cell.col_start + cell.colspan],
                    BorderCandidate {
                        width: st.border_width.right,
                        style: bs.right,
                        origin: BorderOrigin::Cell,
                    },
                );
            }
        }
    }

    let eff_table_border = if is_collapse {
        let top = resolved_h_borders[0]
            .iter()
            .map(|b| b.width * 0.5)
            .fold(0.0_f32, f32::max);
        let bottom = resolved_h_borders[num_rows]
            .iter()
            .map(|b| b.width * 0.5)
            .fold(0.0_f32, f32::max);
        let left = resolved_v_borders
            .iter()
            .map(|r| r[0].width * 0.5)
            .fold(0.0_f32, f32::max);
        let right = resolved_v_borders
            .iter()
            .map(|r| r[num_cols].width * 0.5)
            .fold(0.0_f32, f32::max);
        BoxEdges {
            top,
            right,
            bottom,
            left,
        }
    } else {
        table_border
    };
    let eff_padding = if is_collapse {
        BoxEdges::default()
    } else {
        padding
    };
    let pb_w = edges_horizontal_sum(eff_padding) + edges_horizontal_sum(eff_table_border);
    let total_h_spacing = h_space * (num_cols as f32 + 1.0);
    let total_v_spacing = v_space * (num_rows as f32 + 1.0);

    // Solve column widths (`Fixed` vs `Auto`)
    let target_grid_w = constraints
        .width
        .map(|w| (constraints.clamp_content_width(w) - total_h_spacing).max(0.0));

    let col_widths: Vec<f32> = match table_props.table_layout {
        TableLayoutMode::Fixed => solve_fixed_columns(
            model,
            &col_nodes,
            &placed_cells,
            num_cols,
            target_grid_w.or_else(|| {
                avail_w_opt
                    .map(|aw| (aw - pb_w - margin.left - margin.right - total_h_spacing).max(0.0))
            }),
        ),
        TableLayoutMode::Auto => {
            let mut col_min = vec![0.0_f32; num_cols];
            let mut col_max = vec![0.0_f32; num_cols];

            // Explicit `<col>` widths first
            for (c_idx, &(col_id, _)) in col_nodes.iter().enumerate() {
                if c_idx >= num_cols {
                    break;
                }
                let cs = model.layout_style(col_id);
                if let Some(w) = resolve_lpa(cs.width, cs.deferred_width, target_grid_w) {
                    col_min[c_idx] = col_min[c_idx].max(w);
                    col_max[c_idx] = col_max[c_idx].max(w);
                }
            }

            // Pass 1: colspan == 1 cells
            for cell in placed_cells.iter().filter(|c| c.colspan == 1) {
                let c = cell.col_start;
                let (cell_min, cell_max) = if is_collapse {
                    let cs = model.layout_style(cell.cell_id);
                    let uncollapsed_bw = cs.border_width.left + cs.border_width.right;
                    let half_l = resolved_v_borders[cell.row_start][c].width * 0.5;
                    let half_r = resolved_v_borders[cell.row_start][c + 1].width * 0.5;
                    (
                        (cell.min_w - uncollapsed_bw).max(0.0) + half_l + half_r,
                        (cell.max_w - uncollapsed_bw).max(0.0) + half_l + half_r,
                    )
                } else {
                    (cell.min_w, cell.max_w)
                };
                col_min[c] = col_min[c].max(cell_min);
                col_max[c] = col_max[c].max(cell_max);
                if let Some(ew) = cell.explicit_w {
                    col_min[c] = col_min[c].max(ew);
                    col_max[c] = col_max[c].max(ew);
                }
            }

            // Pass 2: colspan > 1 spanning cells excess distribution
            for cell in placed_cells.iter().filter(|c| c.colspan > 1) {
                let end = (cell.col_start + cell.colspan).min(num_cols);
                let span_gaps = h_space * ((end - cell.col_start).saturating_sub(1) as f32);
                let cur_min: f32 = col_min[cell.col_start..end].iter().sum::<f32>() + span_gaps;
                let cur_max: f32 = col_max[cell.col_start..end].iter().sum::<f32>() + span_gaps;
                let needed_min = cell.min_w.max(cell.explicit_w.unwrap_or(0.0));
                let needed_max = cell.max_w.max(cell.explicit_w.unwrap_or(0.0));
                let span_f = (end - cell.col_start).max(1) as f32;
                if needed_min > cur_min {
                    let diff = (needed_min - cur_min) / span_f;
                    for w in &mut col_min[cell.col_start..end] {
                        *w += diff;
                    }
                }
                if needed_max > cur_max {
                    let diff = (needed_max - cur_max) / span_f;
                    for w in &mut col_max[cell.col_start..end] {
                        *w += diff;
                    }
                }
            }

            autofit_auto_columns(
                &col_min,
                &col_max,
                target_grid_w,
                avail_w_opt
                    .map(|aw| (aw - pb_w - margin.left - margin.right - total_h_spacing).max(0.0)),
            )
        }
    };

    let grid_content_w: f32 = col_widths.iter().sum::<f32>() + total_h_spacing;
    let mut final_content_w = constraints.clamp_content_width(grid_content_w);
    let mut table_border_w = final_content_w + pb_w;

    // Probe captions first: CSS 2.2 §17.4 requires table box width >= caption min/specified width
    let mut cap_max_w = 0.0_f32;
    for &cap_id in &captions {
        let cap_probe = callbacks.layout_table_caption(
            cap_id,
            (AvailableSpace::MinContent, AvailableSpace::MaxContent),
            false,
        );
        let cw = cap_probe.border_box.size.width + cap_probe.margin.left + cap_probe.margin.right;
        let cs = model.layout_style(cap_id);
        let spec_cw = resolve_lpa(cs.width, cs.deferred_width, avail_w_opt).unwrap_or(0.0);
        cap_max_w = cap_max_w.max(cw).max(spec_cw);
    }
    if cap_max_w > table_border_w {
        table_border_w = cap_max_w;
        final_content_w = (table_border_w - pb_w).max(0.0);
    }

    // Lay out captions and compute top vs bottom caption placement
    let mut top_captions = Vec::new();
    let mut bottom_captions = Vec::new();
    let mut top_cap_h = 0.0_f32;
    let mut bottom_cap_h = 0.0_f32;

    for cap_id in captions {
        let mut cap_box = callbacks.layout_table_caption(
            cap_id,
            (
                AvailableSpace::Definite(table_border_w),
                AvailableSpace::MaxContent,
            ),
            perform_layout,
        );
        let h = cap_box.border_box.size.height + cap_box.margin.top + cap_box.margin.bottom;
        let cap_side = ext.props_ref(cap_id).caption_side;
        if cap_side == CaptionSide::Bottom {
            cap_box.border_box.origin = LayoutPoint {
                x: cap_box.margin.left,
                y: bottom_cap_h + cap_box.margin.top,
            };
            bottom_cap_h += h;
            bottom_captions.push(cap_box);
        } else {
            cap_box.border_box.origin = LayoutPoint {
                x: cap_box.margin.left,
                y: top_cap_h + cap_box.margin.top,
            };
            top_cap_h += h;
            top_captions.push(cap_box);
        }
    }

    // Lay out all cells at their resolved spanned column widths & resolve row heights (Pass 1: rowspan==1, Pass 2: rowspan>1)
    let mut laid_cells: Vec<(usize, LayoutBox, f32)> = Vec::with_capacity(placed_cells.len());
    let mut row_heights = vec![0.0_f32; num_rows];
    let mut row_baselines: Vec<Option<f32>> = vec![None; num_rows];

    for (r_idx, row) in ordered_rows.iter().enumerate() {
        if let Some(rn) = row.row_node {
            let rs = model.layout_style(rn);
            if let Some(eh) = resolve_lpa(rs.height, rs.deferred_height, avail_h_opt) {
                row_heights[r_idx] = row_heights[r_idx].max(eh);
            }
        }
    }

    for (idx, cell) in placed_cells.iter().enumerate() {
        let end_col = (cell.col_start + cell.colspan).min(num_cols);
        let span_w: f32 = col_widths[cell.col_start..end_col].iter().sum::<f32>()
            + h_space * ((end_col - cell.col_start).saturating_sub(1) as f32);
        let (cell_avail_w, _half_l, _half_r, half_t, half_b, full_l, full_r, full_t, full_b) =
            if is_collapse {
                let cs = model.layout_style(cell.cell_id);
                let hl = resolved_v_borders[cell.row_start][cell.col_start].width * 0.5;
                let hr = resolved_v_borders[cell.row_start][end_col].width * 0.5;
                let ht = resolved_h_borders[cell.row_start][cell.col_start].width * 0.5;
                let hb =
                    resolved_h_borders[cell.row_start + cell.rowspan][cell.col_start].width * 0.5;
                let fl = if resolved_v_borders[cell.row_start][cell.col_start].origin
                    == BorderOrigin::Cell
                {
                    resolved_v_borders[cell.row_start][cell.col_start].width
                } else {
                    hl
                };
                let fr = if resolved_v_borders[cell.row_start][end_col].origin == BorderOrigin::Cell
                {
                    resolved_v_borders[cell.row_start][end_col].width
                } else {
                    hr
                };
                let ft = if resolved_h_borders[cell.row_start][cell.col_start].origin
                    == BorderOrigin::Cell
                {
                    resolved_h_borders[cell.row_start][cell.col_start].width
                } else {
                    ht
                };
                let fb = if resolved_h_borders[cell.row_start + cell.rowspan][cell.col_start].origin
                    == BorderOrigin::Cell
                {
                    resolved_h_borders[cell.row_start + cell.rowspan][cell.col_start].width
                } else {
                    hb
                };
                let uncollapsed_bw = cs.border_width.left + cs.border_width.right;
                let avail = (span_w - hl - hr + uncollapsed_bw).max(uncollapsed_bw);
                (avail, hl, hr, ht, hb, fl, fr, ft, fb)
            } else {
                (span_w, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };
        let mut cbox = callbacks.layout_table_cell_ext(
            cell.cell_id,
            (
                AvailableSpace::Definite(cell_avail_w),
                AvailableSpace::MaxContent,
            ),
            perform_layout,
        );
        let natural_cell_h = if is_collapse {
            let cs = model.layout_style(cell.cell_id);
            let old_off_x = cbox.padding.left + cs.border_width.left;
            let new_off_x = cbox.padding.left + full_l;
            let dx = new_off_x - old_off_x;
            let old_off_y = cbox.padding.top + cs.border_width.top;
            let new_off_y = cbox.padding.top + full_t;
            let dy = new_off_y - old_off_y;
            if dx.abs() > 0.01 || dy.abs() > 0.01 {
                for ch in &mut cbox.children {
                    ch.border_box.origin.x += dx;
                    ch.border_box.origin.y += dy;
                }
            }
            cbox.border = BoxEdges {
                top: full_t,
                bottom: full_b,
                left: full_l,
                right: full_r,
            };
            let uncollapsed_bh = cs.border_width.top + cs.border_width.bottom;
            (cbox.border_box.size.height - uncollapsed_bh).max(0.0) + half_t + half_b
        } else {
            cbox.border_box.size.height
        };
        if cell.rowspan == 1 {
            row_heights[cell.row_start] = row_heights[cell.row_start].max(natural_cell_h);
            if ext.props_ref(cell.cell_id).vertical_align == VerticalAlignMode::Baseline
                && let Some(b) = cbox.baseline
            {
                let adj_b = if is_collapse {
                    let cs = model.layout_style(cell.cell_id);
                    b + (half_t - cs.border_width.top)
                } else {
                    b
                };
                row_baselines[cell.row_start] =
                    Some(row_baselines[cell.row_start].unwrap_or(0.0).max(adj_b));
            }
        }
        laid_cells.push((idx, cbox, natural_cell_h));
    }

    // Pass 2: distribute excess height of rowspan > 1 cells
    for &(idx, _, natural_cell_h) in &laid_cells {
        let cell = &placed_cells[idx];
        if cell.rowspan > 1 {
            let end_r = (cell.row_start + cell.rowspan).min(num_rows);
            let span_gaps = v_space * ((end_r - cell.row_start).saturating_sub(1) as f32);
            let cur_h: f32 = row_heights[cell.row_start..end_r].iter().sum::<f32>() + span_gaps;
            if natural_cell_h > cur_h {
                let extra = (natural_cell_h - cur_h) / (end_r - cell.row_start) as f32;
                for h in &mut row_heights[cell.row_start..end_r] {
                    *h += extra;
                }
            }
        }
    }

    // Precompute column X offsets and row Y offsets relative to grid content origin
    let mut col_x = vec![h_space; num_cols];
    for c in 1..num_cols {
        col_x[c] = col_x[c - 1] + col_widths[c - 1] + h_space;
    }
    let mut row_y = vec![v_space; num_rows];
    for r in 1..num_rows {
        row_y[r] = row_y[r - 1] + row_heights[r - 1] + v_space;
    }

    let grid_origin_x = eff_padding.left + eff_table_border.left;
    let grid_origin_y = top_cap_h + eff_padding.top + eff_table_border.top;

    // Position cells & apply `vertical-align`
    let mut table_children = Vec::new();
    table_children.extend(top_captions);

    // Group row boxes by `ordered_rows` index when `row_node.is_some()`
    let mut row_boxes: Vec<Option<LayoutBox>> = ordered_rows
        .iter()
        .enumerate()
        .map(|(r_idx, row)| {
            row.row_node.map(|rn| LayoutBox {
                node: rn,
                fc_kind: FormattingContextKind::Table,
                border_box: LayoutRect::new(
                    grid_origin_x,
                    grid_origin_y + row_y[r_idx],
                    final_content_w,
                    row_heights[r_idx],
                ),
                padding: BoxEdges::default(),
                border: BoxEdges::default(),
                margin: BoxEdges::default(),
                content_size: LayoutSize {
                    width: final_content_w,
                    height: row_heights[r_idx],
                },
                baseline: row_baselines[r_idx],
                children: Vec::new(),
            })
        })
        .collect();

    let mut loose_cell_boxes = Vec::new();
    for (idx, mut cbox, natural_h) in laid_cells {
        let cell = &placed_cells[idx];
        let end_col = (cell.col_start + cell.colspan).min(num_cols);
        let end_r = (cell.row_start + cell.rowspan).min(num_rows);
        let cell_w: f32 = col_widths[cell.col_start..end_col].iter().sum::<f32>()
            + h_space * ((end_col - cell.col_start).saturating_sub(1) as f32);
        let cell_h: f32 = row_heights[cell.row_start..end_r].iter().sum::<f32>()
            + v_space * ((end_r - cell.row_start).saturating_sub(1) as f32);

        let va = ext.props_ref(cell.cell_id).vertical_align;
        let dy = match va {
            VerticalAlignMode::Middle => ((cell_h - natural_h) * 0.5).max(0.0),
            VerticalAlignMode::Bottom => (cell_h - natural_h).max(0.0),
            VerticalAlignMode::Baseline => {
                if let (Some(rb), Some(cb)) = (row_baselines[cell.row_start], cbox.baseline) {
                    (rb - cb).max(0.0)
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        if dy > 0.0 {
            for ch in &mut cbox.children {
                ch.border_box.origin.y += dy;
            }
            if perform_layout {
                callbacks.shift_cell_runs(cell.cell_id, dy);
            }
        }

        let (cell_box_w, shift_x) = if is_collapse {
            let hl = resolved_v_borders[cell.row_start][cell.col_start].width * 0.5;
            let hr = resolved_v_borders[cell.row_start][end_col].width * 0.5;
            let extra_l = (cbox.border.left - hl).max(0.0);
            let extra_r = (cbox.border.right - hr).max(0.0);
            (cell_w + extra_l + extra_r, -extra_l)
        } else {
            (cell_w, 0.0)
        };
        let (cell_box_h, shift_y) = if is_collapse {
            let ht = resolved_h_borders[cell.row_start][cell.col_start].width * 0.5;
            let hb = resolved_h_borders[end_r][cell.col_start].width * 0.5;
            let extra_t = (cbox.border.top - ht).max(0.0);
            let extra_b = (cbox.border.bottom - hb).max(0.0);
            (cell_h + extra_t + extra_b, -extra_t)
        } else {
            (cell_h, 0.0)
        };

        cbox.border_box.size = LayoutSize {
            width: cell_box_w,
            height: cell_box_h,
        };
        cbox.content_size = LayoutSize {
            width: (cell_box_w
                - edges_horizontal_sum(cbox.padding)
                - edges_horizontal_sum(cbox.border))
            .max(0.0),
            height: (cell_box_h
                - edges_vertical_sum(cbox.padding)
                - edges_vertical_sum(cbox.border))
            .max(0.0),
        };

        if let Some(Some(rbox)) = row_boxes.get_mut(cell.row_start) {
            cbox.border_box.origin = LayoutPoint {
                x: col_x[cell.col_start] + shift_x,
                y: shift_y,
            };
            rbox.children.push(cbox);
        } else {
            cbox.border_box.origin = LayoutPoint {
                x: grid_origin_x + col_x[cell.col_start] + shift_x,
                y: grid_origin_y + row_y[cell.row_start] + shift_y,
            };
            loose_cell_boxes.push(cbox);
        }
    }

    for rbox in row_boxes.into_iter().flatten() {
        table_children.push(rbox);
    }
    table_children.extend(loose_cell_boxes);

    let grid_content_h: f32 = row_heights.iter().sum::<f32>() + total_v_spacing;
    let clamped_grid_h =
        constraints.clamp_content_height(constraints.height.unwrap_or(grid_content_h));
    let grid_border_h =
        clamped_grid_h + edges_vertical_sum(eff_padding) + edges_vertical_sum(eff_table_border);

    for mut bcap in bottom_captions {
        bcap.border_box.origin.y += top_cap_h + grid_border_h;
        table_children.push(bcap);
    }

    let first_baseline = row_baselines
        .first()
        .and_then(|&b| b)
        .map(|b| grid_origin_y + row_y[0] + b);

    LayoutBox {
        node,
        fc_kind: FormattingContextKind::Table,
        border_box: LayoutRect::new(
            0.0,
            0.0,
            table_border_w,
            top_cap_h + grid_border_h + bottom_cap_h,
        ),
        padding: eff_padding,
        border: eff_table_border,
        margin,
        content_size: LayoutSize {
            width: final_content_w,
            height: clamped_grid_h,
        },
        baseline: first_baseline,
        children: table_children,
    }
}

fn collect_rows_inside_group<M: LayoutTreeModel>(
    model: &M,
    group_node: NodeId,
    row_group_node: Option<NodeId>,
    out: &mut Vec<ParsedRow>,
) {
    for child in collect_table_children(model, group_node) {
        let cs = model.layout_style(child);
        if matches!(cs.position, PositionMode::Absolute | PositionMode::Fixed) {
            continue;
        }
        if cs.display == DisplayMode::TableRow {
            let cells = collect_table_children(model, child)
                .into_iter()
                .filter(|&c| {
                    let st = model.layout_style(c);
                    !matches!(st.position, PositionMode::Absolute | PositionMode::Fixed)
                })
                .collect();
            out.push(ParsedRow {
                row_node: Some(child),
                row_group_node,
                cells,
            });
        }
    }
}

fn solve_fixed_columns<M: LayoutTreeModel>(
    model: &M,
    col_nodes: &[(NodeId, Option<NodeId>)],
    placed_cells: &[PlacedCell],
    num_cols: usize,
    target_w: Option<f32>,
) -> Vec<f32> {
    let mut fixed = vec![None; num_cols];
    for (c_idx, &(col_id, _)) in col_nodes.iter().enumerate() {
        if c_idx >= num_cols {
            break;
        }
        let cs = model.layout_style(col_id);
        if let Some(w) = resolve_lpa(cs.width, cs.deferred_width, target_w) {
            fixed[c_idx] = Some(w.max(0.0));
        }
    }
    for cell in placed_cells.iter().filter(|c| c.row_start == 0) {
        if let Some(ew) = cell.explicit_w {
            let share = (ew / cell.colspan as f32).max(0.0);
            for slot in &mut fixed[cell.col_start..(cell.col_start + cell.colspan).min(num_cols)] {
                if slot.is_none() {
                    *slot = Some(share);
                }
            }
        }
    }

    let specified_sum: f32 = fixed.iter().flatten().sum();
    let auto_count = fixed.iter().filter(|w| w.is_none()).count();
    let total_w = target_w.unwrap_or(specified_sum + auto_count as f32 * 80.0);
    let rem = (total_w - specified_sum).max(0.0);
    let auto_w = if auto_count > 0 {
        rem / auto_count as f32
    } else {
        0.0
    };
    fixed.into_iter().map(|w| w.unwrap_or(auto_w)).collect()
}

fn autofit_auto_columns(
    col_min: &[f32],
    col_max: &[f32],
    definite_w: Option<f32>,
    avail_w: Option<f32>,
) -> Vec<f32> {
    let n = col_min.len();
    if n == 0 {
        return Vec::new();
    }
    let total_min: f32 = col_min.iter().sum();
    let total_max: f32 = col_max.iter().sum();

    let target = if let Some(dw) = definite_w {
        dw.max(total_min)
    } else if let Some(aw) = avail_w {
        if total_max <= aw {
            return col_max.to_vec();
        }
        aw.max(total_min)
    } else {
        return col_max.to_vec();
    };

    if target >= total_max {
        if definite_w.is_none() {
            return col_max.to_vec();
        }
        let excess = target - total_max;
        if total_max > 0.0 {
            let scale = target / total_max;
            col_max.iter().map(|&m| m * scale).collect()
        } else {
            vec![excess / n as f32; n]
        }
    } else if target <= total_min {
        col_min.to_vec()
    } else {
        let denom = (total_max - total_min).max(1e-5);
        let frac = (target - total_min) / denom;
        col_min
            .iter()
            .zip(col_max.iter())
            .map(|(&mn, &mx)| mn + (mx - mn) * frac)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ExtendedNodeProps;
    use browser_abi::style::LengthPercentageAuto;
    use layout_fc::types::LayoutStyleInput;
    use std::collections::HashMap;

    struct TableTestModel {
        children: HashMap<NodeId, Vec<NodeId>>,
        styles: HashMap<NodeId, LayoutStyleInput>,
        default: LayoutStyleInput,
        cell_sizes: HashMap<NodeId, (f32, f32, f32)>, // (min_w, max_w, h)
    }

    impl TableTestModel {
        fn new() -> Self {
            Self {
                children: HashMap::new(),
                styles: HashMap::new(),
                default: LayoutStyleInput::default(),
                cell_sizes: HashMap::new(),
            }
        }
    }

    impl LayoutTreeModel for TableTestModel {
        fn children(&self, node: NodeId) -> &[NodeId] {
            self.children.get(&node).map(Vec::as_slice).unwrap_or(&[])
        }
        fn layout_style(&self, node: NodeId) -> &LayoutStyleInput {
            self.styles.get(&node).unwrap_or(&self.default)
        }
        fn text_content(&self, _node: NodeId) -> Option<&str> {
            None
        }
        fn intrinsic_replaced_size(&self, _node: NodeId) -> Option<LayoutSize> {
            None
        }
    }

    struct MockTableCb<'a> {
        model: &'a TableTestModel,
        shifted: Vec<(NodeId, f32)>,
    }

    impl<'a> TableExtCallbacks for MockTableCb<'a> {
        fn layout_table_cell_ext(
            &mut self,
            node: NodeId,
            available: (AvailableSpace, AvailableSpace),
            _perform_layout: bool,
        ) -> LayoutBox {
            let (min_w, max_w, h) = self
                .model
                .cell_sizes
                .get(&node)
                .copied()
                .unwrap_or((30.0, 60.0, 20.0));
            let w = match available.0 {
                AvailableSpace::MinContent => min_w,
                AvailableSpace::MaxContent => max_w,
                AvailableSpace::Definite(dw) => dw,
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
                baseline: Some(14.0),
                children: Vec::new(),
            }
        }

        fn layout_table_caption(
            &mut self,
            node: NodeId,
            available: (AvailableSpace, AvailableSpace),
            _perform_layout: bool,
        ) -> LayoutBox {
            let w = match available.0 {
                AvailableSpace::Definite(w) => w,
                _ => 100.0,
            };
            LayoutBox {
                node,
                fc_kind: FormattingContextKind::Block,
                border_box: LayoutRect::new(0.0, 0.0, w, 24.0),
                padding: BoxEdges::default(),
                border: BoxEdges::default(),
                margin: BoxEdges::default(),
                content_size: LayoutSize {
                    width: w,
                    height: 24.0,
                },
                baseline: None,
                children: Vec::new(),
            }
        }

        fn shift_cell_runs(&mut self, cell_node: NodeId, dy: f32) {
            self.shifted.push((cell_node, dy));
        }
    }

    #[test]
    fn border_collapse_conflict_resolution_precedence() {
        let thin_solid = BorderCandidate {
            width: 2.0,
            style: BorderStyle::Solid,
            origin: BorderOrigin::Cell,
        };
        let thick_dashed = BorderCandidate {
            width: 4.0,
            style: BorderStyle::Dashed,
            origin: BorderOrigin::Table,
        };
        let hidden = BorderCandidate {
            width: 1.0,
            style: BorderStyle::Hidden,
            origin: BorderOrigin::Table,
        };
        let double_same_w = BorderCandidate {
            width: 2.0,
            style: BorderStyle::Double,
            origin: BorderOrigin::Row,
        };

        assert_eq!(
            resolve_collapsed_border(thin_solid, thick_dashed).width,
            4.0
        );
        assert_eq!(
            resolve_collapsed_border(thin_solid, hidden).style,
            BorderStyle::Hidden
        );
        assert_eq!(
            resolve_collapsed_border(thin_solid, double_same_w).style,
            BorderStyle::Double
        );
    }

    #[test]
    fn colspan_rowspan_thead_tfoot_and_caption_side_bottom() {
        let mut model = TableTestModel::new();
        let mut ext = ExtendedStyleMap::new();

        let tbl = NodeId(1);
        let cap = NodeId(2);
        let tfoot = NodeId(3);
        let r_foot = NodeId(4);
        let c_foot = NodeId(5);
        let thead = NodeId(6);
        let r_head = NodeId(7);
        let c_head = NodeId(8);
        let r1 = NodeId(9);
        let c_rs = NodeId(10); // rowspan=2 in col 0
        let c_11 = NodeId(11);
        let r2 = NodeId(12);
        let c_21 = NodeId(13); // lands in col 1 because col 0 is occupied by c_rs!

        model.children.insert(tbl, vec![cap, tfoot, thead, r1, r2]);
        model.children.insert(tfoot, vec![r_foot]);
        model.children.insert(r_foot, vec![c_foot]);
        model.children.insert(thead, vec![r_head]);
        model.children.insert(r_head, vec![c_head]);
        model.children.insert(r1, vec![c_rs, c_11]);
        model.children.insert(r2, vec![c_21]);

        model.styles.insert(
            tbl,
            LayoutStyleInput {
                display: DisplayMode::Table,
                width: LengthPercentageAuto::Px(200.0),
                ..Default::default()
            },
        );
        for &r in &[r_foot, r_head, r1, r2] {
            model.styles.insert(
                r,
                LayoutStyleInput {
                    display: DisplayMode::TableRow,
                    ..Default::default()
                },
            );
        }
        for &c in &[c_foot, c_head, c_rs, c_11, c_21] {
            model.styles.insert(
                c,
                LayoutStyleInput {
                    display: DisplayMode::TableCell,
                    ..Default::default()
                },
            );
        }

        ext.insert(
            tbl,
            ExtendedNodeProps {
                table_layout: TableLayoutMode::Fixed,
                border_spacing: (10.0, 10.0),
                ..Default::default()
            },
        );
        ext.insert(
            cap,
            ExtendedNodeProps {
                is_table_caption: true,
                caption_side: CaptionSide::Bottom,
                ..Default::default()
            },
        );
        ext.insert(
            tfoot,
            ExtendedNodeProps {
                is_table_footer_group: true,
                ..Default::default()
            },
        );
        ext.insert(
            thead,
            ExtendedNodeProps {
                is_table_header_group: true,
                ..Default::default()
            },
        );
        ext.insert(
            c_head,
            ExtendedNodeProps {
                table_span: crate::types::TableSpanMeta {
                    colspan: 2,
                    rowspan: 1,
                    is_header: true,
                },
                ..Default::default()
            },
        );
        ext.insert(
            c_foot,
            ExtendedNodeProps {
                table_span: crate::types::TableSpanMeta {
                    colspan: 2,
                    rowspan: 1,
                    is_header: false,
                },
                ..Default::default()
            },
        );
        ext.insert(
            c_rs,
            ExtendedNodeProps {
                table_span: crate::types::TableSpanMeta {
                    colspan: 1,
                    rowspan: 2,
                    is_header: false,
                },
                vertical_align: VerticalAlignMode::Middle,
                ..Default::default()
            },
        );
        model.cell_sizes.insert(c_rs, (40.0, 60.0, 50.0));
        model.cell_sizes.insert(c_11, (40.0, 60.0, 20.0));
        model.cell_sizes.insert(c_21, (40.0, 60.0, 20.0));

        let mut cb = MockTableCb {
            model: &model,
            shifted: Vec::new(),
        };
        let tbox = layout_table_ext(
            &model,
            &ext,
            &mut cb,
            tbl,
            (AvailableSpace::Definite(400.0), AvailableSpace::MaxContent),
            true,
        );

        // Ordered children: r_head, r1, r2, r_foot, cap (bottom!)
        assert_eq!(tbox.children.len(), 5);
        assert_eq!(tbox.children[0].node, r_head);
        assert_eq!(tbox.children[1].node, r1);
        assert_eq!(tbox.children[2].node, r2);
        assert_eq!(tbox.children[3].node, r_foot);
        assert_eq!(tbox.children[4].node, cap);
        // Caption is placed at the bottom, below the grid!
        assert!(tbox.children[4].border_box.origin.y >= tbox.content_size.height);
        // Cell c_21 in r2 must be shifted to col 1 (x > col 0 x) because c_rs occupies col 0!
        let c_rs_box = &tbox.children[1].children[0];
        let c_21_box = &tbox.children[2].children[0];
        assert!(c_21_box.border_box.origin.x > c_rs_box.border_box.origin.x);
        // c_rs spans 2 rows + 10px border-spacing: height >= 50px
        assert!(c_rs_box.border_box.size.height >= 50.0);
    }
}
