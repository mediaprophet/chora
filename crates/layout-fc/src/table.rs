use crate::bfc::{collect_flow_children, resolve_box_sizing_constraints};
use crate::types::{
    AvailableSpace, BoxEdges, DisplayMode, FormattingContextKind, LayoutBox, LayoutPoint,
    LayoutRect, LayoutSize, LayoutTreeModel, PositionMode, box_edges_from_f32,
    edges_horizontal_sum, edges_vertical_sum, resolve_lpa, resolve_lpa_or_zero,
};
use browser_abi::dom::NodeId;

/// Callback allowing `layout_table` to lay out table cell contents using `RootLayoutDispatcher`.
pub trait TableCellDispatcher {
    fn layout_table_cell(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        perform_layout: bool,
    ) -> LayoutBox;
}

struct TableRowGroup {
    row_node: Option<NodeId>,
    cells: Vec<NodeId>,
}

/// Basic Slice-1 CSS Table layout: rows, cells, column width distribution, and row height alignment.
pub fn layout_table<M: LayoutTreeModel, D: TableCellDispatcher>(
    model: &M,
    dispatcher: &mut D,
    node: NodeId,
    available: (AvailableSpace, AvailableSpace),
    perform_layout: bool,
) -> LayoutBox {
    let style = model.layout_style(node);
    let padding = box_edges_from_f32(style.padding);
    let border = box_edges_from_f32(style.border_width);

    let avail_w_opt = match available.0 {
        AvailableSpace::Definite(w) => Some(w),
        _ => None,
    };
    let avail_h_opt = match available.1 {
        AvailableSpace::Definite(h) => Some(h),
        _ => None,
    };
    let constraints =
        resolve_box_sizing_constraints(style, padding, border, avail_w_opt, avail_h_opt);
    let margin = BoxEdges {
        top: resolve_lpa_or_zero(style.margin.top, avail_w_opt),
        right: resolve_lpa_or_zero(style.margin.right, avail_w_opt),
        bottom: resolve_lpa_or_zero(style.margin.bottom, avail_w_opt),
        left: resolve_lpa_or_zero(style.margin.left, avail_w_opt),
    };

    let flow_children = collect_flow_children(model, node);
    let mut rows: Vec<TableRowGroup> = Vec::new();
    let mut loose_cells: Vec<NodeId> = Vec::new();

    for child in flow_children {
        let cs = model.layout_style(child);
        if matches!(cs.position, PositionMode::Absolute | PositionMode::Fixed) {
            continue;
        }
        if cs.display == DisplayMode::TableRow {
            if !loose_cells.is_empty() {
                rows.push(TableRowGroup {
                    row_node: None,
                    cells: core::mem::take(&mut loose_cells),
                });
            }
            let row_cells = collect_flow_children(model, child)
                .into_iter()
                .filter(|&c| {
                    let st = model.layout_style(c);
                    !matches!(st.position, PositionMode::Absolute | PositionMode::Fixed)
                })
                .collect();
            rows.push(TableRowGroup {
                row_node: Some(child),
                cells: row_cells,
            });
        } else {
            loose_cells.push(child);
        }
    }
    if !loose_cells.is_empty() {
        rows.push(TableRowGroup {
            row_node: None,
            cells: loose_cells,
        });
    }

    let num_cols = rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
    if num_cols == 0 {
        let cw = constraints.clamp_content_width(constraints.width.unwrap_or(0.0));
        let ch = constraints.clamp_content_height(constraints.height.unwrap_or(0.0));
        return LayoutBox {
            node,
            fc_kind: FormattingContextKind::Table,
            border_box: LayoutRect::new(
                0.0,
                0.0,
                cw + edges_horizontal_sum(padding) + edges_horizontal_sum(border),
                ch + edges_vertical_sum(padding) + edges_vertical_sum(border),
            ),
            padding,
            border,
            margin,
            content_size: LayoutSize {
                width: cw,
                height: ch,
            },
            baseline: None,
            children: Vec::new(),
        };
    }

    // Measure intrinsic column widths
    let mut col_intrinsic = vec![0.0_f32; num_cols];
    let mut col_explicit: Vec<Option<f32>> = vec![None; num_cols];

    for row in &rows {
        for (col_idx, &cell_id) in row.cells.iter().enumerate() {
            let cs = model.layout_style(cell_id);
            if let Some(exp_w) = resolve_lpa(
                cs.width,
                cs.deferred_width,
                constraints.width.or(avail_w_opt),
            ) {
                col_explicit[col_idx] = Some(col_explicit[col_idx].unwrap_or(0.0).max(exp_w));
            }
            let probe = dispatcher.layout_table_cell(
                cell_id,
                (AvailableSpace::MaxContent, AvailableSpace::MaxContent),
                false,
            );
            col_intrinsic[col_idx] = col_intrinsic[col_idx].max(probe.border_box.size.width);
        }
    }

    let mut col_widths: Vec<f32> = (0..num_cols)
        .map(|i| col_explicit[i].unwrap_or(col_intrinsic[i]).max(1.0))
        .collect();
    let intrinsic_sum: f32 = col_widths.iter().sum();

    let pb_w = edges_horizontal_sum(padding) + edges_horizontal_sum(border);
    let target_content_w = if let Some(w) = constraints.width {
        Some(constraints.clamp_content_width(w))
    } else if let Some(aw) = avail_w_opt {
        let max_cw = (aw - pb_w - margin.left - margin.right).max(0.0);
        if intrinsic_sum > max_cw && max_cw > 0.0 {
            Some(max_cw)
        } else {
            None
        }
    } else {
        None
    };

    if let Some(target_w) = target_content_w {
        if intrinsic_sum > 0.0 && (intrinsic_sum - target_w).abs() > 0.01 {
            let scale = target_w / intrinsic_sum;
            for w in &mut col_widths {
                *w *= scale;
            }
        } else if intrinsic_sum == 0.0 {
            let even = target_w / num_cols as f32;
            col_widths.fill(even);
        }
    }

    let content_w = constraints.clamp_content_width(col_widths.iter().sum());
    let origin_x = padding.left + border.left;
    let origin_y = padding.top + border.top;

    let mut cursor_y = 0.0_f32;
    let mut table_children = Vec::new();
    let mut first_baseline = None;

    for row in rows {
        let mut row_cells = Vec::with_capacity(row.cells.len());
        let mut row_height = 0.0_f32;
        let mut row_baseline: Option<f32> = None;

        for (col_idx, cell_id) in row.cells.into_iter().enumerate() {
            let col_w = col_widths[col_idx];
            let cell_box = dispatcher.layout_table_cell(
                cell_id,
                (AvailableSpace::Definite(col_w), AvailableSpace::MaxContent),
                perform_layout,
            );
            row_height = row_height.max(cell_box.border_box.size.height);
            if row_baseline.is_none() {
                row_baseline = cell_box.baseline;
            }
            row_cells.push(cell_box);
        }

        if first_baseline.is_none()
            && let Some(rb) = row_baseline
        {
            first_baseline = Some(origin_y + cursor_y + rb);
        }

        let mut x = 0.0_f32;
        for (col_idx, cell) in row_cells.iter_mut().enumerate() {
            let col_w = col_widths[col_idx];
            cell.border_box.size.width = col_w;
            cell.border_box.size.height = row_height;
            if row.row_node.is_some() {
                cell.border_box.origin = LayoutPoint { x, y: 0.0 };
            } else {
                cell.border_box.origin = LayoutPoint {
                    x: origin_x + x,
                    y: origin_y + cursor_y,
                };
            }
            x += col_w;
        }

        if let Some(row_node) = row.row_node {
            let row_box = LayoutBox {
                node: row_node,
                fc_kind: FormattingContextKind::Table,
                border_box: LayoutRect::new(origin_x, origin_y + cursor_y, content_w, row_height),
                padding: BoxEdges::default(),
                border: BoxEdges::default(),
                margin: BoxEdges::default(),
                content_size: LayoutSize {
                    width: content_w,
                    height: row_height,
                },
                baseline: row_baseline,
                children: row_cells,
            };
            table_children.push(row_box);
        } else {
            table_children.extend(row_cells);
        }

        cursor_y += row_height;
    }

    let content_h = constraints.clamp_content_height(constraints.height.unwrap_or(cursor_y));
    let border_w = content_w + pb_w;
    let border_h = content_h + edges_vertical_sum(padding) + edges_vertical_sum(border);

    LayoutBox {
        node,
        fc_kind: FormattingContextKind::Table,
        border_box: LayoutRect::new(0.0, 0.0, border_w, border_h),
        padding,
        border,
        margin,
        content_size: LayoutSize {
            width: content_w,
            height: content_h,
        },
        baseline: first_baseline,
        children: table_children,
    }
}
