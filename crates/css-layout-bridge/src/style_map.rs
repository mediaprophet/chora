use browser_abi::style::PropertyId;
use css_cascade::ValueEvalContext;
use css_cascade::computed::ResolvedStyle;
use css_cascade::values::{
    AlignContent as CAlignContent, AlignItems as CAlignItems, FlexDirection as CFlexDirection,
    FlexWrap as CFlexWrap, FontStyleMode as CFontStyleMode, GridAutoFlow as CGridAutoFlow,
    GridLine as CGridLine, GridRepeatCount as CGridRepeatCount, GridTrackEntry as CGridTrackEntry,
    GridTrackList, GridTrackSize as CGridTrackSize, JustifyContent as CJustifyContent,
    SpecifiedLengthPercentage, TextAlignMode as CTextAlignMode, VisibilityMode,
    WhiteSpaceMode as CWhiteSpaceMode, resolve_length,
};
use layout_fc::types::{
    AlignContent, AlignItems, CalcLinear, FlexDirection, FlexLayoutInput, FlexWrap, FontStyleMode,
    GridAutoFlow, GridLayoutInput, GridLine, GridRepeatCount, GridTrackEntry, GridTrackSize,
    JustifyContent, LayoutStyleInput, TextAlignMode, TextLayoutStyle, WhiteSpaceMode,
};

/// Maps a `css-cascade` [`ResolvedStyle`] into a [`layout_fc::types::LayoutStyleInput`],
/// including deferred `calc(px + %)` combinations and Flex/Grid/Typography fields.
pub fn style_to_layout(style: &ResolvedStyle) -> LayoutStyleInput {
    let base = &style.base;
    let eval_ctx = ValueEvalContext {
        element_font_size_px: base.font_size_px,
        element_line_height_px: base.line_height_px,
        writing_mode: base.writing_mode,
        direction: base.direction,
        current_color: base.color,
        ..ValueEvalContext::default()
    };

    let deferred = |pid: PropertyId| -> Option<CalcLinear> {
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
        justify_content: map_justify(style.flex.justify_content),
        align_items: map_align_items(style.flex.align_items),
        align_self: style.flex.align_self.map(map_align_items),
        align_content: map_align_content(style.flex.align_content),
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

fn map_justify(j: CJustifyContent) -> JustifyContent {
    match j {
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

fn map_align_content(a: CAlignContent) -> AlignContent {
    match a {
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
    use browser_abi::style::{DisplayMode, LengthPercentageAuto};

    #[test]
    fn maps_deferred_calc_and_display_modes() {
        let mut rs = ResolvedStyle::default();
        rs.base.display = DisplayMode::Grid;
        rs.base.width = LengthPercentageAuto::Px(100.0);
        rs.deferred_calc_lengths
            .insert(PropertyId::Width, (-24.0, 50.0));
        rs.flex.grow = 2.0;
        rs.visibility = VisibilityMode::Hidden;

        let mapped = style_to_layout(&rs);
        assert_eq!(mapped.display, DisplayMode::Grid);
        assert_eq!(mapped.deferred_width, Some(CalcLinear::new(-24.0, 50.0)));
        assert_eq!(mapped.deferred_width.unwrap().resolve(400.0), 176.0);
        assert_eq!(mapped.flex.grow, 2.0);
        assert!(!mapped.visible);
    }
}
