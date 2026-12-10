//! CSS Writing Modes Level 3 logical ↔ physical coordinate mapping (`10A-4`):
//! - `HorizontalTb`, `VerticalRl` (right-to-left block flow), `VerticalLr` (left-to-right block flow)
//! - Logical edges (`block-start`/`block-end`/`inline-start`/`inline-end`) ↔ physical `BoxEdges`
//! - Logical sizes/available spaces, child/line box placement, float logical side resolution
//! - Upright CJK vs sideways Latin metrics (`text-orientation: mixed`).

use crate::ifc_ext::is_east_asian;
use browser_abi::layout::{AvailableSpace, BoxEdges, LayoutPoint, LayoutRect, LayoutSize};
use browser_abi::style::{ClearMode, FloatMode, TextDirection, WritingMode};
use layout_fc::text::TextMeasurer;
use layout_fc::types::TextLayoutStyle;

/// Logical 2D size in inline/block coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LogicalSize {
    pub inline_size: f32,
    pub block_size: f32,
}

/// Logical 4-sided edges (`block_start`, `block_end`, `inline_start`, `inline_end`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LogicalEdges {
    pub block_start: f32,
    pub block_end: f32,
    pub inline_start: f32,
    pub inline_end: f32,
}

impl LogicalEdges {
    #[inline]
    pub fn inline_sum(self) -> f32 {
        self.inline_start + self.inline_end
    }

    #[inline]
    pub fn block_sum(self) -> f32 {
        self.block_start + self.block_end
    }
}

/// Logical float alignment along the inline axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicalFloatSide {
    None,
    InlineStart,
    InlineEnd,
}

/// Logical clear constraint along the inline axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicalClearSide {
    None,
    InlineStart,
    InlineEnd,
    Both,
}

/// Returns `true` for vertical writing modes (`vertical-rl` or `vertical-lr`).
#[inline]
pub fn is_vertical(mode: WritingMode) -> bool {
    matches!(mode, WritingMode::VerticalRl | WritingMode::VerticalLr)
}

/// Converts a physical `LayoutSize` `(width, height)` into `LogicalSize` `(inline, block)`.
#[inline]
pub fn physical_to_logical_size(size: LayoutSize, mode: WritingMode) -> LogicalSize {
    if is_vertical(mode) {
        LogicalSize {
            inline_size: size.height,
            block_size: size.width,
        }
    } else {
        LogicalSize {
            inline_size: size.width,
            block_size: size.height,
        }
    }
}

/// Converts a `LogicalSize` `(inline, block)` into physical `LayoutSize` `(width, height)`.
#[inline]
pub fn logical_to_physical_size(size: LogicalSize, mode: WritingMode) -> LayoutSize {
    if is_vertical(mode) {
        LayoutSize {
            width: size.block_size,
            height: size.inline_size,
        }
    } else {
        LayoutSize {
            width: size.inline_size,
            height: size.block_size,
        }
    }
}

/// Converts physical `(AvailableSpace, AvailableSpace)` `(width, height)` to logical `(inline, block)`.
#[inline]
pub fn physical_to_logical_available(
    avail: (AvailableSpace, AvailableSpace),
    mode: WritingMode,
) -> (AvailableSpace, AvailableSpace) {
    if is_vertical(mode) {
        (avail.1, avail.0)
    } else {
        avail
    }
}

/// Converts logical `(inline, block)` `AvailableSpace` back to physical `(width, height)`.
#[inline]
pub fn logical_to_physical_available(
    avail: (AvailableSpace, AvailableSpace),
    mode: WritingMode,
) -> (AvailableSpace, AvailableSpace) {
    if is_vertical(mode) {
        (avail.1, avail.0)
    } else {
        avail
    }
}

/// Maps physical `BoxEdges` (`top`, `right`, `bottom`, `left`) to `LogicalEdges`
/// according to `WritingMode` and `TextDirection` (CSS Writing Modes §6.4 / CSS Logical §2).
pub fn physical_to_logical_edges(
    edges: BoxEdges,
    mode: WritingMode,
    dir: TextDirection,
) -> LogicalEdges {
    match (mode, dir) {
        (WritingMode::HorizontalTb, TextDirection::Ltr) => LogicalEdges {
            block_start: edges.top,
            block_end: edges.bottom,
            inline_start: edges.left,
            inline_end: edges.right,
        },
        (WritingMode::HorizontalTb, TextDirection::Rtl) => LogicalEdges {
            block_start: edges.top,
            block_end: edges.bottom,
            inline_start: edges.right,
            inline_end: edges.left,
        },
        (WritingMode::VerticalRl, TextDirection::Ltr) => LogicalEdges {
            block_start: edges.right,
            block_end: edges.left,
            inline_start: edges.top,
            inline_end: edges.bottom,
        },
        (WritingMode::VerticalRl, TextDirection::Rtl) => LogicalEdges {
            block_start: edges.right,
            block_end: edges.left,
            inline_start: edges.bottom,
            inline_end: edges.top,
        },
        (WritingMode::VerticalLr, TextDirection::Ltr) => LogicalEdges {
            block_start: edges.left,
            block_end: edges.right,
            inline_start: edges.top,
            inline_end: edges.bottom,
        },
        (WritingMode::VerticalLr, TextDirection::Rtl) => LogicalEdges {
            block_start: edges.left,
            block_end: edges.right,
            inline_start: edges.bottom,
            inline_end: edges.top,
        },
    }
}

/// Maps `LogicalEdges` back into physical `BoxEdges`.
pub fn logical_to_physical_edges(
    edges: LogicalEdges,
    mode: WritingMode,
    dir: TextDirection,
) -> BoxEdges {
    match (mode, dir) {
        (WritingMode::HorizontalTb, TextDirection::Ltr) => BoxEdges {
            top: edges.block_start,
            right: edges.inline_end,
            bottom: edges.block_end,
            left: edges.inline_start,
        },
        (WritingMode::HorizontalTb, TextDirection::Rtl) => BoxEdges {
            top: edges.block_start,
            right: edges.inline_start,
            bottom: edges.block_end,
            left: edges.inline_end,
        },
        (WritingMode::VerticalRl, TextDirection::Ltr) => BoxEdges {
            top: edges.inline_start,
            right: edges.block_start,
            bottom: edges.inline_end,
            left: edges.block_end,
        },
        (WritingMode::VerticalRl, TextDirection::Rtl) => BoxEdges {
            top: edges.inline_end,
            right: edges.block_start,
            bottom: edges.inline_start,
            left: edges.block_end,
        },
        (WritingMode::VerticalLr, TextDirection::Ltr) => BoxEdges {
            top: edges.inline_start,
            right: edges.block_end,
            bottom: edges.inline_end,
            left: edges.block_start,
        },
        (WritingMode::VerticalLr, TextDirection::Rtl) => BoxEdges {
            top: edges.inline_end,
            right: edges.block_end,
            bottom: edges.inline_start,
            left: edges.block_start,
        },
    }
}

/// Maps a logical rectangle `(inline_offset, block_offset, inline_size, block_size)` inside
/// a container content box of physical size `container_content_size` into a physical `LayoutRect`
/// relative to the container's content-box origin.
///
/// - `HorizontalTb`: block flows top → bottom (`y = block_offset`).
/// - `VerticalRl`: block flows right → left (`x = container_w - block_offset - block_size`).
/// - `VerticalLr`: block flows left → right (`x = block_offset`).
pub fn logical_rect_to_physical(
    inline_offset: f32,
    block_offset: f32,
    size: LogicalSize,
    container_content_size: LayoutSize,
    mode: WritingMode,
    dir: TextDirection,
) -> LayoutRect {
    let phys_size = logical_to_physical_size(size, mode);
    let origin = match (mode, dir) {
        (WritingMode::HorizontalTb, TextDirection::Ltr) => LayoutPoint {
            x: inline_offset,
            y: block_offset,
        },
        (WritingMode::HorizontalTb, TextDirection::Rtl) => LayoutPoint {
            x: container_content_size.width - inline_offset - phys_size.width,
            y: block_offset,
        },
        (WritingMode::VerticalRl, TextDirection::Ltr) => LayoutPoint {
            x: container_content_size.width - block_offset - phys_size.width,
            y: inline_offset,
        },
        (WritingMode::VerticalRl, TextDirection::Rtl) => LayoutPoint {
            x: container_content_size.width - block_offset - phys_size.width,
            y: container_content_size.height - inline_offset - phys_size.height,
        },
        (WritingMode::VerticalLr, TextDirection::Ltr) => LayoutPoint {
            x: block_offset,
            y: inline_offset,
        },
        (WritingMode::VerticalLr, TextDirection::Rtl) => LayoutPoint {
            x: block_offset,
            y: container_content_size.height - inline_offset - phys_size.height,
        },
    };
    LayoutRect {
        origin,
        size: phys_size,
    }
}

/// Resolves CSS `float` (`left`, `right`, `inline-start`, `inline-end`) into a logical inline-axis side.
/// Under CSS Writing Modes §7.1, `float: left` maps to line-left (`inline-start` in LTR, `inline-end` in RTL).
#[inline]
pub fn resolve_logical_float(side: FloatMode, dir: TextDirection) -> LogicalFloatSide {
    match (side, dir) {
        (FloatMode::None, _) => LogicalFloatSide::None,
        (FloatMode::InlineStart, _) => LogicalFloatSide::InlineStart,
        (FloatMode::InlineEnd, _) => LogicalFloatSide::InlineEnd,
        (FloatMode::Left, TextDirection::Ltr) | (FloatMode::Right, TextDirection::Rtl) => {
            LogicalFloatSide::InlineStart
        }
        (FloatMode::Right, TextDirection::Ltr) | (FloatMode::Left, TextDirection::Rtl) => {
            LogicalFloatSide::InlineEnd
        }
    }
}

/// Resolves CSS `clear` into a logical inline-axis clear mode.
#[inline]
pub fn resolve_logical_clear(clear: ClearMode, dir: TextDirection) -> LogicalClearSide {
    match (clear, dir) {
        (ClearMode::None, _) => LogicalClearSide::None,
        (ClearMode::Both, _) => LogicalClearSide::Both,
        (ClearMode::InlineStart, _) => LogicalClearSide::InlineStart,
        (ClearMode::InlineEnd, _) => LogicalClearSide::InlineEnd,
        (ClearMode::Left, TextDirection::Ltr) | (ClearMode::Right, TextDirection::Rtl) => {
            LogicalClearSide::InlineStart
        }
        (ClearMode::Right, TextDirection::Ltr) | (ClearMode::Left, TextDirection::Rtl) => {
            LogicalClearSide::InlineEnd
        }
    }
}

/// Returns `true` if `ch` is set upright in vertical writing mode (`text-orientation: mixed`),
/// vs rotated 90° clockwise sideways (Latin/ASCII/Cyrillic).
#[inline]
pub fn is_upright_in_vertical(ch: char) -> bool {
    is_east_asian(ch)
}

/// Measures the inline advance of `text` in vertical writing mode (`text-orientation: mixed`):
/// - Upright East Asian characters contribute `1em` (`font_size_px`) along the vertical inline axis.
/// - Sideways Latin runs delegate to `measurer.measure_advance` (their horizontal glyph advance becomes vertical inline advance).
pub fn measure_vertical_inline_advance<T: TextMeasurer>(
    text: &str,
    style: &TextLayoutStyle,
    measurer: &mut T,
) -> f32 {
    let font_size = style.font_size_px.max(1.0);
    let mut total = 0.0_f32;
    let mut latin_buf = String::new();

    for ch in text.chars() {
        if is_upright_in_vertical(ch) {
            if !latin_buf.is_empty() {
                total += measurer.measure_advance(&latin_buf, style);
                latin_buf.clear();
            }
            total += font_size;
        } else {
            latin_buf.push(ch);
        }
    }
    if !latin_buf.is_empty() {
        total += measurer.measure_advance(&latin_buf, style);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use layout_fc::text::DeterministicTestMeasurer;

    #[test]
    fn vertical_rl_and_vertical_lr_block_progression_and_edge_mapping() {
        let edges = BoxEdges {
            top: 4.0,
            right: 8.0,
            bottom: 12.0,
            left: 16.0,
        };
        let l_rl = physical_to_logical_edges(edges, WritingMode::VerticalRl, TextDirection::Ltr);
        assert_eq!(
            l_rl,
            LogicalEdges {
                block_start: 8.0,
                block_end: 16.0,
                inline_start: 4.0,
                inline_end: 12.0,
            }
        );
        assert_eq!(
            logical_to_physical_edges(l_rl, WritingMode::VerticalRl, TextDirection::Ltr),
            edges
        );

        let container = LayoutSize {
            width: 200.0,
            height: 300.0,
        };
        // Two consecutive blocks of block_size=40, inline_size=100 in vertical-rl:
        // Block 1 at block_offset=0 -> x = 200 - 0 - 40 = 160
        // Block 2 at block_offset=40 -> x = 200 - 40 - 40 = 120
        let b1_rl = logical_rect_to_physical(
            0.0,
            0.0,
            LogicalSize {
                inline_size: 100.0,
                block_size: 40.0,
            },
            container,
            WritingMode::VerticalRl,
            TextDirection::Ltr,
        );
        let b2_rl = logical_rect_to_physical(
            0.0,
            40.0,
            LogicalSize {
                inline_size: 100.0,
                block_size: 40.0,
            },
            container,
            WritingMode::VerticalRl,
            TextDirection::Ltr,
        );
        assert_eq!(b1_rl, LayoutRect::new(160.0, 0.0, 40.0, 100.0));
        assert_eq!(b2_rl, LayoutRect::new(120.0, 0.0, 40.0, 100.0));

        // Same blocks in vertical-lr progress left-to-right: x=0, then x=40
        let b1_lr = logical_rect_to_physical(
            0.0,
            0.0,
            LogicalSize {
                inline_size: 100.0,
                block_size: 40.0,
            },
            container,
            WritingMode::VerticalLr,
            TextDirection::Ltr,
        );
        let b2_lr = logical_rect_to_physical(
            0.0,
            40.0,
            LogicalSize {
                inline_size: 100.0,
                block_size: 40.0,
            },
            container,
            WritingMode::VerticalLr,
            TextDirection::Ltr,
        );
        assert_eq!(b1_lr, LayoutRect::new(0.0, 0.0, 40.0, 100.0));
        assert_eq!(b2_lr, LayoutRect::new(40.0, 0.0, 40.0, 100.0));
    }

    #[test]
    fn float_logical_mapping_and_upright_cjk_vs_sideways_latin_metrics() {
        assert_eq!(
            resolve_logical_float(FloatMode::InlineStart, TextDirection::Ltr),
            LogicalFloatSide::InlineStart
        );
        assert_eq!(
            resolve_logical_float(FloatMode::Left, TextDirection::Rtl),
            LogicalFloatSide::InlineEnd
        );

        let mut measurer = DeterministicTestMeasurer::new(); // 0.6 * 20 = 12px for Latin
        let style = TextLayoutStyle {
            font_size_px: 20.0,
            line_height_px: 24.0,
            ..Default::default()
        };
        // 2 upright CJK chars (2 * 20 = 40px) + 2 sideways Latin chars (2 * 12 = 24px) = 64px
        let adv = measure_vertical_inline_advance("日本語ab", &style, &mut measurer);
        assert!((adv - (3.0 * 20.0 + 2.0 * 12.0)).abs() < 0.01);
        assert!(is_upright_in_vertical('漢'));
        assert!(!is_upright_in_vertical('A'));
    }
}
