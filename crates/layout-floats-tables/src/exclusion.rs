//! Multi-level float exclusion space (`10A-2`) implementing CSS 2.2 §9.5.1 float placement,
//! multi-shelf stair-stepping, `clear`, speculative `snapshot_len`/`restore_len`,
//! and BFC-avoiding-floats placement.

use browser_abi::layout::{BoxEdges, ExclusionSpace, FloatExclusion, LayoutRect, LayoutSize};
use browser_abi::style::{ClearMode, FloatMode, TextDirection, WritingMode};

/// Multi-level float exclusion tracker implementing [`browser_abi::layout::ExclusionSpace`].
#[derive(Clone, Debug, Default)]
pub struct MultiLevelExclusionSpace {
    floats: Vec<FloatExclusion>,
    /// Tracks the lowest `y` of any float or line box barrier for CSS 2.2 §9.5.1 rules 5 & 6.
    min_top_y: f32,
}

impl MultiLevelExclusionSpace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn floats(&self) -> &[FloatExclusion] {
        &self.floats
    }

    /// Advances the CSS 2.2 §9.5.1 rule 6 barrier (a float cannot be higher than an earlier line box).
    pub fn record_line_top(&mut self, line_y: f32) {
        self.min_top_y = self.min_top_y.max(line_y);
    }

    /// Resolves `InlineStart` / `InlineEnd` against `TextDirection` and `WritingMode`.
    #[inline]
    pub fn resolve_float_side(
        side: FloatMode,
        direction: TextDirection,
        _writing_mode: WritingMode,
    ) -> FloatMode {
        match (side, direction) {
            (FloatMode::InlineStart, TextDirection::Ltr) => FloatMode::Left,
            (FloatMode::InlineStart, TextDirection::Rtl) => FloatMode::Right,
            (FloatMode::InlineEnd, TextDirection::Ltr) => FloatMode::Right,
            (FloatMode::InlineEnd, TextDirection::Rtl) => FloatMode::Left,
            (other, _) => other,
        }
    }

    /// Resolves `ClearMode::InlineStart` / `InlineEnd` against `TextDirection` and `WritingMode`.
    #[inline]
    pub fn resolve_clear_mode(
        clear: ClearMode,
        direction: TextDirection,
        _writing_mode: WritingMode,
    ) -> ClearMode {
        match (clear, direction) {
            (ClearMode::InlineStart, TextDirection::Ltr) => ClearMode::Left,
            (ClearMode::InlineStart, TextDirection::Rtl) => ClearMode::Right,
            (ClearMode::InlineEnd, TextDirection::Ltr) => ClearMode::Right,
            (ClearMode::InlineEnd, TextDirection::Rtl) => ClearMode::Left,
            (other, _) => other,
        }
    }

    /// Places a float according to CSS 2.2 §9.5.1 rules 1–9:
    /// - Never higher than `min_y`, any earlier float top (rule 5), or clearance (`clear`).
    /// - Avoids colliding with existing left/right floats; steps down along float bottom shelves
    ///   until `margin_w` fits in `(band_left, band_width)` or no floats remain on the shelf.
    /// - Handles negative margins cleanly (`outer_w = (border_w + margin.left + margin.right).max(0.0)`).
    ///
    /// Places a float inside `[sub_left, sub_left + sub_width]` within the BFC exclusion space.
    #[allow(clippy::too_many_arguments)]
    pub fn place_float_in_sub_band(
        &mut self,
        side: FloatMode,
        direction: TextDirection,
        writing_mode: WritingMode,
        border_box_size: LayoutSize,
        margin: BoxEdges,
        min_y: f32,
        sub_left: f32,
        sub_width: f32,
        clear: ClearMode,
    ) -> FloatExclusion {
        let resolved_side = Self::resolve_float_side(side, direction, writing_mode);
        let resolved_clear = Self::resolve_clear_mode(clear, direction, writing_mode);

        let mut y = self
            .clear_y(resolved_clear, min_y)
            .max(self.min_top_y)
            .max(0.0);
        for existing in &self.floats {
            y = y.max(existing.margin_box.origin.y);
        }

        let margin_w = (border_box_size.width + margin.left + margin.right).max(0.0);
        let margin_h = (border_box_size.height + margin.top + margin.bottom).max(0.0);
        let probe_h = margin_h.max(0.5);
        let sub_right = sub_left + sub_width.max(0.0);

        let (band_left, band_width) = loop {
            let (raw_left, raw_w) = self.available_band(y, probe_h, sub_right);
            let left = raw_left.max(sub_left);
            let right = (raw_left + raw_w).min(sub_right);
            let avail_w = (right - left).max(0.0);
            let has_overlapping_floats = self.any_float_overlaps(y, probe_h);
            if avail_w + 0.01 >= margin_w || !has_overlapping_floats {
                break (left, avail_w);
            }
            match self.next_shelf_after(y, probe_h) {
                Some(next_y) if next_y > y => y = next_y,
                _ => break (left, avail_w),
            }
        };

        let margin_x = match resolved_side {
            FloatMode::Right => (band_left + band_width - margin_w).max(band_left),
            FloatMode::Left | FloatMode::None | FloatMode::InlineStart | FloatMode::InlineEnd => {
                band_left
            }
        };

        let margin_box = LayoutRect::new(margin_x, y, margin_w, margin_h);
        let border_rect = LayoutRect::new(
            margin_x + margin.left,
            y + margin.top,
            border_box_size.width,
            border_box_size.height,
        );

        let exclusion = FloatExclusion {
            side: resolved_side,
            rect: border_rect,
            margin_box,
        };
        self.insert_float(exclusion);
        exclusion
    }

    #[allow(clippy::too_many_arguments)]
    pub fn place_float(
        &mut self,
        side: FloatMode,
        direction: TextDirection,
        writing_mode: WritingMode,
        border_box_size: LayoutSize,
        margin: BoxEdges,
        min_y: f32,
        containing_width: f32,
        clear: ClearMode,
    ) -> FloatExclusion {
        self.place_float_in_sub_band(
            side,
            direction,
            writing_mode,
            border_box_size,
            margin,
            min_y,
            0.0,
            containing_width,
            clear,
        )
    }

    /// Finds `(x, y)` for a new BFC box (e.g. `overflow: hidden` or `table`) that must NOT
    /// overlap any float in the exclusion space, stepping down past floats if `needed_w` does not fit.
    #[allow(clippy::too_many_arguments)]
    pub fn place_bfc_avoiding_floats(
        &self,
        min_y: f32,
        needed_w: f32,
        needed_h: f32,
        containing_width: f32,
        clear: ClearMode,
        direction: TextDirection,
        writing_mode: WritingMode,
    ) -> (f32, f32, f32) {
        self.place_bfc_avoiding_floats_in_sub_band(
            min_y,
            needed_w,
            needed_h,
            0.0,
            containing_width,
            clear,
            direction,
            writing_mode,
        )
    }

    /// Finds `(x, y, band_w)` inside `[sub_left, sub_left + sub_width]` for a new BFC box
    /// (e.g. `overflow: hidden`, `flow-root`, or `table`) avoiding non-empty floats.
    #[allow(clippy::too_many_arguments)]
    pub fn place_bfc_avoiding_floats_in_sub_band(
        &self,
        min_y: f32,
        needed_w: f32,
        needed_h: f32,
        sub_left: f32,
        sub_width: f32,
        clear: ClearMode,
        direction: TextDirection,
        writing_mode: WritingMode,
    ) -> (f32, f32, f32) {
        let resolved_clear = Self::resolve_clear_mode(clear, direction, writing_mode);
        let mut y = self.clear_y(resolved_clear, min_y).max(0.0);
        let probe_h = needed_h.max(1.0);
        let sub_right = sub_left + sub_width.max(0.0);

        loop {
            let (raw_left, raw_w) = self.available_band(y, probe_h, sub_right);
            let band_left = raw_left.max(sub_left);
            let band_right = (raw_left + raw_w).min(sub_right);
            let band_w = (band_right - band_left).max(0.0);
            if band_w + 0.01 >= needed_w
                || !self.any_non_empty_float_overlaps_sub_band(y, probe_h, sub_left, sub_right)
            {
                return (band_left, y, band_w);
            }
            match self.next_shelf_after(y, probe_h) {
                Some(next_y) if next_y > y => y = next_y,
                _ => return (band_left, y, band_w),
            }
        }
    }

    /// Returns the lowest bottom edge among floats in this exclusion space (`0.0` if empty).
    pub fn max_float_bottom(&self) -> f32 {
        self.floats
            .iter()
            .map(|f| f.margin_box.bottom())
            .fold(0.0_f32, f32::max)
    }

    /// Returns the next float bottom edge strictly above `y` that overlaps `[y, y + height)`.
    pub fn next_shelf_after(&self, y: f32, height: f32) -> Option<f32> {
        let band_bottom = y + height.max(0.0);
        let mut best = f32::INFINITY;
        for f in &self.floats {
            if f.margin_box.size.width <= 0.0 {
                continue;
            }
            let top = f.margin_box.origin.y;
            let bottom = f.margin_box.bottom();
            let overlaps = if height <= 0.0 {
                top <= y && bottom > y
            } else {
                bottom > y && top < band_bottom
            };
            if overlaps && bottom > y {
                best = best.min(bottom);
            }
        }
        if best.is_finite() { Some(best) } else { None }
    }

    fn any_float_overlaps(&self, y: f32, height: f32) -> bool {
        let band_bottom = y + height.max(0.0);
        self.floats.iter().any(|f| {
            if f.margin_box.size.width <= 0.0 {
                return false;
            }
            let top = f.margin_box.origin.y;
            let bottom = f.margin_box.bottom();
            if height <= 0.0 {
                top <= y && bottom > y
            } else {
                bottom > y && top < band_bottom
            }
        })
    }

    fn any_non_empty_float_overlaps_sub_band(
        &self,
        y: f32,
        height: f32,
        sub_left: f32,
        sub_right: f32,
    ) -> bool {
        let band_bottom = y + height.max(0.0);
        self.floats.iter().any(|f| {
            if f.margin_box.size.width <= 0.0 {
                return false;
            }
            if f.margin_box.right() <= sub_left || f.margin_box.origin.x >= sub_right {
                return false;
            }
            let top = f.margin_box.origin.y;
            let bottom = f.margin_box.bottom();
            if height <= 0.0 {
                top <= y && bottom > y
            } else {
                bottom > y && top < band_bottom
            }
        })
    }
}

impl ExclusionSpace for MultiLevelExclusionSpace {
    fn insert_float(&mut self, exclusion: FloatExclusion) {
        self.min_top_y = self.min_top_y.max(exclusion.margin_box.origin.y);
        self.floats.push(exclusion);
    }

    fn available_band(&self, y: f32, height: f32, containing_width: f32) -> (f32, f32) {
        let mut left = 0.0_f32;
        let mut right = containing_width.max(0.0);
        let band_bottom = y + height.max(0.0);

        for f in &self.floats {
            let top = f.margin_box.origin.y;
            let bottom = f.margin_box.bottom();
            let overlaps = if height <= 0.0 {
                top <= y && bottom > y
            } else {
                bottom > y && top < band_bottom
            };
            if overlaps && f.margin_box.size.width > 0.0 {
                match f.side {
                    FloatMode::Left | FloatMode::InlineStart => {
                        left = left.max(f.margin_box.right());
                    }
                    FloatMode::Right | FloatMode::InlineEnd => {
                        right = right.min(f.margin_box.origin.x);
                    }
                    FloatMode::None => {}
                }
            }
        }
        (left, (right - left).max(0.0))
    }

    fn clear_y(&self, clear: ClearMode, current_y: f32) -> f32 {
        let mut target = current_y;
        for f in &self.floats {
            let matches_side = match (clear, f.side) {
                (ClearMode::None, _) => false,
                (
                    ClearMode::Left | ClearMode::InlineStart,
                    FloatMode::Left | FloatMode::InlineStart,
                ) => true,
                (
                    ClearMode::Right | ClearMode::InlineEnd,
                    FloatMode::Right | FloatMode::InlineEnd,
                ) => true,
                (ClearMode::Both, _) => f.side != FloatMode::None,
                _ => false,
            };
            if matches_side {
                target = target.max(f.margin_box.bottom());
            }
        }
        target
    }

    fn snapshot_len(&self) -> usize {
        self.floats.len()
    }

    fn restore_len(&mut self, len: usize) {
        self.floats.truncate(len);
        self.min_top_y = self
            .floats
            .iter()
            .map(|f| f.margin_box.origin.y)
            .fold(0.0_f32, f32::max);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_float_stair_stepping_and_negative_margin_avoidance() {
        let mut space = MultiLevelExclusionSpace::new();

        // First left float: 100x100 at (0, 0)
        let f1 = space.place_float(
            FloatMode::Left,
            TextDirection::Ltr,
            WritingMode::HorizontalTb,
            LayoutSize {
                width: 100.0,
                height: 100.0,
            },
            BoxEdges::default(),
            0.0,
            300.0,
            ClearMode::None,
        );
        assert_eq!(f1.rect, LayoutRect::new(0.0, 0.0, 100.0, 100.0));

        // Second left float with negative margin-left: -100px, width 50, height 30 at y=50
        let f2 = space.place_float(
            FloatMode::Left,
            TextDirection::Ltr,
            WritingMode::HorizontalTb,
            LayoutSize {
                width: 50.0,
                height: 30.0,
            },
            BoxEdges {
                left: -100.0,
                ..BoxEdges::default()
            },
            50.0,
            300.0,
            ClearMode::None,
        );
        // Margin box starts at x=100 with outer width 0 -> border box starts at x=0
        assert_eq!(f2.margin_box.origin.x, 100.0);
        assert_eq!(f2.rect.origin.x, 0.0);

        // Third left float (50x10) at y=60 must STILL avoid f1 and sit at x=100!
        let f3 = space.place_float(
            FloatMode::Left,
            TextDirection::Ltr,
            WritingMode::HorizontalTb,
            LayoutSize {
                width: 50.0,
                height: 10.0,
            },
            BoxEdges::default(),
            60.0,
            300.0,
            ClearMode::None,
        );
        assert_eq!(f3.rect.origin.x, 100.0);
        assert_eq!(f3.rect.origin.y, 60.0);
    }

    #[test]
    fn bfc_avoiding_floats_and_speculative_restore() {
        let mut space = MultiLevelExclusionSpace::new();
        space.place_float(
            FloatMode::Left,
            TextDirection::Ltr,
            WritingMode::HorizontalTb,
            LayoutSize {
                width: 120.0,
                height: 40.0,
            },
            BoxEdges::default(),
            0.0,
            300.0,
            ClearMode::None,
        );
        let snap = space.snapshot_len();
        space.place_float(
            FloatMode::Right,
            TextDirection::Ltr,
            WritingMode::HorizontalTb,
            LayoutSize {
                width: 100.0,
                height: 80.0,
            },
            BoxEdges::default(),
            0.0,
            300.0,
            ClearMode::None,
        );

        // Available at y=0 is 300 - 120 - 100 = 80px.
        // A 150px BFC fits at y=40 (where left float ends -> 200px available).
        let (x, y, w) = space.place_bfc_avoiding_floats(
            0.0,
            150.0,
            30.0,
            300.0,
            ClearMode::None,
            TextDirection::Ltr,
            WritingMode::HorizontalTb,
        );
        assert_eq!((x, y, w), (0.0, 40.0, 200.0));

        // A 250px BFC must drop below both floats to y=80.
        let (x2, y2, w2) = space.place_bfc_avoiding_floats(
            0.0,
            250.0,
            30.0,
            300.0,
            ClearMode::None,
            TextDirection::Ltr,
            WritingMode::HorizontalTb,
        );
        assert_eq!((x2, y2, w2), (0.0, 80.0, 300.0));

        assert_eq!(space.clear_y(ClearMode::Left, 0.0), 40.0);
        assert_eq!(space.clear_y(ClearMode::Right, 0.0), 80.0);
        assert_eq!(space.clear_y(ClearMode::Both, 0.0), 80.0);

        space.restore_len(snap);
        assert_eq!(space.snapshot_len(), 1);
        assert_eq!(space.available_band(10.0, 10.0, 300.0), (120.0, 180.0));
    }
}
