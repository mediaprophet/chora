//! Frozen root formatting context, float exclusion space, layout tree, and display list contracts.

use crate::dom::NodeId;
use crate::style::{ClearMode, FloatMode, RgbaColor};
use serde::{Deserialize, Serialize};

/// Formatting context algorithm responsible for laying out a box subtree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FormattingContextKind {
    Block,
    Inline,
    Flex,
    Grid,
    Table,
    Positioned,
}

/// Delegated low-level sub-solver kind (`taffy` Flex or Grid).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SubSolverKind {
    TaffyFlex,
    TaffyGrid,
}

/// CSS sizing constraint passed to formatting contexts.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AvailableSpace {
    Definite(f32),
    MinContent,
    MaxContent,
}

/// 2D point in CSS pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayoutPoint {
    pub x: f32,
    pub y: f32,
}

/// 2D size in CSS pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayoutSize {
    pub width: f32,
    pub height: f32,
}

/// Axis-aligned rectangle in CSS pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayoutRect {
    pub origin: LayoutPoint,
    pub size: LayoutSize,
}

impl LayoutRect {
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            origin: LayoutPoint { x, y },
            size: LayoutSize { width, height },
        }
    }

    pub fn right(self) -> f32 {
        self.origin.x + self.size.width
    }

    pub fn bottom(self) -> f32 {
        self.origin.y + self.size.height
    }
}

/// Resolved box edges in CSS pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoxEdges {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

/// Placed float rectangle recorded inside an `ExclusionSpace`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloatExclusion {
    pub side: FloatMode,
    pub rect: LayoutRect,
    pub margin_box: LayoutRect,
}

/// Float exclusion space tracked across a Block Formatting Context (BFC).
pub trait ExclusionSpace {
    fn insert_float(&mut self, exclusion: FloatExclusion);
    fn available_band(&self, y: f32, height: f32, containing_width: f32) -> (f32, f32);
    fn clear_y(&self, clear: ClearMode, current_y: f32) -> f32;
    fn snapshot_len(&self) -> usize;
    fn restore_len(&mut self, len: usize);
}

/// Laid-out box tree node produced by `FormattingContext`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayoutBox {
    pub node: NodeId,
    pub fc_kind: FormattingContextKind,
    pub border_box: LayoutRect,
    pub padding: BoxEdges,
    pub border: BoxEdges,
    pub margin: BoxEdges,
    pub content_size: LayoutSize,
    pub baseline: Option<f32>,
    pub children: Vec<LayoutBox>,
}

/// Root formatting context dispatcher contract (`layout-fc` / `layout-floats-tables`).
pub trait FormattingContext {
    fn layout_root(&mut self, root: NodeId, viewport: LayoutSize) -> LayoutBox;
    fn layout_bfc(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        exclusions: &mut dyn ExclusionSpace,
    ) -> LayoutBox;
    fn layout_ifc(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        exclusions: &dyn ExclusionSpace,
    ) -> LayoutBox;
    fn layout_table(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
    ) -> LayoutBox;
    fn dispatch_sub_solver(
        &mut self,
        kind: SubSolverKind,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
    ) -> LayoutBox;
}

/// Flat display-list command emitted from layout to the Vello/Etalon compositor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DisplayItem {
    SolidRect {
        rect: LayoutRect,
        color: RgbaColor,
    },
    Border {
        rect: LayoutRect,
        widths: BoxEdges,
        color: RgbaColor,
    },
    GlyphRun {
        origin: LayoutPoint,
        text: String,
        font_size_px: f32,
        color: RgbaColor,
    },
    ClipPush {
        rect: LayoutRect,
    },
    ClipPop,
    StackingContextPush {
        z_index: i32,
        bounds: LayoutRect,
        opacity: f32,
    },
    StackingContextPop,
    GpuCanvasLayer {
        rect: LayoutRect,
        surface_id: u64,
    },
}

/// Ordered frame display list for a viewport.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DisplayList {
    pub items: Vec<DisplayItem>,
    pub viewport: LayoutSize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct SimpleExclusionSpace {
        floats: Vec<FloatExclusion>,
    }

    impl ExclusionSpace for SimpleExclusionSpace {
        fn insert_float(&mut self, exclusion: FloatExclusion) {
            self.floats.push(exclusion);
        }

        fn available_band(&self, y: f32, height: f32, containing_width: f32) -> (f32, f32) {
            let mut left = 0.0_f32;
            let mut right = containing_width;
            let band_bottom = y + height;

            for f in &self.floats {
                let top = f.margin_box.origin.y;
                let bottom = f.margin_box.bottom();
                if bottom > y && top < band_bottom {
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
                    (ClearMode::Left, FloatMode::Left)
                    | (ClearMode::InlineStart, FloatMode::InlineStart) => true,
                    (ClearMode::Right, FloatMode::Right)
                    | (ClearMode::InlineEnd, FloatMode::InlineEnd) => true,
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
        }
    }

    #[test]
    fn exclusion_space_computes_bands_clear_y_and_snapshots() {
        let mut space = SimpleExclusionSpace::default();
        space.insert_float(FloatExclusion {
            side: FloatMode::Left,
            rect: LayoutRect::new(0.0, 10.0, 100.0, 50.0),
            margin_box: LayoutRect::new(0.0, 10.0, 110.0, 60.0),
        });
        let snap = space.snapshot_len();
        space.insert_float(FloatExclusion {
            side: FloatMode::Right,
            rect: LayoutRect::new(700.0, 20.0, 100.0, 80.0),
            margin_box: LayoutRect::new(690.0, 20.0, 110.0, 80.0),
        });

        assert_eq!(space.available_band(25.0, 20.0, 800.0), (110.0, 580.0));
        assert_eq!(space.clear_y(ClearMode::Left, 0.0), 70.0);
        assert_eq!(space.clear_y(ClearMode::Right, 0.0), 100.0);
        assert_eq!(space.clear_y(ClearMode::Both, 0.0), 100.0);

        space.restore_len(snap);
        assert_eq!(space.snapshot_len(), 1);
        assert_eq!(space.available_band(25.0, 20.0, 800.0), (110.0, 690.0));
    }
}
