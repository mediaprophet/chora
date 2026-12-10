#![forbid(unsafe_code)]
//! Clean-room extended CSS layout crate (`WP-10` Worker 10A).
//!
//! Implements `browser_abi::layout::{FormattingContext, ExclusionSpace}` over
//! `dom-core`, `css-cascade`, `css-syntax`, `css-selectors`, and `layout-fc`
//! (delegating Flex/Grid sub-trees to `layout_fc::taffy_bridge::solve_taffy_container`).

pub mod dispatcher;
pub mod exclusion;
pub mod ifc_ext;
pub mod math;
pub mod stacking;
pub mod style_ext;
pub mod table_ext;
pub mod types;
pub mod writing_modes;

pub use dispatcher::{ExtendedLayoutDispatcher, apply_sticky_offsets, layout_document_extended};
pub use exclusion::MultiLevelExclusionSpace;
pub use stacking::build_display_list_css2;
pub use style_ext::ExtendedStyleMap;
pub use types::{
    BorderCollapseMode, BreakHint, CaptionSide, ExtendedLayoutOutput, ExtendedNodeProps,
    ExtendedRunPlacement, LineBreakRule, MathDrawPrimitive, StickyConstraints, TableLayoutMode,
    TableSpanMeta, UnicodeBidiMode, VerticalAlignMode, WordBreakMode,
};
