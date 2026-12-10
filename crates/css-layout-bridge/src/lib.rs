#![forbid(unsafe_code)]
//! Clean-room bridge connecting `dom-core` and `css-cascade` to `layout-fc` and `DisplayList`.

pub mod display_list;
pub mod snapshot;
pub mod style_map;

pub use display_list::build_display_list;
pub use snapshot::{
    DomLayoutTreeAdapter, LayoutFrameOutput, SnapshotBoxNode, layout_and_paint_document,
    to_snapshot_json, to_snapshot_tree,
};
pub use style_map::style_to_layout;
