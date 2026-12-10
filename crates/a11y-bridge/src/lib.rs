#![forbid(unsafe_code)]
//! Clean-room HTML5 & WAI-ARIA accessibility tree bridge emitting `accesskit::TreeUpdate`.

pub mod role_map;
pub mod tree_builder;

pub use role_map::resolve_element_role;
pub use tree_builder::{build_accessibility_tree, layout_rect_to_accesskit};
