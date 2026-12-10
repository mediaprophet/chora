#![forbid(unsafe_code)]
//! Clean-room Oilpan DOM core, W3C EventDispatch, `html5ever` TreeSink, and CSS Cascade host.

pub mod events;
pub mod gc_heap;
pub mod html_parser;
pub mod style_host;
pub mod tree;

pub use events::{EventDispatchState, ListenerRecord};
pub use gc_heap::{ListenerSlot, OilpanDomHeap, StrongMember, TracedReference, WeakMember};
pub use html_parser::{parse_html_document, parse_html_fragment};
pub use style_host::DocumentStyleHost;
pub use tree::{
    DocumentTree, DomAttribute, DomError, DomNode, ElementData, ElementNodeView, NodeKind,
};
