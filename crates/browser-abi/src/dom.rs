//! Frozen DOM tree, mutation observation, and event dispatch contracts.

use bitflags::bitflags;
use serde::{Deserialize, Serialize};

/// Opaque DOM node identifier within a document tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u64);

/// Opaque DOM document identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DocumentId(pub u64);

/// Opaque EventTarget identifier (Window, Document, Node, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EventTargetId(pub u64);

bitflags! {
    /// Dynamic pseudo-class and interactive element state bitflags.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct ElementState: u32 {
        const HOVER = 1 << 0;
        const FOCUS = 1 << 1;
        const FOCUS_VISIBLE = 1 << 2;
        const ACTIVE = 1 << 3;
        const DISABLED = 1 << 4;
        const CHECKED = 1 << 5;
        const LINK = 1 << 6;
        const VISITED = 1 << 7;
        const TARGET = 1 << 8;
        const READ_ONLY = 1 << 9;
        const REQUIRED = 1 << 10;
        const INVALID = 1 << 11;
    }
}

/// Read-only element view consumed by CSS selector matching and cascade engines.
pub trait DomElement {
    fn node_id(&self) -> NodeId;
    fn tag_name(&self) -> &str;
    fn namespace_uri(&self) -> Option<&str>;
    fn id(&self) -> Option<&str>;
    fn has_class(&self, class_name: &str) -> bool;
    fn class_list(&self) -> Vec<&str>;
    fn attr(&self, name: &str) -> Option<&str>;
    fn parent_element(&self) -> Option<NodeId>;
    fn prev_sibling_element(&self) -> Option<NodeId>;
    fn next_sibling_element(&self) -> Option<NodeId>;
    fn first_child_element(&self) -> Option<NodeId>;
    fn last_child_element(&self) -> Option<NodeId>;
    fn is_empty_element(&self) -> bool;
    fn element_state(&self) -> ElementState;
}

/// Granular DOM tree mutation records emitted to style/layout invalidation and observers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DomMutation {
    ChildListAdded {
        parent: NodeId,
        node: NodeId,
        previous_sibling: Option<NodeId>,
        next_sibling: Option<NodeId>,
    },
    ChildListRemoved {
        parent: NodeId,
        node: NodeId,
        previous_sibling: Option<NodeId>,
        next_sibling: Option<NodeId>,
    },
    AttributeChanged {
        element: NodeId,
        name: String,
        namespace_uri: Option<String>,
        old_value: Option<String>,
        new_value: Option<String>,
    },
    CharacterDataChanged {
        node: NodeId,
        old_value: Option<String>,
        new_value: String,
    },
    StateChanged {
        element: NodeId,
        old_state: ElementState,
        new_state: ElementState,
    },
}

/// Sink collecting DOM mutations for incremental restyle and relayout.
pub trait DomMutationSink {
    fn record_mutation(&mut self, mutation: DomMutation);
    fn flush_mutations(&mut self) -> Vec<DomMutation>;
}

/// W3C DOM Event propagation phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EventPhase {
    None = 0,
    Capturing = 1,
    AtTarget = 2,
    Bubbling = 3,
}

/// Event descriptor routed through `EventDispatch`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchEvent {
    pub event_type: String,
    pub target: EventTargetId,
    pub bubbles: bool,
    pub cancelable: bool,
    pub composed: bool,
    pub default_prevented: bool,
}

impl DispatchEvent {
    pub fn new(
        event_type: impl Into<String>,
        target: EventTargetId,
        bubbles: bool,
        cancelable: bool,
        composed: bool,
    ) -> Self {
        Self {
            event_type: event_type.into(),
            target,
            bubbles,
            cancelable,
            composed,
            default_prevented: false,
        }
    }

    pub fn prevent_default(&mut self) {
        if self.cancelable {
            self.default_prevented = true;
        }
    }
}

/// Event listener registration and dispatch boundary.
pub trait EventDispatch {
    fn dispatch_event(&mut self, event: &mut DispatchEvent) -> bool;
    fn add_listener_slot(&mut self, target: EventTargetId, event_type: &str, capture: bool) -> u64;
    fn remove_listener_slot(&mut self, target: EventTargetId, slot_id: u64) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct MockElement {
        id_num: NodeId,
        tag: &'static str,
        dom_id: Option<&'static str>,
        classes: Vec<&'static str>,
        attrs: BTreeMap<&'static str, &'static str>,
        parent: Option<NodeId>,
        state: ElementState,
    }

    impl DomElement for MockElement {
        fn node_id(&self) -> NodeId {
            self.id_num
        }

        fn tag_name(&self) -> &str {
            self.tag
        }

        fn namespace_uri(&self) -> Option<&str> {
            Some("http://www.w3.org/1999/xhtml")
        }

        fn id(&self) -> Option<&str> {
            self.dom_id
        }

        fn has_class(&self, class_name: &str) -> bool {
            self.classes.contains(&class_name)
        }

        fn class_list(&self) -> Vec<&str> {
            self.classes.clone()
        }

        fn attr(&self, name: &str) -> Option<&str> {
            self.attrs.get(name).copied()
        }

        fn parent_element(&self) -> Option<NodeId> {
            self.parent
        }

        fn prev_sibling_element(&self) -> Option<NodeId> {
            None
        }

        fn next_sibling_element(&self) -> Option<NodeId> {
            None
        }

        fn first_child_element(&self) -> Option<NodeId> {
            None
        }

        fn last_child_element(&self) -> Option<NodeId> {
            None
        }

        fn is_empty_element(&self) -> bool {
            true
        }

        fn element_state(&self) -> ElementState {
            self.state
        }
    }

    #[derive(Default)]
    struct MockBus {
        mutations: Vec<DomMutation>,
        next_slot: u64,
        slots: BTreeMap<u64, (EventTargetId, String, bool)>,
        cancel_on_dispatch: bool,
    }

    impl DomMutationSink for MockBus {
        fn record_mutation(&mut self, mutation: DomMutation) {
            self.mutations.push(mutation);
        }

        fn flush_mutations(&mut self) -> Vec<DomMutation> {
            core::mem::take(&mut self.mutations)
        }
    }

    impl EventDispatch for MockBus {
        fn dispatch_event(&mut self, event: &mut DispatchEvent) -> bool {
            if self.cancel_on_dispatch {
                event.prevent_default();
            }
            !event.default_prevented
        }

        fn add_listener_slot(
            &mut self,
            target: EventTargetId,
            event_type: &str,
            capture: bool,
        ) -> u64 {
            self.next_slot += 1;
            self.slots
                .insert(self.next_slot, (target, event_type.to_string(), capture));
            self.next_slot
        }

        fn remove_listener_slot(&mut self, target: EventTargetId, slot_id: u64) -> bool {
            match self.slots.get(&slot_id) {
                Some((owner, _, _)) if *owner == target => self.slots.remove(&slot_id).is_some(),
                _ => false,
            }
        }
    }

    #[test]
    fn dom_element_and_mutation_sink_work() {
        let mut attrs = BTreeMap::new();
        attrs.insert("data-role", "nav");
        let el = MockElement {
            id_num: NodeId(10),
            tag: "nav",
            dom_id: Some("main-nav"),
            classes: vec!["primary", "sticky"],
            attrs,
            parent: Some(NodeId(1)),
            state: ElementState::HOVER | ElementState::FOCUS_VISIBLE,
        };

        assert_eq!(el.node_id(), NodeId(10));
        assert_eq!(el.tag_name(), "nav");
        assert_eq!(el.id(), Some("main-nav"));
        assert!(el.has_class("primary"));
        assert!(!el.has_class("hidden"));
        assert_eq!(el.attr("data-role"), Some("nav"));
        assert!(el.element_state().contains(ElementState::HOVER));
        assert!(el.element_state().contains(ElementState::FOCUS_VISIBLE));

        let mut bus = MockBus::default();
        bus.record_mutation(DomMutation::StateChanged {
            element: el.node_id(),
            old_state: ElementState::empty(),
            new_state: el.element_state(),
        });
        assert_eq!(bus.flush_mutations().len(), 1);
        assert!(bus.flush_mutations().is_empty());
    }

    #[test]
    fn event_dispatch_respects_cancelable_and_listener_slots() {
        let mut bus = MockBus {
            cancel_on_dispatch: true,
            ..Default::default()
        };
        let target = EventTargetId(5);
        let slot = bus.add_listener_slot(target, "click", false);
        assert!(slot > 0);
        assert!(!bus.remove_listener_slot(EventTargetId(99), slot));
        assert!(bus.remove_listener_slot(target, slot));

        let mut cancelable = DispatchEvent::new("click", target, true, true, true);
        assert!(!bus.dispatch_event(&mut cancelable));
        assert!(cancelable.default_prevented);

        let mut non_cancelable = DispatchEvent::new("scroll", target, false, false, false);
        assert!(bus.dispatch_event(&mut non_cancelable));
        assert!(!non_cancelable.default_prevented);
    }
}
