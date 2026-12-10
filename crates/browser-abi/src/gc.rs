//! Safe, V8-independent Oilpan garbage-collection tracing contracts.
//!
//! Mirrors `v8::cppgc` (`Member`, `WeakMember`, `TracedReference`, `GarbageCollected`,
//! `Visitor`, and `StackState`) in `#![forbid(unsafe_code)]` Rust so DOM/style/layout
//! crates can participate in GC tracing without linking `v8`.

use core::ffi::CStr;
use serde::{Deserialize, Serialize};

/// Stack scanning state reported to GC lifecycle hooks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GcStackState {
    MayContainHeapPointers,
    NoHeapPointers,
}

/// Stable wrapper type identifier tag paired with Oilpan/V8 `Object::wrap` bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GcWrapperTag(pub u16);

/// Reference strength of a traced GC edge slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GcSlotKind {
    StrongMember,
    WeakMember,
    TracedReference,
}

/// Snapshot of managed GC heap utilization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcHeapStats {
    pub used_bytes: usize,
    pub allocated_bytes: usize,
    pub object_count: usize,
}

/// Abstract visitor invoked during `GcTraced::trace`.
pub trait GcVisitor {
    fn visit_slot(&mut self, tag: GcWrapperTag, slot_id: u64, kind: GcSlotKind);
}

/// Safe tracing contract implemented by DOM nodes and WebIDL state structs.
pub trait GcTraced {
    fn trace(&self, visitor: &mut dyn GcVisitor);
}

/// Named GC-managed object contract mirroring `v8::cppgc::GarbageCollected::get_name`.
pub trait GcObject: GcTraced {
    fn gc_type_name(&self) -> &'static CStr;
}

/// Lifecycle observer invoked around GC mark/sweep cycles.
pub trait GcLifecycleHook {
    fn on_before_gc(&mut self, stack_state: GcStackState);
    fn on_after_gc(&mut self, stats: GcHeapStats);
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockNode {
        child_slot: u64,
        weak_parent_slot: Option<u64>,
        js_listener_slot: Option<u64>,
    }

    impl GcTraced for MockNode {
        fn trace(&self, visitor: &mut dyn GcVisitor) {
            visitor.visit_slot(GcWrapperTag(1), self.child_slot, GcSlotKind::StrongMember);
            if let Some(parent) = self.weak_parent_slot {
                visitor.visit_slot(GcWrapperTag(1), parent, GcSlotKind::WeakMember);
            }
            if let Some(listener) = self.js_listener_slot {
                visitor.visit_slot(GcWrapperTag(2), listener, GcSlotKind::TracedReference);
            }
        }
    }

    impl GcObject for MockNode {
        fn gc_type_name(&self) -> &'static CStr {
            c"MockNode"
        }
    }

    #[derive(Default)]
    struct RecordingVisitor {
        visited: Vec<(GcWrapperTag, u64, GcSlotKind)>,
    }

    impl GcVisitor for RecordingVisitor {
        fn visit_slot(&mut self, tag: GcWrapperTag, slot_id: u64, kind: GcSlotKind) {
            self.visited.push((tag, slot_id, kind));
        }
    }

    #[derive(Default)]
    struct MockHook {
        events: Vec<String>,
    }

    impl GcLifecycleHook for MockHook {
        fn on_before_gc(&mut self, stack_state: GcStackState) {
            self.events.push(format!("before:{stack_state:?}"));
        }

        fn on_after_gc(&mut self, stats: GcHeapStats) {
            self.events.push(format!(
                "after:used={}:count={}",
                stats.used_bytes, stats.object_count
            ));
        }
    }

    #[test]
    fn gc_traced_records_all_slot_kinds_and_type_name() {
        let node = MockNode {
            child_slot: 42,
            weak_parent_slot: Some(7),
            js_listener_slot: Some(99),
        };
        let mut visitor = RecordingVisitor::default();
        node.trace(&mut visitor);

        assert_eq!(node.gc_type_name(), c"MockNode");
        assert_eq!(
            visitor.visited,
            vec![
                (GcWrapperTag(1), 42, GcSlotKind::StrongMember),
                (GcWrapperTag(1), 7, GcSlotKind::WeakMember),
                (GcWrapperTag(2), 99, GcSlotKind::TracedReference),
            ]
        );
    }

    #[test]
    fn gc_lifecycle_hook_receives_stack_state_and_stats() {
        let mut hook = MockHook::default();
        hook.on_before_gc(GcStackState::NoHeapPointers);
        hook.on_after_gc(GcHeapStats {
            used_bytes: 1024,
            allocated_bytes: 4096,
            object_count: 12,
        });
        assert_eq!(
            hook.events,
            vec![
                "before:NoHeapPointers".to_string(),
                "after:used=1024:count=12".to_string(),
            ]
        );
    }
}
