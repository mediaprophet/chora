//! Oilpan-style traced DOM heap and tri-color mark-sweep cycle collector.
//!
//! Zero `unsafe` code; implements `browser_abi::gc` contracts (`GcTraced`, `GcObject`,
//! `GcVisitor`, `GcLifecycleHook`, `GcStackState`, `GcSlotKind`, `GcHeapStats`).

use core::ffi::CStr;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::mem::size_of;

use browser_abi::dom::{EventTargetId, NodeId};
use browser_abi::gc::{
    GcHeapStats, GcLifecycleHook, GcObject, GcSlotKind, GcStackState, GcTraced, GcVisitor,
    GcWrapperTag,
};

use crate::tree::DomNode;

/// Wrapper tag for `DomNode` allocations on `OilpanDomHeap`.
pub const DOM_NODE_GC_TAG: u16 = 0x0101;
/// Wrapper tag for `ListenerSlot` allocations on `OilpanDomHeap`.
pub const LISTENER_SLOT_GC_TAG: u16 = 0x0102;
/// Wrapper tag for external JS callback targets held via `TracedReference`.
pub const JS_CALLBACK_GC_TAG: u16 = 0x0103;

/// Strong traced edge pointing to a `DomNode` on `OilpanDomHeap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StrongMember(pub NodeId);

impl GcTraced for StrongMember {
    fn trace(&self, visitor: &mut dyn GcVisitor) {
        visitor.visit_slot(
            GcWrapperTag(DOM_NODE_GC_TAG),
            self.0.0,
            GcSlotKind::StrongMember,
        );
    }
}

/// Weak traced edge pointing to a `DomNode` on `OilpanDomHeap` (cleared when target is swept).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WeakMember(pub Option<NodeId>);

impl WeakMember {
    #[inline]
    pub const fn empty() -> Self {
        Self(None)
    }

    #[inline]
    pub const fn new(node: NodeId) -> Self {
        Self(Some(node))
    }

    #[inline]
    pub const fn get(&self) -> Option<NodeId> {
        self.0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.0 = None;
    }
}

impl GcTraced for WeakMember {
    fn trace(&self, visitor: &mut dyn GcVisitor) {
        if let Some(id) = self.0 {
            visitor.visit_slot(GcWrapperTag(DOM_NODE_GC_TAG), id.0, GcSlotKind::WeakMember);
        }
    }
}

/// Cross-heap traced reference representing a JS wrapper or event listener callback handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TracedReference {
    pub slot_id: u64,
    pub tag: GcWrapperTag,
    pub alive: bool,
}

impl TracedReference {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            slot_id: 0,
            tag: GcWrapperTag(JS_CALLBACK_GC_TAG),
            alive: false,
        }
    }

    #[inline]
    pub const fn new(slot_id: u64, tag: GcWrapperTag) -> Self {
        Self {
            slot_id,
            tag,
            alive: true,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.alive = false;
        self.slot_id = 0;
    }
}

impl Default for TracedReference {
    fn default() -> Self {
        Self::empty()
    }
}

impl GcTraced for TracedReference {
    fn trace(&self, visitor: &mut dyn GcVisitor) {
        if self.alive {
            visitor.visit_slot(self.tag, self.slot_id, GcSlotKind::TracedReference);
        }
    }
}

/// Heap-allocated event listener slot owned via `StrongMember` edges from its `EventTarget`.
///
/// May hold `StrongMember` edges (modeling JS closure captures of DOM nodes) and a
/// `TracedReference` back to the JS callback object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListenerSlot {
    pub slot_id: u64,
    pub target: EventTargetId,
    pub event_type: String,
    pub capture: bool,
    pub once: bool,
    pub passive: bool,
    pub callback_ref: TracedReference,
    pub captured_nodes: Vec<StrongMember>,
}

impl ListenerSlot {
    pub fn new(
        slot_id: u64,
        target: EventTargetId,
        event_type: impl Into<String>,
        capture: bool,
    ) -> Self {
        Self {
            slot_id,
            target,
            event_type: event_type.into(),
            capture,
            once: false,
            passive: false,
            callback_ref: TracedReference::new(slot_id, GcWrapperTag(JS_CALLBACK_GC_TAG)),
            captured_nodes: Vec::new(),
        }
    }

    pub(crate) fn approx_bytes(&self) -> usize {
        size_of::<Self>()
            + self.event_type.capacity()
            + self.captured_nodes.capacity() * size_of::<StrongMember>()
    }
}

impl GcTraced for ListenerSlot {
    fn trace(&self, visitor: &mut dyn GcVisitor) {
        self.callback_ref.trace(visitor);
        for node_ref in &self.captured_nodes {
            node_ref.trace(visitor);
        }
    }
}

impl GcObject for ListenerSlot {
    fn gc_type_name(&self) -> &'static CStr {
        c"ListenerSlot"
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TriColor {
    White,
    Grey,
    Black,
}

struct MarkVisitor<'a> {
    node_colors: &'a mut BTreeMap<NodeId, TriColor>,
    listener_colors: &'a mut BTreeMap<u64, TriColor>,
    grey_nodes: &'a mut VecDeque<NodeId>,
    grey_listeners: &'a mut VecDeque<u64>,
}

impl GcVisitor for MarkVisitor<'_> {
    fn visit_slot(&mut self, tag: GcWrapperTag, slot_id: u64, kind: GcSlotKind) {
        match kind {
            GcSlotKind::StrongMember => {
                if tag.0 == DOM_NODE_GC_TAG {
                    let nid = NodeId(slot_id);
                    if let Some(color) = self.node_colors.get_mut(&nid)
                        && *color == TriColor::White
                    {
                        *color = TriColor::Grey;
                        self.grey_nodes.push_back(nid);
                    }
                } else if tag.0 == LISTENER_SLOT_GC_TAG
                    && let Some(color) = self.listener_colors.get_mut(&slot_id)
                    && *color == TriColor::White
                {
                    *color = TriColor::Grey;
                    self.grey_listeners.push_back(slot_id);
                }
            }
            GcSlotKind::TracedReference => {
                // Cross-heap traced edges into DOM/listener objects mark target if internal.
                if tag.0 == DOM_NODE_GC_TAG {
                    let nid = NodeId(slot_id);
                    if let Some(color) = self.node_colors.get_mut(&nid)
                        && *color == TriColor::White
                    {
                        *color = TriColor::Grey;
                        self.grey_nodes.push_back(nid);
                    }
                } else if tag.0 == LISTENER_SLOT_GC_TAG
                    && let Some(color) = self.listener_colors.get_mut(&slot_id)
                    && *color == TriColor::White
                {
                    *color = TriColor::Grey;
                    self.grey_listeners.push_back(slot_id);
                }
            }
            GcSlotKind::WeakMember => {
                // Weak edges do NOT keep targets alive during tri-color marking.
            }
        }
    }
}

/// Safe Oilpan DOM heap managing `DomNode` and `ListenerSlot` lifetimes with tri-color cycle GC.
pub struct OilpanDomHeap {
    nodes: BTreeMap<NodeId, DomNode>,
    listeners: BTreeMap<u64, ListenerSlot>,
    roots: BTreeSet<NodeId>,
    stack_pinned_nodes: BTreeSet<NodeId>,
    external_traced_nodes: BTreeSet<NodeId>,
    external_traced_listeners: BTreeSet<u64>,
    hooks: Vec<Box<dyn GcLifecycleHook>>,
    last_stats: GcHeapStats,
}

impl Default for OilpanDomHeap {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for OilpanDomHeap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OilpanDomHeap")
            .field("node_count", &self.nodes.len())
            .field("listener_count", &self.listeners.len())
            .field("roots", &self.roots)
            .field("last_stats", &self.last_stats)
            .finish()
    }
}

impl OilpanDomHeap {
    pub fn new() -> Self {
        Self {
            nodes: BTreeMap::new(),
            listeners: BTreeMap::new(),
            roots: BTreeSet::new(),
            stack_pinned_nodes: BTreeSet::new(),
            external_traced_nodes: BTreeSet::new(),
            external_traced_listeners: BTreeSet::new(),
            hooks: Vec::new(),
            last_stats: GcHeapStats::default(),
        }
    }

    pub fn add_root(&mut self, node: NodeId) {
        self.roots.insert(node);
    }

    pub fn remove_root(&mut self, node: NodeId) {
        self.roots.remove(&node);
    }

    pub fn pin_on_stack(&mut self, node: NodeId) {
        self.stack_pinned_nodes.insert(node);
    }

    pub fn unpin_on_stack(&mut self, node: NodeId) {
        self.stack_pinned_nodes.remove(&node);
    }

    pub fn add_external_node_root(&mut self, node: NodeId) {
        self.external_traced_nodes.insert(node);
    }

    pub fn remove_external_node_root(&mut self, node: NodeId) {
        self.external_traced_nodes.remove(&node);
    }

    pub fn add_external_listener_root(&mut self, slot_id: u64) {
        self.external_traced_listeners.insert(slot_id);
    }

    pub fn remove_external_listener_root(&mut self, slot_id: u64) {
        self.external_traced_listeners.remove(&slot_id);
    }

    pub fn register_lifecycle_hook(&mut self, hook: Box<dyn GcLifecycleHook>) {
        self.hooks.push(hook);
    }

    pub fn insert_node(&mut self, node: DomNode) {
        self.nodes.insert(node.id, node);
    }

    #[inline]
    pub fn get_node(&self, id: NodeId) -> Option<&DomNode> {
        self.nodes.get(&id)
    }

    #[inline]
    pub fn get_node_mut(&mut self, id: NodeId) -> Option<&mut DomNode> {
        self.nodes.get_mut(&id)
    }

    #[inline]
    pub fn contains_node(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    pub fn insert_listener(&mut self, slot: ListenerSlot) {
        self.listeners.insert(slot.slot_id, slot);
    }

    #[inline]
    pub fn get_listener(&self, slot_id: u64) -> Option<&ListenerSlot> {
        self.listeners.get(&slot_id)
    }

    #[inline]
    pub fn get_listener_mut(&mut self, slot_id: u64) -> Option<&mut ListenerSlot> {
        self.listeners.get_mut(&slot_id)
    }

    pub fn remove_listener(&mut self, slot_id: u64) -> Option<ListenerSlot> {
        self.external_traced_listeners.remove(&slot_id);
        self.listeners.remove(&slot_id)
    }

    pub fn nodes_iter(&self) -> impl Iterator<Item = (&NodeId, &DomNode)> {
        self.nodes.iter()
    }

    pub fn listeners_iter(&self) -> impl Iterator<Item = (&u64, &ListenerSlot)> {
        self.listeners.iter()
    }

    pub fn stats(&self) -> GcHeapStats {
        let used_bytes = self.compute_used_bytes();
        let object_count = self.nodes.len() + self.listeners.len();
        GcHeapStats {
            used_bytes,
            allocated_bytes: used_bytes,
            object_count,
        }
    }

    fn compute_used_bytes(&self) -> usize {
        let node_bytes: usize = self.nodes.values().map(DomNode::approx_bytes).sum();
        let listener_bytes: usize = self
            .listeners
            .values()
            .map(ListenerSlot::approx_bytes)
            .sum();
        node_bytes + listener_bytes
    }

    /// Runs a full tri-color mark-sweep cycle collection over all `DomNode`s and `ListenerSlot`s.
    pub fn collect_garbage(&mut self, stack_state: GcStackState) -> GcHeapStats {
        for hook in &mut self.hooks {
            hook.on_before_gc(stack_state);
        }

        let mut node_colors: BTreeMap<NodeId, TriColor> =
            self.nodes.keys().map(|&id| (id, TriColor::White)).collect();
        let mut listener_colors: BTreeMap<u64, TriColor> = self
            .listeners
            .keys()
            .map(|&id| (id, TriColor::White))
            .collect();

        let mut grey_nodes = VecDeque::new();
        let mut grey_listeners = VecDeque::new();

        for &root in &self.roots {
            if let Some(color) = node_colors.get_mut(&root)
                && *color == TriColor::White
            {
                *color = TriColor::Grey;
                grey_nodes.push_back(root);
            }
        }
        for &ext_node in &self.external_traced_nodes {
            if let Some(color) = node_colors.get_mut(&ext_node)
                && *color == TriColor::White
            {
                *color = TriColor::Grey;
                grey_nodes.push_back(ext_node);
            }
        }
        for &ext_listener in &self.external_traced_listeners {
            if let Some(color) = listener_colors.get_mut(&ext_listener)
                && *color == TriColor::White
            {
                *color = TriColor::Grey;
                grey_listeners.push_back(ext_listener);
            }
        }
        if stack_state == GcStackState::MayContainHeapPointers {
            for &pinned in &self.stack_pinned_nodes {
                if let Some(color) = node_colors.get_mut(&pinned)
                    && *color == TriColor::White
                {
                    *color = TriColor::Grey;
                    grey_nodes.push_back(pinned);
                }
            }
        }

        // Tri-color mark propagation.
        while !grey_nodes.is_empty() || !grey_listeners.is_empty() {
            while let Some(nid) = grey_nodes.pop_front() {
                if let Some(node) = self.nodes.get(&nid) {
                    let mut visitor = MarkVisitor {
                        node_colors: &mut node_colors,
                        listener_colors: &mut listener_colors,
                        grey_nodes: &mut grey_nodes,
                        grey_listeners: &mut grey_listeners,
                    };
                    node.trace(&mut visitor);
                }
                if let Some(color) = node_colors.get_mut(&nid) {
                    *color = TriColor::Black;
                }
            }
            while let Some(sid) = grey_listeners.pop_front() {
                if let Some(slot) = self.listeners.get(&sid) {
                    let mut visitor = MarkVisitor {
                        node_colors: &mut node_colors,
                        listener_colors: &mut listener_colors,
                        grey_nodes: &mut grey_nodes,
                        grey_listeners: &mut grey_listeners,
                    };
                    slot.trace(&mut visitor);
                }
                if let Some(color) = listener_colors.get_mut(&sid) {
                    *color = TriColor::Black;
                }
            }
        }

        // Sweep phase: reclaim White objects.
        self.nodes
            .retain(|id, _| node_colors.get(id) == Some(&TriColor::Black));
        self.listeners
            .retain(|id, _| listener_colors.get(id) == Some(&TriColor::Black));

        // Clear any WeakMember references to swept objects.
        let live_nodes: BTreeSet<NodeId> = self.nodes.keys().copied().collect();
        let live_listeners: BTreeSet<u64> = self.listeners.keys().copied().collect();
        for node in self.nodes.values_mut() {
            if let Some(pid) = node.parent.get()
                && !live_nodes.contains(&pid)
            {
                node.parent.clear();
            }
            if let Some(ps) = node.prev_sibling.get()
                && !live_nodes.contains(&ps)
            {
                node.prev_sibling.clear();
            }
            if let Some(ns) = node.next_sibling
                && !live_nodes.contains(&ns)
            {
                node.next_sibling = None;
            }
            node.children_ids.retain(|cid| live_nodes.contains(cid));
            node.listener_slots
                .retain(|sid| live_listeners.contains(sid));
        }

        let stats = self.stats();
        self.last_stats = stats;
        for hook in &mut self.hooks {
            hook.on_after_gc(stats);
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{DomNode, ElementData, NodeKind};
    use std::sync::{Arc, Mutex};

    struct RecordingHook {
        events: Arc<Mutex<Vec<String>>>,
    }

    impl GcLifecycleHook for RecordingHook {
        fn on_before_gc(&mut self, stack_state: GcStackState) {
            self.events
                .lock()
                .unwrap()
                .push(format!("before:{stack_state:?}"));
        }

        fn on_after_gc(&mut self, stats: GcHeapStats) {
            self.events.lock().unwrap().push(format!(
                "after:used={}:count={}",
                stats.used_bytes, stats.object_count
            ));
        }
    }

    #[derive(Default)]
    struct EdgeRecorder {
        edges: Vec<(GcWrapperTag, u64, GcSlotKind)>,
    }

    impl GcVisitor for EdgeRecorder {
        fn visit_slot(&mut self, tag: GcWrapperTag, slot_id: u64, kind: GcSlotKind) {
            self.edges.push((tag, slot_id, kind));
        }
    }

    #[test]
    fn detached_cyclic_parent_child_listener_island_is_collected() {
        let mut heap = OilpanDomHeap::new();
        let hook_log = Arc::new(Mutex::new(Vec::new()));
        heap.register_lifecycle_hook(Box::new(RecordingHook {
            events: Arc::clone(&hook_log),
        }));

        let parent_id = NodeId(10);
        let child_id = NodeId(11);
        let slot_id = 100u64;

        let mut parent = DomNode::new(
            parent_id,
            NodeKind::Element(ElementData::new(
                "div",
                "http://www.w3.org/1999/xhtml",
                None,
            )),
        );
        parent.children_ids.push(child_id);

        let mut child = DomNode::new(
            child_id,
            NodeKind::Element(ElementData::new(
                "button",
                "http://www.w3.org/1999/xhtml",
                None,
            )),
        );
        child.parent = WeakMember::new(parent_id);
        child.listener_slots.push(slot_id);

        let mut listener = ListenerSlot::new(slot_id, EventTargetId(child_id.0), "click", false);
        // Cycle: parent -> StrongMember(child) -> StrongMember(listener) -> StrongMember(parent)
        listener.captured_nodes.push(StrongMember(parent_id));

        // Verify GcObject & GcTraced edges before GC.
        assert_eq!(parent.gc_type_name(), c"DomNode");
        assert_eq!(listener.gc_type_name(), c"ListenerSlot");
        let mut rec = EdgeRecorder::default();
        child.trace(&mut rec);
        assert!(rec.edges.contains(&(
            GcWrapperTag(LISTENER_SLOT_GC_TAG),
            slot_id,
            GcSlotKind::StrongMember
        )));
        assert!(rec.edges.contains(&(
            GcWrapperTag(DOM_NODE_GC_TAG),
            parent_id.0,
            GcSlotKind::WeakMember
        )));

        heap.insert_node(parent);
        heap.insert_node(child);
        heap.insert_listener(listener);

        assert_eq!(heap.stats().object_count, 3);
        assert!(heap.stats().used_bytes > 0);

        // No root reaches this cyclic island -> full collection drops everything to 0.
        let stats = heap.collect_garbage(GcStackState::NoHeapPointers);
        assert_eq!(stats.object_count, 0);
        assert_eq!(stats.used_bytes, 0);
        assert_eq!(stats.allocated_bytes, 0);

        let log = hook_log.lock().unwrap();
        assert_eq!(
            log.as_slice(),
            &[
                "before:NoHeapPointers".to_string(),
                "after:used=0:count=0".to_string(),
            ]
        );
    }

    #[test]
    fn rooted_graph_survives_while_detached_cycle_sweeps_and_weak_clears() {
        let mut heap = OilpanDomHeap::new();
        let root_id = NodeId(1);
        let kept_child_id = NodeId(2);
        let dead_parent_id = NodeId(3);
        let dead_child_id = NodeId(4);

        let mut root = DomNode::new(root_id, NodeKind::Document);
        root.children_ids.push(kept_child_id);
        let mut kept_child = DomNode::new(
            kept_child_id,
            NodeKind::Element(ElementData::new(
                "span",
                "http://www.w3.org/1999/xhtml",
                None,
            )),
        );
        kept_child.parent = WeakMember::new(root_id);
        // Simulate stale weak sibling pointing at a node that will be collected.
        kept_child.prev_sibling = WeakMember::new(dead_child_id);

        let mut dead_parent = DomNode::new(
            dead_parent_id,
            NodeKind::Element(ElementData::new(
                "div",
                "http://www.w3.org/1999/xhtml",
                None,
            )),
        );
        dead_parent.children_ids.push(dead_child_id);
        let mut dead_child = DomNode::new(
            dead_child_id,
            NodeKind::Element(ElementData::new("p", "http://www.w3.org/1999/xhtml", None)),
        );
        dead_child.parent = WeakMember::new(dead_parent_id);

        heap.insert_node(root);
        heap.insert_node(kept_child);
        heap.insert_node(dead_parent);
        heap.insert_node(dead_child);
        heap.add_root(root_id);

        let stats = heap.collect_garbage(GcStackState::NoHeapPointers);
        assert_eq!(stats.object_count, 2);
        assert!(heap.contains_node(root_id));
        assert!(heap.contains_node(kept_child_id));
        assert!(!heap.contains_node(dead_parent_id));
        assert!(!heap.contains_node(dead_child_id));
        // WeakMember pointing to swept node was cleared.
        assert_eq!(
            heap.get_node(kept_child_id).unwrap().prev_sibling.get(),
            None
        );
    }

    #[test]
    fn stack_pinned_node_survives_may_contain_heap_pointers_until_unpinned() {
        let mut heap = OilpanDomHeap::new();
        let temp_id = NodeId(42);
        let temp = DomNode::new(
            temp_id,
            NodeKind::Element(ElementData::new(
                "div",
                "http://www.w3.org/1999/xhtml",
                None,
            )),
        );
        heap.insert_node(temp);
        heap.pin_on_stack(temp_id);

        let s1 = heap.collect_garbage(GcStackState::MayContainHeapPointers);
        assert_eq!(s1.object_count, 1);

        let s2 = heap.collect_garbage(GcStackState::NoHeapPointers);
        assert_eq!(s2.object_count, 0);
        assert_eq!(s2.used_bytes, 0);
    }
}
