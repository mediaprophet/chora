//! W3C DOM Event dispatch (`Capturing` -> `AtTarget` -> `Bubbling`) and listener slots.

use std::collections::BTreeMap;
use std::fmt;

use browser_abi::dom::{DispatchEvent, EventPhase, EventTargetId, NodeId};

use crate::gc_heap::{ListenerSlot, OilpanDomHeap, StrongMember};

/// Contextual state passed to an active event listener handler during W3C dispatch.
#[derive(Debug)]
pub struct EventContext<'a> {
    pub event: &'a mut DispatchEvent,
    pub phase: EventPhase,
    pub current_target: EventTargetId,
    pub stop_propagation: bool,
    pub stop_immediate_propagation: bool,
}

impl EventContext<'_> {
    #[inline]
    pub fn prevent_default(&mut self) {
        self.event.prevent_default();
    }

    #[inline]
    pub fn stop_propagation(&mut self) {
        self.stop_propagation = true;
    }

    #[inline]
    pub fn stop_immediate_propagation(&mut self) {
        self.stop_propagation = true;
        self.stop_immediate_propagation = true;
    }
}

/// Optional Rust callback handler bound to a registered `ListenerSlot`.
pub type EventHandler = Box<dyn FnMut(&mut EventContext<'_>)>;

/// Recorded invocation entry useful for tracing/verifying phase propagation order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListenerRecord {
    pub slot_id: u64,
    pub target: EventTargetId,
    pub phase: EventPhase,
    pub event_type: String,
}

/// Internal listener slot registry & handler map owned by `DocumentTree`.
pub struct EventDispatchState {
    next_slot_id: u64,
    handlers: BTreeMap<u64, EventHandler>,
}

impl Default for EventDispatchState {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for EventDispatchState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventDispatchState")
            .field("next_slot_id", &self.next_slot_id)
            .field("handler_count", &self.handlers.len())
            .finish()
    }
}

impl EventDispatchState {
    pub fn new() -> Self {
        Self {
            next_slot_id: 1,
            handlers: BTreeMap::new(),
        }
    }

    pub fn add_listener_slot(
        &mut self,
        heap: &mut OilpanDomHeap,
        target: EventTargetId,
        event_type: &str,
        capture: bool,
    ) -> u64 {
        let slot_id = self.next_slot_id;
        self.next_slot_id = self.next_slot_id.saturating_add(1);

        let slot = ListenerSlot::new(slot_id, target, event_type, capture);
        heap.insert_listener(slot);

        let nid = NodeId(target.0);
        if let Some(node) = heap.get_node_mut(nid) {
            node.listener_slots.push(slot_id);
        }
        slot_id
    }

    pub fn set_handler(&mut self, slot_id: u64, handler: EventHandler) {
        self.handlers.insert(slot_id, handler);
    }

    pub fn set_once(&self, heap: &mut OilpanDomHeap, slot_id: u64, once: bool) {
        if let Some(slot) = heap.get_listener_mut(slot_id) {
            slot.once = once;
        }
    }

    pub fn attach_captured_node(&self, heap: &mut OilpanDomHeap, slot_id: u64, node: NodeId) {
        if let Some(slot) = heap.get_listener_mut(slot_id) {
            slot.captured_nodes.push(StrongMember(node));
        }
    }

    pub fn remove_listener_slot(
        &mut self,
        heap: &mut OilpanDomHeap,
        target: EventTargetId,
        slot_id: u64,
    ) -> bool {
        let Some(slot) = heap.get_listener(slot_id) else {
            return false;
        };
        if slot.target != target {
            return false;
        }
        heap.remove_listener(slot_id);
        self.handlers.remove(&slot_id);
        let nid = NodeId(target.0);
        if let Some(node) = heap.get_node_mut(nid) {
            node.listener_slots.retain(|&id| id != slot_id);
        }
        true
    }

    /// Computes W3C propagation path `[root, ..., parent, target]`.
    pub fn build_propagation_path(
        heap: &OilpanDomHeap,
        target: EventTargetId,
    ) -> Vec<EventTargetId> {
        let mut chain = Vec::new();
        let mut cur = Some(NodeId(target.0));
        // Guard against any pathological cycles in manual node construction.
        let max_depth = 65_536usize;
        while let Some(nid) = cur {
            if chain.len() >= max_depth {
                break;
            }
            chain.push(EventTargetId(nid.0));
            cur = heap.get_node(nid).and_then(|n| n.parent.get());
        }
        if chain.is_empty() {
            chain.push(target);
        }
        chain.reverse();
        chain
    }

    /// Dispatches `event` across `Capturing -> AtTarget -> Bubbling` phases per W3C DOM §2.9.
    ///
    /// Returns `!event.default_prevented`.
    pub fn dispatch_event(&mut self, heap: &mut OilpanDomHeap, event: &mut DispatchEvent) -> bool {
        let path = Self::build_propagation_path(heap, event.target);
        if path.is_empty() {
            return !event.default_prevented;
        }
        let target_idx = path.len() - 1;
        let mut stop_prop = false;
        let mut once_to_remove: Vec<(EventTargetId, u64)> = Vec::new();

        // Phase 1: Capturing (root -> ... -> parent, excluding target).
        for &cur_target in &path[..target_idx] {
            if stop_prop {
                break;
            }
            let matching = collect_matching_slots(heap, cur_target, &event.event_type, Some(true));
            for (slot_id, is_once) in matching {
                let (sp, sip) = self.invoke_slot(event, EventPhase::Capturing, cur_target, slot_id);
                if is_once {
                    once_to_remove.push((cur_target, slot_id));
                }
                if sp {
                    stop_prop = true;
                }
                if sip {
                    break;
                }
            }
        }

        // Phase 2: AtTarget (all matching listeners on target in registration order).
        if !stop_prop {
            let cur_target = path[target_idx];
            let matching = collect_matching_slots(heap, cur_target, &event.event_type, None);
            for (slot_id, is_once) in matching {
                let (sp, sip) = self.invoke_slot(event, EventPhase::AtTarget, cur_target, slot_id);
                if is_once {
                    once_to_remove.push((cur_target, slot_id));
                }
                if sp {
                    stop_prop = true;
                }
                if sip {
                    break;
                }
            }
        }

        // Phase 3: Bubbling (parent -> ... -> root) if `event.bubbles`.
        if event.bubbles && !stop_prop {
            for &cur_target in path[..target_idx].iter().rev() {
                if stop_prop {
                    break;
                }
                let matching =
                    collect_matching_slots(heap, cur_target, &event.event_type, Some(false));
                for (slot_id, is_once) in matching {
                    let (sp, sip) =
                        self.invoke_slot(event, EventPhase::Bubbling, cur_target, slot_id);
                    if is_once {
                        once_to_remove.push((cur_target, slot_id));
                    }
                    if sp {
                        stop_prop = true;
                    }
                    if sip {
                        break;
                    }
                }
            }
        }

        for (t, sid) in once_to_remove {
            self.remove_listener_slot(heap, t, sid);
        }

        !event.default_prevented
    }

    fn invoke_slot(
        &mut self,
        event: &mut DispatchEvent,
        phase: EventPhase,
        current_target: EventTargetId,
        slot_id: u64,
    ) -> (bool, bool) {
        if let Some(handler) = self.handlers.get_mut(&slot_id) {
            let mut ctx = EventContext {
                event,
                phase,
                current_target,
                stop_propagation: false,
                stop_immediate_propagation: false,
            };
            handler(&mut ctx);
            (ctx.stop_propagation, ctx.stop_immediate_propagation)
        } else {
            (false, false)
        }
    }
}

fn collect_matching_slots(
    heap: &OilpanDomHeap,
    target: EventTargetId,
    event_type: &str,
    capture_filter: Option<bool>,
) -> Vec<(u64, bool)> {
    let nid = NodeId(target.0);
    let Some(node) = heap.get_node(nid) else {
        return Vec::new();
    };
    let mut matched = Vec::new();
    for &slot_id in &node.listener_slots {
        if let Some(slot) = heap.get_listener(slot_id)
            && slot.event_type == event_type
            && capture_filter.is_none_or(|c| slot.capture == c)
        {
            matched.push((slot_id, slot.once));
        }
    }
    matched
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::DocumentTree;
    use browser_abi::dom::EventDispatch;
    use std::sync::{Arc, Mutex};

    #[test]
    fn four_level_capture_at_target_bubble_ordering_and_cancelable() {
        let mut tree = DocumentTree::new();
        let html = tree.create_element("html", None);
        let body = tree.create_element("body", None);
        let section = tree.create_element("section", None);
        let button = tree.create_element("button", None);

        tree.append_child(tree.root_node_id(), html).unwrap();
        tree.append_child(html, body).unwrap();
        tree.append_child(body, section).unwrap();
        tree.append_child(section, button).unwrap();

        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let nodes = [
            ("doc", tree.root_node_id()),
            ("html", html),
            ("body", body),
            ("section", section),
            ("button", button),
        ];

        for (label, nid) in nodes {
            let target = EventTargetId(nid.0);
            let cap_slot = tree.add_listener_slot(target, "click", true);
            let log_cap = Arc::clone(&log);
            tree.set_event_handler(
                cap_slot,
                Box::new(move |ctx| {
                    log_cap
                        .lock()
                        .unwrap()
                        .push(format!("{label}:cap:{:?}", ctx.phase));
                }),
            );

            let bub_slot = tree.add_listener_slot(target, "click", false);
            let log_bub = Arc::clone(&log);
            let is_section = label == "section";
            tree.set_event_handler(
                bub_slot,
                Box::new(move |ctx| {
                    log_bub
                        .lock()
                        .unwrap()
                        .push(format!("{label}:bub:{:?}", ctx.phase));
                    if is_section {
                        ctx.prevent_default();
                    }
                }),
            );
        }

        let mut ev = DispatchEvent::new("click", EventTargetId(button.0), true, true, true);
        let not_canceled = tree.dispatch_event(&mut ev);
        assert!(!not_canceled);
        assert!(ev.default_prevented);

        let recorded = log.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                "doc:cap:Capturing",
                "html:cap:Capturing",
                "body:cap:Capturing",
                "section:cap:Capturing",
                "button:cap:AtTarget",
                "button:bub:AtTarget",
                "section:bub:Bubbling",
                "body:bub:Bubbling",
                "html:bub:Bubbling",
                "doc:bub:Bubbling",
            ]
        );
    }

    #[test]
    fn non_bubbling_and_non_cancelable_and_stop_propagation() {
        let mut tree = DocumentTree::new();
        let div = tree.create_element("div", None);
        let span = tree.create_element("span", None);
        tree.append_child(tree.root_node_id(), div).unwrap();
        tree.append_child(div, span).unwrap();

        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let div_cap = tree.add_listener_slot(EventTargetId(div.0), "focus", true);
        let log1 = Arc::clone(&log);
        tree.set_event_handler(
            div_cap,
            Box::new(move |_| {
                log1.lock().unwrap().push("div:cap".to_string());
            }),
        );

        let div_bub = tree.add_listener_slot(EventTargetId(div.0), "focus", false);
        let log2 = Arc::clone(&log);
        tree.set_event_handler(
            div_bub,
            Box::new(move |_| {
                log2.lock().unwrap().push("div:bub".to_string());
            }),
        );

        let span_bub = tree.add_listener_slot(EventTargetId(span.0), "focus", false);
        let log3 = Arc::clone(&log);
        tree.set_event_handler(
            span_bub,
            Box::new(move |ctx| {
                log3.lock().unwrap().push("span:at_target".to_string());
                ctx.prevent_default(); // non-cancelable -> must stay false
            }),
        );

        // Non-bubbling, non-cancelable event.
        let mut focus_ev = DispatchEvent::new("focus", EventTargetId(span.0), false, false, false);
        assert!(tree.dispatch_event(&mut focus_ev));
        assert!(!focus_ev.default_prevented);
        assert_eq!(
            *log.lock().unwrap(),
            vec!["div:cap".to_string(), "span:at_target".to_string()]
        );

        // Ownership check on remove_listener_slot.
        assert!(!tree.remove_listener_slot(EventTargetId(div.0), span_bub));
        assert!(tree.remove_listener_slot(EventTargetId(span.0), span_bub));
        assert!(!tree.remove_listener_slot(EventTargetId(span.0), span_bub));
    }

    #[test]
    fn stop_propagation_and_once_listener_behavior() {
        let mut tree = DocumentTree::new();
        let parent = tree.create_element("div", None);
        let child = tree.create_element("p", None);
        tree.append_child(tree.root_node_id(), parent).unwrap();
        tree.append_child(parent, child).unwrap();

        let count = Arc::new(Mutex::new(0usize));
        let c1 = Arc::clone(&count);
        let s1 = tree.add_listener_slot(EventTargetId(child.0), "ping", false);
        tree.set_listener_once(s1, true);
        tree.set_event_handler(
            s1,
            Box::new(move |ctx| {
                *c1.lock().unwrap() += 1;
                ctx.stop_propagation();
            }),
        );

        let c2 = Arc::clone(&count);
        let s2 = tree.add_listener_slot(EventTargetId(parent.0), "ping", false);
        tree.set_event_handler(
            s2,
            Box::new(move |_| {
                *c2.lock().unwrap() += 100;
            }),
        );

        let mut ev1 = DispatchEvent::new("ping", EventTargetId(child.0), true, true, false);
        assert!(tree.dispatch_event(&mut ev1));
        assert_eq!(*count.lock().unwrap(), 1);

        // Second dispatch: `once` listener on child was removed, so parent now receives it.
        let mut ev2 = DispatchEvent::new("ping", EventTargetId(child.0), true, true, false);
        assert!(tree.dispatch_event(&mut ev2));
        assert_eq!(*count.lock().unwrap(), 101);
    }
}
