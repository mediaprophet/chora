//! Deterministic browser event loop (`MicrotasksPolicy::Explicit`, timers, rAF,
//! `HostPromiseRejectionTracker`, and async host wakeups).

use std::time::{Duration, Instant};

use browser_abi::ipc::ReplyError;
use dom_v8_bindings::{
    PromiseRejectionRecord, RealmRuntimeHandle, ScheduledTask, ScheduledTaskKind,
};

use crate::v8_ffi::register_promise_reject_hook;

/// Tracks `v8::Global<v8::Promise>` identities for `PromiseHandlerAddedAfterReject`.
#[derive(Default)]
struct TrackedRejectionHandles {
    next_id: u64,
    entries: Vec<(u64, v8::Global<v8::Promise>)>,
}

/// Installs the `HostPromiseRejectionTracker` on `isolate`.
pub fn install_promise_rejection_tracker(isolate: &mut v8::Isolate) {
    isolate.set_slot(TrackedRejectionHandles::default());
    register_promise_reject_hook(isolate, handle_promise_reject_message);
}

fn handle_promise_reject_message(
    scope: &mut v8::PinScope<'_, '_>,
    msg: v8::PromiseRejectMessage<'_>,
) {
    let promise = msg.get_promise();
    let event = msg.get_event();
    match event {
        v8::PromiseRejectEvent::PromiseRejectWithNoHandler => {
            let reason = msg
                .get_value()
                .map(|v| v.to_rust_string_lossy(scope))
                .unwrap_or_else(|| "Unhandled rejection".to_string());
            let global_promise = v8::Global::new(scope, promise);
            let id = {
                let Some(tracked) = scope.get_slot_mut::<TrackedRejectionHandles>() else {
                    return;
                };
                tracked.next_id = tracked.next_id.wrapping_add(1).max(1);
                let id = tracked.next_id;
                tracked.entries.push((id, global_promise));
                id
            };
            if let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned() {
                rt_handle
                    .0
                    .borrow_mut()
                    .promise_rejections
                    .push(PromiseRejectionRecord {
                        id,
                        reason,
                        handled: false,
                    });
            }
        }
        v8::PromiseRejectEvent::PromiseHandlerAddedAfterReject => {
            let matched_id = {
                let Some(tracked) = scope.get_slot_mut::<TrackedRejectionHandles>() else {
                    return;
                };
                let mut found = None;
                let mut idx_to_remove = None;
                for (idx, (id, gp)) in tracked.entries.iter().enumerate() {
                    if *gp == promise {
                        found = Some(*id);
                        idx_to_remove = Some(idx);
                        break;
                    }
                }
                if let Some(idx) = idx_to_remove {
                    tracked.entries.swap_remove(idx);
                }
                found
            };
            if let Some(id) = matched_id
                && let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned()
            {
                let mut rt = rt_handle.0.borrow_mut();
                for rec in &mut rt.promise_rejections {
                    if rec.id == id {
                        rec.handled = true;
                    }
                }
            }
        }
        v8::PromiseRejectEvent::PromiseRejectAfterResolved
        | v8::PromiseRejectEvent::PromiseResolveAfterResolved => {}
    }
}

/// Clears tracked promise rejection handles before isolate teardown.
pub fn clear_promise_rejection_handles(isolate: &mut v8::Isolate) {
    if let Some(tracked) = isolate.get_slot_mut::<TrackedRejectionHandles>() {
        tracked.entries.clear();
    }
}

/// Installs `setTimeout`, `clearTimeout`, `setInterval`, `clearInterval`,
/// `queueMicrotask`, `requestAnimationFrame`, and `cancelAnimationFrame` on `global`.
pub fn install_event_loop_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
) {
    macro_rules! install_global_fn {
        ($name:literal, $cb:path) => {
            if let Some(key) = v8::String::new(scope, $name) {
                let tmpl = v8::FunctionTemplate::new(scope, $cb);
                if let Some(func) = tmpl.get_function(scope) {
                    global.set(scope, key.into(), func.into());
                }
            }
        };
    }

    install_global_fn!("setTimeout", set_timeout_cb);
    install_global_fn!("clearTimeout", clear_timer_cb);
    install_global_fn!("setInterval", set_interval_cb);
    install_global_fn!("clearInterval", clear_timer_cb);
    install_global_fn!("queueMicrotask", queue_microtask_cb);
    install_global_fn!("requestAnimationFrame", request_animation_frame_cb);
    install_global_fn!("cancelAnimationFrame", clear_timer_cb);
}

fn schedule_timer_impl(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
    kind: ScheduledTaskKind,
) {
    let Ok(func) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        rv.set(v8::Integer::new(scope, 0).into());
        return;
    };
    let delay_ms = args
        .get(1)
        .number_value(scope)
        .map(|n| {
            if n.is_finite() && n > 0.0 {
                n as u64
            } else {
                0
            }
        })
        .unwrap_or(0);

    let mut extra_args = Vec::new();
    for i in 2..args.length() {
        extra_args.push(v8::Global::new(scope, args.get(i)));
    }

    let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned() else {
        rv.set(v8::Integer::new(scope, 0).into());
        return;
    };

    let now = Instant::now();
    let task = ScheduledTask {
        id: 0,
        kind,
        epoch_generation: 0,
        delay_ms,
        due_at: now + Duration::from_millis(delay_ms),
        interval_ms: if kind == ScheduledTaskKind::Interval {
            delay_ms.max(1)
        } else {
            0
        },
        callback: v8::Global::new(scope, func),
        args: extra_args,
        cancelled: false,
    };
    let id = rt_handle.0.borrow_mut().schedule_task(task);
    rv.set(v8::Number::new(scope, id as f64).into());
}

fn set_timeout_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    schedule_timer_impl(scope, args, rv, ScheduledTaskKind::Timeout);
}

fn set_interval_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    schedule_timer_impl(scope, args, rv, ScheduledTaskKind::Interval);
}

fn clear_timer_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let id = args
        .get(0)
        .number_value(scope)
        .map(|n| {
            if n.is_finite() && n > 0.0 {
                n as u64
            } else {
                0
            }
        })
        .unwrap_or(0);
    if id > 0
        && let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned()
    {
        rt_handle.0.borrow_mut().cancel_task(id);
    }
    rv.set(v8::undefined(scope).into());
}

fn queue_microtask_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(func) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        if let Some(msg) = v8::String::new(scope, "queueMicrotask requires a callback function") {
            let err = v8::Exception::type_error(scope, msg);
            scope.throw_exception(err);
        }
        return;
    };
    scope.enqueue_microtask(func);
    if let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned() {
        rt_handle.0.borrow_mut().microtask_dirty = true;
    }
    rv.set(v8::undefined(scope).into());
}

fn request_animation_frame_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(func) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        if let Some(msg) =
            v8::String::new(scope, "requestAnimationFrame requires a callback function")
        {
            let err = v8::Exception::type_error(scope, msg);
            scope.throw_exception(err);
        }
        return;
    };
    let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned() else {
        rv.set(v8::Integer::new(scope, 0).into());
        return;
    };
    let task = ScheduledTask {
        id: 0,
        kind: ScheduledTaskKind::AnimationFrame,
        epoch_generation: 0,
        delay_ms: 0,
        due_at: Instant::now(),
        interval_ms: 0,
        callback: v8::Global::new(scope, func),
        args: Vec::new(),
        cancelled: false,
    };
    let id = rt_handle.0.borrow_mut().schedule_task(task);
    rv.set(v8::Number::new(scope, id as f64).into());
}

/// Deterministic browser event loop turn driver.
pub struct EventLoopDriver;

impl EventLoopDriver {
    /// Performs an explicit V8 microtask checkpoint and flushes registered DOM observer hooks.
    pub fn perform_microtask_checkpoint(scope: &mut v8::PinScope<'_, '_>) {
        scope.perform_microtask_checkpoint();

        if let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned() {
            let hooks = rt_handle.0.borrow().microtask_flush_hooks.clone();
            for hook in hooks {
                hook.borrow_mut()(scope);
            }
            rt_handle.0.borrow_mut().microtask_dirty = false;
            scope.perform_microtask_checkpoint();
        }
    }

    /// Polls async host completions (e.g., `HostMessaging` replies) and settles their Promises.
    pub fn drain_host_completions(scope: &mut v8::PinScope<'_, '_>) -> usize {
        let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned() else {
            return 0;
        };
        let replies = {
            let rt = rt_handle.0.borrow();
            let mut sink = rt.capability_sink.borrow_mut();
            sink.host_messaging_poll_replies()
        };

        let mut settled = 0usize;
        for (id, outcome) in replies {
            let resolver_global = rt_handle.0.borrow_mut().pending_host_promises.remove(&id);
            let Some(resolver_global) = resolver_global else {
                continue;
            };
            let resolver = v8::Local::new(scope, &resolver_global);
            match outcome {
                Ok(body) => {
                    if let Some(s) = v8::String::new(scope, &body) {
                        resolver.resolve(scope, s.into());
                    }
                }
                Err(err) => {
                    let msg_str = reply_error_message(err);
                    if let Some(msg) = v8::String::new(scope, msg_str) {
                        let ex = v8::Exception::error(scope, msg);
                        resolver.reject(scope, ex);
                    }
                }
            }
            settled += 1;
        }

        if settled > 0 {
            Self::perform_microtask_checkpoint(scope);
        }
        settled
    }

    /// Runs all queued `requestAnimationFrame` callbacks belonging to the active epoch.
    pub fn tick_animation_frame(scope: &mut v8::PinScope<'_, '_>, timestamp_ms: f64) -> usize {
        let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned() else {
            return 0;
        };

        let (active_epoch, raf_tasks) = {
            let mut rt = rt_handle.0.borrow_mut();
            let epoch = rt.epoch_generation;
            let mut due = Vec::new();
            let mut remaining = std::collections::VecDeque::new();
            while let Some(task) = rt.pending_timers.pop_front() {
                if task.cancelled || task.epoch_generation != epoch {
                    continue;
                }
                if task.kind == ScheduledTaskKind::AnimationFrame {
                    due.push(task);
                } else {
                    remaining.push_back(task);
                }
            }
            rt.pending_timers = remaining;
            (epoch, due)
        };

        let mut executed = 0usize;
        for task in raf_tasks {
            if rt_handle.0.borrow().epoch_generation != active_epoch {
                break;
            }
            v8::scope!(let inner_scope, scope);
            let func = v8::Local::new(inner_scope, &task.callback);
            let recv = v8::undefined(inner_scope).into();
            let ts = v8::Number::new(inner_scope, timestamp_ms).into();
            let _ = func.call(inner_scope, recv, &[ts]);
            Self::perform_microtask_checkpoint(inner_scope);
            executed += 1;
        }
        executed
    }

    /// Executes due `Timeout` and `Interval` tasks whose `due_at <= now` and epoch matches.
    pub fn step_timers(scope: &mut v8::PinScope<'_, '_>, now: Instant) -> usize {
        let Some(rt_handle) = scope.get_slot::<RealmRuntimeHandle>().cloned() else {
            return 0;
        };

        let (active_epoch, due_tasks) = {
            let mut rt = rt_handle.0.borrow_mut();
            let epoch = rt.epoch_generation;
            let mut due = Vec::new();
            let mut remaining = std::collections::VecDeque::new();
            while let Some(task) = rt.pending_timers.pop_front() {
                if task.cancelled || task.epoch_generation != epoch {
                    continue;
                }
                if matches!(
                    task.kind,
                    ScheduledTaskKind::Timeout | ScheduledTaskKind::Interval
                ) && task.due_at <= now
                {
                    due.push(task);
                } else {
                    remaining.push_back(task);
                }
            }
            rt.pending_timers = remaining;
            (epoch, due)
        };

        let mut executed = 0usize;
        for mut task in due_tasks {
            if rt_handle.0.borrow().epoch_generation != active_epoch {
                break;
            }
            {
                v8::scope!(let inner_scope, scope);
                let func = v8::Local::new(inner_scope, &task.callback);
                let recv = v8::undefined(inner_scope).into();
                let arg_locals: Vec<v8::Local<'_, v8::Value>> = task
                    .args
                    .iter()
                    .map(|g| v8::Local::new(inner_scope, g))
                    .collect();
                let _ = func.call(inner_scope, recv, &arg_locals);
                Self::perform_microtask_checkpoint(inner_scope);
            }
            executed += 1;

            if task.kind == ScheduledTaskKind::Interval {
                let mut rt = rt_handle.0.borrow_mut();
                if rt.epoch_generation == active_epoch {
                    task.due_at = now + Duration::from_millis(task.interval_ms.max(1));
                    rt.pending_timers.push_back(task);
                }
            }
        }
        executed
    }

    /// Runs microtasks, host completions, animation frames, and timers deterministically up to `max_turns`.
    pub fn run_until_idle(
        scope: &mut v8::PinScope<'_, '_>,
        max_turns: usize,
        virtual_advance: Duration,
    ) -> usize {
        let mut total = 0usize;
        let base_now = Instant::now();
        let deadline_now = base_now + virtual_advance;

        for turn in 0..max_turns {
            Self::perform_microtask_checkpoint(scope);
            let mut progressed = 0usize;
            progressed += Self::drain_host_completions(scope);
            progressed += Self::tick_animation_frame(scope, (turn as f64) * 16.0);
            progressed += Self::step_timers(scope, deadline_now);
            total += progressed;
            if progressed == 0 {
                break;
            }
        }
        total
    }
}

fn reply_error_message(err: ReplyError) -> &'static str {
    err.canonical_message()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc_router::HostCapabilityRouter;
    use crate::isolate::V8IsolateOwner;
    use browser_abi::ipc::{CallerContext, RouteStamp};
    use dom_v8_bindings::RealmRuntime;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn setup_isolate_with_runtime() -> V8IsolateOwner {
        let mut owner =
            V8IsolateOwner::new("https://eventloop.example", 16 * 1024 * 1024, 1_000_000).unwrap();
        let caller = CallerContext {
            engine_instance: [1; 16],
            webview: "wv-el".to_string(),
            pipeline: "pipe-el".to_string(),
            navigation_epoch: [2; 16],
            origin: "https://eventloop.example".to_string(),
            private_browsing: false,
        };
        let url = url::Url::parse("https://eventloop.example/index.html").unwrap();
        let stamp = RouteStamp {
            session: [1; 16],
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        };
        let router = Rc::new(RefCell::new(HostCapabilityRouter::new()));
        let rt = RealmRuntime::new(caller, url, stamp, router);
        owner.with_entered(|isolate| {
            isolate.set_slot(RealmRuntimeHandle::new(rt));
            install_promise_rejection_tracker(isolate);
        });
        owner
    }

    #[test]
    fn html_event_loop_ordering_sync_microtask_raf_macrotask() {
        let mut owner = setup_isolate_with_runtime();
        owner.with_entered(|isolate| {
            v8::scope!(handle_scope, isolate);
            let ctx = v8::Context::new(handle_scope, Default::default());
            let scope = &mut v8::ContextScope::new(handle_scope, ctx);
            let global = ctx.global(scope);
            install_event_loop_globals(scope, global);

            let code = v8::String::new(
                scope,
                r#"
            globalThis.log = [];
            setTimeout(() => log.push('timer0'), 0);
            requestAnimationFrame(() => log.push('raf'));
            Promise.resolve().then(() => log.push('promise'));
            queueMicrotask(() => log.push('microtask'));
            log.push('sync');
            "#,
            )
            .unwrap();
            let script = v8::Script::compile(scope, code, None).unwrap();
            script.run(scope).unwrap();

            // Synchronous finished; microtasks NOT drained yet under Explicit policy.
            let check_sync = v8::String::new(scope, "log.join(',')").unwrap();
            let s1 = v8::Script::compile(scope, check_sync, None)
                .unwrap()
                .run(scope)
                .unwrap()
                .to_rust_string_lossy(scope);
            assert_eq!(s1, "sync");

            // Drain microtasks -> Promise.then + queueMicrotask run before rAF and timers.
            EventLoopDriver::perform_microtask_checkpoint(scope);
            let s2 = v8::Script::compile(scope, check_sync, None)
                .unwrap()
                .run(scope)
                .unwrap()
                .to_rust_string_lossy(scope);
            assert_eq!(s2, "sync,promise,microtask");

            // Tick rAF -> runs before timer0.
            assert_eq!(EventLoopDriver::tick_animation_frame(scope, 16.0), 1);
            let s3 = v8::Script::compile(scope, check_sync, None)
                .unwrap()
                .run(scope)
                .unwrap()
                .to_rust_string_lossy(scope);
            assert_eq!(s3, "sync,promise,microtask,raf");

            // Step timers -> timer0 executes.
            assert_eq!(
                EventLoopDriver::step_timers(scope, Instant::now() + Duration::from_millis(10)),
                1
            );
            let s4 = v8::Script::compile(scope, check_sync, None)
                .unwrap()
                .run(scope)
                .unwrap()
                .to_rust_string_lossy(scope);
            assert_eq!(s4, "sync,promise,microtask,raf,timer0");
        });
    }

    #[test]
    fn stale_timers_do_not_fire_after_epoch_rotation_and_rejections_track() {
        let mut owner = setup_isolate_with_runtime();
        owner.with_entered(|isolate| {
            v8::scope!(handle_scope, isolate);
            let ctx = v8::Context::new(handle_scope, Default::default());
            let scope = &mut v8::ContextScope::new(handle_scope, ctx);
            let global = ctx.global(scope);
            install_event_loop_globals(scope, global);

            let code = v8::String::new(
                scope,
                r#"
            globalThis.fired = 0;
            const t1 = setTimeout(() => { fired++; }, 0);
            const t2 = setTimeout(() => { fired++; }, 0);
            clearTimeout(t1);
            const p = Promise.reject(new Error('boom'));
            globalThis.held = p;
            "#,
            )
            .unwrap();
            v8::Script::compile(scope, code, None)
                .unwrap()
                .run(scope)
                .unwrap();
            EventLoopDriver::perform_microtask_checkpoint(scope);

            let rt_handle = scope.get_slot::<RealmRuntimeHandle>().unwrap().clone();
            assert_eq!(rt_handle.0.borrow().promise_rejections.len(), 1);
            assert!(!rt_handle.0.borrow().promise_rejections[0].handled);

            // Attaching .catch marks rejection handled.
            let catch_code = v8::String::new(scope, "globalThis.held.catch(() => {});").unwrap();
            v8::Script::compile(scope, catch_code, None)
                .unwrap()
                .run(scope)
                .unwrap();
            EventLoopDriver::perform_microtask_checkpoint(scope);
            assert!(rt_handle.0.borrow().promise_rejections[0].handled);

            // Rotate epoch -> t2 must never fire.
            rt_handle
                .0
                .borrow_mut()
                .rotate_navigation_epoch([9; 16], None);
            assert_eq!(
                EventLoopDriver::step_timers(scope, Instant::now() + Duration::from_millis(50)),
                0
            );
            let fired = v8::Script::compile(scope, v8::String::new(scope, "fired").unwrap(), None)
                .unwrap()
                .run(scope)
                .unwrap()
                .int32_value(scope);
            assert_eq!(fired, Some(0));

            clear_promise_rejection_handles(scope);
        });
    }
}
