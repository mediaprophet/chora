//! Per-origin `V8IsolateOwner`, heap limits, `CppHeap` verification, and reusable tick watchdog.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use browser_abi::script::ScriptHostError;
use dom_v8_bindings::{RealmRuntimeHandle, TemplateRegistry};

use crate::v8_ffi::{
    EnteredIsolateGuard, NearHeapLimitRegistration, NearHeapLimitState, ensure_v8_initialized,
    enter_isolate_for_drop, exit_newly_created_isolate,
};

/// Minimum heap limit enforced when a caller passes `0` so V8 can bootstrap a realm.
pub const MIN_ISOLATE_HEAP_BYTES: usize = 4 * 1024 * 1024;

/// Converts an abstract `max_ticks` budget into a bounded wall-clock watchdog timeout.
///
/// Small test budgets (e.g. `<= 10_000`) map to `5..50ms` so infinite-loop tests fail fast,
/// while standard `1_000_000+` budgets map to `500ms..10s`.
pub fn tick_budget_to_duration(max_ticks: u64) -> Duration {
    if max_ticks == 0 {
        return Duration::from_millis(1);
    }
    let micros = max_ticks.saturating_mul(2).clamp(5_000, 10_000_000);
    Duration::from_micros(micros)
}

#[derive(Default)]
struct WatchdogShared {
    armed_gen: u64,
    completed_gen: u64,
    budget: Duration,
    shutdown: bool,
}

struct ReusableWatchdog {
    shared: Arc<(Mutex<WatchdogShared>, Condvar)>,
    timed_out: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    current_gen: u64,
}

impl ReusableWatchdog {
    fn new(isolate_handle: v8::IsolateHandle) -> Self {
        let shared = Arc::new((Mutex::new(WatchdogShared::default()), Condvar::new()));
        let timed_out = Arc::new(AtomicBool::new(false));

        let shared_bg = Arc::clone(&shared);
        let timed_out_bg = Arc::clone(&timed_out);
        let handle = std::thread::spawn(move || {
            let (lock, cvar) = &*shared_bg;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                while !guard.shutdown && guard.armed_gen == guard.completed_gen {
                    guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                if guard.shutdown {
                    break;
                }
                let target_gen = guard.armed_gen;
                let deadline = Instant::now() + guard.budget;
                while !guard.shutdown && guard.completed_gen < target_gen {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        timed_out_bg.store(true, Ordering::SeqCst);
                        isolate_handle.terminate_execution();
                        guard.completed_gen = target_gen;
                        break;
                    }
                    let (next_guard, wait_res) = cvar
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next_guard;
                    if wait_res.timed_out() && guard.completed_gen < target_gen && !guard.shutdown {
                        timed_out_bg.store(true, Ordering::SeqCst);
                        isolate_handle.terminate_execution();
                        guard.completed_gen = target_gen;
                        break;
                    }
                }
            }
        });

        Self {
            shared,
            timed_out,
            handle: Some(handle),
            current_gen: 0,
        }
    }

    fn arm(&mut self, budget: Duration) -> u64 {
        self.timed_out.store(false, Ordering::SeqCst);
        self.current_gen = self.current_gen.wrapping_add(1).max(1);
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.budget = budget;
        guard.armed_gen = self.current_gen;
        cvar.notify_one();
        self.current_gen
    }

    fn disarm(&mut self, gen_id: u64) -> bool {
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if guard.completed_gen < gen_id {
                guard.completed_gen = gen_id;
            }
            cvar.notify_one();
        }
        self.timed_out.load(Ordering::SeqCst)
    }
}

impl Drop for ReusableWatchdog {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Owns one per-origin `v8::OwnedIsolate` configured with built-in `CppHeap`,
/// `MicrotasksPolicy::Explicit`, heap limits, and reusable execution watchdog.
pub struct V8IsolateOwner {
    origin: String,
    max_heap_bytes: usize,
    max_ticks: u64,
    ticks_used: u64,
    heap_state: Arc<NearHeapLimitState>,
    near_heap_reg: Option<NearHeapLimitRegistration>,
    watchdog: Option<ReusableWatchdog>,
    isolate: v8::OwnedIsolate,
}

impl V8IsolateOwner {
    /// Creates a new per-origin `V8IsolateOwner` with `MicrotasksPolicy::Explicit`
    /// and verifies that V8 attached a built-in `CppHeap`.
    pub fn new(
        origin: impl Into<String>,
        max_heap_bytes: usize,
        max_ticks: u64,
    ) -> Result<Self, ScriptHostError> {
        ensure_v8_initialized();
        let origin = origin.into();
        let effective_max_heap = max_heap_bytes.max(MIN_ISOLATE_HEAP_BYTES);
        let params = v8::CreateParams::default().heap_limits(0, effective_max_heap);
        let mut isolate = v8::Isolate::new(params);

        if isolate.get_cpp_heap().is_none() {
            return Err(ScriptHostError::CapabilityDenied);
        }

        isolate.set_microtasks_policy(v8::MicrotasksPolicy::Explicit);
        isolate.set_capture_stack_trace_for_uncaught_exceptions(true, 32);

        let heap_state = NearHeapLimitState::new(effective_max_heap);
        let near_heap_reg =
            NearHeapLimitRegistration::register(&mut isolate, Arc::clone(&heap_state));
        let watchdog = ReusableWatchdog::new(isolate.thread_safe_handle());
        exit_newly_created_isolate(&isolate);

        Ok(Self {
            origin,
            max_heap_bytes: effective_max_heap,
            max_ticks,
            ticks_used: 0,
            heap_state,
            near_heap_reg: Some(near_heap_reg),
            watchdog: Some(watchdog),
            isolate,
        })
    }

    pub fn origin(&self) -> &str {
        &self.origin
    }

    pub fn max_heap_bytes(&self) -> usize {
        self.max_heap_bytes
    }

    pub fn max_ticks(&self) -> u64 {
        self.max_ticks
    }

    pub fn ticks_used(&self) -> u64 {
        self.ticks_used
    }

    pub fn add_ticks(&mut self, delta: u64) {
        self.ticks_used = self.ticks_used.saturating_add(delta);
    }

    pub fn reset_ticks(&mut self) {
        self.ticks_used = 0;
    }

    pub fn has_cpp_heap(&mut self) -> bool {
        self.with_entered(|isolate| isolate.get_cpp_heap().is_some())
    }

    pub fn near_heap_limit_hits(&self) -> usize {
        self.heap_state.hits()
    }

    pub fn heap_statistics(&mut self) -> v8::HeapStatistics {
        self.with_entered(|isolate| isolate.get_heap_statistics())
    }

    /// Enters the owned `v8::Isolate` for the duration of `f` and exits it on return.
    pub fn with_entered<T>(&mut self, f: impl FnOnce(&mut v8::OwnedIsolate) -> T) -> T {
        let mut entered = EnteredIsolateGuard::enter(&mut self.isolate);
        f(entered.isolate_mut())
    }

    pub fn gc_collect_full(&mut self) {
        self.with_entered(|isolate| {
            isolate.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
        });
    }

    /// Runs `f` inside `self.isolate` guarded by both the `near_heap_limit` callback
    /// and the reusable tick watchdog thread.
    pub fn run_with_watchdog<T>(
        &mut self,
        budget_ticks: Option<u64>,
        f: impl FnOnce(&mut v8::OwnedIsolate) -> T,
    ) -> Result<(T, u64), ScriptHostError> {
        let ticks = budget_ticks.unwrap_or(self.max_ticks);
        let budget = tick_budget_to_duration(ticks);
        self.heap_state.reset_exceeded();

        let mut entered = EnteredIsolateGuard::enter(&mut self.isolate);
        let gen_id = self.watchdog.as_mut().map(|w| w.arm(budget)).unwrap_or(0);

        let started = Instant::now();
        let out = f(entered.isolate_mut());
        let elapsed_ticks = (started.elapsed().as_micros() as u64).max(1);

        let was_timed_out = self
            .watchdog
            .as_mut()
            .map(|w| w.disarm(gen_id))
            .unwrap_or(false);

        let was_heap_exceeded = self.heap_state.is_exceeded();
        if entered.isolate_mut().is_execution_terminating() {
            entered.isolate_mut().cancel_terminate_execution();
        }
        drop(entered);

        self.ticks_used = self.ticks_used.saturating_add(elapsed_ticks);

        if was_heap_exceeded {
            return Err(ScriptHostError::HeapLimitExceeded);
        }
        if was_timed_out {
            return Err(ScriptHostError::TickBudgetExhausted);
        }
        Ok((out, elapsed_ticks))
    }
}

impl Drop for V8IsolateOwner {
    fn drop(&mut self) {
        self.watchdog.take();
        enter_isolate_for_drop(&self.isolate);
        if let Some(handle) = self.isolate.remove_slot::<RealmRuntimeHandle>() {
            handle.0.borrow_mut().clear_v8_handles();
        }
        let _ = self.isolate.remove_slot::<TemplateRegistry>();
        if let Some(mut reg) = self.near_heap_reg.take() {
            reg.unregister(&mut self.isolate, self.max_heap_bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolate_has_cpp_heap_and_explicit_microtasks_policy() {
        let mut owner = V8IsolateOwner::new("https://example.org", 16 * 1024 * 1024, 1_000_000)
            .expect("isolate owner must initialize");
        assert!(owner.has_cpp_heap());
        let policy = owner.with_entered(|isolate| isolate.get_microtasks_policy());
        assert_eq!(policy, v8::MicrotasksPolicy::Explicit);
    }

    #[test]
    fn infinite_loop_terminates_with_tick_budget_exhausted() {
        let mut owner =
            V8IsolateOwner::new("https://loop.example", 32 * 1024 * 1024, 5_000).unwrap();

        let res = owner.run_with_watchdog(Some(5_000), |isolate| {
            v8::scope!(handle_scope, isolate);
            let ctx = v8::Context::new(handle_scope, Default::default());
            let scope = &mut v8::ContextScope::new(handle_scope, ctx);
            let code = v8::String::new(scope, "while (true) {}").unwrap();
            let script = v8::Script::compile(scope, code, None).unwrap();
            script.run(scope).is_some()
        });

        assert_eq!(res, Err(ScriptHostError::TickBudgetExhausted));

        // Isolate remains usable after termination cancellation.
        let (ok, _) = owner
            .run_with_watchdog(Some(50_000), |isolate| {
                v8::scope!(handle_scope, isolate);
                let ctx = v8::Context::new(handle_scope, Default::default());
                let scope = &mut v8::ContextScope::new(handle_scope, ctx);
                let code = v8::String::new(scope, "21 * 2").unwrap();
                let script = v8::Script::compile(scope, code, None).unwrap();
                script.run(scope).and_then(|v| v.int32_value(scope))
            })
            .unwrap();
        assert_eq!(ok, Some(42));
    }

    #[test]
    fn unbounded_allocation_terminates_with_heap_limit_exceeded() {
        let mut owner =
            V8IsolateOwner::new("https://oom.example", 4 * 1024 * 1024, 2_000_000).unwrap();

        let res = owner.run_with_watchdog(None, |isolate| {
            v8::scope!(handle_scope, isolate);
            let ctx = v8::Context::new(handle_scope, Default::default());
            let scope = &mut v8::ContextScope::new(handle_scope, ctx);
            let code = v8::String::new(
                scope,
                "const leak = []; while (true) { leak.push(new Array(2048).fill('mem')); }",
            )
            .unwrap();
            let script = v8::Script::compile(scope, code, None).unwrap();
            script.run(scope).is_some()
        });

        assert_eq!(res, Err(ScriptHostError::HeapLimitExceeded));
        assert!(owner.near_heap_limit_hits() >= 1);
    }
}
