// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Bounded engine-owned request storage, independent of IPC and DOM runtimes.
//! Reused directly from `vendor/first-party-chora-cleared/wp8_sandbox_lifecycle/message_lifecycle.rs`.

use std::collections::HashMap;
use std::hash::Hash;
use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct PendingRequest<I, R, S> {
    pub id: I,
    pub route: R,
    pub responder: S,
    deadline: Instant,
}

#[derive(Debug)]
pub struct PendingRequests<I, R, S> {
    entries: HashMap<I, PendingRequest<I, R, S>>,
    capacity: usize,
    timeout: Duration,
}

impl<I: Copy + Eq + Hash, R, S> PendingRequests<I, R, S> {
    pub fn new(capacity: usize, timeout: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            capacity,
            timeout,
        }
    }

    /// Failure returns the responder to the caller so it can reject explicitly.
    pub fn insert(&mut self, id: I, route: R, responder: S, now: Instant) -> Result<(), S> {
        if self.entries.len() >= self.capacity || self.entries.contains_key(&id) {
            return Err(responder);
        }
        self.entries.insert(
            id,
            PendingRequest {
                id,
                route,
                responder,
                deadline: now + self.timeout,
            },
        );
        Ok(())
    }

    pub fn take(&mut self, id: I) -> Option<PendingRequest<I, R, S>> {
        self.entries.remove(&id)
    }

    /// Returns the shortest remaining time until the next deadline.
    pub fn wait_duration(&self, now: Instant) -> Option<Duration> {
        self.entries
            .values()
            .map(|entry| entry.deadline.saturating_duration_since(now))
            .min()
    }

    pub fn expire(&mut self, now: Instant) -> Vec<PendingRequest<I, R, S>> {
        let ids: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(id, entry)| (entry.deadline <= now).then_some(*id))
            .collect();
        ids.into_iter()
            .filter_map(|id| self.entries.remove(&id))
            .collect()
    }

    pub fn cancel_where(
        &mut self,
        mut cancelled: impl FnMut(&R) -> bool,
    ) -> Vec<PendingRequest<I, R, S>> {
        let ids: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(id, entry)| cancelled(&entry.route).then_some(*id))
            .collect();
        ids.into_iter()
            .filter_map(|id| self.entries.remove(&id))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
