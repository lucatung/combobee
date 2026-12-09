//! Cooperative cancellation tokens with parent-to-child propagation.
//!
//! Cancelling a [`Cancellation`] also cancels every child created from it, never its parent or
//! siblings. A turn's token is a child of the one the host supplied, so cancelling the turn leaves the
//! host's token alone. Tokens support blocking waits for worker threads, a future for async code, and
//! `on_cancel` callbacks that are removed when their guard is dropped.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use crate::wake::WakerSet;

struct NodeState {
    cancelled: bool,
    // Keyed by id so a guard can remove its own callback; ids also keep registration order.
    callbacks: BTreeMap<u64, Box<dyn FnOnce() + Send>>,
    // Weak so dropped children do not stay alive; pruned in `Cancellation::child`.
    children: Vec<Weak<Node>>,
}

struct Node {
    // Never read. It keeps the ancestor chain alive: parents only hold weak references to
    // children, so dropping an intermediate token would otherwise cut off propagation from above.
    _parent: Option<Arc<Node>>,
    // Mirror of `NodeState::cancelled` for lock-free `is_cancelled`.
    fast_cancelled: AtomicBool,
    state: Mutex<NodeState>,
    condvar: Condvar,
    next_id: AtomicU64,
}

impl Node {
    fn new(cancelled: bool, parent: Option<Arc<Node>>) -> Self {
        Self {
            _parent: parent,
            fast_cancelled: AtomicBool::new(cancelled),
            state: Mutex::new(NodeState {
                cancelled,
                callbacks: BTreeMap::new(),
                children: Vec::new(),
            }),
            condvar: Condvar::new(),
            next_id: AtomicU64::new(1),
        }
    }

    fn cancel(&self) {
        // Callbacks and children are collected under the lock but run after releasing it. That
        // lets callbacks re-enter the token (register, drop guards) and avoids holding a parent's
        // lock while taking a child's, so locks are never nested.
        let (callbacks, children) = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.cancelled {
                return;
            }
            state.cancelled = true;
            self.fast_cancelled.store(true, Ordering::Release);
            let callbacks: Vec<_> = std::mem::take(&mut state.callbacks).into_values().collect();
            let children: Vec<_> = std::mem::take(&mut state.children)
                .into_iter()
                .filter_map(|weak| weak.upgrade())
                .collect();
            self.condvar.notify_all();
            (callbacks, children)
        };
        for callback in callbacks {
            callback();
        }
        for child in children {
            child.cancel();
        }
    }
}

/// Unregisters an [`Cancellation::on_cancel`] callback when dropped before cancellation fires.
///
/// If cancellation has already started running callbacks, the callback may still run after the
/// guard is dropped.
pub struct CancelGuard {
    node: Option<Weak<Node>>,
    id: u64,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if let Some(node) = self.node.take().and_then(|weak| weak.upgrade())
            && let Ok(mut state) = node.state.lock()
        {
            state.callbacks.remove(&self.id);
        }
    }
}

/// Cancelling a token also cancels its children, never its parent or siblings.
#[derive(Clone)]
pub struct Cancellation {
    node: Arc<Node>,
}

impl Cancellation {
    /// Creates a root token that is not cancelled.
    pub fn new() -> Self {
        Self {
            node: Arc::new(Node::new(false, None)),
        }
    }

    /// Creates a token that is cancelled whenever this one is, but can also be cancelled alone.
    ///
    /// A child of an already cancelled token starts cancelled.
    pub fn child(&self) -> Self {
        // A cancelled (or unusable) parent never notifies children registered after the fact, so
        // hand out an already cancelled, detached token instead of one that could never fire.
        let Ok(mut state) = self.node.state.lock() else {
            return Self {
                node: Arc::new(Node::new(true, None)),
            };
        };
        if state.cancelled {
            return Self {
                node: Arc::new(Node::new(true, None)),
            };
        }
        // Prune here so a long-lived parent with short-lived children does not grow without bound.
        state.children.retain(|weak| weak.strong_count() > 0);
        let child = Arc::new(Node::new(false, Some(self.node.clone())));
        state.children.push(Arc::downgrade(&child));
        Self { node: child }
    }

    /// Cancels this token and all its descendants. Idempotent. Registered callbacks run on the
    /// calling thread before this returns.
    pub fn cancel(&self) {
        self.node.cancel();
    }

    /// Returns whether this token or an ancestor has been cancelled. Never blocks.
    pub fn is_cancelled(&self) -> bool {
        self.node.fast_cancelled.load(Ordering::Acquire)
    }

    /// Blocks the calling thread until this token or an ancestor is cancelled.
    pub fn wait(&self) {
        if self.is_cancelled() {
            return;
        }
        let Ok(mut state) = self.node.state.lock() else {
            return;
        };
        while !state.cancelled {
            let Ok(next) = self.node.condvar.wait(state) else {
                return;
            };
            state = next;
        }
    }

    /// Blocks up to `timeout`; returns `true` if cancelled and `false` if the timeout elapsed.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        if self.is_cancelled() {
            return true;
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            self.wait();
            return true;
        };
        let Ok(mut state) = self.node.state.lock() else {
            return true;
        };
        while !state.cancelled {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let Ok((next, _)) = self.node.condvar.wait_timeout(state, remaining) else {
                return true;
            };
            state = next;
        }
        true
    }

    /// Returns a future that resolves when this token or an ancestor is cancelled. It does not
    /// block the thread: futures select on it while tasks stay parked.
    pub fn cancelled(&self) -> WaitCancelled {
        WaitCancelled {
            token: self.clone(),
            wakers: Arc::new(WakerSet::default()),
            guard: None,
        }
    }

    /// Registers `callback` to run when this token is cancelled, or runs it immediately if already
    /// cancelled. Dropping the returned guard removes the callback if it has not fired yet.
    ///
    /// The callback runs on whichever thread cancels the token, outside the token's locks.
    pub fn on_cancel<F>(&self, callback: F) -> CancelGuard
    where
        F: FnOnce() + Send + 'static,
    {
        let immediate = {
            // With a poisoned lock the token state is unknown, so fail safe by firing the callback.
            let Ok(mut state) = self.node.state.lock() else {
                callback();
                return CancelGuard { node: None, id: 0 };
            };
            if state.cancelled {
                Some(callback)
            } else {
                let id = self.node.next_id.fetch_add(1, Ordering::Relaxed);
                state.callbacks.insert(id, Box::new(callback));
                return CancelGuard {
                    node: Some(Arc::downgrade(&self.node)),
                    id,
                };
            }
        };
        if let Some(callback) = immediate {
            callback();
        }
        CancelGuard { node: None, id: 0 }
    }
}

impl Default for Cancellation {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Cancellation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cancellation")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

/// Cancellation future created by [`Cancellation::cancelled`]. The wake callback is registered
/// once and unregistered when the future is dropped.
pub struct WaitCancelled {
    token: Cancellation,
    wakers: Arc<WakerSet>,
    guard: Option<CancelGuard>,
}

impl Future for WaitCancelled {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        if this.token.is_cancelled() {
            return Poll::Ready(());
        }
        // Register the waker before the callback: if cancellation lands in between, the callback
        // fires immediately and finds this waker, so the wake-up cannot be lost.
        this.wakers.register(cx.waker());
        if this.guard.is_none() {
            let wakers = Arc::downgrade(&this.wakers);
            this.guard = Some(this.token.on_cancel(move || {
                if let Some(wakers) = wakers.upgrade() {
                    wakers.wake_all();
                }
            }));
        }
        Poll::Pending
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;

    #[test]
    fn cancellation_flows_to_children_only() {
        let parent = Cancellation::new();
        let child = parent.child();
        let sibling = parent.child();
        child.cancel();
        assert!(child.is_cancelled());
        assert!(!parent.is_cancelled());
        assert!(!sibling.is_cancelled());
        parent.cancel();
        assert!(sibling.is_cancelled());
    }

    #[test]
    fn wait_resolves_when_a_grandparent_is_cancelled() {
        let grandparent = Cancellation::new();
        let grandchild = grandparent.child().child();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            ready_tx.send(()).unwrap();
            grandchild.wait();
            done_tx.send(()).unwrap();
        });
        ready_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(done_rx.recv_timeout(Duration::from_millis(15)).is_err());
        grandparent.cancel();
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("grandparent cancellation wakes the waiter");
    }

    #[test]
    fn wait_timeout_reports_timeout_then_cancellation() {
        let token = Cancellation::new();
        assert!(!token.wait_timeout(Duration::from_millis(10)));
        token.cancel();
        assert!(token.wait_timeout(Duration::ZERO));

        let parent = Cancellation::new();
        parent.cancel();
        let child = parent.child();
        assert!(child.is_cancelled());
        assert!(child.wait_timeout(Duration::ZERO));
    }

    #[test]
    fn on_cancel_runs_immediately_or_unregisters_on_guard_drop() {
        let token = Cancellation::new();
        let count = Arc::new(AtomicU64::new(0));
        {
            let count = count.clone();
            let _dropped_guard = token.on_cancel(move || {
                count.fetch_add(1, Ordering::SeqCst);
            });
        }
        let count_kept = count.clone();
        let _kept_guard = token.on_cancel(move || {
            count_kept.fetch_add(10, Ordering::SeqCst);
        });
        token.cancel();
        assert_eq!(count.load(Ordering::SeqCst), 10);

        let count_after = count.clone();
        let _after_guard = token.on_cancel(move || {
            count_after.fetch_add(100, Ordering::SeqCst);
        });
        assert_eq!(count.load(Ordering::SeqCst), 110);
    }
}
