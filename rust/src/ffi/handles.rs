//! Owns native resources for opaque C ABI tokens.

use crate::error::{Error, Result};
use parking_lot::{ArcRwLockReadGuard, Mutex, RawRwLock, RwLock};
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

type Slot<T> = Arc<RwLock<Option<T>>>;

/// Tokens have process-lifetime uniqueness across all handle kinds. They are
/// passed through the C ABI as opaque pointers and are never dereferenced.
pub(super) struct Handles<T>(LazyLock<Mutex<HashMap<usize, Slot<T>>>>);

impl<T> Handles<T> {
    pub(super) const fn new() -> Self {
        Self(LazyLock::new(|| Mutex::new(HashMap::new())))
    }

    pub(super) fn insert<H>(&self, value: T) -> Result<*mut H> {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        let id = loop {
            let id = NEXT.load(Ordering::Relaxed);
            let next = id
                .checked_add(1)
                .ok_or_else(|| Error::Full("native handle token space exhausted".into()))?;
            if NEXT
                .compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break id;
            }
        };
        self.0.lock().insert(id, Arc::new(RwLock::new(Some(value))));
        Ok(std::ptr::without_provenance_mut(id))
    }

    pub(super) fn borrow<H>(&self, handle: *const H) -> Result<Lease<T>> {
        let slot = self
            .0
            .lock()
            .get(&handle.addr())
            .cloned()
            .ok_or_else(invalid_handle)?;
        let lease = slot.read_arc();
        if lease.is_none() {
            return Err(invalid_handle());
        }
        Ok(Lease(lease))
    }

    pub(super) fn remove<H>(&self, handle: *const H) -> Result<T> {
        let slot = self
            .0
            .lock()
            .remove(&handle.addr())
            .ok_or_else(invalid_handle)?;
        let value = slot.write().take().ok_or_else(invalid_handle)?;
        Ok(value)
    }
}

fn invalid_handle() -> Error {
    Error::invalid("null, foreign, or already-closed native handle")
}

pub(super) struct Lease<T>(ArcRwLockReadGuard<RawRwLock, Option<T>>);

impl<T> Deref for Lease<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.0.as_ref().expect("lease holds the slot open")
    }
}
