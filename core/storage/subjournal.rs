use crate::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use crate::turso_assert;

use crate::{LimboError, Result};

/// How many bytes the journal keeps allocated when it becomes empty. The next
/// statement writes its pages there without an allocation.
const KEPT_CAPACITY: usize = 64 * 1024;

/// The before-images of the pages that savepoints changed. It lives in memory:
/// each entry is the page number (4 bytes, big-endian) and the page.
#[derive(Clone)]
pub struct Subjournal {
    entries: Arc<Mutex<Vec<u8>>>,
    in_use: Arc<AtomicBool>,
}

impl Subjournal {
    pub fn new() -> Self {
        Self {
            entries: Arc::new(Mutex::new(Vec::new())),
            in_use: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(super) fn try_use(&self) -> Result<()> {
        let result = self
            .in_use
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst);
        if result.is_err() {
            return Err(LimboError::Busy);
        }
        Ok(())
    }

    pub(super) fn stop_use(&self) {
        let result = self
            .in_use
            .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst);
        turso_assert!(
            result.is_ok(),
            "try_start_use must succeed before stop_use call"
        );
    }

    pub(super) fn in_use(&self) -> bool {
        self.in_use.load(Ordering::SeqCst)
    }

    /// Writes an entry at `offset` and returns the offset after it. What was
    /// there and after it is dropped: it belongs to savepoints that have ended.
    pub(super) fn write_page(&self, offset: u64, page_id: u32, page: &[u8]) -> Result<u64> {
        let mut entries = self.entries.lock();
        let offset = offset as usize;
        turso_assert!(
            offset <= entries.len(),
            "subjournal entry must follow the ones before it"
        );
        entries.truncate(offset);
        entries.try_reserve(4 + page.len())?;
        entries.extend_from_slice(&page_id.to_be_bytes());
        entries.extend_from_slice(page);
        Ok(entries.len() as u64)
    }

    /// Calls `f` with the page number and the page of each entry from `start`
    /// to `end`, in the order they were written.
    pub(super) fn for_each_page(
        &self,
        start: u64,
        end: u64,
        page_size: usize,
        mut f: impl FnMut(u32, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let entries = self.entries.lock();
        for entry in entries[start as usize..end as usize].chunks_exact(4 + page_size) {
            if let Some((page_id, page)) = entry.split_first_chunk() {
                f(u32::from_be_bytes(*page_id), page)?;
            }
        }
        Ok(())
    }

    pub fn truncate(&self, offset: u64) {
        let mut entries = self.entries.lock();
        entries.truncate(offset as usize);
        if entries.is_empty() && entries.capacity() > KEPT_CAPACITY {
            *entries = Vec::new();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_of_a_savepoint_are_read_in_order() -> Result<()> {
        let journal = Subjournal::new();
        let first = journal.write_page(0, 7, &[1; 512])?;
        let second = journal.write_page(first, 9, &[2; 512])?;
        let read = |start, end| -> Result<Vec<(u32, u8)>> {
            let mut pages = Vec::new();
            journal.for_each_page(start, end, 512, |id, page| {
                assert_eq!(page.len(), 512);
                pages.push((id, page[0]));
                Ok(())
            })?;
            Ok(pages)
        };
        assert_eq!(read(0, second)?, [(7, 1), (9, 2)]);
        assert_eq!(read(first, second)?, [(9, 2)]);
        // The inner savepoint has ended: its entry makes room for the next.
        let third = journal.write_page(first, 11, &[3; 512])?;
        assert_eq!(third, second);
        assert_eq!(read(0, third)?, [(7, 1), (11, 3)]);
        journal.truncate(0);
        assert_eq!(journal.write_page(0, 5, &[4; 512])?, first);
        Ok(())
    }
}
