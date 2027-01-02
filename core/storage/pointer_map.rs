//! The pointer map of a database with `auto_vacuum`, and what it is for: moving pages to the
//! front of the file, so that the file can become shorter.
//!
//! As in SQLite (btree.c: ptrmapPut(), relocatePage(), autoVacuumCommit(), btreeCreateTable(),
//! btreeDropTable()), pages of the map are in the file at fixed places. They have an entry for
//! each other page but the first: what it is, and which page points to it. The root pages come
//! first in the file, with no other page between them, and the header has the number of the last.
//!
//! SQLite writes the entry of a page at each change of the pointer to it. Here
//! [Pager::update_pointer_map] does it for a transaction at once, when it commits or when it has
//! to move a page: a pointer that changed is on a page that the transaction wrote, so these
//! pages have all entries that can be out of date.
//!
//! The functions here wait for their I/O.

use super::btree::btree_init_page;
use super::pager::{AutoVacuumMode, PageContent, PageRef, Pager};
use super::sqlite3_ondisk::{OverflowChain, PageType};
use crate::storage::page_cache::PageCacheKey;
use crate::util::IOExt as _;
use crate::{LimboError, Result};
use roaring::RoaringBitmap;
use std::collections::BTreeSet;

/// What a page is, and the page that points to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Entry {
    Root,
    Free,
    /// The first overflow page of a cell on this page.
    FirstOverflow(u32),
    /// An overflow page after this one.
    NextOverflow(u32),
    /// A child page of this one.
    Child(u32),
}

impl Entry {
    const SIZE: usize = 5;

    fn to_bytes(self) -> [u8; Self::SIZE] {
        let (kind, parent) = match self {
            Self::Root => (1, 0),
            Self::Free => (2, 0),
            Self::FirstOverflow(parent) => (3, parent),
            Self::NextOverflow(parent) => (4, parent),
            Self::Child(parent) => (5, parent),
        };
        let [a, b, c, d] = u32::to_be_bytes(parent);
        [kind, a, b, c, d]
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let &[kind, a, b, c, d] = bytes else {
            return None;
        };
        let parent = u32::from_be_bytes([a, b, c, d]);
        Some(match kind {
            1 => Self::Root,
            2 => Self::Free,
            3 => Self::FirstOverflow(parent),
            4 => Self::NextOverflow(parent),
            5 => Self::Child(parent),
            _ => return None,
        })
    }
}

/// The free pages of a database: the trunk pages in their order, each with its leaves.
type Trunks = Vec<(u32, Vec<u32>)>;

fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(LimboError::Corrupt(format!("page {what}")))
}

impl Pager {
    pub(crate) fn has_pointer_map(&self) -> bool {
        self.get_auto_vacuum_mode() != AutoVacuumMode::None
    }

    /// The page of the map that has the entry of `page`, or `page` itself if it is one of the map
    /// (ptrmapPageno()).
    fn map_page_of(&self, page: u32) -> u32 {
        let group = (self.usable_space() / Entry::SIZE) as u32 + 1;
        let map_page = (page - 2) / group * group + 2;
        map_page + u32::from(Some(map_page) == self.pending_byte_page_id())
    }

    /// Whether no b-tree can have `page`: it is one of the map, or SQLite never uses it.
    pub(super) fn is_reserved_page(&self, page: u32) -> bool {
        page >= 2 && (Some(page) == self.pending_byte_page_id() || self.map_page_of(page) == page)
    }

    fn read(&self, page: u32) -> Result<PageRef> {
        let (page, completion) = self.io.block(|| self.read_page(i64::from(page)))?;
        if let Some(completion) = completion {
            self.io.wait_for_completion(completion)?;
        }
        Ok(page)
    }

    fn page_count(&self) -> Result<u32> {
        self.io
            .block(|| self.with_header(|header| header.database_size.get()))
    }

    fn map_entry(&self, page: u32) -> Result<Entry> {
        let map_page = self.map_page_of(page);
        let at = Entry::SIZE * (page - map_page - 1) as usize;
        let map = self.read(map_page)?;
        let bytes = &map.get_contents().as_ptr()[at..at + Entry::SIZE];
        match Entry::from_bytes(bytes) {
            Some(entry) => Ok(entry),
            None => damaged(format_args!("{page} has no entry in the pointer map")),
        }
    }

    fn set_map_entry(&self, page: u32, entry: Entry) -> Result<()> {
        if page < 2 || page > self.page_count()? || self.is_reserved_page(page) {
            return damaged(format_args!("{page} can't be {entry:?}"));
        }
        let map_page = self.map_page_of(page);
        let at = Entry::SIZE * (page - map_page - 1) as usize;
        let map = self.read(map_page)?;
        let bytes = entry.to_bytes();
        let old = &map.get_contents().as_ptr()[at..at + Entry::SIZE];
        if old.iter().any(|b| *b != 0) && Entry::from_bytes(old).is_none() {
            // A damaged header can say that there is a map where another page is. It stays.
            return Ok(());
        }
        if *old != bytes {
            self.add_dirty(&map)?;
            map.get_contents().as_ptr()[at..at + Entry::SIZE].copy_from_slice(&bytes);
        }
        Ok(())
    }

    /// The pages of the freelist.
    fn all_free_pages(&self) -> Result<Trunks> {
        let mut found = Trunks::new();
        self.free_pages(&mut found)?;
        Ok(found)
    }

    /// The pages of the freelist. Of a damaged one, `found` gets those before the damage.
    fn free_pages(&self, found: &mut Trunks) -> Result<()> {
        let (mut trunk, count) = self.io.block(|| {
            self.with_header(|header| {
                (
                    header.freelist_trunk_page.get(),
                    header.freelist_pages.get(),
                )
            })
        })?;
        let pages = self.page_count()?;
        let mut seen = 0;
        // (As in SQLite, the header says how many there are. What the list has after them, or
        // where it is when there are none, is not looked at.)
        while trunk != 0 && seen < count {
            seen += 1;
            if trunk > pages {
                return damaged(format_args!("{trunk} is no trunk of the freelist"));
            }
            let page = self.read(trunk)?;
            let contents = page.get_contents();
            let leaves = contents.read_u32_no_offset(4) as usize;
            if leaves > self.usable_space() / 4 - 2 {
                return damaged(format_args!("{trunk} has {leaves} free pages"));
            }
            let leaves: Vec<u32> = (0..leaves)
                .map(|i| contents.read_u32_no_offset(8 + 4 * i))
                .collect();
            seen += leaves.len() as u32;
            found.push((trunk, leaves));
            trunk = contents.read_u32_no_offset(0);
        }
        if seen < count {
            return damaged(format_args!(
                "the freelist has {seen} pages, not {count}: 0"
            ));
        }
        Ok(())
    }

    /// Whether `page`, which isn't free, is one of a b-tree. Of an overflow page the first four
    /// bytes are the number of the next one. Of a b-tree's the first byte is its kind, and as a
    /// number of a page they are more than 33 million. In a database that has so many pages, the
    /// map knows it, unless the page is new in this transaction and its type byte fits.
    fn is_btree_page(&self, page: u32, contents: &PageContent) -> Result<bool> {
        if contents.page_type().is_err() {
            return Ok(false);
        }
        if page == 1 || contents.read_u32_no_offset(0) > self.page_count()? {
            return Ok(true);
        }
        Ok(!matches!(
            self.map_entry(page),
            Ok(Entry::FirstOverflow(_) | Entry::NextOverflow(_))
        ))
    }

    /// Whether the transaction has written pages. The map knows of them when it is committed.
    pub(super) fn has_stale_pointer_map(&self) -> bool {
        !self.written_pages.lock().is_empty()
    }

    /// Writes the entries of all pages that the transaction has given another place or parent.
    pub(crate) fn update_pointer_map(&self) -> Result<()> {
        // They stay until the commit: a savepoint can take the entries back.
        let written = self.written_pages.lock().clone();
        let count = self.page_count()?;
        let mut trunks = Trunks::new();
        // (SQLite finds a damage of the list when it takes a page from it.)
        match self.free_pages(&mut trunks) {
            Ok(()) | Err(LimboError::Corrupt(_)) => {}
            Err(error) => return Err(error),
        }
        let mut free = RoaringBitmap::new();
        for (trunk, leaves) in &trunks {
            free.insert(*trunk);
            free.extend(leaves.iter().copied());
        }
        for (trunk, leaves) in &trunks {
            if written.contains(*trunk) {
                for page in std::iter::once(trunk).chain(leaves) {
                    self.set_map_entry(*page, Entry::Free)?;
                }
            }
        }
        for page in &written {
            if page <= count && !free.contains(page) && !self.is_reserved_page(page) {
                self.map_pointers_of(page, &written)?;
            }
        }
        Ok(())
    }

    /// Writes the entries of the pages that `page` points to, and of the overflow pages after
    /// these, as far as they are in `written`.
    fn map_pointers_of(&self, page: u32, written: &RoaringBitmap) -> Result<()> {
        let loaded = self.read(page)?;
        let contents = loaded.get_contents();
        if !self.is_btree_page(page, contents)? {
            // The page before it has led here, or still does.
            return Ok(());
        }
        let usable_space = self.usable_space();
        for i in 0..contents.cell_count() {
            let links = contents.cell_links(i, usable_space)?;
            if let Some(child) = links.left_child {
                self.set_map_entry(child, Entry::Child(page))?;
            }
            if let Some(OverflowChain { first, pages }) = links.overflow {
                self.set_map_entry(first, Entry::FirstOverflow(page))?;
                let mut last = first;
                for _ in 1..pages {
                    if !written.contains(last) {
                        break;
                    }
                    let next = self.read(last)?.get_contents().read_u32_no_offset(0);
                    self.set_map_entry(next, Entry::NextOverflow(last))?;
                    last = next;
                }
            }
        }
        if let Some(child) = contents.rightmost_pointer()? {
            self.set_map_entry(child, Entry::Child(page))?;
        }
        Ok(())
    }

    /// Moves the contents of the page `from` to the page `to`, which is no longer free
    /// (relocatePage()). The entries of the map have to be up to date, and are afterwards.
    fn relocate_page(&self, from: u32, to: u32) -> Result<()> {
        let entry = self.map_entry(from)?;
        let source = self.read(from)?;
        let is_btree_page = match entry {
            Entry::Root | Entry::Child(_) => true,
            Entry::FirstOverflow(_) | Entry::NextOverflow(_) => false,
            Entry::Free => return damaged(format_args!("{from} is free, and in use")),
        };
        let bytes = source.get_contents().as_ptr().to_vec();
        let target = self.read(to)?;
        self.add_dirty(&target)?;
        target.get_contents().as_ptr().copy_from_slice(&bytes);
        self.set_map_entry(to, entry)?;
        if is_btree_page {
            self.map_pointers_of(to, &RoaringBitmap::new())?;
        } else if let next @ 1.. = target.get_contents().read_u32_no_offset(0) {
            self.set_map_entry(next, Entry::NextOverflow(to))?;
        }
        let parent = match entry {
            Entry::Root | Entry::Free => return Ok(()),
            Entry::FirstOverflow(parent) | Entry::NextOverflow(parent) | Entry::Child(parent) => {
                parent
            }
        };
        let page = self.read(parent)?;
        let Some(at) = self.place_of_pointer(page.get_contents(), entry, from)? else {
            return damaged(format_args!("{parent} doesn't point to {from}"));
        };
        self.add_dirty(&page)?;
        page.get_contents().write_u32_no_offset(at, to);
        Ok(())
    }

    /// Where on the parent page `contents` the pointer to `page` is (modifyPagePointer()).
    fn place_of_pointer(
        &self,
        contents: &PageContent,
        entry: Entry,
        page: u32,
    ) -> Result<Option<usize>> {
        if matches!(entry, Entry::NextOverflow(_)) {
            return Ok((contents.read_u32_no_offset(0) == page).then_some(0));
        }
        let usable_space = self.usable_space();
        for i in 0..contents.cell_count() {
            let links = contents.cell_links(i, usable_space)?;
            let at = match entry {
                Entry::Child(_) if links.left_child == Some(page) => links.start,
                Entry::FirstOverflow(_) if links.overflow.is_some_and(|o| o.first == page) => {
                    links.overflow_at
                }
                _ => continue,
            };
            return Ok(Some(at));
        }
        let is_last =
            matches!(entry, Entry::Child(_)) && contents.rightmost_pointer()? == Some(page);
        Ok(is_last.then(|| contents.offset() + super::btree::offset::BTREE_RIGHTMOST_PTR))
    }

    /// Takes the free page `wanted` off the freelist.
    fn take_free_page(&self, trunks: &Trunks, wanted: u32) -> Result<()> {
        // The page that leads to a trunk page; None is the header.
        let mut before: Option<u32> = None;
        for (trunk, leaves) in trunks {
            let page = self.read(*trunk)?;
            if let Some(i) = leaves.iter().position(|leaf| *leaf == wanted) {
                self.add_dirty(&page)?;
                let contents = page.get_contents();
                contents.write_u32_no_offset(8 + 4 * i, leaves[leaves.len() - 1]);
                contents.write_u32_no_offset(4, leaves.len() as u32 - 1);
                return self.count_free_page_less(None);
            }
            if *trunk == wanted {
                let next = page.get_contents().read_u32_no_offset(0);
                // Its first leaf is the trunk of the others.
                let new_trunk = match leaves.split_first() {
                    None => next,
                    Some((first, others)) => {
                        let first_page = self.read(*first)?;
                        self.add_dirty(&first_page)?;
                        let contents = first_page.get_contents();
                        contents.write_u32_no_offset(0, next);
                        contents.write_u32_no_offset(4, others.len() as u32);
                        for (i, leaf) in others.iter().enumerate() {
                            contents.write_u32_no_offset(8 + 4 * i, *leaf);
                        }
                        *first
                    }
                };
                if let Some(before) = before {
                    let before = self.read(before)?;
                    self.add_dirty(&before)?;
                    before.get_contents().write_u32_no_offset(0, new_trunk);
                    return self.count_free_page_less(None);
                }
                return self.count_free_page_less(Some(new_trunk));
            }
            before = Some(*trunk);
        }
        damaged(format_args!("{wanted} isn't free"))
    }

    fn count_free_page_less(&self, first_trunk: Option<u32>) -> Result<()> {
        self.io.block(|| {
            self.with_header_mut(|header| {
                header.freelist_pages = (header.freelist_pages.get() - 1).into();
                if let Some(trunk) = first_trunk {
                    header.freelist_trunk_page = trunk.into();
                }
            })
        })
    }

    /// Has each cursor note its place, and let go of its pages: they may become others.
    fn save_cursors(&self) -> Result<()> {
        self.io.block(|| self.cursors().save_all())?;
        self.cursors().invalidate_all();
        Ok(())
    }

    fn largest_root(&self) -> Result<u32> {
        self.io
            .block(|| self.with_header(|header| header.vacuum_mode_largest_root_page.get()))
    }

    fn set_largest_root(&self, page: u32) -> Result<()> {
        self.io
            .block(|| self.with_header_mut(|h| h.vacuum_mode_largest_root_page = page.into()))
    }

    /// Makes the root page of a new b-tree: the page after the last root page, whose contents
    /// move to another one if it is in use (btreeCreateTable()).
    pub(crate) fn create_root_page(&self, page_type: PageType) -> Result<u32> {
        self.update_pointer_map()?;
        self.save_cursors()?;
        let mut root = self.largest_root()? + 1;
        while self.is_reserved_page(root) {
            root += 1;
        }
        if root <= self.page_count()? {
            let trunks = self.all_free_pages()?;
            let is_free = trunks
                .iter()
                .any(|(trunk, leaves)| *trunk == root || leaves.contains(&root));
            if is_free {
                self.take_free_page(&trunks, root)?;
            } else {
                if self.map_entry(root)? == Entry::Root {
                    return damaged(format_args!("{root} is a root page already"));
                }
                let other = self.io.block(|| self.allocate_page())?.get().id() as u32;
                self.relocate_page(root, other)?;
            }
        } else {
            let page = self.io.block(|| self.allocate_page())?.get().id() as u32;
            if page != root {
                return damaged(format_args!("{page} is free before the root page {root}"));
            }
        }
        let page = self.read(root)?;
        self.add_dirty(&page)?;
        page.get_contents().as_ptr().fill(0);
        btree_init_page(&page, page_type, 0, self.usable_space());
        self.set_map_entry(root, Entry::Root)?;
        self.set_largest_root(root)?;
        Ok(root)
    }

    /// After the b-tree with the root page `root` has gone and its pages are free: moves the last
    /// root page to this place, and returns its number, if it was another one (btreeDropTable()).
    pub(crate) fn close_gap_of_root_page(&self, root: u32) -> Result<Option<u32>> {
        self.update_pointer_map()?;
        self.save_cursors()?;
        let last = self.largest_root()?;
        let moves = last != root;
        if moves {
            self.take_free_page(&self.all_free_pages()?, root)?;
            if self.map_entry(last)? != Entry::Root {
                return damaged(format_args!("{last} is no root page"));
            }
            self.relocate_page(last, root)?;
            self.io.block(|| self.free_page(None, last as usize))?;
            self.update_pointer_map()?;
        }
        let mut largest = last - 1;
        while largest > 1 && self.is_reserved_page(largest) {
            largest -= 1;
        }
        self.set_largest_root(largest.max(1))?;
        Ok(moves.then_some(last))
    }

    /// The size of the database without its `free` free pages (finalDbSize()).
    fn size_without_free_pages(&self, size: u32, free: u32) -> u32 {
        let entries = (self.usable_space() / Entry::SIZE) as i64;
        let map_page = i64::from(self.map_page_of(size));
        let map_pages = (i64::from(free) - i64::from(size) + map_page + entries) / entries;
        let mut left = i64::from(size) - i64::from(free) - map_pages;
        if let Some(pending) = self.pending_byte_page_id().map(i64::from) {
            if i64::from(size) > pending && left < pending {
                left -= 1;
            }
        }
        let mut left = left.max(1) as u32;
        while self.is_reserved_page(left) {
            left -= 1;
        }
        left
    }

    /// What a commit does for `auto_vacuum`: it writes the pointer map, and with FULL it moves the
    /// pages at the end of the database to the free ones, so that none is left
    /// (autoVacuumCommit()).
    pub(super) fn finish_auto_vacuum(&self) -> Result<()> {
        if self.written_pages.lock().is_empty() {
            return Ok(());
        }
        if self.get_auto_vacuum_mode() == AutoVacuumMode::Full {
            self.shorten(u32::MAX)?;
        } else {
            self.update_pointer_map()?;
        }
        self.written_pages.lock().clear();
        Ok(())
    }

    /// `PRAGMA incremental_vacuum(most)`: the database gets shorter by as many pages, if so many
    /// are free (sqlite3BtreeIncrVacuum()).
    pub(crate) fn incremental_vacuum(&self, most: u32) -> Result<()> {
        if self.get_auto_vacuum_mode() == AutoVacuumMode::None {
            return Ok(());
        }
        self.shorten(most)
    }

    /// Takes pages off the end of the database: `most` of them, or as many as are free. Those
    /// that are in use move to free pages before the end.
    fn shorten(&self, most: u32) -> Result<()> {
        self.update_pointer_map()?;
        let mut free: BTreeSet<u32> = BTreeSet::new();
        let size = self.page_count()?;
        let count = self
            .io
            .block(|| self.with_header(|header| header.freelist_pages.get()))?;
        if count >= size || self.is_reserved_page(size) {
            return damaged(format_args!(
                "{size} can't be the last one, with {count} free"
            ));
        }
        if count == 0 || most == 0 {
            return Ok(());
        }
        for (trunk, leaves) in self.all_free_pages()? {
            free.insert(trunk);
            free.extend(leaves);
        }
        let end = self.size_without_free_pages(size, free.len() as u32);
        self.save_cursors()?;
        let mut last = size;
        for _ in 0..most {
            if last <= end || free.is_empty() {
                break;
            }
            if !self.is_reserved_page(last) && !free.remove(&last) {
                let Some(place) = free.pop_first().filter(|place| *place <= end) else {
                    return damaged(format_args!("{last} has no free page to go to"));
                };
                self.relocate_page(last, place)?;
            }
            last -= 1;
            while self.is_reserved_page(last) {
                last -= 1;
            }
        }
        self.write_freelist(&free.into_iter().collect::<Vec<_>>())?;
        self.cut_off(last)
    }

    /// Makes `pages` the free pages.
    fn write_freelist(&self, pages: &[u32]) -> Result<()> {
        // SQLite leaves the last entries of a trunk page empty, for its versions before 3.6.0.
        let trunks: Vec<&[u32]> = pages.chunks(self.usable_space() / 4 - 7).collect();
        for (i, trunk) in trunks.iter().enumerate() {
            let page = self.read(trunk[0])?;
            self.add_dirty(&page)?;
            let contents = page.get_contents();
            contents.write_u32_no_offset(0, trunks.get(i + 1).map_or(0, |next| next[0]));
            contents.write_u32_no_offset(4, trunk.len() as u32 - 1);
            for (i, leaf) in trunk[1..].iter().enumerate() {
                contents.write_u32_no_offset(8 + 4 * i, *leaf);
            }
        }
        self.io.block(|| {
            self.with_header_mut(|header| {
                header.freelist_trunk_page = pages.first().copied().unwrap_or(0).into();
                header.freelist_pages = (pages.len() as u32).into();
            })
        })
    }

    /// Makes `size` the number of pages of the database.
    fn cut_off(&self, size: u32) -> Result<()> {
        let old_size = self.page_count()?;
        // A savepoint has to have the pages that it gives back.
        for page in size + 1..=old_size {
            let page = self.read(page)?;
            self.add_dirty(&page)?;
        }
        self.io
            .block(|| self.with_header_mut(|header| header.database_size = size.into()))?;
        let mut dirty_pages = self.dirty_pages.write();
        let mut cache = self.page_cache.write();
        for page in size + 1..=old_size {
            if let Some(page) = cache.get(&PageCacheKey::new(page as usize))? {
                page.clear_dirty();
                page.try_unpin();
            }
        }
        dirty_pages.remove_range(size + 1..=old_size);
        cache.truncate(size as usize)?;
        Ok(())
    }
}
