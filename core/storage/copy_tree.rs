//! Copies a whole b-tree into an empty one, cell by cell, without decoding a record.
//!
//! SQLite does this for `INSERT INTO a SELECT * FROM b` and for VACUUM (insert.c,
//! xferOptimization(); btree.c, sqlite3BtreeTransferRow()): it appends each cell to the new tree.
//! Here the new tree is built from its leaves up, as the cells come in their order already. So a
//! page is written once, and is full.
//!
//! The functions here wait for their I/O.

use super::btree::{payload_overflow_threshold_max, payload_overflow_threshold_min};
use super::pager::{PageContent, PageRef, Pager};
use super::sqlite3_ondisk::{payload_overflows, read_varint, write_varint, PageType};
use crate::util::IOExt as _;
use crate::{LimboError, Result};

/// A b-tree of a database.
pub(crate) struct Tree<'a> {
    pub pager: &'a Pager,
    pub root: i64,
}

/// What [copy_tree] has copied.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Copied {
    pub entries: u64,
    /// The rowid of the last row in the new tree of a table with rowids.
    pub last_rowid: Option<i64>,
}

/// More levels than this has no tree whose pages are all different ones (BTCURSOR_MAX_DEPTH).
const MAX_DEPTH: usize = 20;

fn damaged<T>(page: u32) -> Result<T> {
    Err(LimboError::Corrupt(format!("page {page} can't be copied")))
}

/// Reads the page `id` and waits for it.
pub(super) fn read_page(pager: &Pager, id: u32) -> Result<PageRef> {
    let (page, completion) = pager.io.block(|| pager.read_page(i64::from(id)))?;
    if let Some(completion) = completion {
        pager.io.wait_for_completion(completion)?;
    }
    Ok(page)
}

/// The sizes of a cell in a database with pages of this usable size.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Limits {
    usable: usize,
    max_local: usize,
    min_local: usize,
}

impl Limits {
    fn new(pager: &Pager, is_table: bool) -> Self {
        let usable = pager.usable_space();
        let leaf = if is_table {
            PageType::TableLeaf
        } else {
            PageType::IndexLeaf
        };
        Self {
            usable,
            max_local: payload_overflow_threshold_max(leaf, usable),
            min_local: payload_overflow_threshold_min(leaf, usable),
        }
    }

    /// How many bytes of the payload are in the cell, if not all.
    fn local_of_overflowing(&self, payload: usize) -> Option<usize> {
        payload_overflows(payload, self.max_local, self.min_local, self.usable).map(|n| n - 4)
    }
}

/// A cell of the old tree: of a table's leaf, or of any page of an index.
struct Entry<'a> {
    rowid: i64,
    payload_size: usize,
    /// The part of the payload that is in the cell.
    local: &'a [u8],
    /// The first overflow page, whatever number the cell has for it.
    overflow: Option<u32>,
}

impl<'a> Entry<'a> {
    /// Reads the cell at `at` of the page `id`, after the number of a left child.
    fn read(
        page: &'a [u8],
        id: u32,
        mut at: usize,
        is_table: bool,
        limits: &Limits,
    ) -> Result<Self> {
        let Some((size, n)) = page.get(at..).and_then(|cell| read_varint(cell).ok()) else {
            return damaged(id);
        };
        at += n;
        let mut rowid = 0;
        if is_table {
            let Some((value, n)) = page.get(at..).and_then(|cell| read_varint(cell).ok()) else {
                return damaged(id);
            };
            rowid = value as i64;
            at += n;
        }
        // SQLite has the size of a payload in 32 bits.
        let payload_size = size as u32 as usize;
        let (local, overflow) = match limits.local_of_overflowing(payload_size) {
            None => (payload_size, None),
            Some(local) => match page.get(at + local..at + local + 4) {
                Some(number) => (
                    local,
                    Some(u32::from_be_bytes(number.try_into().expect("4 bytes"))),
                ),
                None => return damaged(id),
            },
        };
        let Some(local) = page.get(at..at + local) else {
            return damaged(id);
        };
        Ok(Self {
            rowid,
            payload_size,
            local,
            overflow,
        })
    }
}

/// Copies the b-tree `from` into the empty one `to`. Both are of tables, or both of indexes that
/// have the same columns in the same order. With `new_rowids`, the rows get the rowids from 1 on.
pub(crate) fn copy_tree(from: &Tree<'_>, to: &Tree<'_>, new_rowids: bool) -> Result<Copied> {
    let root = u32::try_from(from.root).or_else(|_| damaged(0))?;
    let page = read_page(from.pager, root)?;
    let is_table = page.get_contents().page_type()?.is_table();
    let new_root = read_page(to.pager, u32::try_from(to.root).or_else(|_| damaged(0))?)?;
    if new_root.get_contents().page_type()?.is_table() != is_table {
        // moveToRoot()
        return damaged(root);
    }
    let mut copy = Copy {
        from: from.pager,
        read: Limits::new(from.pager, is_table),
        pages: from
            .pager
            .io
            .block(|| from.pager.with_header(|header| header.database_size.get()))?,
        is_table,
        new_rowids,
        path: Vec::with_capacity(MAX_DEPTH),
        builder: Builder::new(to.pager, is_table),
        copied: Copied::default(),
    };
    copy.page(root, &page)?;
    copy.builder.finish(to.root)?;
    Ok(copy.copied)
}

/// A copy that is being made.
struct Copy<'a> {
    from: &'a Pager,
    read: Limits,
    /// How many pages the old database has.
    pages: u32,
    is_table: bool,
    new_rowids: bool,
    /// The pages from the root to the current one.
    path: Vec<u32>,
    builder: Builder<'a>,
    copied: Copied,
}

impl Copy<'_> {
    /// Copies what is under the page `id`.
    fn page(&mut self, id: u32, page: &PageRef) -> Result<()> {
        // The cursor pins it in the same way: the cache keeps it while its children are read.
        page.pin();
        self.path.push(id);
        let copied = self.entries_of(id, page.get_contents());
        self.path.pop();
        page.unpin();
        copied
    }

    fn entries_of(&mut self, id: u32, contents: &PageContent) -> Result<()> {
        let buf = contents.as_ptr();
        let cells = contents.cell_count();
        let pointers = contents.cell_pointer_array_offset();
        // btreeInitPage(): MX_CELL, and moveToChild().
        if cells > (buf.len() - 8) / 6 || (cells == 0 && self.path.len() > 1) {
            return damaged(id);
        }
        let is_leaf = contents.is_leaf();
        for i in 0..cells {
            let pointer = [buf[pointers + 2 * i], buf[pointers + 2 * i + 1]];
            // findCell(): `maskPage`
            let at = usize::from(u16::from_be_bytes(pointer)) & (buf.len() - 1);
            if is_leaf {
                let entry = Entry::read(buf, id, at, self.is_table, &self.read)?;
                self.entry(&entry)?;
                continue;
            }
            let Some(child) = buf.get(at..at + 4) else {
                return damaged(id);
            };
            self.child(u32::from_be_bytes(child.try_into().expect("4 bytes")))?;
            if !self.is_table {
                let entry = Entry::read(buf, id, at + 4, false, &self.read)?;
                self.entry(&entry)?;
            }
        }
        if let Some(last) = contents.rightmost_pointer()? {
            self.child(last)?;
        }
        Ok(())
    }

    fn child(&mut self, id: u32) -> Result<()> {
        if id < 2 || id > self.pages || self.path.contains(&id) || self.path.len() > MAX_DEPTH {
            return damaged(id);
        }
        let page = read_page(self.from, id)?;
        if page.get_contents().page_type()?.is_table() != self.is_table {
            return damaged(id);
        }
        self.page(id, &page)
    }

    fn entry(&mut self, entry: &Entry<'_>) -> Result<()> {
        self.copied.entries += 1;
        let rowid = if self.new_rowids {
            self.copied.entries as i64
        } else {
            entry.rowid
        };
        if self.is_table {
            self.copied.last_rowid = Some(rowid);
        }
        let mut cell = std::mem::take(&mut self.builder.cell);
        cell.clear();
        push_varint(&mut cell, entry.payload_size as u64);
        if self.is_table {
            push_varint(&mut cell, rowid as u64);
        }
        if entry.overflow.is_none() && self.builder.limits == self.read {
            cell.extend_from_slice(entry.local);
        } else {
            self.copy_payload(entry, &mut cell)?;
        }
        // A cell takes the room of a free block at least.
        if cell.len() < 4 {
            cell.resize(4, 0);
        }
        self.builder.cell = cell;
        self.builder.add(rowid)
    }

    /// Writes the payload of `entry` to `cell`, and what has no room there to overflow pages.
    #[inline(never)]
    fn copy_payload(&self, entry: &Entry<'_>, cell: &mut Vec<u8>) -> Result<()> {
        let to = &self.builder;
        let mut reader = PayloadReader {
            pager: self.from,
            pages: self.pages,
            room: self.read.usable - 4,
            rest: entry.local.to_vec(),
            next: entry.overflow.unwrap_or(0),
        };
        let local = to.limits.local_of_overflowing(entry.payload_size);
        reader.read(local.unwrap_or(entry.payload_size), cell)?;
        let Some(local) = local else {
            return Ok(());
        };
        let mut left = entry.payload_size - local;
        // The page that the number of the next one goes to. None is the cell.
        let mut before: Option<PageRef> = None;
        let room = to.limits.usable - 4;
        let mut bytes = Vec::with_capacity(room);
        while left > 0 {
            let size = left.min(room);
            bytes.clear();
            reader.read(size, &mut bytes)?;
            let page = to.pager.io.block(|| to.pager.allocate_overflow_page())?;
            let id = page.get().id() as u32;
            let buf = page.get_contents().as_ptr();
            buf[..4].fill(0);
            buf[4..4 + size].copy_from_slice(&bytes);
            buf[4 + size..].fill(0);
            match &before {
                None => cell.extend_from_slice(&id.to_be_bytes()),
                Some(before) => {
                    before.get_contents().as_ptr()[..4].copy_from_slice(&id.to_be_bytes());
                    before.unpin();
                }
            }
            // A page of the cache that could be written out before it has its number.
            page.pin();
            before = Some(page);
            left -= size;
        }
        if let Some(before) = before {
            before.unpin();
        }
        Ok(())
    }
}

/// Reads a payload from its cell and its overflow pages.
struct PayloadReader<'a> {
    pager: &'a Pager,
    pages: u32,
    /// How many bytes of a payload an overflow page has.
    room: usize,
    /// What was read of the last page and not used.
    rest: Vec<u8>,
    next: u32,
}

impl PayloadReader<'_> {
    fn read(&mut self, mut size: usize, to: &mut Vec<u8>) -> Result<()> {
        loop {
            let n = size.min(self.rest.len());
            to.extend(self.rest.drain(..n));
            size -= n;
            if size == 0 {
                return Ok(());
            }
            if self.next == 0 {
                return damaged(self.next);
            }
            if self.next > self.pages {
                // (SQLite's pager gives zeros for a page that the file doesn't have.)
                self.next = 0;
                self.rest.resize(self.room, 0);
                continue;
            }
            let page = read_page(self.pager, self.next)?;
            let buf = page.get_contents().as_ptr();
            self.next = u32::from_be_bytes(buf[..4].try_into().expect("4 bytes"));
            self.rest.extend_from_slice(&buf[4..4 + self.room]);
        }
    }
}

fn push_varint(to: &mut Vec<u8>, value: u64) {
    if value < 0x80 {
        to.push(value as u8);
        return;
    }
    let mut bytes = [0; 9];
    let n = write_varint(&mut bytes, value);
    to.extend_from_slice(&bytes[..n]);
}

/// A page that is being filled: its cells one after the other from the end on.
struct Filling {
    page_type: PageType,
    buf: Vec<u8>,
    cells: usize,
    /// Where the cell that was added last begins.
    start: usize,
}

impl Filling {
    fn new(page_type: PageType, size: usize, usable: usize) -> Self {
        Self {
            page_type,
            buf: vec![0; size],
            cells: 0,
            start: usable,
        }
    }

    fn header_size(&self) -> usize {
        match self.page_type {
            PageType::IndexInterior | PageType::TableInterior => 12,
            PageType::IndexLeaf | PageType::TableLeaf => 8,
        }
    }

    fn has_room_for(&self, cell: usize) -> bool {
        self.header_size() + 2 * self.cells + 2 + cell <= self.start
    }

    fn add(&mut self, parts: [&[u8]; 2]) {
        let size = parts[0].len() + parts[1].len();
        self.start -= size;
        let (first, second) = self.buf[self.start..self.start + size].split_at_mut(parts[0].len());
        first.copy_from_slice(parts[0]);
        second.copy_from_slice(parts[1]);
        let pointer = self.header_size() + 2 * self.cells;
        self.buf[pointer..pointer + 2].copy_from_slice(&(self.start as u16).to_be_bytes());
        self.cells += 1;
    }

    /// Takes the cell that was added last out again.
    fn take_last(&mut self, usable: usize) -> Vec<u8> {
        self.cells -= 1;
        let pointers = self.header_size();
        let end = match self.cells {
            0 => usable,
            n => {
                let at = pointers + 2 * (n - 1);
                usize::from(u16::from_be_bytes([self.buf[at], self.buf[at + 1]]))
            }
        };
        let cell = self.buf[self.start..end].to_vec();
        self.buf[self.start..end].fill(0);
        self.buf[pointers + 2 * self.cells..pointers + 2 * self.cells + 2].fill(0);
        self.start = end;
        cell
    }

    /// Writes the page as the page `page` of the database.
    fn write(&mut self, page: &PageRef, right_child: u32) {
        self.buf[0] = self.page_type as u8;
        self.buf[3..5].copy_from_slice(&(self.cells as u16).to_be_bytes());
        // 65,536 is written as 0.
        self.buf[5..7].copy_from_slice(&(self.start as u16).to_be_bytes());
        if self.header_size() == 12 {
            self.buf[8..12].copy_from_slice(&right_child.to_be_bytes());
        }
        page.get_contents().as_ptr().copy_from_slice(&self.buf);
    }

    fn clear(&mut self, usable: usize) {
        self.buf.fill(0);
        self.cells = 0;
        self.start = usable;
    }
}

/// Builds the new tree: the leaves while the cells come, and the pages above them at the end.
struct Builder<'a> {
    pager: &'a Pager,
    is_table: bool,
    limits: Limits,
    /// The cell to add, without the number of a left child.
    cell: Vec<u8>,
    leaf: Filling,
    /// The last rowid on the leaf.
    last_rowid: i64,
    /// The leaves before this one, each with the cell that is between it and the next one in the
    /// page above: of an index an entry, of a table the last rowid of the leaf.
    children: Vec<(u32, Box<[u8]>)>,
    /// The page of an index before this leaf. It can have to give its last entry away.
    before: Option<(u32, Filling)>,
}

impl<'a> Builder<'a> {
    fn new(pager: &'a Pager, is_table: bool) -> Self {
        let limits = Limits::new(pager, is_table);
        let leaf = if is_table {
            PageType::TableLeaf
        } else {
            PageType::IndexLeaf
        };
        let size = pager.get_page_size_unchecked().get() as usize;
        Self {
            pager,
            is_table,
            limits,
            cell: Vec::new(),
            leaf: Filling::new(leaf, size, limits.usable),
            last_rowid: 0,
            children: Vec::new(),
            before: None,
        }
    }

    fn allocate(&self) -> Result<PageRef> {
        self.pager.io.block(|| self.pager.allocate_page())
    }

    /// Adds [Self::cell], of the row `rowid`, as the next one.
    fn add(&mut self, rowid: i64) -> Result<()> {
        if self.leaf.has_room_for(self.cell.len()) {
            self.leaf.add([&self.cell, &[]]);
            self.last_rowid = rowid;
            return Ok(());
        }
        let page = self.allocate()?;
        let id = page.get().id() as u32;
        if self.is_table {
            self.leaf.write(&page, 0);
            self.leaf.clear(self.limits.usable);
            let mut key = Vec::with_capacity(9);
            push_varint(&mut key, self.last_rowid as u64);
            self.children.push((id, key.into()));
            self.leaf.add([&self.cell, &[]]);
            self.last_rowid = rowid;
            return Ok(());
        }
        // The entry goes to the page above, between the leaf and the next one.
        self.leaf.write(&page, 0);
        self.children.push((id, self.cell.as_slice().into()));
        let empty = match self.before.take() {
            Some((_, mut before)) => {
                before.clear(self.limits.usable);
                before
            }
            None => Filling::new(self.leaf.page_type, self.leaf.buf.len(), self.limits.usable),
        };
        self.before = Some((id, std::mem::replace(&mut self.leaf, empty)));
        Ok(())
    }

    /// Writes the last leaf and all pages above, of which the last one is `root`.
    fn finish(mut self, root: i64) -> Result<()> {
        if let Some((id, before)) = self.before.as_mut().filter(|_| self.leaf.cells == 0) {
            // The last entry went to the page above. It comes to this leaf, and the last one of
            // the leaf before takes its place.
            let last = before.take_last(self.limits.usable);
            let page = read_page(self.pager, *id)?;
            self.pager.add_dirty(&page)?;
            before.write(&page, 0);
            let above = &mut self.children.last_mut().expect("the leaf before").1;
            let entry = std::mem::replace(above, last.into());
            self.leaf.add([&entry, &[]]);
        }
        let root = u32::try_from(root).or_else(|_| damaged(0))?;
        let root = read_page(self.pager, root)?;
        self.pager.add_dirty(&root)?;
        if self.children.is_empty() {
            self.leaf.write(&root, 0);
            return Ok(());
        }
        let page = self.allocate()?;
        self.leaf.write(&page, 0);
        let mut right_child = page.get().id() as u32;
        let mut children = self.children;
        let page_type = if self.is_table {
            PageType::TableInterior
        } else {
            PageType::IndexInterior
        };
        let mut filling = Filling::new(page_type, self.leaf.buf.len(), self.limits.usable);
        loop {
            // One level: pages with the cells (child, cell after it) and a right child. The cell
            // after that one goes a level up.
            let mut above: Vec<(u32, Box<[u8]>)> = Vec::new();
            let count = children.len();
            let mut i = 0;
            while i < count {
                let (child, cell) = &children[i];
                if filling.has_room_for(4 + cell.len())
                    // The last page needs a cell: it has more than a right child.
                    && !(i + 2 == count && filling.cells > 1 && {
                        let (_, last) = &children[i + 1];
                        let size = filling.header_size() + 2 * filling.cells + 4;
                        size + 8 + cell.len() + last.len() > filling.start
                    })
                {
                    filling.add([&child.to_be_bytes(), cell]);
                } else {
                    let page = self.pager.io.block(|| self.pager.allocate_page())?;
                    filling.write(&page, *child);
                    filling.clear(self.limits.usable);
                    above.push((page.get().id() as u32, cell.clone()));
                }
                i += 1;
            }
            if above.is_empty() {
                filling.write(&root, right_child);
                return Ok(());
            }
            let page = self.pager.io.block(|| self.pager.allocate_page())?;
            filling.write(&page, right_child);
            filling.clear(self.limits.usable);
            right_child = page.get().id() as u32;
            children = above;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_gives_its_last_cell_back() {
        let mut page = Filling::new(PageType::IndexLeaf, 512, 512);
        page.add([b"first", b""]);
        page.add([b"sec", b"ond"]);
        assert_eq!(page.take_last(512), b"second");
        assert_eq!(page.cells, 1);
        page.add([b"third", b""]);
        assert_eq!(page.take_last(512), b"third");
        assert_eq!(page.take_last(512), b"first");
        assert_eq!((page.cells, page.start), (0, 512));
        assert!(page.buf.iter().all(|b| *b == 0));
    }
}
