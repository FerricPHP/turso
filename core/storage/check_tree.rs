//! Checks the pages of a database as SQLite does, and says what is wrong in
//! SQLite's words (`sqlite3BtreeIntegrityCheck()` of btree.c).
//!
//! SQLite's texts are what applications and support staff know, so each check
//! comes in the order that it has there.

use super::copy_tree::read_page;
use super::pager::{PageRef, Pager};
use crate::util::IOExt as _;
use crate::Result;

/// `SQLITE_CORRUPT`
const CORRUPT: u32 = 11;

/// The types of the entries of a pointer map.
const ROOT_PAGE: u32 = 1;
const FREE_PAGE: u32 = 2;
const OVERFLOW_1: u32 = 3;
const OVERFLOW_2: u32 = 4;
const TREE_PAGE: u32 = 5;

/// What stands before a message.
#[derive(Clone, Copy)]
enum Place {
    Nowhere,
    Freelist,
    Page,
    Cell,
    RightChild,
}

/// What is wrong with the pages of a database: how many faults there are, at
/// most `most`, and a line for each. If the first of `roots` is 0, they aren't
/// all trees: then it is not known which pages belong to none.
pub(crate) fn check(pager: &Pager, roots: &[u32], most: usize) -> Result<(usize, String)> {
    if !pager.db_initialized() {
        // (A database that nothing was written to has no pages.)
        return Ok((0, String::new()));
    }
    let is_partial = roots.first() == Some(&0);
    let first = read_page(pager, 1)?;
    let header = bytes(&first);
    let of_header = pager
        .io
        .block(|| pager.with_header(|header| header.database_size.get()))?;
    let count = of_header as usize;
    let mut check = Check {
        pager,
        usable: pager.usable_space(),
        count,
        is_seen: vec![false; count + 1],
        left: most,
        found: 0,
        text: String::new(),
        place: Place::Nowhere,
        tree: 0,
        page: 0,
        cell: 0,
        has_map: four(header, 52) != 0,
        pending: pager.pending_byte_page_id(),
    };
    if count == 0 {
        return Ok((0, String::new()));
    }
    if let Some(pending) = check.pending.filter(|page| *page as usize <= count) {
        check.is_seen[pending as usize] = true;
    }
    if !is_partial || roots.get(1) == Some(&1) {
        check.place = Place::Freelist;
        check.list(true, four(header, 32), four(header, 36))?;
        check.place = Place::Nowhere;
    }
    if !is_partial {
        check.highest_root(roots, header);
    }
    for &root in roots {
        if check.left == 0 {
            break;
        }
        if root == 0 {
            continue;
        }
        if check.has_map && root > 1 && !is_partial {
            check.map_entry(root, ROOT_PAGE, 0)?;
        }
        check.tree = root;
        check.tree_page(root, i64::MAX)?;
    }
    if !is_partial {
        check.unused();
    }
    Ok((check.found, check.text))
}

/// `IntegrityCk`
struct Check<'a> {
    pager: &'a Pager,
    usable: usize,
    count: usize,
    is_seen: Vec<bool>,
    /// How many more faults are told.
    left: usize,
    found: usize,
    text: String,
    place: Place,
    tree: u32,
    page: u32,
    cell: usize,
    /// Whether the database has pointer maps.
    has_map: bool,
    pending: Option<u32>,
}

fn bytes(page: &PageRef) -> &[u8] {
    page.get_contents().as_ptr()
}

fn two(data: &[u8], at: usize) -> usize {
    let found = data.get(at..at + 2);
    found.map_or(0, |b| usize::from(b[0]) << 8 | usize::from(b[1]))
}

fn four(data: &[u8], at: usize) -> u32 {
    let found = data.get(at..).and_then(|rest| rest.first_chunk());
    found.map_or(0, |bytes| u32::from_be_bytes(*bytes))
}

/// A varint and the place after it.
fn varint(data: &[u8], mut at: usize) -> (u64, usize) {
    let mut value = 0u64;
    for i in 0..9 {
        let byte = data.get(at).copied().unwrap_or(0);
        at += 1;
        if i == 8 {
            return (value << 8 | u64::from(byte), at);
        }
        value = value << 7 | u64::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            break;
        }
    }
    (value, at)
}

/// `CellInfo`
struct Cell {
    key: i64,
    payload: usize,
    local: usize,
    size: usize,
}

impl Check<'_> {
    /// `checkAppendMsg()`
    fn tell(&mut self, what: &str) {
        if self.left == 0 {
            return;
        }
        self.left -= 1;
        self.found += 1;
        if !self.text.is_empty() {
            self.text.push('\n');
        }
        let (tree, page, cell) = (self.tree, self.page, self.cell);
        self.text += &match self.place {
            Place::Nowhere => String::new(),
            Place::Freelist => "Freelist: ".to_string(),
            Place::Page => format!("Tree {tree} page {page}: "),
            Place::Cell => format!("Tree {tree} page {page} cell {cell}: "),
            Place::RightChild => format!("Tree {tree} page {page} right child: "),
        };
        self.text += what;
    }

    /// Notes that the page is used. Returns false if it can't be.
    /// (`checkRef()`)
    fn is_first_use(&mut self, page: u32) -> bool {
        if page == 0 || page as usize > self.count {
            self.tell(&format!("invalid page number {page}"));
            return false;
        }
        if std::mem::replace(&mut self.is_seen[page as usize], true) {
            self.tell(&format!("2nd reference to page {page}"));
            return false;
        }
        true
    }

    /// The pointer map that has the entry of a page. (`ptrmapPageno()`)
    fn map_of(&self, page: u32) -> u32 {
        if page < 2 {
            return 0;
        }
        let each = (self.usable / 5) as u32 + 1;
        let map = (page - 2) / each * each + 2;
        map + u32::from(Some(map) == self.pending)
    }

    /// `checkPtrmap()`
    fn map_entry(&mut self, page: u32, kind: u32, parent: u32) -> Result<()> {
        let map = self.map_of(page);
        let mut entry = None;
        if map != 0 && map as usize <= self.count && page > map {
            let content = read_page(self.pager, map)?;
            let at = 5 * (page - map - 1) as usize;
            let data = bytes(&content);
            if at + 5 <= self.usable {
                entry = Some((u32::from(data[at]), four(data, at + 1)));
            }
        }
        match entry.filter(|(kind, _)| (ROOT_PAGE..=TREE_PAGE).contains(kind)) {
            None => self.tell(&format!("Failed to read ptrmap key={page}")),
            Some(found) if found != (kind, parent) => self.tell(&format!(
                "Bad ptr map entry key={page} expected=({kind},{parent}) got=({},{})",
                found.0, found.1
            )),
            Some(_) => {}
        }
        Ok(())
    }

    /// Checks the list of the free pages, or one of overflow pages.
    /// (`checkList()`)
    fn list(&mut self, is_free: bool, mut page: u32, expected: u32) -> Result<()> {
        let mut missing = expected;
        let found = self.found;
        while page != 0 && self.left > 0 {
            if !self.is_first_use(page) {
                break;
            }
            missing = missing.wrapping_sub(1);
            let Ok(content) = read_page(self.pager, page) else {
                self.tell(&format!("failed to get page {page}"));
                break;
            };
            let data = bytes(&content);
            if is_free {
                let leaves = four(data, 4);
                if self.has_map {
                    self.map_entry(page, FREE_PAGE, 0)?;
                }
                if leaves as usize > self.usable / 4 - 2 {
                    self.tell(&format!("freelist leaf count too big on page {page}"));
                    missing = missing.wrapping_sub(1);
                } else {
                    for i in 0..leaves as usize {
                        let leaf = four(data, 8 + i * 4);
                        if self.has_map {
                            self.map_entry(leaf, FREE_PAGE, 0)?;
                        }
                        self.is_first_use(leaf);
                    }
                    missing = missing.wrapping_sub(leaves);
                }
            } else if self.has_map && missing > 0 {
                self.map_entry(four(data, 0), OVERFLOW_2, page)?;
            }
            page = four(data, 0);
        }
        if missing != 0 && found == self.found {
            let what = if is_free {
                "size"
            } else {
                "overflow list length"
            };
            let length = expected.wrapping_sub(missing);
            self.tell(&format!("{what} is {length} but should be {expected}"));
        }
        Ok(())
    }

    /// The largest root page, which the header has if there are pointer maps.
    fn highest_root(&mut self, roots: &[u32], header: &[u8]) {
        if self.has_map {
            let (highest, of_header) = (roots.iter().max().copied().unwrap_or(0), four(header, 52));
            if highest != of_header {
                self.tell(&format!(
                    "max rootpage ({highest}) disagrees with header ({of_header})"
                ));
            }
        } else if four(header, 64) != 0 {
            self.tell("incremental_vacuum enabled with a max rootpage of zero");
        }
    }

    fn unused(&mut self) {
        for page in 1..=self.count as u32 {
            if self.left == 0 {
                return;
            }
            let is_map = self.has_map && self.map_of(page) == page;
            match self.is_seen[page as usize] {
                false if !is_map => self.tell(&format!("Page {page}: never used")),
                true if is_map => self.tell(&format!("Page {page}: pointer map referenced")),
                _ => {}
            }
        }
    }

    /// Checks a page of a tree and those below it, whose rowids are at most
    /// `most`. Returns the depth, and the least rowid. (`checkTreePage()`)
    fn tree_page(&mut self, page: u32, most: i64) -> Result<(i32, i64)> {
        if self.left == 0 {
            return Ok((0, most));
        }
        if page == 0 || !self.is_first_use(page) {
            return Ok((0, most));
        }
        let before = (self.place, self.page, self.cell);
        let done = self.seen_tree_page(page, most);
        (self.place, self.page, self.cell) = before;
        done
    }

    fn seen_tree_page(&mut self, page: u32, mut most: i64) -> Result<(i32, i64)> {
        (self.place, self.page) = (Place::Page, page);
        let Ok(content) = read_page(self.pager, page) else {
            self.tell(&format!("unable to get the page. error code={CORRUPT}"));
            return Ok((0, most));
        };
        let data = bytes(&content);
        let header = if page == 1 { 100 } else { 0 };
        let Some(layout) = Layout::read(data, header, self.usable) else {
            self.tell(&format!("btreeInitPage() returns error code {CORRUPT}"));
            return Ok((0, most));
        };
        if !layout.has_sound_space(data, self.usable) {
            self.tell("free space corruption");
            return Ok((0, most));
        }
        self.place = Place::Cell;
        let usable = self.usable;
        let content_start = layout.content_start(data);
        let mut depth = -1;
        let mut can_be_equal = true;
        let mut covers = true;
        let mut spans = Vec::with_capacity(layout.cells + 8);
        if !layout.is_leaf {
            let child = four(data, header + 8);
            if self.has_map {
                self.place = Place::RightChild;
                self.map_entry(child, TREE_PAGE, page)?;
            }
            (depth, most) = self.tree_page(child, most)?;
            can_be_equal = false;
        }
        for i in (0..layout.cells).rev() {
            if self.left == 0 {
                break;
            }
            self.cell = i;
            let at = layout.cell(data, i);
            if at < content_start || at > usable - 4 {
                let last = usable - 4;
                self.tell(&format!("Offset {at} out of range {content_start}..{last}"));
                covers = false;
                continue;
            }
            let cell = layout.parse(data, at, usable);
            if at + cell.size > usable {
                self.tell("Extends off end of page");
                covers = false;
                continue;
            }
            if layout.has_rowids {
                if cell.key > most || (cell.key == most && !can_be_equal) {
                    self.tell(&format!("Rowid {} out of order", cell.key));
                }
                (most, can_be_equal) = (cell.key, false);
            }
            if cell.payload > cell.local {
                let pages = (cell.payload - cell.local + usable - 5) / (usable - 4);
                let first = four(data, at + cell.size - 4);
                if self.has_map {
                    self.map_entry(first, OVERFLOW_1, page)?;
                }
                self.list(false, first, pages as u32)?;
            }
            if layout.is_leaf {
                spans.push((at, at + cell.size - 1));
            } else {
                let child = four(data, at);
                if self.has_map {
                    self.map_entry(child, TREE_PAGE, page)?;
                }
                let of_child;
                (of_child, most) = self.tree_page(child, most)?;
                can_be_equal = false;
                if of_child != depth {
                    self.tell("Child page depth differs");
                    depth = of_child;
                }
            }
        }
        self.place = Place::Nowhere;
        if covers && self.left > 0 {
            if !layout.is_leaf {
                for i in (0..layout.cells).rev() {
                    let at = layout.cell(data, i);
                    let size = layout.parse(data, at, usable).size;
                    spans.push((at, at + size - 1));
                }
            }
            self.coverage(page, data, &layout, spans);
        }
        Ok((depth + 1, most))
    }

    /// Checks that each byte of a page belongs to one thing.
    fn coverage(
        &mut self,
        page: u32,
        data: &[u8],
        layout: &Layout,
        mut spans: Vec<(usize, usize)>,
    ) {
        let mut free = two(data, layout.header + 1);
        while free > 0 {
            spans.push((free, free + two(data, free + 2) - 1));
            free = two(data, free);
        }
        spans.sort_unstable();
        let mut last = layout.content_start(data) - 1;
        let mut lost = 0;
        for (number, (start, end)) in spans.iter().enumerate() {
            if last >= *start {
                self.tell(&format!("Multiple uses for byte {start} of page {page}"));
                if number + 1 < spans.len() {
                    return;
                }
                break;
            }
            lost += start - last - 1;
            last = *end;
        }
        lost += self.usable - (last & 0xffff) - 1;
        let told = usize::from(data[layout.header + 7]);
        if lost != told {
            self.tell(&format!(
                "Fragmentation of {lost} bytes reported as {told} on page {page}"
            ));
        }
    }
}

/// What the header of a page of a tree says.
struct Layout {
    header: usize,
    is_leaf: bool,
    has_rowids: bool,
    cells: usize,
}

impl Layout {
    /// `btreeInitPage()`
    fn read(data: &[u8], header: usize, usable: usize) -> Option<Self> {
        let (is_leaf, has_rowids) = match data[header] {
            2 => (false, false),
            5 => (false, true),
            10 => (true, false),
            13 => (true, true),
            _ => return None,
        };
        let cells = two(data, header + 3);
        // (`MX_CELL`)
        let most = (data.len().max(usable) - 8) / 6;
        (cells <= most).then_some(Self {
            header,
            is_leaf,
            has_rowids,
            cells,
        })
    }

    fn cells_start(&self) -> usize {
        self.header + if self.is_leaf { 8 } else { 12 }
    }

    fn cell(&self, data: &[u8], number: usize) -> usize {
        two(data, self.cells_start() + 2 * number)
    }

    fn content_start(&self, data: &[u8]) -> usize {
        match two(data, self.header + 5) {
            0 => 0x10000,
            start => start,
        }
    }

    /// `btreeComputeFreeSpace()`
    fn has_sound_space(&self, data: &[u8], usable: usize) -> bool {
        let top = self.content_start(data);
        let mut free = usize::from(data[self.header + 7]) + top;
        let mut at = two(data, self.header + 1);
        if at > 0 {
            if at < top {
                return false;
            }
            loop {
                if at > usable - 4 {
                    return false;
                }
                let (next, size) = (two(data, at), two(data, at + 2));
                free += size;
                if next > at + size + 3 {
                    at = next;
                } else if next > 0 || at + size > usable {
                    return false;
                } else {
                    break;
                }
            }
        }
        (self.cells_start() + 2 * self.cells..=usable).contains(&free)
    }

    /// The cell at `at`. (`xParseCell()`)
    fn parse(&self, data: &[u8], at: usize, usable: usize) -> Cell {
        if self.has_rowids && !self.is_leaf {
            let (key, end) = varint(data, at + 4);
            return Cell {
                key: key as i64,
                payload: 0,
                local: 0,
                size: end - at,
            };
        }
        let (payload, mut start) = varint(data, at + if self.is_leaf { 0 } else { 4 });
        let payload = payload as u32 as usize;
        let mut key = payload as i64;
        let least = (usable - 12) * 32 / 255 - 23;
        let mut most = (usable - 12) * 64 / 255 - 23;
        if self.has_rowids {
            let (rowid, end) = varint(data, start);
            (key, start, most) = (rowid as i64, end, usable - 35);
        }
        let header = start - at;
        if payload <= most {
            return Cell {
                key,
                payload,
                local: payload,
                size: (header + payload).max(4),
            };
        }
        let surplus = least + (payload - least) % (usable - 4);
        let local = if surplus <= most { surplus } else { least };
        Cell {
            key,
            payload,
            local,
            size: header + local + 4,
        }
    }
}
