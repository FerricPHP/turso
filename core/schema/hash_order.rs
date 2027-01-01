//! The order of the names in SQLite's hash tables.
//!
//! SQLite keeps the tables of a database in a hash table (hash.c), and what goes through all of
//! them, such as PRAGMA table_list, goes through it. The order depends on what was added and
//! removed before. So this has the keys of such a table, and does what SQLite does to it.

use std::sync::Arc;

/// SQLite wants no larger allocation for the buckets: `SQLITE_MALLOC_SOFT_LIMIT`, of 16 bytes each.
const MOST_BUCKETS: u32 = 64;

/// `Hash`
#[derive(Debug, Clone, Default)]
pub(super) struct HashOrder {
    /// The names with their hashes.
    names: Vec<(u32, Arc<str>)>,
    buckets: u32,
}

/// `strHash()`
fn hash(name: &str) -> u32 {
    name.bytes().fold(0u32, |hash, byte| {
        let sum = hash.wrapping_add(u32::from(byte.to_ascii_lowercase()));
        sum.wrapping_mul(0x9e37_79b1)
    })
}

impl HashOrder {
    fn place_of(&self, name: &str) -> Option<usize> {
        let hash = hash(name);
        self.names
            .iter()
            .position(|(other, of)| *other == hash && of.eq_ignore_ascii_case(name))
    }

    /// Adds `name`, if it isn't there. (`sqlite3HashInsert()`)
    pub(super) fn add(&mut self, name: &str) {
        if self.place_of(name).is_some() {
            return;
        }
        let count = u32::try_from(self.names.len()).map_or(u32::MAX, |n| n + 1);
        if count >= 10 && count > self.buckets.saturating_mul(2) {
            self.rehash(count.saturating_mul(2).min(MOST_BUCKETS));
        }
        self.insert((hash(name), name.into()));
    }

    /// `rehash()`
    fn rehash(&mut self, buckets: u32) {
        if buckets == self.buckets {
            return;
        }
        self.buckets = buckets;
        for name in std::mem::take(&mut self.names) {
            self.insert(name);
        }
    }

    /// Puts a name before those of its bucket, or else before all. (`insertElement()`)
    fn insert(&mut self, name: (u32, Arc<str>)) {
        let bucket = |hash: u32| hash.checked_rem(self.buckets);
        let own = bucket(name.0);
        let first = self
            .names
            .iter()
            .position(|(hash, _)| own.is_some() && bucket(*hash) == own);
        self.names.insert(first.unwrap_or(0), name);
    }

    pub(super) fn remove(&mut self, name: &str) {
        if let Some(place) = self.place_of(name) {
            self.names.remove(place);
        }
        if self.names.is_empty() {
            self.buckets = 0;
        }
    }

    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.names.iter().map(|(_, name)| &**name)
    }
}

#[cfg(test)]
mod tests {
    use super::HashOrder;

    /// The order is that of PRAGMA table_list in SQLite 3.45.
    #[test]
    fn names_have_sqlites_order() {
        let mut order = HashOrder::default();
        order.add("sqlite_master");
        for i in 0..14 {
            order.add(&format!("tab{i}"));
        }
        order.remove("tab1");
        order.add("zz");
        let names: Vec<&str> = order.names().collect();
        assert_eq!(
            names,
            [
                "zz",
                "tab13",
                "tab12",
                "tab10",
                "tab9",
                "tab8",
                "tab11",
                "sqlite_master",
                "tab0",
                "tab2",
                "tab3",
                "tab4",
                "tab5",
                "tab6",
                "tab7"
            ]
        );
    }
}
