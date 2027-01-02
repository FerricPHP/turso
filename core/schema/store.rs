//! The schema that was read last, for the next open of a database that has the
//! same one. A process that opens a database for each request it answers reads
//! the same rows of `sqlite_schema` each time. With a [`SchemaStore`] they are
//! compared with those the schema in the store was made from, and parsed only
//! when they differ.

use super::Schema;
use crate::storage::btree::{BTreeCursor, CursorTrait};
use crate::storage::pager::Pager;
use crate::sync::{Arc, Mutex};
use crate::types::{IOResult, IOResultOr};
use crate::{return_if_io, turso_assert};

/// Where [`crate::Database::open`] finds the schema of an earlier open and leaves
/// the one it has read ([`crate::OpenOptions::schema_store`]). It has the last one
/// only.
#[derive(Default)]
pub struct SchemaStore(Mutex<Option<KnownSchema>>);

#[derive(Clone)]
pub(crate) struct KnownSchema {
    pub schema: Arc<Schema>,
    rows: Arc<[u8]>,
}

impl SchemaStore {
    /// The schema in the store. A connection has it if its own is the same
    /// object: one that changes its schema changes a copy.
    pub fn schema(&self) -> Option<Arc<Schema>> {
        self.0.lock().as_ref().map(|known| known.schema.clone())
    }

    /// The schema in the store, if it is of the version `cookie`.
    pub(crate) fn known(&self, cookie: u32) -> Option<KnownSchema> {
        let known = self.0.lock().clone();
        known.filter(|known| known.schema.schema_version == cookie)
    }

    /// Takes in the schema that was made of `rows`, for the one that is there.
    pub(crate) fn put(&self, schema: Arc<Schema>, rows: SchemaRowsRead) {
        let known = rows.0.map(|rows| KnownSchema {
            schema,
            rows: rows.into(),
        });
        // What was there is freed after the lock.
        drop(std::mem::replace(&mut *self.0.lock(), known));
    }
}

/// The records of the rows that a schema is read from, each after its length.
/// None when the schema is made of more than them, or they are too long.
pub(crate) struct SchemaRowsRead(Option<Vec<u8>>);

impl SchemaRowsRead {
    /// The most that is kept, which is about 60 tables with their indexes.
    const LONGEST: usize = 32 * 1024;

    pub fn new() -> Self {
        Self(Some(Vec::new()))
    }

    /// Notes a row: one of an ordinary table or index. The schema has more than
    /// the rows with a virtual table, statistics or a table of the engine's
    /// own, and views and triggers are resolved by the connection.
    pub fn add(&mut self, ty: &str, name: &str, root_page: i64, record: &[u8]) {
        let Some(rows) = &mut self.0 else { return };
        let begins = |prefix: &str| {
            let start = name.as_bytes().get(..prefix.len());
            start.is_some_and(|start| start.eq_ignore_ascii_case(prefix.as_bytes()))
        };
        let ordinary = matches!(ty, "table" | "index")
            && root_page > 0
            && !begins("sqlite_stat")
            && !begins("__turso_internal_");
        if ordinary && rows.len() + record.len() < Self::LONGEST {
            rows.extend(record.len().to_le_bytes());
            rows.extend(record);
        } else {
            self.0 = None;
        }
    }
}

/// Reads the rows of `sqlite_schema` and compares them with those of a known
/// schema.
pub(crate) struct Comparison {
    pub known: KnownSchema,
    cursor: Option<BTreeCursor>,
    step: Step,
    /// How much of the known rows was found.
    found: usize,
}

#[derive(Clone, Copy)]
enum Step {
    Rewind,
    Compare,
    Advance,
}

impl Comparison {
    pub fn new(known: KnownSchema) -> Self {
        Self {
            known,
            cursor: None,
            step: Step::Rewind,
            found: 0,
        }
    }

    /// Whether the rows are the same, in a read transaction of its own.
    pub fn run(&mut self, pager: &Arc<Pager>) -> IOResultOr<bool> {
        let _encoding = pager.use_text_encoding();
        if self.cursor.is_none() {
            pager.begin_read_tx()?;
            self.cursor = Some(BTreeCursor::new_table(Arc::clone(pager), 1, 10));
        }
        let result = self.compare();
        if !matches!(result, Ok(IOResult::IO(_))) {
            self.cursor = None;
            pager.end_read_tx();
        }
        result
    }

    fn compare(&mut self) -> IOResultOr<bool> {
        let cursor = self.cursor.as_mut().expect("made by run()");
        loop {
            match self.step {
                Step::Rewind => {
                    return_if_io!(cursor.rewind());
                    self.step = Step::Compare;
                }
                Step::Compare => {
                    let rest = &self.known.rows[self.found..];
                    let Some(row) = return_if_io!(cursor.record()) else {
                        return Ok(IOResult::Done(rest.is_empty()));
                    };
                    let row = row.get_payload();
                    let known = rest
                        .split_first_chunk()
                        .and_then(|(len, rest)| rest.get(..usize::from_le_bytes(*len)));
                    if known != Some(row) {
                        return Ok(IOResult::Done(false));
                    }
                    self.found += size_of::<usize>() + row.len();
                    turso_assert!(self.found <= self.known.rows.len(), "a whole row was found");
                    self.step = Step::Advance;
                }
                Step::Advance => {
                    return_if_io!(cursor.next());
                    self.step = Step::Compare;
                }
            }
        }
    }
}
