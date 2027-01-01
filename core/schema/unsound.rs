//! Reads the rows of a `sqlite_schema` that may be damaged, as SQLite does.
//!
//! SQLite opens a file whatever its schema is. The first statement that needs
//! the schema reads it, and fails with the first row that is not sound
//! (`sqlite3InitCallback()`). With `PRAGMA writable_schema` it goes on with the
//! objects of the other rows. So for a dialect that asks for it
//! ([`crate::dialect::SchemaFacts::keeps_unsound_schemas`]) a load does not fail:
//! [`Schema::malformed`] has the message, and the schema has what is sound.

use super::{normalize_ident, Index, Schema, UnbuiltViewsAndIndexes};
use crate::ast::{Cmd, Stmt};
use crate::dialect::{Dialect, StoredSchemaRow};
use crate::namespace::NamespaceId;
use crate::types::ValueRef;
use crate::util::PRIMARY_KEY_AUTOMATIC_INDEX_NAME_PREFIX;
use crate::{CompletionError, LimboError, Result, SymbolTable};
use std::sync::Arc;

/// The root page of a b-tree whose row names none: no file has it.
pub(crate) const NO_PAGE: i64 = u32::MAX as i64 - 1;

/// A row of `sqlite_schema` with the texts that SQLite's callback gets for its
/// values. None is NULL.
pub(crate) struct UnsoundRow {
    kind: Option<String>,
    name: Option<String>,
    table_name: Option<String>,
    root_page: Option<String>,
    sql: Option<String>,
}

impl UnsoundRow {
    /// `value` gives the value of each of the five columns.
    pub(crate) fn read<'a>(value: impl Fn(usize) -> Result<ValueRef<'a>>) -> Result<Self> {
        let text = |column: usize| -> Result<Option<String>> {
            let bytes = match value(column)? {
                ValueRef::Null => return Ok(None),
                ValueRef::Text(text) => text.as_str().as_bytes().to_vec(),
                ValueRef::Blob(bytes) => bytes.to_vec(),
                number @ ValueRef::Numeric(_) => number.to_string().into_bytes(),
            };
            let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
            Ok(Some(String::from_utf8_lossy(&bytes[..end]).into_owned()))
        };
        Ok(Self {
            kind: text(0)?,
            name: text(1)?,
            table_name: text(2)?,
            root_page: text(3)?,
            sql: text(4)?,
        })
    }
}

impl UnsoundRow {
    /// The type, the name and the root page, which is 0 if it is no number.
    pub(super) fn ordinary_parts(&self) -> (&str, &str, i64) {
        let root_page = self.root_page.as_deref().and_then(page_number);
        (
            self.kind.as_deref().unwrap_or_default(),
            self.name.as_deref().unwrap_or_default(),
            root_page.unwrap_or(0),
        )
    }
}

/// `sqlite3GetUInt32()`: a number of digits only, up to 2^32.
fn page_number(text: &str) -> Option<i64> {
    let is_number = !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    let number = text.parse().ok().filter(|_| is_number);
    number.filter(|n| *n <= 1 << 32)
}

/// What is wrong with a row, for the end of SQLite's message. It can be empty.
type Fault = String;

/// The fault of a row that isn't about the object that its text creates.
/// (`sqlite3CheckObjectName()`) It has no words in the message.
const OTHER_OBJECT: &str = "another object";

/// Whether `error` is about a page or a record of the file.
pub(super) fn is_of_damaged_page(error: &LimboError) -> bool {
    matches!(
        error,
        LimboError::Corrupt(_) | LimboError::CompletionError(CompletionError::ShortRead { .. })
    )
}

impl Schema {
    /// SQLite's message on the first row of the stored schema that is not sound.
    pub fn malformed(&self) -> Option<&str> {
        self.malformed.as_deref()
    }

    /// Whether a row is not sound that `PRAGMA writable_schema` doesn't change that of: one whose
    /// text is another object's than the row says is as good as any then.
    pub fn is_damaged(&self) -> bool {
        self.is_damaged
    }

    /// Notes that the row of `name` is not sound, unless one before it was not.
    fn note_malformed(&mut self, name: Option<&str>, fault: &str) {
        if self.malformed.is_some() {
            return;
        }
        let name = name.unwrap_or("?");
        let end = if fault.is_empty() { "" } else { " - " };
        self.malformed = Some(format!("malformed database schema ({name}){end}{fault}").into());
    }

    /// Notes that the rows can't be read to their end, unless one before it was not sound.
    pub(super) fn note_unreadable(&mut self) {
        self.is_damaged = true;
        if self.malformed.is_none() {
            self.malformed = Some("database disk image is malformed".into());
        }
    }

    /// Adds the object of `row`, or notes why it can't be. `last_page` is the
    /// number of pages of the file.
    pub(crate) fn add_unsound_row(
        &mut self,
        row: &UnsoundRow,
        last_page: u32,
        syms: &SymbolTable,
        unbuilt: &mut UnbuiltViewsAndIndexes,
        resolve_attached_db: &dyn Fn(&str) -> Option<usize>,
        dialect: &dyn Dialect,
    ) {
        if let (Some("table" | "view"), Some(name)) = (row.kind.as_deref(), &row.name) {
            let name = normalize_ident(self.ident_rules, name);
            self.namespace_mut(NamespaceId::ROOT).listed.add(&name);
        }
        let added =
            self.try_unsound_row(row, last_page, syms, unbuilt, resolve_attached_db, dialect);
        if let Err(fault) = added {
            self.is_damaged |= fault != OTHER_OBJECT;
            let fault = if fault == OTHER_OBJECT { "" } else { &fault };
            self.note_malformed(row.name.as_deref(), fault);
        }
    }

    fn try_unsound_row(
        &mut self,
        row: &UnsoundRow,
        last_page: u32,
        syms: &SymbolTable,
        unbuilt: &mut UnbuiltViewsAndIndexes,
        resolve_attached_db: &dyn Fn(&str) -> Option<usize>,
        dialect: &dyn Dialect,
    ) -> std::result::Result<(), Fault> {
        let Some(root_text) = &row.root_page else {
            return Err(Fault::new());
        };
        let number = page_number(root_text);
        let in_file = number.filter(|n| *n <= i64::from(last_page) || last_page == 0);
        let invalid = || Fault::from("invalid rootpage");
        let sql = row.sql.as_deref().unwrap_or_default();
        let creates = sql.get(..2).is_some_and(|c| c.eq_ignore_ascii_case("cr"));
        if creates {
            // The object is there, too, when only its page is wrong.
            let page = number
                .filter(|n| *n <= i64::from(u32::MAX))
                .unwrap_or(NO_PAGE);
            let created =
                self.create_unsound(row, sql, page, syms, unbuilt, resolve_attached_db, dialect);
            return match in_file {
                Some(_) => created,
                None => Err(invalid()),
            };
        }
        let Some(name) = row.name.as_deref().filter(|_| sql.is_empty()) else {
            return Err(Fault::new());
        };
        // The index of a PRIMARY KEY or UNIQUE, which its table has made.
        let Some(table) = self.table_of_automatic_index(name, row.table_name.as_deref()) else {
            return Err("orphan index".into());
        };
        let indexes = unbuilt.automatic_indices.entry(table).or_default();
        let is_twice = indexes.iter().any(|(_, page)| Some(*page) == number);
        let sound = in_file.filter(|n| *n >= 2 && !is_twice);
        let page = number.filter(|n| *n >= 2).unwrap_or(NO_PAGE);
        indexes.push((name.to_string(), page));
        sound.map(|_| ()).ok_or_else(invalid)
    }

    /// Creates the object that `sql` of `row` makes.
    #[expect(clippy::too_many_arguments)]
    fn create_unsound(
        &mut self,
        row: &UnsoundRow,
        sql: &str,
        root_page: i64,
        syms: &SymbolTable,
        unbuilt: &mut UnbuiltViewsAndIndexes,
        resolve_attached_db: &dyn Fn(&str) -> Option<usize>,
        dialect: &dyn Dialect,
    ) -> std::result::Result<(), Fault> {
        let root = NamespaceId::ROOT;
        let fault = |error: LimboError| dialect.format_error(error).to_string();
        // Most rows are sound, and the text of one is parsed when its object is
        // made. That it has the name of its row is easily seen.
        if let (Some(kind @ ("table" | "view")), Some(name)) =
            (row.kind.as_deref(), row.name.as_deref())
        {
            let is_plain = row.table_name.as_deref() == Some(name)
                && (root_page != 0) == (kind == "table")
                && creates_name(sql, kind, name)
                && self.is_name_free(name).is_ok();
            if is_plain {
                let of_row = StoredSchemaRow {
                    kind,
                    name,
                    table_name: name,
                    root_page,
                    definition: Some(sql),
                };
                let catalog = dialect.catalog();
                catalog
                    .add_stored_row(self, &of_row, syms, unbuilt, resolve_attached_db, dialect)
                    .map_err(fault)?;
                let is_broken = kind == "view" && self.get_view(root, name).is_none();
                if !is_broken {
                    return Ok(());
                }
            }
        }
        let parsed = match crate::dialect::parse_statement(dialect, sql) {
            Ok(Some(Cmd::Stmt(stmt))) => stmt,
            other => {
                // The name of a table or a view is compared before the rest is read.
                let (kind, name) = started(sql).unwrap_or_default();
                let is_row = |text: &Option<String>, other: &str| {
                    text.as_deref()
                        .is_some_and(|t| t.eq_ignore_ascii_case(other))
                };
                if !kind.is_empty() && !(is_row(&row.kind, &kind) && is_row(&row.name, &name)) {
                    return Err(Fault::new());
                }
                return Err(match other {
                    Err(error) => fault(error),
                    Ok(_) => "incomplete input".into(),
                });
            }
        };
        // `sqlite3CheckObjectName()`
        let is_row = |kind: &str, name: &str, table: &str| {
            let is = |text: &Option<String>, other: &str| {
                text.as_deref()
                    .is_some_and(|t| t.eq_ignore_ascii_case(other))
            };
            is(&row.kind, kind) && is(&row.name, name) && is(&row.table_name, table)
        };
        let no_table = |name: &str| format!("no such table: main.{name}");
        let mut add = |schema: &mut Self, kind: &str, name: &str, table: &str, page: i64| {
            dialect
                .catalog()
                .add_stored_row(
                    schema,
                    &StoredSchemaRow {
                        kind,
                        name,
                        table_name: table,
                        root_page: page,
                        definition: Some(sql),
                    },
                    syms,
                    unbuilt,
                    resolve_attached_db,
                    dialect,
                )
                .map_err(fault)
        };
        match &parsed {
            Stmt::CreateTable { tbl_name, .. }
            | Stmt::CreateView {
                view_name: tbl_name,
                ..
            } => {
                let kind = match &parsed {
                    Stmt::CreateTable { .. } => "table",
                    _ => "view",
                };
                if kind == "view" && root_page != 0 {
                    return Err(Fault::new());
                }
                let name = tbl_name.name.as_str();
                // (With `PRAGMA writable_schema` the object is there.)
                let is_sound = is_row(kind, name, name);
                if self.is_name_free(name).is_err() && !is_sound {
                    return Err(Fault::new());
                }
                self.is_name_free(name)?;
                // (A table with the page 0 would be a virtual one.)
                let page = match (kind, root_page) {
                    ("table", 0) => NO_PAGE,
                    _ => root_page,
                };
                let added = add(self, kind, name, name, page);
                added.and(is_sound.then_some(()).ok_or_else(|| OTHER_OBJECT.into()))
            }
            Stmt::CreateVirtualTable(table) => {
                if root_page != 0 {
                    return Err(Fault::new());
                }
                let name = table.tbl_name.name.as_str();
                let is_sound = is_row("table", name, name);
                if self.is_name_free(name).is_err() && !is_sound {
                    return Err(Fault::new());
                }
                self.is_name_free(name)?;
                let added = add(self, "table", name, name, 0);
                added.and(is_sound.then_some(()).ok_or_else(|| OTHER_OBJECT.into()))
            }
            Stmt::CreateIndex {
                idx_name, tbl_name, ..
            } => {
                let (name, table_name) = (idx_name.name.as_str(), tbl_name.as_str());
                let table = self.get_table(root, table_name);
                let Some(btree) = table.as_ref().and_then(|table| table.btree()) else {
                    let is_view = self.get_view(root, table_name).is_some();
                    return Err(match table {
                        Some(_) => "virtual tables may not be indexed".into(),
                        None if is_view => "views may not be indexed".into(),
                        None => no_table(table_name),
                    });
                };
                let is_sound = is_row("index", name, btree.name.as_str());
                let is_this = |index: &super::UnparsedFromSqlIndex| {
                    let built = index.built.as_ref();
                    built.is_some_and(|built| built.name.as_str().eq_ignore_ascii_case(name))
                };
                let exists = unbuilt.from_sql_indexes.iter().any(is_this);
                if exists && !is_sound {
                    return Err(Fault::new());
                }
                if unbuilt.from_sql_indexes.iter().any(is_this) {
                    return Err(format!("index {name} already exists"));
                }
                let root_page = if root_page == 0 { NO_PAGE } else { root_page };
                let index = Index::from_sql(dialect, syms, sql, root_page, &btree, self);
                unbuilt.from_sql_indexes.push(super::UnparsedFromSqlIndex {
                    table_name: btree.name.as_str().to_string(),
                    root_page,
                    sql: sql.to_string(),
                    built: Some(Box::new(index.map_err(fault)?)),
                });
                is_sound.then_some(()).ok_or_else(|| OTHER_OBJECT.into())
            }
            Stmt::CreateTrigger {
                trigger_name,
                tbl_name,
                ..
            } => {
                let (name, table) = (trigger_name.name.as_str(), tbl_name.name.as_str());
                let of_table = self.get_table(root, table);
                let of_view = || self.get_view(root, table).map(|_| table.to_string());
                let stored = of_table.map(|t| t.legacy_name()).or_else(of_view);
                let Some(stored) = stored else {
                    return Err(no_table(table));
                };
                let is_sound = is_row("trigger", name, &stored);
                if self.get_trigger(root, name).is_some() {
                    return Err(if is_sound {
                        format!("trigger {name} already exists")
                    } else {
                        Fault::new()
                    });
                }
                let added = add(self, "trigger", name, &stored, 0);
                added.and(is_sound.then_some(()).ok_or_else(|| OTHER_OBJECT.into()))
            }
            _ => Err(Fault::new()),
        }
    }

    /// The error of `sqlite3StartTable()` for a name that is taken.
    fn is_name_free(&self, name: &str) -> std::result::Result<(), Fault> {
        if self.get_table(NamespaceId::ROOT, name).is_some() {
            return Err(format!("table {name} already exists"));
        }
        if self.get_view(NamespaceId::ROOT, name).is_some() {
            return Err(format!("view {name} already exists"));
        }
        Ok(())
    }

    /// The names of the automatic indexes of `table`, for which
    /// `sqlite_schema` has a row, in the order of their constraints.
    fn automatic_index_names(table: &super::BTreeTable) -> Vec<String> {
        let mut names = Vec::new();
        let mut number = 0;
        for set in &table.unique_sets {
            let is_rowid = set.is_primary_key
                && set.columns.len() == 1
                && table
                    .get_column(&set.columns[0].name)
                    .is_some_and(|(_, column)| column.is_rowid_alias());
            if is_rowid {
                continue;
            }
            number += 1;
            if !set.is_primary_key || table.has_rowid {
                let prefix = PRIMARY_KEY_AUTOMATIC_INDEX_NAME_PREFIX;
                names.push(format!("{prefix}{}_{number}", table.name.as_str()));
            }
        }
        names
    }

    /// The table that has the automatic index `name`, which the row puts at
    /// `table`.
    fn table_of_automatic_index(&self, name: &str, table: Option<&str>) -> Option<String> {
        let root = NamespaceId::ROOT;
        let has_it = |table: &super::BTreeTable| {
            let names = Self::automatic_index_names(table);
            names.iter().any(|n| n.eq_ignore_ascii_case(name))
        };
        let of_row = table.and_then(|table| self.get_btree_table(root, table));
        if let Some(table) = of_row.filter(|table| has_it(table)) {
            return Some(table.name.as_str().to_string());
        }
        let mut tables = self.namespace(root).tables.values();
        let found = tables.find_map(|table| table.btree().filter(|btree| has_it(btree)));
        found.map(|table| table.name.as_str().to_string())
    }

    /// Builds the views and the indexes, without those that can't be.
    pub(crate) fn build_unsound(
        &mut self,
        dialect: &Arc<dyn Dialect>,
        syms: &SymbolTable,
        mut unbuilt: UnbuiltViewsAndIndexes,
        mvcc_enabled: bool,
        bind: Option<super::StoredBindFailure>,
    ) -> Result<()> {
        // Each table has all of its indexes, in their order, whatever rows
        // there are.
        let mut of_rows = std::mem::take(&mut unbuilt.automatic_indices);
        let tables = self.namespace(NamespaceId::ROOT).tables.values();
        for table in tables.filter_map(|table| table.btree()) {
            let names = Self::automatic_index_names(&table);
            if names.is_empty() {
                continue;
            }
            let name = table.name.as_str().to_string();
            let rows = of_rows.remove(&name).unwrap_or_default();
            let mut indexes = crate::alloc::vec![];
            for index in names {
                let row = rows.iter().find(|(of, _)| of.eq_ignore_ascii_case(&index));
                indexes.push(row.cloned().unwrap_or((index, NO_PAGE)));
            }
            unbuilt.automatic_indices.insert(name, indexes);
        }
        let catalog = dialect.catalog();
        let mut built =
            catalog.build_views_and_indexes(self, dialect, syms, unbuilt, mvcc_enabled, bind);
        // An expression that can't be bound: its table or its index goes, and
        // the others are bound.
        while let Err(LimboError::Corrupt(message)) = &built {
            let of_schema = message.strip_prefix("malformed database schema (");
            let Some((name, fault)) = of_schema.and_then(|m| m.split_once(") - ")) else {
                break;
            };
            self.note_malformed(Some(name), fault);
            if !self.remove_unsound(&normalize_ident(self.ident_rules, name)) {
                break;
            }
            built =
                self.bind_schema_expressions(dialect, syms, None, super::StoredBindFailure::OfLoad);
        }
        if let Err(error) = built {
            let message = dialect.format_error(error).to_string();
            self.note_malformed(None, &message);
        }
        Ok(())
    }

    /// Takes the table or the index `name` away. Returns whether there was one.
    fn remove_unsound(&mut self, name: &str) -> bool {
        let root = NamespaceId::ROOT;
        if self.get_table(root, name).is_some() {
            self.remove_table(root, name);
            self.remove_indices_for_table(root, name);
            return true;
        }
        let indexes = self.namespace(root).indexes.by_table();
        let found = indexes
            .into_iter()
            .flat_map(|(_, indexes)| indexes.iter())
            .find(|index| index.name.as_str().eq_ignore_ascii_case(name))
            .cloned();
        found
            .inspect(|index| self.remove_index(root, index))
            .is_some()
    }
}

/// The kind and the name of the table or view that `sql` begins to create.
fn started(sql: &str) -> Option<(String, String)> {
    let mut words = sql.split_ascii_whitespace().skip(1).peekable();
    words.next_if(|w| w.eq_ignore_ascii_case("temp") || w.eq_ignore_ascii_case("temporary"));
    let kind = words.next()?.to_ascii_lowercase();
    if kind != "table" && kind != "view" {
        return None;
    }
    let name = words.next()?;
    let name = match name.strip_prefix('"') {
        Some(quoted) => quoted.split('"').next(),
        None => name.split('(').next(),
    };
    name.map(|name| (kind, name.to_string()))
}

/// Whether `sql` is written as `CREATE kind name`, as most texts are.
fn creates_name(sql: &str, kind: &str, name: &str) -> bool {
    let word = |sql: &str, word: &str| -> Option<usize> {
        let is = sql.get(..word.len())?.eq_ignore_ascii_case(word);
        (is && sql.as_bytes().get(word.len()) == Some(&b' ')).then_some(word.len() + 1)
    };
    let Some(at) = word(sql, "create") else {
        return false;
    };
    let Some(end) = word(&sql[at..], kind) else {
        return false;
    };
    let named = &sql[at + end..];
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80;
    let ends = |b: Option<&u8>| matches!(b, Some(b) if !is_word(*b) && *b != b'.' && *b != b'"');
    match named.strip_prefix('"') {
        Some(quoted) => {
            let after = quoted.strip_prefix(name).and_then(|a| a.strip_prefix('"'));
            after.is_some_and(|a| ends(a.as_bytes().first()))
        }
        None => {
            let after = named.strip_prefix(name);
            name.bytes().all(is_word) && after.is_some_and(|a| ends(a.as_bytes().first()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{creates_name, page_number};

    #[test]
    fn page_numbers_have_digits_only() {
        assert_eq!(page_number("17"), Some(17));
        for text in ["", "-1", "2.5", "x", " 3", "4294967297"] {
            assert_eq!(page_number(text), None, "{text}");
        }
    }

    #[test]
    fn a_text_that_creates_a_name() {
        assert!(creates_name("CREATE TABLE t(a)", "table", "t"));
        assert!(creates_name("CREATE TABLE \"a b\" (a)", "table", "a b"));
        assert!(creates_name("create view v AS SELECT 1", "view", "v"));
        for sql in [
            "CREATE TABLE tt(a)",
            "CREATE TABLE t.x(a)",
            "CREATE VIEW t AS SELECT 1",
            "cr",
        ] {
            assert!(!creates_name(sql, "table", "t"), "{sql}");
        }
    }
}
