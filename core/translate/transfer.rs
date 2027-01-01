//! `INSERT INTO a SELECT * FROM b` between two tables that are alike: the b-trees of `b` are copied
//! as they are, without decoding a record (insert.c, xferOptimization()).
//!
//! It isn't only faster. The rows of a table without a rowid alias, but with an index, keep their
//! rowids. Generated columns may be there, whose values the statement would otherwise have to
//! leave out.

use crate::ast::{self, OneSelect, ResolveType, ResultColumn, SelectTable};
use crate::error::SQLITE_CONSTRAINT_PRIMARYKEY;
use crate::namespace::NamespaceRef;
use crate::schema::{BTreeTable, Column, GeneratedType, Index};
use crate::sync::Arc;
use crate::translate::collate::CollationSeq;
use crate::translate::emitter::Resolver;
use crate::translate::expr::{walk_expr, WalkControl};
use crate::translate::trigger_exec::has_triggers_including_temp;
use crate::util::PRIMARY_KEY_AUTOMATIC_INDEX_NAME_PREFIX;
use crate::vdbe::builder::{CursorType, ProgramBuilder};
use crate::vdbe::insn::{
    ConstraintInfo, CopiedTree, HaltAction, IdxInsertFlags, InsertFlags, Insn, RegisterOrLiteral,
};
use crate::vdbe::BranchOffset;
use crate::{Connection, LimboError, Result};

/// A statement that can copy b-trees.
pub(super) struct Transfer {
    to: NamespaceRef,
    to_table: Arc<BTreeTable>,
    from: NamespaceRef,
    from_table: Arc<BTreeTable>,
    /// The indexes of the new table, each with the one that is copied.
    indexes: Vec<(Arc<Index>, Arc<Index>)>,
    on_conflict: ResolveType,
    /// Whether it works only as long as there are no rows yet: an entry of an index would need
    /// another rowid, or the rows could be in conflict with those that are there.
    pub needs_empty_table: bool,
}

/// What is asked of `INSERT OR on_conflict INTO table (columns) body RETURNING returning`.
pub(super) struct Insert<'a> {
    pub with: bool,
    pub on_conflict: Option<ResolveType>,
    pub table: &'a ast::QualifiedName,
    pub columns: &'a [ast::Name],
    pub body: &'a ast::InsertBody,
    pub returning: &'a [ResultColumn],
}

/// The table whose whole rows are the result of `select`, if it is no more than that.
fn whole_table(select: &ast::Select) -> Option<&ast::QualifiedName> {
    let OneSelect::Select {
        distinctness,
        columns,
        from: Some(from),
        where_clause: None,
        group_by: None,
        window_clause,
    } = &select.body.select
    else {
        return None;
    };
    let is_plain = select.with.is_none()
        && select.body.compounds.is_empty()
        && select.order_by.is_empty()
        && select.limit.is_none()
        && *distinctness != Some(ast::SelectDistinctness::Distinct)
        && window_clause.is_empty()
        && from.joins.is_empty()
        && matches!(columns.as_slice(), [ResultColumn::Star]);
    match &*from.select {
        SelectTable::Table(name, ..) if is_plain => Some(name),
        _ => None,
    }
}

impl Transfer {
    /// The transfer that `insert` is, if its tables are alike.
    pub fn plan(
        insert: &Insert<'_>,
        resolver: &Resolver,
        connection: &Arc<Connection>,
    ) -> Result<Option<Self>> {
        let ast::InsertBody::Select(select, None) = insert.body else {
            return Ok(None);
        };
        let Some(source) = whole_table(select) else {
            return Ok(None);
        };
        let may = !insert.with
            && insert.columns.is_empty()
            && insert.returning.is_empty()
            && crate::schema::allow_user_dml(insert.table.name.as_str())
            && !connection.get_count_changes()
            && connection.get_capture_data_changes_info().is_none()
            && !resolver.typing.has_typer();
        if !may {
            return Ok(None);
        }
        // What is wrong with the names, the statement says in the usual way.
        let table_of = |name: &ast::QualifiedName| {
            let place = resolver.resolve_queried_table(name).ok()?;
            if connection.mv_store_for_db(place.database_id).is_some()
                || resolver.table_overlay(place, name.name.as_str()).is_some()
            {
                return None;
            }
            let table = resolver.with_schema(place.database_id, |schema| {
                if schema.is_materialized_view(place.id, name.name.as_str()) {
                    return None;
                }
                schema.get_table(place.id, name.name.as_str())?.btree()
            })?;
            Some((place, table))
        };
        let (Some((to, to_table)), Some((from, from_table))) =
            (table_of(insert.table), table_of(source))
        else {
            return Ok(None);
        };
        let is_same =
            to.database_id == from.database_id && to_table.root_page == from_table.root_page;
        if is_same
            || !are_alike(&to_table, &from_table)
            || (connection.foreign_keys_enabled() && !to_table.foreign_keys.is_empty())
            // The sequence of the table follows its rowids.
            || to_table.has_autoincrement
            || has_triggers_including_temp(
                resolver,
                to,
                ast::TriggerEvent::Insert,
                None,
                &to_table,
                connection,
            )
        {
            return Ok(None);
        }
        let indexes_of = |place: NamespaceRef, table: &BTreeTable| -> Vec<Arc<Index>> {
            resolver.with_schema(place.database_id, |schema| {
                schema
                    .get_indices(place.id, table.name.as_str())
                    .cloned()
                    .collect()
            })
        };
        let sources = indexes_of(from, &from_table);
        let mut indexes = Vec::new();
        for index in indexes_of(to, &to_table) {
            if index.index_method.is_some() {
                return Ok(None);
            }
            let Some(source) = sources.iter().find(|source| is_same_index(&index, source)) else {
                return Ok(None);
            };
            indexes.push((index, Arc::clone(source)));
        }
        let has_rowid_alias = to_table.columns().iter().any(Column::is_rowid_alias);
        let of_table = to_table
            .rowid_alias_conflict_clause
            .filter(|_| has_rowid_alias);
        let on_conflict = insert
            .on_conflict
            .or(of_table)
            .unwrap_or(ResolveType::Abort);
        let needs_empty_table = !to_table.has_rowid
            || (!has_rowid_alias && !indexes.is_empty())
            || indexes.iter().any(|(index, _)| index.unique)
            || !matches!(on_conflict, ResolveType::Abort | ResolveType::Rollback);
        Ok(Some(Self {
            to,
            to_table,
            from,
            from_table,
            indexes,
            on_conflict,
            needs_empty_table,
        }))
    }

    /// Emits the copy. If it [needs an empty table](Self::needs_empty_table) and there is none, the
    /// program goes on after it, and else at the label that is returned.
    pub fn emit(&self, program: &mut ProgramBuilder, resolver: &Resolver) -> Result<BranchOffset> {
        program.begin_write_on_database(self.to.database_id, resolver)?;
        program.begin_read_on_database(self.from.database_id, resolver)?;
        let end = program.allocate_label();
        let to = program.alloc_cursor_id(CursorType::BTreeTable(self.to_table.clone()));
        program.emit_insn(Insn::OpenWrite {
            cursor_id: to,
            root_page: self.to_table.root_page.into(),
            db: self.to.database_id,
        });
        let is_empty = program.allocate_label();
        program.emit_insn(Insn::Rewind {
            cursor_id: to,
            pc_if_empty: is_empty,
        });
        let after = program.allocate_label();
        if self.needs_empty_table {
            program.emit_insn(Insn::Goto { target_pc: after });
        } else {
            program.set_may_abort(true);
            self.emit_rows(program, to, end)?;
        }
        program.preassign_label_to_next_insn(is_empty);
        let has_rowid_alias = self.to_table.columns().iter().any(Column::is_rowid_alias);
        let tree = |db: NamespaceRef, root| CopiedTree {
            db: db.database_id,
            root,
        };
        program.emit_insn(Insn::CopyTree {
            from: tree(self.from, self.from_table.root_page),
            to: tree(self.to, self.to_table.root_page),
            new_rowids: self.to_table.has_rowid && !has_rowid_alias && self.indexes.is_empty(),
            counts_rows: true,
        });
        for (index, source) in &self.indexes {
            if has_collation_of_application(index) {
                // The function can order the entries in another way today.
                self.emit_entries(program, index, source)?;
                continue;
            }
            program.emit_insn(Insn::CopyTree {
                from: tree(self.from, source.root_page),
                to: tree(self.to, index.root_page),
                new_rowids: false,
                counts_rows: false,
            });
        }
        program.emit_insn(Insn::Goto { target_pc: end });
        program.preassign_label_to_next_insn(after);
        Ok(end)
    }

    /// Emits the code that adds the rows to those that are in the table.
    fn emit_rows(&self, program: &mut ProgramBuilder, to: usize, end: BranchOffset) -> Result<()> {
        let from = program.alloc_cursor_id(CursorType::BTreeTable(self.from_table.clone()));
        program.emit_insn(Insn::OpenRead {
            cursor_id: from,
            root_page: self.from_table.root_page,
            db: self.from.database_id,
        });
        program.emit_insn(Insn::Rewind {
            cursor_id: from,
            pc_if_empty: end,
        });
        let row = program.allocate_label();
        program.preassign_label_to_next_insn(row);
        let (rowid, record) = (program.alloc_register(), program.alloc_register());
        if let Some(column) = self.to_table.columns().iter().find(|c| c.is_rowid_alias()) {
            program.emit_insn(Insn::RowId {
                cursor_id: from,
                dest: rowid,
            });
            let is_new = program.allocate_label();
            program.emit_insn(Insn::NotExists {
                cursor: to,
                rowid_reg: rowid,
                target_pc: is_new,
            });
            let table = self.to_table.name.as_str();
            program.emit_insn(Insn::Halt {
                constraint_info: Some(Box::new(ConstraintInfo::primary_key(
                    self.to.id,
                    table,
                    self.to_table.primary_key_constraint_name.clone(),
                    [column.name.as_str()],
                    [rowid],
                ))),
                err_code: SQLITE_CONSTRAINT_PRIMARYKEY,
                description: compact_str::format_compact!("{table}.{}", column.name),
                on_error: HaltAction::Error(crate::error::ErrorAction::from_resolve_type(
                    self.on_conflict,
                )),
                description_reg: None,
            });
            program.preassign_label_to_next_insn(is_new);
        } else {
            program.emit_insn(Insn::NewRowid {
                cursor: to,
                rowid_reg: rowid,
                prev_largest_reg: 0,
            });
        }
        program.emit_insn(Insn::RowData {
            cursor_id: from,
            dest: record,
        });
        program.emit_insn(Insn::Insert {
            cursor: to,
            key_reg: rowid,
            record_reg: record,
            flag: InsertFlags::new().set_last_rowid(),
            table_name: self.to_table.name.as_str().into(),
        });
        program.emit_insn(Insn::Next {
            cursor_id: from,
            pc_if_next: row,
            fullscan: false,
            is_index: false,
        });
        for (index, source) in &self.indexes {
            self.emit_entries(program, index, source)?;
        }
        program.emit_insn(Insn::Goto { target_pc: end });
        Ok(())
    }

    /// Emits the code that adds the entries of `source` to those of `index`.
    fn emit_entries(
        &self,
        program: &mut ProgramBuilder,
        index: &Arc<Index>,
        source: &Arc<Index>,
    ) -> Result<()> {
        let from = program.alloc_cursor_index(None, source)?;
        let to = program.alloc_cursor_index(None, index)?;
        program.emit_insn(Insn::OpenRead {
            cursor_id: from,
            root_page: source.root_page,
            db: self.from.database_id,
        });
        program.emit_insn(Insn::OpenWrite {
            cursor_id: to,
            root_page: RegisterOrLiteral::Literal(index.root_page),
            db: self.to.database_id,
        });
        let end = program.allocate_label();
        program.emit_insn(Insn::Rewind {
            cursor_id: from,
            pc_if_empty: end,
        });
        let entry = program.allocate_label();
        program.preassign_label_to_next_insn(entry);
        let record = program.alloc_register();
        program.emit_insn(Insn::RowData {
            cursor_id: from,
            dest: record,
        });
        program.emit_insn(Insn::IdxInsert {
            cursor_id: to,
            record_reg: record,
            unpacked_start: None,
            unpacked_count: None,
            flags: IdxInsertFlags::new(),
        });
        program.emit_insn(Insn::Next {
            cursor_id: from,
            pc_if_next: entry,
            fullscan: false,
            is_index: true,
        });
        program.preassign_label_to_next_insn(end);
        Ok(())
    }
}

/// Whether an application orders the keys of `index`, at least those of one column.
pub(crate) fn has_collation_of_application(index: &Index) -> bool {
    index
        .entry_columns()
        .any(|column| column.collation.is_custom())
}

/// Whether the rows of `from` are rows of `to` as they are.
fn are_alike(to: &BTreeTable, from: &BTreeTable) -> bool {
    let alias = |table: &BTreeTable| table.columns().iter().position(Column::is_rowid_alias);
    if to.has_rowid != from.has_rowid
        || to.columns().len() != from.columns().len()
        || alias(to) != alias(from)
        || (to.is_strict && !from.is_strict)
    {
        return false;
    }
    let is_any = |column: &Column| column.ty_str.eq_ignore_ascii_case("ANY");
    let columns = to.columns().iter().zip(from.columns()).enumerate();
    for (i, (a, b)) in columns {
        let of_one_kind = match (a.generated_type(), b.generated_type()) {
            (GeneratedType::NotGenerated, GeneratedType::NotGenerated) => {
                // The records of the first column always have a value.
                i == 0 || a.default.as_deref() == b.default.as_deref()
            }
            (GeneratedType::Virtual { .. }, GeneratedType::Virtual { .. })
            | (GeneratedType::Stored { .. }, GeneratedType::Stored { .. }) => {
                a.bound_generated_expr() == b.bound_generated_expr()
            }
            _ => false,
        };
        if !of_one_kind
            || a.affinity() != b.affinity()
            || a.collation() != b.collation()
            || (a.notnull() && !b.notnull())
            // (ANY has the affinity of BLOB, and values of all types.)
            || (to.is_strict && is_any(b) && !is_any(a))
        {
            return false;
        }
    }
    if !to.has_rowid {
        // The table is the index of its PRIMARY KEY.
        let keys = |table: &BTreeTable| {
            let keys = table.stored_key_columns();
            keys.map(|key| (key.position, key.order, key.collation.clone()))
                .collect::<Vec<_>>()
        };
        if keys(to) != keys(from)
            || to.rowid_alias_conflict_clause != from.rowid_alias_conflict_clause
        {
            return false;
        }
    }
    // As they come in the statement: those of the columns are before those of the table.
    let checks = |table: &BTreeTable| {
        let mut checks: Vec<_> = table.check_constraints.iter().collect();
        checks.sort_by_key(|check| check.column.is_none());
        checks
            .into_iter()
            .map(|check| check.bound_expr().clone())
            .collect::<Vec<_>>()
    };
    // The rows can get other rowids, and a CHECK can name those.
    let names_rowid = |check: &crate::ast::Expr| {
        let mut names = false;
        let _ = walk_expr(check, &mut |expr| {
            names |= matches!(expr, crate::ast::Expr::RowId { .. });
            Ok(WalkControl::Continue)
        });
        names
    };
    let of_target = checks(to);
    of_target.is_empty() || (of_target == checks(from) && !of_target.iter().any(names_rowid))
}

/// Whether the entries of `from` are entries of `to` as they are (xferCompatibleIndex()).
fn is_same_index(to: &Index, from: &Index) -> bool {
    // A constraint without ON CONFLICT isn't the same as CREATE UNIQUE INDEX, which aborts.
    let conflict = |index: &Index| {
        let is_constraint = index
            .name
            .as_str()
            .starts_with(PRIMARY_KEY_AUTOMATIC_INDEX_NAME_PREFIX);
        let default = (!is_constraint).then_some(ResolveType::Abort);
        index.unique.then(|| index.on_conflict.or(default))
    };
    let column = |index: &Index, i: usize| -> (usize, ast::SortOrder, CollationSeq) {
        let column = &index.columns[i];
        (column.pos_in_table, column.order, column.collation.clone())
    };
    to.columns.len() == from.columns.len()
        && to.entry_len() == from.entry_len()
        && conflict(to) == conflict(from)
        && (0..to.columns.len()).all(|i| {
            column(to, i) == column(from, i) && to.bound_key_expr(i) == from.bound_key_expr(i)
        })
        && to.bound_where_clause() == from.bound_where_clause()
}

/// Copies the tree for [Insn::CopyTree].
pub(crate) fn copy(
    connection: &Arc<Connection>,
    from: CopiedTree,
    to: CopiedTree,
    new_rowids: bool,
) -> Result<crate::storage::copy_tree::Copied, LimboError> {
    use crate::storage::copy_tree::{copy_tree, Tree};
    use crate::util::IOExt as _;
    let (from_pager, to_pager) = (
        connection.get_pager_from_database_index(&from.db)?,
        connection.get_pager_from_database_index(&to.db)?,
    );
    // A query can be at the end of the empty table.
    to_pager.io.block(|| to_pager.cursors().save_all())?;
    let (from, to) = (
        Tree {
            pager: &from_pager,
            root: from.root,
        },
        Tree {
            pager: &to_pager,
            root: to.root,
        },
    );
    copy_tree(&from, &to, new_rowids)
}
