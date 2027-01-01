use crate::alloc::Arc;
use crate::ast::{self, TableInternalId};
use crate::namespace::{NamespaceId, NamespaceRef};
use crate::schema::Column;
use crate::translate::collate::CollationSeq;
use crate::translate::expr::{emit_stored_column, emit_table_column};
use crate::vdbe::builder::SelfTableContext;
use crate::{
    schema::{BTreeTable, Index, Schema, Table},
    translate::{
        emitter::Resolver,
        expr::{
            bound_to_table, translate_check_constraint_jumps, translate_condition_expr,
            translate_expr_no_constant_opt, ConditionMetadata, NoConstantOptReason,
        },
        plan::{ColumnUsedMask, IterationDirection, JoinedTable, Operation, Scan, TableReferences},
    },
    vdbe::{
        affinity::Affinity,
        builder::{CursorKey, CursorType, ProgramBuilder},
        insn::{CmpInsFlags, Insn, IntegrityCkData},
        BranchOffset, CursorID,
    },
    HashSet,
};
use crate::{
    types::{KeyInfo, StrictType, ValueType},
    Result,
};
use compact_str::CompactString;

/// Maximum number of errors to report with integrity check. If we exceed this number we will
/// short circuit the procedure and return early to not waste time. SQLite uses 100 as default.
pub(super) const MAX_INTEGRITY_CHECK_ERRORS: usize = 100;

enum BoundIndexColumn {
    Column(usize),
    Expr(Box<ast::Expr>),
}

struct BoundIntegrityIndex {
    index: crate::sync::Arc<Index>,
    cursor_id: usize,
    expected_count_reg: usize,
    where_expr: Option<ast::Expr>,
    columns: Vec<BoundIndexColumn>,
    unique_nullable: Vec<bool>,
}

/// What PRAGMA integrity_check or PRAGMA quick_check is to check.
pub(super) struct IntegrityCheckOf {
    /// The database, or None for all.
    pub(super) database: Option<usize>,
    /// The only table to check, if there is one.
    pub(super) table: Option<String>,
    pub(super) max_errors: usize,
    pub(super) quick: bool,
}

/// Translates PRAGMA integrity_check and PRAGMA quick_check.
pub(super) fn translate_integrity_check(
    program: &mut ProgramBuilder,
    resolver: &Resolver,
    what: &IntegrityCheckOf,
    connection: &crate::Connection,
) -> crate::Result<()> {
    let databases: Vec<usize> = match what.database {
        Some(database) => vec![database],
        None => connection
            .list_all_databases()
            .into_iter()
            .map(|(database, ..)| database)
            .collect(),
    };
    if let Some(name) = &what.table {
        let has_it = |database: &usize| {
            resolver.with_schema(*database, |schema| {
                schema.get_table(NamespaceId::ROOT, name).is_some()
                    || schema.get_view(NamespaceId::ROOT, name).is_some()
            })
        };
        if !databases.iter().any(has_it) {
            let refusal = crate::dialect::Refusal::MissingRelation { name };
            return Err(resolver.catalog.dialect.refusal_error(refusal));
        }
    }
    let registers = Registers::init(program, what.max_errors);
    let mut is_found = false;
    for database in databases {
        // Only the first database that has the table is checked.
        if is_found && what.table.is_some() {
            break;
        }
        is_found = match &what.table {
            Some(name) => resolver.with_schema(database, |schema| {
                schema.get_table(NamespaceId::ROOT, name).is_some()
            }),
            None => true,
        };
        if !is_found {
            continue;
        }
        program.begin_read_on_database(database, resolver)?;
        match connection.mv_store_for_db(database) {
            Some(mv_store) => {
                // Integrity checks read the target's physical file. Its root pages match the
                // shared MVCC schema, not a connection's potentially older transaction snapshot.
                // Row checks read through the transaction, so they only cover the objects that
                // this transaction can still see.
                let file_schema = connection.clone_shared_schema(database);
                resolver.with_schema(database, |connection_schema| {
                    translate_integrity_check_for_schema(
                        &file_schema,
                        connection_schema,
                        program,
                        resolver,
                        (database, what, &registers),
                        connection,
                        Some(mv_store.as_ref()),
                    )
                })?;
            }
            None => resolver.with_schema(database, |schema| {
                translate_integrity_check_for_schema(
                    schema,
                    schema,
                    program,
                    resolver,
                    (database, what, &registers),
                    connection,
                    None,
                )
            })?,
        }
    }

    let has_errors_label = program.allocate_label();
    program.emit_insn(Insn::If {
        reg: registers.had_error,
        target_pc: has_errors_label,
        jump_if_null: false,
    });
    program.emit_string8("ok".to_string(), registers.message);
    program.emit_result_row(registers.message, 1);
    program.preassign_label_to_next_insn(has_errors_label);
    let column_name = if what.quick {
        "quick_check"
    } else {
        "integrity_check"
    };
    program.add_pragma_result_column(column_name.into());
    Ok(())
}

fn emit_integrity_result_row(program: &mut ProgramBuilder, registers: &Registers) {
    let continue_label = program.allocate_label();
    emit_integrity_result_row_then(program, registers, continue_label);
    program.preassign_label_to_next_insn(continue_label);
}

/// Reports what the message register has, and goes on at `continue_label` if more errors are
/// reported.
fn emit_integrity_result_row_then(
    program: &mut ProgramBuilder,
    registers: &Registers,
    continue_label: BranchOffset,
) {
    program.emit_int(1, registers.had_error);
    program.emit_result_row(registers.message, 1);
    program.emit_insn(Insn::IfPos {
        reg: registers.remaining_errors,
        target_pc: continue_label,
        decrement_by: 1,
    });
    program.emit_insn(Insn::Halt {
        constraint_info: None,
        err_code: 0,
        on_error: crate::vdbe::insn::HaltAction::ABORT,
        description_reg: None,
        description: CompactString::default(),
    });
}

/// Reports `before`, the number of the row, `after` and the name of the index, and goes on at
/// `next`.
fn emit_row_of_index_error(
    program: &mut ProgramBuilder,
    registers: &Registers,
    row_number_reg: usize,
    (before, after): (&str, &str),
    index_name: &str,
    next: BranchOffset,
) {
    program.emit_string8(before.to_string(), registers.message);
    program.emit_insn(Insn::Concat {
        lhs: registers.message,
        rhs: row_number_reg,
        dest: registers.message,
    });
    program.emit_string8(after.to_string(), registers.scratch);
    program.emit_insn(Insn::Concat {
        lhs: registers.message,
        rhs: registers.scratch,
        dest: registers.message,
    });
    program.emit_string8(index_name.to_string(), registers.scratch);
    program.emit_insn(Insn::Concat {
        lhs: registers.message,
        rhs: registers.scratch,
        dest: registers.message,
    });
    emit_integrity_result_row_then(program, registers, next);
}

fn translate_integrity_check_for_schema(
    schema: &Schema,
    connection_schema: &Schema,
    program: &mut ProgramBuilder,
    resolver: &Resolver,
    (database_id, what, registers): (usize, &IntegrityCheckOf, &Registers),
    connection: &crate::Connection,
    mv_store: Option<&crate::MvStore>,
) -> crate::Result<()> {
    let quick = what.quick;
    let only = what
        .table
        .as_ref()
        .and_then(|name| schema.get_table(NamespaceId::ROOT, name));
    // 1) Run low-level btree/freelist/overflow verification first. This mirrors
    // SQLite's OP_IntegrityCk front-pass and can already emit corruption errors
    // before any row-by-row semantic checks run.
    let mut root_pages = resolved_root_pages(schema, only.as_ref(), mv_store);
    let live_root_pages: HashSet<i64> = root_pages.iter().copied().collect();
    let connection_root_pages: HashSet<i64> =
        resolved_root_pages(connection_schema, None, mv_store)
            .into_iter()
            .collect();

    let passive = mv_store.is_some_and(|mv_store| mv_store.uses_passive_checkpoint());
    let mut dropped_roots = Vec::new();
    for &dropped_root in &schema.dropped_root_pages {
        if only.is_some() || live_root_pages.contains(&dropped_root) {
            continue;
        }
        if passive {
            dropped_roots.push(dropped_root);
        } else {
            root_pages.push(dropped_root);
        }
    }

    program.emit_insn(Insn::IntegrityCk {
        data: Box::new(IntegrityCkData {
            db: database_id,
            remaining_errors_register: registers.remaining_errors,
            roots: root_pages,
            dropped_roots,
            message_register: registers.message,
        }),
    });

    let no_structural_error_label = program.allocate_label();
    program.emit_insn(Insn::IsNull {
        reg: registers.message,
        target_pc: no_structural_error_label,
    });

    let database_name = resolver
        .namespace_name(database_id)
        .expect("resolved integrity-check database must still exist");
    program.emit_string8(
        format!("*** in database {database_name} ***\n"),
        registers.scratch,
    );
    program.emit_insn(Insn::Concat {
        lhs: registers.scratch,
        rhs: registers.message,
        dest: registers.message,
    });
    emit_integrity_result_row(program, registers);
    program.preassign_label_to_next_insn(no_structural_error_label);

    // 2) For each ordinary btree table, scan every row and validate:
    //    - NOT NULL constraints
    //    - CHECK constraints
    //    - index membership/uniqueness (integrity_check only)
    //    - index cardinality cross-checks
    for (namespace, table) in schema.namespace_ids().flat_map(|namespace| {
        schema
            .tables_as_listed(namespace)
            .into_iter()
            .map(move |table| (namespace, table))
    }) {
        let Table::BTree(btree_table) = table.as_ref() else {
            continue;
        };
        if only.as_ref().is_some_and(|only| !Arc::ptr_eq(only, table)) {
            continue;
        }

        if btree_table.root_page <= 0 || !connection_root_pages.contains(&btree_table.root_page) {
            continue;
        }

        let table_ref_id = program.table_reference_counter.next();
        let table_cursor_id = program.alloc_cursor_id_keyed(
            CursorKey::table(table_ref_id),
            CursorType::BTreeTable(btree_table.clone()),
        );
        program.emit_insn(Insn::OpenRead {
            cursor_id: table_cursor_id,
            root_page: btree_table.root_page,
            db: database_id,
        });

        let table_namespace = NamespaceRef {
            database_id,
            id: namespace,
        };
        let bind = |expr: &ast::Expr| bound_to_table(expr, table_ref_id);
        let table_references = TableReferences::new(
            vec![JoinedTable {
                op: Operation::Scan(Scan::BTreeTable {
                    iter_dir: IterationDirection::Forwards,
                    index: None,
                }),
                unmatched_right_rows_plan: None,
                table: Table::BTree(btree_table.clone()),
                identifier: btree_table.name.compact_key(),
                has_alias: false,
                internal_id: table_ref_id,
                join_info: None,
                col_used_mask: ColumnUsedMask::default(),
                column_use_counts: Vec::new(),
                expression_index_usages: Vec::new(),
                read_columns: None,
                namespace: table_namespace,
                indexed: None,
                plan_estimate: None,
                row_filter: None,
                permissions: None,
            }],
            vec![],
        );

        let mut bound_indexes = Vec::new();
        for index in schema.get_indices(namespace, btree_table.name.as_str()) {
            if index.root_page <= 0 || !connection_root_pages.contains(&index.root_page) {
                continue;
            }

            let cursor_id = program.alloc_cursor_index(None, index)?;
            program.emit_insn(Insn::OpenRead {
                cursor_id,
                root_page: index.root_page,
                db: database_id,
            });

            let expected_count_reg = program.alloc_register();
            program.emit_int(0, expected_count_reg);

            let where_expr = index.bound_where_clause().map(bind);

            let mut columns = Vec::with_capacity(index.columns.len());
            let mut unique_nullable = Vec::with_capacity(index.columns.len());
            for (pos, col) in index.columns.iter().enumerate() {
                if let Some(expr) = index.bound_key_expr(pos) {
                    columns.push(BoundIndexColumn::Expr(Box::new(bind(expr))));
                    unique_nullable.push(true);
                } else {
                    columns.push(BoundIndexColumn::Column(col.pos_in_table));
                    unique_nullable.push(!btree_table.columns()[col.pos_in_table].notnull());
                }
            }

            bound_indexes.push(BoundIntegrityIndex {
                index: index.clone(),
                cursor_id,
                expected_count_reg,
                where_expr,
                columns,
                unique_nullable,
            });
        }

        let mut bound_checks = Vec::with_capacity(btree_table.check_constraints.len());
        for check in &btree_table.check_constraints {
            bound_checks.push(bind(check.bound_expr()));
        }

        let row_number_reg = program.alloc_register();
        program.emit_int(0, row_number_reg);

        let table_empty_label = program.allocate_label();
        let loop_start_label = program.allocate_label();
        let key_registers =
            (!quick && !btree_table.has_rowid).then(|| emit_no_previous_key(program, btree_table));

        program.emit_insn(Insn::Rewind {
            cursor_id: table_cursor_id,
            pc_if_empty: table_empty_label,
        });
        program.preassign_label_to_next_insn(loop_start_label);

        program.emit_insn(Insn::AddImm {
            register: row_number_reg,
            value: 1,
        });

        // The last column: the whole header of the record is read, and is found damaged if it is.
        let last = btree_table
            .columns()
            .iter()
            .enumerate()
            .filter(|(_, column)| !column.is_virtual_generated() && !column.is_rowid_alias())
            .map(|(at, _)| btree_table.logical_to_physical_column(at))
            .max();
        if let Some(last) = last {
            let next = program.allocate_label();
            program.emit_insn(Insn::IsType {
                reg: registers.scratch,
                column: Some((table_cursor_id, last)),
                target_pc: next,
                types: 0,
            });
            program.preassign_label_to_next_insn(next);
        }

        if let Some(key_registers) = key_registers {
            emit_key_order_check(
                program,
                registers,
                btree_table,
                table_cursor_id,
                key_registers,
            );
        }

        // As SQLite, all columns that are NOT NULL or whose type says what their values are.
        let checked_columns = btree_table
            .columns()
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_rowid_alias()) // nothing to check on IPK cols
            .filter(|(_, c)| c.notnull() || btree_table.is_strict || c.affinity() != Affinity::Blob)
            .collect::<Vec<_>>();

        for (idx, col) in &checked_columns {
            let col_reg = emit_checked_column(
                program,
                resolver,
                table_cursor_id,
                table_ref_id,
                &table_references,
                col,
                *idx,
            )?;

            let col_name = col.name.as_str();
            // As in SQLite, a NULL in a NOT NULL column is reported once and
            // skips the type check: a stored NaN reads as NULL but has the
            // REAL serial type, so the type check would report it again.
            let column_checked = program.allocate_label();
            // A stored column is checked by its serial type, as SQLite
            // does: a NaN REAL reads into the register as NULL.
            let stored_column = (!col.is_virtual_generated()).then(|| {
                (
                    table_cursor_id,
                    btree_table.logical_to_physical_column(*idx),
                )
            });
            if col.notnull() {
                emit_notnull_check(
                    program,
                    registers,
                    btree_table,
                    col_name,
                    col_reg,
                    stored_column.map(|(cursor_id, at)| (cursor_id, at, *idx)),
                    Some(column_checked),
                );
            }
            if !btree_table.is_strict {
                let stored = stored_column.map(|(cursor_id, at)| (cursor_id, at, *idx));
                emit_loose_type_check(program, registers, btree_table, col, col_reg, stored);
            } else {
                emit_strict_type_check(
                    program,
                    registers,
                    btree_table,
                    col,
                    col_name,
                    col_reg,
                    stored_column,
                )?;
            }
            program.preassign_label_to_next_insn(column_checked);
        }

        if !bound_checks.is_empty() && !connection.check_constraints_ignored() {
            // One report for all CHECK constraints of the row. One passes when it is TRUE or
            // NULL. Only FALSE is a violation.
            let (checks_ok, check_failed) = (program.allocate_label(), program.allocate_label());
            for check_expr in &bound_checks {
                let next = program.allocate_label();
                translate_check_constraint_jumps(
                    program,
                    &table_references,
                    check_expr,
                    next,
                    resolver,
                )?;
                program.emit_insn(Insn::Goto {
                    target_pc: check_failed,
                });
                program.preassign_label_to_next_insn(next);
            }
            program.emit_insn(Insn::Goto {
                target_pc: checks_ok,
            });
            program.preassign_label_to_next_insn(check_failed);
            program.emit_string8(
                format!("CHECK constraint failed in {}", btree_table.name.as_str()),
                registers.message,
            );
            emit_integrity_result_row(program, registers);
            program.preassign_label_to_next_insn(checks_ok);
        }

        // (`quick_check` ends here for a row.)
        for bound_index in bound_indexes.iter().filter(|_| !quick) {
            let skip_current_index = program.allocate_label();

            if let Some(where_expr) = bound_index.where_expr.as_ref() {
                let where_failed = skip_current_index;
                let where_true_fallthrough = program.allocate_label();
                translate_condition_expr(
                    program,
                    &table_references,
                    where_expr,
                    ConditionMetadata {
                        // For partial indexes, rows that evaluate predicate to FALSE/NULL
                        // are not part of the index and must be skipped.
                        jump_if_condition_is_true: false,
                        jump_target_when_true: where_true_fallthrough,
                        jump_target_when_false: where_failed,
                        jump_target_when_null: where_failed,
                    },
                    resolver,
                )?;
                program.preassign_label_to_next_insn(where_true_fallthrough);
            }

            // Count rows that are expected to appear in this index. For partial
            // indexes this is only rows where the predicate is true.
            program.emit_insn(Insn::AddImm {
                register: bound_index.expected_count_reg,
                value: 1,
            });

            let key_start_reg = program.alloc_registers(bound_index.index.entry_len());
            for (i, col) in bound_index.columns.iter().enumerate() {
                let target = key_start_reg + i;
                match col {
                    BoundIndexColumn::Column(pos) => {
                        emit_table_column(
                            program,
                            table_cursor_id,
                            table_ref_id,
                            &table_references,
                            &btree_table.columns()[*pos],
                            *pos,
                            target,
                            resolver,
                        )?;
                    }
                    BoundIndexColumn::Expr(expr) => {
                        let self_table_context =
                            table_references.joined_tables().first().map(|jt| {
                                SelfTableContext::ForSelect {
                                    table_ref_id: jt.internal_id,
                                    referenced_tables: table_references.clone(),
                                }
                            });

                        resolver.with_self_table_context(
                            program,
                            self_table_context.as_ref(),
                            |program, _| {
                                translate_expr_no_constant_opt(
                                    program,
                                    Some(&table_references),
                                    expr,
                                    target,
                                    resolver,
                                    NoConstantOptReason::RegisterReuse,
                                )?;
                                Ok(())
                            },
                        )?;
                    }
                }
            }

            let row_key_reg = key_start_reg + bound_index.columns.len();
            if bound_index.index.has_rowid {
                program.emit_insn(Insn::RowId {
                    cursor_id: table_cursor_id,
                    dest: row_key_reg,
                });
            }
            for (i, key) in bound_index.index.primary_key.iter().enumerate() {
                let position = btree_table.logical_to_physical_column(key.pos_in_table);
                program.emit_insn(Insn::Column {
                    cursor_id: table_cursor_id,
                    column: position,
                    dest: row_key_reg + i,
                    default: None,
                });
            }

            if !quick {
                let found_label = program.allocate_label();
                // Verify the table row has a matching index entry (key columns + rowid).
                program.emit_insn(Insn::FoundEntry {
                    cursor_id: bound_index.cursor_id,
                    target_pc: found_label,
                    record_reg: key_start_reg,
                    num_regs: bound_index.index.entry_len(),
                });
                let name = bound_index.index.name.as_str();
                emit_row_of_index_error(
                    program,
                    registers,
                    row_number_reg,
                    ("row ", " missing from index "),
                    name,
                    skip_current_index,
                );
                program.preassign_label_to_next_insn(found_label);

                if bound_index.index.has_rowid {
                    // The rowid has to be the last thing in the record of the index.
                    let rowid_ok = program.allocate_label();
                    program.emit_insn(Insn::IdxRowId {
                        cursor_id: bound_index.cursor_id,
                        dest: registers.scratch,
                    });
                    program.emit_insn(Insn::Eq {
                        lhs: registers.scratch,
                        rhs: row_key_reg,
                        target_pc: rowid_ok,
                        flags: CmpInsFlags::default(),
                        collation: CollationSeq::for_internal_values(),
                    });
                    emit_row_of_index_error(
                        program,
                        registers,
                        row_number_reg,
                        ("rowid not at end-of-record for row ", " of index "),
                        name,
                        skip_current_index,
                    );
                    program.preassign_label_to_next_insn(rowid_ok);
                }

                // A column with another collation than BINARY has to have the very text of the
                // table.
                let (values_ok, values_differ) =
                    (program.allocate_label(), program.allocate_label());
                let mut has_collation = false;
                for (i, column) in bound_index.index.columns.iter().enumerate() {
                    if column.collation == CollationSeq::BINARY {
                        continue;
                    }
                    has_collation = true;
                    program.emit_insn(Insn::Column {
                        cursor_id: bound_index.cursor_id,
                        column: i,
                        dest: registers.scratch,
                        default: None,
                    });
                    program.emit_insn(Insn::Ne {
                        lhs: registers.scratch,
                        rhs: key_start_reg + i,
                        target_pc: values_differ,
                        flags: CmpInsFlags::default(),
                        collation: CollationSeq::for_internal_values(),
                    });
                }
                if has_collation {
                    program.emit_insn(Insn::Goto {
                        target_pc: values_ok,
                    });
                }
                program.preassign_label_to_next_insn(values_differ);
                if has_collation {
                    emit_row_of_index_error(
                        program,
                        registers,
                        row_number_reg,
                        ("row ", " values differ from index "),
                        name,
                        skip_current_index,
                    );
                }
                program.preassign_label_to_next_insn(values_ok);

                if bound_index.index.unique {
                    // Uniqueness rule matches SQLite:
                    //   unique key is valid if any key column is NULL, OR
                    //   the next index entry is strictly greater on key columns.
                    let unique_ok = program.allocate_label();
                    for (i, is_nullable) in bound_index.unique_nullable.iter().enumerate() {
                        if *is_nullable {
                            program.emit_insn(Insn::IsNull {
                                reg: key_start_reg + i,
                                target_pc: unique_ok,
                            });
                        }
                    }

                    let next_exists = program.allocate_label();
                    program.emit_insn(Insn::Next {
                        cursor_id: bound_index.cursor_id,
                        pc_if_next: next_exists,
                        fullscan: false,
                        is_index: false,
                    });
                    program.emit_insn(Insn::Goto {
                        target_pc: unique_ok,
                    });
                    program.preassign_label_to_next_insn(next_exists);

                    program.emit_insn(Insn::IdxGT {
                        cursor_id: bound_index.cursor_id,
                        start_reg: key_start_reg,
                        num_regs: bound_index.columns.len(),
                        target_pc: unique_ok,
                    });
                    program.emit_string8(
                        format!(
                            "non-unique entry in index {}",
                            bound_index.index.name.as_str()
                        ),
                        registers.message,
                    );
                    emit_integrity_result_row(program, registers);
                    program.preassign_label_to_next_insn(unique_ok);
                }
            }
            program.preassign_label_to_next_insn(skip_current_index);
        }

        program.emit_insn(Insn::Next {
            cursor_id: table_cursor_id,
            pc_if_next: loop_start_label,
            fullscan: false,
            is_index: false,
        });
        program.preassign_label_to_next_insn(table_empty_label);

        for bound_index in &bound_indexes {
            if !quick {
                let actual_count_reg = program.alloc_register();
                program.emit_insn(Insn::Count {
                    cursor_id: bound_index.cursor_id,
                    target_reg: actual_count_reg,
                    exact: true,
                });

                let counts_match = program.allocate_label();
                program.emit_insn(Insn::Eq {
                    lhs: actual_count_reg,
                    rhs: bound_index.expected_count_reg,
                    target_pc: counts_match,
                    flags: CmpInsFlags::default(),
                    collation: CollationSeq::for_internal_values(),
                });
                program.emit_string8(
                    format!(
                        "wrong # of entries in index {}",
                        bound_index.index.name.as_str()
                    ),
                    registers.message,
                );
                emit_integrity_result_row(program, registers);
                program.preassign_label_to_next_insn(counts_match);
            }

            program.emit_insn(Insn::Close {
                cursor_id: bound_index.cursor_id,
            });
        }

        program.emit_insn(Insn::Close {
            cursor_id: table_cursor_id,
        });
    }

    Ok(())
}

fn resolved_root_pages(
    schema: &Schema,
    only: Option<&Arc<Table>>,
    mv_store: Option<&crate::MvStore>,
) -> Vec<i64> {
    let mut root_pages = Vec::new();

    // integrity_check verifies the physical file, so a placeholder (negative) root for an
    // object a passive checkpoint has since materialized must be resolved to its real page.
    let resolve_root = |root_page: i64| -> i64 {
        match mv_store {
            Some(mv) => mv.resolve_root_page(root_page),
            None => root_page,
        }
    };

    if only.is_some() {
        root_pages.push(0);
    }
    for (namespace, (table, _)) in schema.namespace_ids().flat_map(|namespace| {
        schema
            .tables_and_views_as_listed(namespace)
            .into_iter()
            .map(move |found| (namespace, found))
    }) {
        if only.is_some_and(|only| !table.is_some_and(|table| Arc::ptr_eq(only, table))) {
            continue;
        }
        let Some(Table::BTree(btree_table)) = table.map(Arc::as_ref) else {
            // SQLite takes the page 0 of a view for the mark of a check of one table, if the
            // view comes first: then pages that belong to nothing are not reported.
            if mv_store.is_none() {
                root_pages.push(0);
            }
            continue;
        };
        let table_root = resolve_root(btree_table.root_page);
        if table_root < 0 {
            continue;
        }
        let mut of_table = Vec::new();
        for index in schema.indices_including_backing(namespace, &btree_table.name.key()) {
            let index_root = resolve_root(index.root_page);
            if index_root > 0 {
                of_table.push((index.name.as_str().to_string(), index_root));
            }
        }
        // The rows of a WITHOUT ROWID table are in the index of its PRIMARY KEY, and the
        // newest index is the first one.
        let mut place = 0;
        if !btree_table.has_rowid {
            place = place_of_primary_key(of_table.iter().map(|(name, _)| name.as_str()));
        }
        of_table.insert(place, (String::new(), table_root));
        root_pages.extend(of_table.into_iter().map(|(_, root)| root));
    }

    if only.is_some() {
        return root_pages;
    }

    // A materialized view created by an incompatible (older) storage version
    // has no `Table::BTree` entry above: it is deliberately kept out of
    // `schema.tables` so reads and writes still fail with the "DROP and
    // recreate" error instead of touching storage this build cannot
    // interpret. Its btree still owns a real page, though, so it must be
    // counted here or the structural pass below reports it as orphaned.
    for root_page in schema
        .namespace_ids()
        .flat_map(|namespace| schema.incompatible_materialized_view_roots(namespace))
    {
        let view_root = resolve_root(root_page);
        if view_root > 0 {
            root_pages.push(view_root);
        }
    }

    root_pages
}

/// Where the index of the PRIMARY KEY of a table without rowid is among its other indexes, which
/// have these `names`. SQLite has the newest one first, and this one is as old as its constraint.
pub(crate) fn place_of_primary_key<'a>(names: impl Iterator<Item = &'a str>) -> usize {
    let numbers: Vec<Option<usize>> = names.map(automatic_index_number).collect();
    let own = (1..)
        .find(|number| !numbers.contains(&Some(*number)))
        .unwrap_or(1);
    let is_older = |number: &Option<usize>| number.is_some_and(|number| number < own);
    let place = numbers.iter().position(is_older);
    place.unwrap_or(numbers.len())
}

/// The number in the name of an index that SQLite makes for a UNIQUE or a PRIMARY KEY.
fn automatic_index_number(name: &str) -> Option<usize> {
    let rest = name.strip_prefix(crate::util::PRIMARY_KEY_AUTOMATIC_INDEX_NAME_PREFIX)?;
    rest.rsplit_once('_')?.1.parse().ok()
}

struct Registers {
    message: usize,
    scratch: usize,
    had_error: usize,
    remaining_errors: usize,
}

impl Registers {
    fn init(program: &mut ProgramBuilder, max_errors: usize) -> Self {
        let remaining_errors = program.alloc_register();
        let had_error = program.alloc_register();
        let message = program.alloc_register();
        let scratch = program.alloc_register();

        program.emit_int(max_errors.saturating_sub(1) as i64, remaining_errors);
        program.emit_int(0, had_error);

        Self {
            message,
            scratch,
            had_error,
            remaining_errors,
        }
    }
}

/// Makes registers for the PRIMARY KEY of the row before the current one of a WITHOUT ROWID
/// table, which is NULL.
fn emit_no_previous_key(program: &mut ProgramBuilder, table: &BTreeTable) -> usize {
    let count = table.stored_key_columns().count();
    let previous = program.alloc_registers(count);
    program.emit_null(previous, Some(previous + count - 1));
    previous
}

/// Reports a row of a WITHOUT ROWID table whose PRIMARY KEY isn't greater than
/// the one of the row before it. `previous` is what [emit_no_previous_key] made.
fn emit_key_order_check(
    program: &mut ProgramBuilder,
    registers: &Registers,
    table: &BTreeTable,
    table_cursor_id: CursorID,
    previous: usize,
) {
    let in_order = program.allocate_label();
    // (It reads the whole record, and so finds that it is damaged.)
    program.emit_insn(Insn::IdxGT {
        cursor_id: table_cursor_id,
        start_reg: previous,
        num_regs: table.stored_key_columns().count(),
        target_pc: in_order,
    });
    // No column of the key is NULL.
    program.emit_insn(Insn::IsNull {
        reg: previous,
        target_pc: in_order,
    });
    program.emit_string8(
        format!("row not in PRIMARY KEY order for {}", table.name.as_str()),
        registers.message,
    );
    emit_integrity_result_row(program, registers);
    program.preassign_label_to_next_insn(in_order);
    for (i, column) in table.stored_key_columns().enumerate() {
        emit_stored_column(program, table_cursor_id, column.position, previous + i);
    }
}

fn emit_strict_type_check(
    program: &mut ProgramBuilder,
    registers: &Registers,
    btree_table: &Arc<BTreeTable>,
    column: &Column,
    col_name: &str,
    col_reg: usize,
    stored_column: Option<(CursorID, usize)>,
) -> Result<()> {
    let value_type = match column.strict_type(&btree_table.name)? {
        StrictType::Stores(storage_class) => storage_class.value_type(),
        StrictType::Any => return Ok(()),
    };

    let type_ok = program.allocate_label();
    program.emit_insn(Insn::IsType {
        reg: col_reg,
        column: stored_column,
        target_pc: type_ok,
        types: value_type.strict_types(),
    });
    program.emit_string8(
        format!(
            "non-{} value in {}.{}",
            column.ty_str.to_ascii_uppercase(),
            btree_table.name.as_str(),
            col_name
        ),
        registers.message,
    );
    emit_integrity_result_row(program, registers);
    program.preassign_label_to_next_insn(type_ok);
    Ok(())
}

/// Reports a number in a TEXT column, and in a column for numbers a text that is one: the affinity
/// of the column would have made it one.
fn emit_loose_type_check(
    program: &mut ProgramBuilder,
    registers: &Registers,
    btree_table: &Arc<BTreeTable>,
    column: &Column,
    col_reg: usize,
    stored: Option<(CursorID, usize, usize)>,
) {
    let stored_column = stored.map(|(cursor_id, at, _)| (cursor_id, at));
    let bits = |types: [ValueType; 3]| types.into_iter().fold(0, |all, t| all | t.type_bit());
    let no_numbers = bits([ValueType::Null, ValueType::Text, ValueType::Blob]);
    let no_text =
        bits([ValueType::Null, ValueType::Integer, ValueType::Float]) | ValueType::Blob.type_bit();
    let type_ok = program.allocate_label();
    let what = match column.affinity() {
        Affinity::Blob | Affinity::None => return,
        Affinity::Text => {
            program.emit_insn(Insn::IsType {
                reg: col_reg,
                column: stored_column,
                target_pc: type_ok,
                types: no_numbers,
            });
            "NUMERIC"
        }
        Affinity::Numeric | Affinity::Integer | Affinity::Real => {
            program.emit_insn(Insn::IsType {
                reg: col_reg,
                column: stored_column,
                target_pc: type_ok,
                types: no_text,
            });
            if let Some((cursor_id, _, column_index)) = stored {
                emit_stored_column(program, cursor_id, column_index, col_reg);
            }
            program.emit_insn(Insn::Affinity {
                start_reg: col_reg,
                count: std::num::NonZeroUsize::MIN,
                affinities: [Affinity::Numeric.aff_mask()].into_iter().collect(),
            });
            program.emit_insn(Insn::IsType {
                reg: col_reg,
                column: None,
                target_pc: type_ok,
                types: no_numbers,
            });
            "TEXT"
        }
    };
    program.emit_string8(
        format!(
            "{what} value in {}.{}",
            btree_table.name.as_str(),
            column.name.as_str()
        ),
        registers.message,
    );
    emit_integrity_result_row(program, registers);
    program.preassign_label_to_next_insn(type_ok);
}

/// Reports a NULL in `col_reg`. After the report, jumps to `after_type_check`
/// when it is given, so the column's type check does not run.
fn emit_notnull_check(
    program: &mut ProgramBuilder,
    registers: &Registers,
    btree_table: &Arc<BTreeTable>,
    col_name: &str,
    col_reg: usize,
    stored_column: Option<(CursorID, usize, usize)>,
    after_type_check: Option<BranchOffset>,
) {
    let not_null_ok = program.allocate_label();
    if let Some((cursor_id, at, column_index)) = stored_column {
        // (A REAL can be a NaN, which is a NULL, so that one is read.)
        let others = [ValueType::Integer, ValueType::Text, ValueType::Blob];
        program.emit_insn(Insn::IsType {
            reg: col_reg,
            column: Some((cursor_id, at)),
            target_pc: not_null_ok,
            types: others.into_iter().fold(0, |all, t| all | t.type_bit()),
        });
        emit_stored_column(program, cursor_id, column_index, col_reg);
    }
    program.emit_insn(Insn::NotNull {
        reg: col_reg,
        target_pc: not_null_ok,
    });
    program.emit_string8(
        format!("NULL value in {}.{}", btree_table.name.as_str(), col_name),
        registers.message,
    );
    emit_integrity_result_row(program, registers);
    if let Some(after_type_check) = after_type_check {
        program.emit_insn(Insn::Goto {
            target_pc: after_type_check,
        });
    }
    program.preassign_label_to_next_insn(not_null_ok);
}

/// Reads a column as it is stored. A virtual column is computed and encoded,
/// so it gets the same checks as a stored column.
fn emit_checked_column(
    program: &mut ProgramBuilder,
    resolver: &Resolver,
    table_cursor_id: usize,
    table_ref_id: TableInternalId,
    table_references: &TableReferences,
    column: &Column,
    column_index: usize,
) -> crate::Result<usize> {
    let col_value_reg = program.alloc_register();
    if column.is_virtual_generated() {
        emit_table_column(
            program,
            table_cursor_id,
            table_ref_id,
            table_references,
            column,
            column_index,
            col_value_reg,
            resolver,
        )?;
    } else if column.default_of_older_rows().is_some() {
        emit_stored_column(program, table_cursor_id, column_index, col_value_reg);
    } else {
        // (The checks look at the header of the record first. The value itself can be in a page
        // that is damaged.)
        program.emit_insn(Insn::Null {
            dest: col_value_reg,
            dest_end: None,
        });
    }
    Ok(col_value_reg)
}
