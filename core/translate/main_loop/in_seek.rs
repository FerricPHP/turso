use super::*;
use crate::alloc::TursoIteratorExt;
use crate::schema::ident::Ident;
use compact_str::CompactString;

/// Emit the start of the two-level loop for an `IN` search.
///
/// The outer loop reads one value from the `IN` list. The inner loop reads all
/// table or index rows that match that value.
/// The main loop and the unmatched-right read use this bytecode shape.
#[expect(clippy::too_many_arguments)]
pub(super) fn emit_in_seek_start(
    program: &mut ProgramBuilder,
    table_references: &TableReferences,
    resolver: &Resolver<'_>,
    index: Option<&Arc<Index>>,
    source: &InSeekSource,
    iter_dir: IterationDirection,
    table_cursor_id: Option<CursorID>,
    index_cursor_id: Option<CursorID>,
    loop_start: BranchOffset,
    loop_end: BranchOffset,
) -> Result<InSeekMetadata> {
    let source_cursor_id =
        open_in_seek_source_cursor(program, table_references, resolver, index, source, 0)?;
    program.emit_insn(Insn::NullRow {
        cursor_id: source_cursor_id,
    });
    // The values come in the order that they have in the index.
    let is_descending = index.is_some_and(|index| index.columns[0].order == SortOrder::Desc);
    let backwards = is_descending != (iter_dir == IterationDirection::Backwards);
    let backwards = emit_first_value(program, source_cursor_id, backwards, loop_end);

    let outer_loop_start = program.allocate_label();
    program.preassign_label_to_next_insn(outer_loop_start);
    let next_value = program.allocate_label();
    let key_len = source.key_len();
    let seek_reg = program.alloc_registers(key_len);
    emit_in_seek_key(program, source_cursor_id, next_value, seek_reg, key_len);
    if index.is_none() {
        program.emit_insn(Insn::SeekRowid {
            cursor_id: table_cursor_id.expect("a rowid IN search must have a table cursor"),
            src_reg: seek_reg,
            target_pc: next_value,
        });
    } else {
        let index_cursor_id =
            index_cursor_id.expect("an indexed IN search must have an index cursor");
        let (cursor_id, start_reg, num_regs) = (index_cursor_id, seek_reg, key_len);
        let (is_index, eq_only) = (true, false);
        let null_matching_mask = Default::default();
        let target_pc = next_value;
        let goes_forwards = iter_dir == IterationDirection::Forwards;
        program.emit_insn(if goes_forwards {
            Insn::SeekGE {
                is_index,
                cursor_id,
                start_reg,
                num_regs,
                target_pc,
                eq_only,
                null_matching_mask,
            }
        } else {
            Insn::SeekLE {
                is_index,
                cursor_id,
                start_reg,
                num_regs,
                target_pc,
                eq_only,
                null_matching_mask,
            }
        });
        program.preassign_label_to_next_insn(loop_start);
        program.emit_insn(if goes_forwards {
            Insn::IdxGT {
                cursor_id,
                start_reg,
                num_regs,
                target_pc,
            }
        } else {
            Insn::IdxLT {
                cursor_id,
                start_reg,
                num_regs,
                target_pc,
            }
        });
        if let Some(table_cursor_id) = table_cursor_id {
            program.emit_deferred_seek(index_cursor_id, table_cursor_id);
        }
    }

    Ok(InSeekMetadata {
        ephemeral_cursor_id: source_cursor_id,
        outer_loop_start,
        next_val_label: next_value,
        backwards,
        iter_dir,
    })
}

/// Go to the first IN value, or to `if_empty` if there is none.
///
/// An index of the database can have the values in descending order. Returns
/// whether the loop goes backwards in the cursor.
fn emit_first_value(
    program: &mut ProgramBuilder,
    cursor_id: CursorID,
    backwards: bool,
    if_empty: BranchOffset,
) -> bool {
    let is_descending = matches!(program.get_cursor_type(cursor_id),
        Some(CursorType::BTreeIndex(index)) if index.columns[0].order == SortOrder::Desc);
    let backwards = backwards != is_descending;
    program.emit_insn(if backwards {
        Insn::Last {
            cursor_id,
            pc_if_empty: if_empty,
        }
    } else {
        Insn::Rewind {
            cursor_id,
            pc_if_empty: if_empty,
        }
    });
    backwards
}

/// Emit the start of the loop over the IN values of a seek key whose IN column
/// is at `key_pos`. The loop ends at `loop_end` when there are no more values.
/// It reads the values in the order of the scan, which goes in the direction `iter_dir`.
/// The seek that follows reads the current value from the returned cursor.
pub(super) fn emit_in_values_loop_start(
    program: &mut ProgramBuilder,
    table_references: &TableReferences,
    resolver: &Resolver<'_>,
    index: Option<&Arc<Index>>,
    source: &InSeekSource,
    key_pos: usize,
    iter_dir: IterationDirection,
    loop_end: BranchOffset,
) -> Result<InSeekMetadata> {
    let source_cursor_id =
        open_in_seek_source_cursor(program, table_references, resolver, index, source, key_pos)?;
    let is_descending = index
        .and_then(|index| index.columns.get(key_pos))
        .is_some_and(|column| column.order == SortOrder::Desc);
    let backwards = is_descending != (iter_dir == IterationDirection::Backwards);
    let backwards = emit_first_value(program, source_cursor_id, backwards, loop_end);
    let outer_loop_start = program.allocate_label();
    program.preassign_label_to_next_insn(outer_loop_start);
    Ok(InSeekMetadata {
        ephemeral_cursor_id: source_cursor_id,
        outer_loop_start,
        next_val_label: program.allocate_label(),
        backwards,
        iter_dir,
    })
}

/// Reads column `column` of the current row of an `IN` subquery into `dest`.
pub(in crate::translate) fn emit_in_subquery_column(
    program: &mut ProgramBuilder,
    cursor_id: CursorID,
    column: usize,
    dest: usize,
) {
    if program.btree_table_from_cursor(cursor_id).is_some() {
        program.emit_insn(Insn::RowId { cursor_id, dest });
        return;
    }
    let column = program.in_subquery_key_column(cursor_id, column);
    program.emit_insn(Insn::Column {
        cursor_id,
        column,
        dest,
        default: None,
    });
}

/// Read the current `IN` value, which has `key_len` columns, into the registers from `seek_reg` on
/// as a seek key. A NULL value matches nothing, so it jumps to `next_value`.
pub(super) fn emit_in_seek_key(
    program: &mut ProgramBuilder,
    source_cursor_id: CursorID,
    next_value: BranchOffset,
    seek_reg: usize,
    key_len: usize,
) {
    for column in 0..key_len {
        emit_in_subquery_column(program, source_cursor_id, column, seek_reg + column);
        program.emit_insn(Insn::IsNull {
            reg: seek_reg + column,
            target_pc: next_value,
        });
    }
}

/// Open or reuse the ephemeral cursor that supplies RHS values for an IN-seek.
///
/// Literal lists are materialized once into a unique ephemeral index so both
/// ordinary `Search::InSeek` and multi-index OR branches can drive repeated
/// equality seeks from the same bytecode pattern. Each literal gets the
/// comparison affinity and, when the seek uses an index, is then encoded
/// before it is inserted, so two spellings of one value (`'12:00'` and
/// `'12:00:00'` for a time) become one entry and the matching rows are read
/// once. IN-subqueries already have an ephemeral cursor from subquery
/// translation, so they are reused directly. `key_pos` is the position of the
/// IN column in the index key.
pub(super) fn open_in_seek_source_cursor(
    program: &mut ProgramBuilder,
    table_references: &TableReferences,
    resolver: &Resolver<'_>,
    index: Option<&Arc<Index>>,
    source: &InSeekSource,
    key_pos: usize,
) -> Result<CursorID> {
    match source {
        InSeekSource::LiteralList { values, affinity } => {
            let label_once_end = if values.iter().all(|value| value.is_constant(resolver)) {
                let label_once_end = program.allocate_label();
                program.emit_insn(Insn::Once {
                    target_pc_when_reentered: label_once_end,
                });
                Some(label_once_end)
            } else {
                None
            };
            let collation = index
                .as_ref()
                .and_then(|idx| idx.columns.get(key_pos))
                .map_or(CollationSeq::BINARY, |c| c.collation.clone());
            let eph_cursor = open_in_values(program, std::iter::once(collation))?;
            let val_reg = program.alloc_register();
            let record_reg = program.alloc_register();
            let affinity_str: CompactString = std::iter::once(affinity.aff_mask()).collect();
            // Each value takes at least three instructions: the value, MakeRecord
            // and IdxInsert.
            program.reserve_insns(values.len() * 3);
            for value in values.iter() {
                translate_expr_no_constant_opt(
                    program,
                    Some(table_references),
                    value,
                    val_reg,
                    resolver,
                    NoConstantOptReason::InListEphemeral,
                )?;
                if index.is_some_and(|index| key_pos < index.columns.len()) {
                    program.emit_insn(Insn::Affinity {
                        start_reg: val_reg,
                        count: std::num::NonZeroUsize::MIN,
                        affinities: affinity_str.clone(),
                    });
                }
                program.emit_insn(Insn::MakeRecord {
                    start_reg: to_u32(val_reg),
                    count: 1,
                    dest_reg: to_u32(record_reg),
                    index_name: None,
                    affinity_str: index.is_none().then(|| affinity_str.clone()),
                });
                program.emit_insn(Insn::IdxInsert {
                    cursor_id: eph_cursor,
                    record_reg,
                    unpacked_start: Some(val_reg),
                    unpacked_count: Some(1),
                    flags: IdxInsertFlags::new().no_op_duplicate(),
                });
            }
            if let Some(label_once_end) = label_once_end {
                program.preassign_label_to_next_insn(label_once_end);
            }
            Ok(eph_cursor)
        }
        InSeekSource::Subquery {
            cursor_id,
            columns,
            is_whole,
        } => {
            program.emit_run_in_subquery_before_read(*cursor_id);
            // The rows are in the order of the key if it has all their columns as they are.
            let is_own_key = match program.get_cursor_type(*cursor_id) {
                _ if columns.len() == 1 => true,
                Some(CursorType::BTreeIndex(rows)) => rows.ephemeral && columns.is_sorted(),
                _ => false,
            };
            if *is_whole && is_own_key {
                return Ok(*cursor_id);
            }
            emit_in_values_of_rows(program, index, *cursor_id, columns)
        }
    }
}

/// Collects the columns `columns` of an `IN` subquery that has more columns or has them in another
/// order, each value once and in the order of the search key.
fn emit_in_values_of_rows(
    program: &mut ProgramBuilder,
    index: Option<&Arc<Index>>,
    rows: CursorID,
    columns: &[usize],
) -> Result<CursorID> {
    let end = program.allocate_label();
    program.emit_insn(Insn::Once {
        target_pc_when_reentered: end,
    });
    let keys = index.map_or(&[][..], |index| &index.columns[..]);
    let collations = (0..columns.len()).map(|at| {
        keys.get(at)
            .map_or(CollationSeq::BINARY, |key| key.collation.clone())
    });
    let values = open_in_values(program, collations)?;
    program.emit_insn(Insn::Rewind {
        cursor_id: rows,
        pc_if_empty: end,
    });
    let (start, next) = (program.allocate_label(), program.allocate_label());
    program.preassign_label_to_next_insn(start);
    let value = program.alloc_registers(columns.len());
    for (at, column) in columns.iter().enumerate() {
        emit_in_subquery_column(program, rows, *column, value + at);
        program.emit_insn(Insn::IsNull {
            reg: value + at,
            target_pc: next,
        });
    }
    let record_reg = program.alloc_register();
    program.emit_insn(Insn::MakeRecord {
        start_reg: to_u32(value),
        count: to_u32(columns.len()),
        dest_reg: to_u32(record_reg),
        index_name: None,
        affinity_str: None,
    });
    program.emit_insn(Insn::IdxInsert {
        cursor_id: values,
        record_reg,
        unpacked_start: Some(value),
        unpacked_count: Some(to_u32(columns.len())),
        flags: IdxInsertFlags::new().no_op_duplicate(),
    });
    program.preassign_label_to_next_insn(next);
    program.emit_insn(Insn::Next {
        cursor_id: rows,
        pc_if_next: start,
        fullscan: false,
        is_index: false,
    });
    program.preassign_label_to_next_insn(end);
    Ok(values)
}

/// Opens a temporary index for the values of an `IN`, with a column for each of `collations`.
fn open_in_values(
    program: &mut ProgramBuilder,
    collations: impl Iterator<Item = CollationSeq>,
) -> Result<CursorID> {
    let columns = collations
        .map(|collation| IndexColumn {
            after_key: false,
            name: String::new(),
            order: SortOrder::Asc,
            nulls_order: None,
            pos_in_table: 0,
            collation,
            explicit_collation: None,
            default: None,
            expr: None,
        })
        .try_collect::<crate::alloc::Vec<_>>()?;
    let ephemeral_index = Arc::new(Index {
        name: Ident::internal(String::new()),
        table_name: String::new(),
        root_page: 0,
        columns,
        unique: true,
        ephemeral: true,
        has_rowid: false,
        primary_key: Default::default(),
        where_clause: None,
        prefilter: None,
        index_method: None,
        on_conflict: None,
        constraint: None,
        bound: None,
    });
    let cursor_id = program.alloc_cursor_id(CursorType::BTreeIndex(ephemeral_index));
    program.emit_insn(Insn::OpenEphemeral {
        cursor_id,
        is_table: false,
    });
    Ok(cursor_id)
}

/// Emit the end of the two-level loop for an `IN` search.
pub(super) fn emit_in_seek_end(
    program: &mut ProgramBuilder,
    index_cursor_id: Option<CursorID>,
    loop_start: BranchOffset,
    meta: &InSeekMetadata,
) {
    if let Some(index_cursor_id) = index_cursor_id {
        // An index key can identify more than one row. The inner loop reads all
        // matching rows before the outer loop advances to the next `IN` value.
        program.emit_insn(match meta.iter_dir {
            IterationDirection::Forwards => Insn::Next {
                cursor_id: index_cursor_id,
                pc_if_next: loop_start,
                fullscan: false,
                is_index: false,
            },
            IterationDirection::Backwards => Insn::Prev {
                cursor_id: index_cursor_id,
                pc_if_prev: loop_start,
                fullscan: false,
                is_index: false,
            },
        });
    }
    program.preassign_label_to_next_insn(meta.next_val_label);
    program.emit_insn(if meta.backwards {
        Insn::Prev {
            cursor_id: meta.ephemeral_cursor_id,
            pc_if_prev: meta.outer_loop_start,
            fullscan: false,
            is_index: false,
        }
    } else {
        Insn::Next {
            cursor_id: meta.ephemeral_cursor_id,
            pc_if_next: meta.outer_loop_start,
            fullscan: false,
            is_index: false,
        }
    });
}
