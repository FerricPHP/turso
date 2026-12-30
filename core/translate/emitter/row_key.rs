//! The key by which a DML statement finds the row that it writes: the rowid,
//! or the PRIMARY KEY of a WITHOUT ROWID table.

use super::Resolver;
use crate::{
    ast::ResolveType,
    error::{ErrorAction, SQLITE_CONSTRAINT_PRIMARYKEY},
    namespace::{NamespaceId, NamespaceRef},
    schema::{BTreeTable, Index},
    translate::{
        collate::CollationSeq, expr::emit_typed_constraint_values_output,
        insert::qualified_column_names,
    },
    vdbe::{
        builder::ProgramBuilder,
        insn::{CmpInsFlags, ConstraintInfo, HaltAction, Insn},
        BranchOffset,
    },
    Connection, Result,
};

/// The registers with the key of a row.
#[derive(Clone, Copy, Debug)]
pub enum RowKey {
    /// The register with the rowid.
    Rowid(usize),
    /// The registers with the PRIMARY KEY of a row of a WITHOUT ROWID table,
    /// in the order of [BTreeTable::stored_key_columns].
    PrimaryKey { start_reg: usize, count: usize },
}

impl RowKey {
    /// Reads the PRIMARY KEY of a WITHOUT ROWID table from the first `count`
    /// columns of the row under `cursor_id`.
    pub fn emit_read_primary_key(
        program: &mut ProgramBuilder,
        cursor_id: usize,
        count: usize,
    ) -> Self {
        let start_reg = program.alloc_registers(count);
        for column in 0..count {
            program.emit_insn(Insn::Column {
                cursor_id,
                column,
                dest: start_reg + column,
                default: None,
            });
        }
        Self::PrimaryKey { start_reg, count }
    }

    /// The key of a row of `table` in the registers from `start_reg`.
    pub fn in_registers(table: &BTreeTable, start_reg: usize) -> Self {
        if table.has_rowid {
            Self::Rowid(start_reg)
        } else {
            Self::PrimaryKey {
                start_reg,
                count: table.stored_key_columns().count(),
            }
        }
    }

    /// The first register of the key.
    pub fn start_reg(self) -> usize {
        match self {
            Self::Rowid(reg) => reg,
            Self::PrimaryKey { start_reg, .. } => start_reg,
        }
    }

    /// New registers for the key of another row of the same table.
    pub fn alloc_same(self, program: &mut ProgramBuilder) -> Self {
        match self {
            Self::Rowid(_) => Self::Rowid(program.alloc_register()),
            Self::PrimaryKey { count, .. } => Self::PrimaryKey {
                start_reg: program.alloc_registers(count),
                count,
            },
        }
    }

    /// Reads this key from the entry under the cursor of an index of `table`.
    pub fn emit_read_from_index(
        self,
        program: &mut ProgramBuilder,
        table: &BTreeTable,
        index: &Index,
        cursor_id: usize,
    ) -> Result<()> {
        let start_reg = match self {
            Self::Rowid(dest) => {
                program.emit_insn(Insn::IdxRowId { cursor_id, dest });
                return Ok(());
            }
            Self::PrimaryKey { start_reg, .. } => start_reg,
        };
        for (i, key) in table.stored_key_columns().enumerate() {
            let Some(column) = index.column_table_pos_to_index_pos(key.position) else {
                crate::bail_corrupt_error!("index {} has no PRIMARY KEY", index.name.as_str());
            };
            program.emit_insn(Insn::Column {
                cursor_id,
                column,
                dest: start_reg + i,
                default: None,
            });
        }
        Ok(())
    }

    /// Jumps to `same` when `other` is the key of the same row.
    pub fn emit_jump_if_same(
        self,
        program: &mut ProgramBuilder,
        table: &BTreeTable,
        other: Self,
        same: BranchOffset,
    ) {
        match (self, other) {
            (Self::PrimaryKey { start_reg: lhs, .. }, Self::PrimaryKey { start_reg: rhs, .. }) => {
                let differs = program.allocate_label();
                for (i, key) in table.stored_key_columns().enumerate() {
                    program.emit_insn(Insn::Ne {
                        lhs: lhs + i,
                        rhs: rhs + i,
                        target_pc: differs,
                        flags: CmpInsFlags::default(),
                        collation: key.collation,
                    });
                }
                program.emit_insn(Insn::Goto { target_pc: same });
                program.preassign_label_to_next_insn(differs);
            }
            (Self::Rowid(lhs), Self::Rowid(rhs)) => program.emit_insn(Insn::Eq {
                lhs,
                rhs,
                target_pc: same,
                flags: CmpInsFlags::default(),
                collation: CollationSeq::for_internal_values(),
            }),
            _ => unreachable!("both keys are of rows of the same table"),
        }
    }

    /// Moves the table cursor `cursor_id` to the row with this key. Jumps to
    /// `not_found` when there is none.
    pub fn emit_seek(
        self,
        program: &mut ProgramBuilder,
        cursor_id: usize,
        not_found: BranchOffset,
    ) {
        program.emit_insn(match self {
            Self::Rowid(rowid_reg) => Insn::NotExists {
                cursor: cursor_id,
                rowid_reg,
                target_pc: not_found,
            },
            Self::PrimaryKey { start_reg, count } => Insn::NotFound {
                cursor_id,
                target_pc: not_found,
                record_reg: start_reg,
                num_regs: count,
            },
        });
    }

    /// [Self::emit_seek] to the row that a new row conflicts with. With a rowid
    /// this is SeekRowid, which takes fewer seeks than NotExists in MVCC mode.
    pub fn emit_seek_conflict(
        self,
        program: &mut ProgramBuilder,
        cursor_id: usize,
        not_found: BranchOffset,
    ) {
        match self {
            Self::Rowid(src_reg) => program.emit_insn(Insn::SeekRowid {
                cursor_id,
                src_reg,
                target_pc: not_found,
            }),
            Self::PrimaryKey { .. } => self.emit_seek(program, cursor_id, not_found),
        }
    }
}

/// Looks for another row with the PRIMARY KEY of the new row of a WITHOUT ROWID
/// table. The key is at the start of the row, in the registers from `new_key`,
/// and the key of the row that the statement changes is in the registers from
/// `old_key`. Jumps to `no_conflict`, or falls through with the table cursor on
/// the other row.
pub(crate) fn emit_primary_key_probe(
    program: &mut ProgramBuilder,
    table: &BTreeTable,
    cursor_id: usize,
    old_key: usize,
    new_key: usize,
    no_conflict: BranchOffset,
) {
    let changed = program.allocate_label();
    let mut num_regs = 0;
    for key in table.stored_key_columns() {
        program.emit_insn(Insn::Ne {
            lhs: new_key + num_regs,
            rhs: old_key + num_regs,
            target_pc: changed,
            flags: CmpInsFlags::default(),
            collation: key.collation,
        });
        num_regs += 1;
    }
    program.emit_insn(Insn::Goto {
        target_pc: no_conflict,
    });
    program.preassign_label_to_next_insn(changed);
    program.emit_insn(Insn::NoConflict {
        cursor_id,
        target_pc: no_conflict,
        record_reg: new_key,
        num_regs,
    });
}

/// Halts with the PRIMARY KEY error of a WITHOUT ROWID table for the key in the
/// registers from `key_start`.
pub(crate) fn emit_primary_key_halt(
    program: &mut ProgramBuilder,
    resolver: &Resolver,
    namespace: NamespaceId,
    table: &BTreeTable,
    key_start: usize,
    on_conflict: ResolveType,
) -> Result<()> {
    let names: Vec<_> = table
        .stored_key_columns()
        .map(|key| key.column.name.as_str())
        .collect();
    let table_name = table.name.as_str();
    let description = qualified_column_names(table_name, names.iter().copied());
    let registers = key_start..key_start + names.len();
    let mut constraint_info = ConstraintInfo::primary_key(
        namespace,
        table_name,
        table.primary_key_constraint_name.clone(),
        names,
        registers,
    );
    emit_typed_constraint_values_output(program, resolver, table, &mut constraint_info, &[])?;
    program.emit_insn(Insn::Halt {
        constraint_info: Some(Box::new(constraint_info)),
        err_code: SQLITE_CONSTRAINT_PRIMARYKEY,
        description,
        on_error: HaltAction::Error(ErrorAction::from_resolve_type(on_conflict)),
        description_reg: None,
    });
    Ok(())
}

/// Refuses a write to a WITHOUT ROWID table that also has to write something
/// that finds the row by its rowid.
pub(crate) fn check_without_rowid_write(
    resolver: &Resolver,
    connection: &Connection,
    namespace: NamespaceRef,
    table: &BTreeTable,
) -> Result<()> {
    if connection.get_capture_data_changes_info().is_some() {
        crate::bail_parse_error!("CDC on WITHOUT ROWID tables is not supported");
    }
    if resolver.with_schema(namespace.database_id, |s| {
        !s.get_dependent_materialized_views(namespace.id, table.name.as_str())
            .is_empty()
    }) {
        crate::bail_parse_error!("materialized views on WITHOUT ROWID tables are not supported");
    }
    Ok(())
}
