//! The key by which a DML statement finds the row that it writes: the rowid,
//! or the PRIMARY KEY of a WITHOUT ROWID table.

use super::{emit_constraint_values_output, Resolver};
use crate::{
    ast::ResolveType,
    error::SQLITE_CONSTRAINT_PRIMARYKEY,
    namespace::NamespaceRef,
    schema::BTreeTable,
    vdbe::{
        builder::ProgramBuilder,
        insn::{CmpInsFlags, ConstraintInfo, Insn},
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
}

/// Refuses a write to a WITHOUT ROWID table that also has to write something
/// that finds the row by its rowid.
pub(crate) fn check_without_rowid_write(
    program: &ProgramBuilder,
    resolver: &Resolver,
    connection: &Connection,
    namespace: NamespaceRef,
    table: &BTreeTable,
) -> Result<()> {
    let table_name = table.name.as_str();
    let (has_fks, has_views, has_indexes) = resolver.with_schema(namespace.database_id, |s| {
        (
            s.has_child_fks(namespace.id, table_name)
                || s.any_resolved_fks_referencing(namespace.id, table_name),
            !s.get_dependent_materialized_views(namespace.id, table_name)
                .is_empty(),
            s.get_indices(namespace.id, table_name).next().is_some(),
        )
    });
    if has_fks && connection.foreign_keys_enabled() {
        crate::bail_parse_error!("foreign keys on WITHOUT ROWID tables are not supported");
    }
    if program.capture_data_changes_info().is_some() {
        crate::bail_parse_error!("CDC on WITHOUT ROWID tables is not supported");
    }
    if has_views {
        crate::bail_parse_error!("materialized views on WITHOUT ROWID tables are not supported");
    }
    if has_indexes {
        crate::bail_parse_error!("secondary indexes on WITHOUT ROWID tables are not supported");
    }
    Ok(())
}
