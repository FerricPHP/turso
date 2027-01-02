use super::*;
use crate::alloc::TursoVecExt;
use crate::schema::{ident::Ident, BTreeCharacteristics, BTreeTable, Column, Index, IndexColumn};
use crate::translate::emitter::row_key::RowKey;
use crate::translate::plan::{MultiIndexBranch, MultiIndexBranchAccess};
use crate::vdbe::insn::{IdxInsertFlags, InsertFlags};

#[expect(clippy::too_many_arguments)]
fn emit_multi_index_or_residual_filters(
    program: &mut ProgramBuilder,
    t_ctx: &mut TranslateCtx,
    table_references: &TableReferences,
    residual_exprs: &[Expr],
    jump_target: BranchOffset,
    index_cursor_id: Option<CursorID>,
    table_cursor_id: CursorID,
    requires_table_cursor: bool,
) -> Result<()> {
    if residual_exprs.is_empty() {
        return Ok(());
    }

    if requires_table_cursor {
        if let Some(index_cursor_id) = index_cursor_id {
            program.emit_deferred_seek(index_cursor_id, table_cursor_id);
        }
    }

    for residual_expr in residual_exprs {
        let jump_target_when_true = program.allocate_label();
        let condition_metadata = ConditionMetadata {
            jump_if_condition_is_true: false,
            jump_target_when_true,
            jump_target_when_false: jump_target,
            jump_target_when_null: jump_target,
        };
        translate_condition_expr(
            program,
            table_references,
            residual_expr,
            condition_metadata,
            &t_ctx.resolver,
        )?;
        program.preassign_label_to_next_insn(jump_target_when_true);
    }

    Ok(())
}

fn emit_seek_multi_index_branch(
    program: &mut ProgramBuilder,
    t_ctx: &mut TranslateCtx,
    table: &JoinedTable,
    table_references: &TableReferences,
    branch: &MultiIndexBranch,
    table_cursor_id: CursorID,
    rowsets: &MultiIndexRowSets,
) -> Result<()> {
    let MultiIndexBranchAccess::Seek { seek_def } = &branch.access else {
        unreachable!("seek branch helper called for non-seek branch");
    };
    let branch_loop_start = program.allocate_label();
    let branch_loop_end = program.allocate_label();
    let branch_next = program.allocate_label();
    let is_index = branch.index.is_some();
    let branch_cursor_id = if let Some(index) = &branch.index {
        program.resolve_cursor_id(&CursorKey::index(table.internal_id, index.clone()))
    } else {
        table_cursor_id
    };

    if let Some(r) = &branch.union_residuals {
        emit_multi_index_or_residual_filters(
            program,
            t_ctx,
            table_references,
            &r.pre_filter_exprs,
            branch_loop_end,
            None,
            table_cursor_id,
            false,
        )?;
    }

    if seek_def.prefix.is_empty()
        && matches!(seek_def.start.last_component, SeekKeyComponent::None)
        && matches!(seek_def.end.last_component, SeekKeyComponent::None)
    {
        // All of the index is read. (A search without a key would leave out NULLs.)
        program.emit_insn(Insn::Rewind {
            cursor_id: branch_cursor_id,
            pc_if_empty: branch_loop_end,
        });
        program.preassign_label_to_next_insn(branch_loop_start);
    } else {
        let max_key_regs = seek_def
            .size(&seek_def.start)
            .max(seek_def.size(&seek_def.end))
            .max(1);
        let key_start_reg = program.alloc_registers(max_key_regs);
        SeekEmitter::new(
            program,
            table_references,
            seek_def,
            t_ctx,
            branch_cursor_id,
            key_start_reg,
            branch_loop_end,
            branch.index.as_ref(),
        )
        .emit(branch_loop_start, false)?;
    }

    rowsets.emit_key(program, table, branch.index.as_deref(), branch_cursor_id)?;

    if let Some(r) = &branch.union_residuals {
        emit_multi_index_or_residual_filters(
            program,
            t_ctx,
            table_references,
            &r.post_filter_exprs,
            branch_next,
            is_index.then_some(branch_cursor_id),
            table_cursor_id,
            r.requires_table_cursor,
        )?;
    }

    rowsets.emit_add(program, branch_next);

    program.preassign_label_to_next_insn(branch_next);
    match seek_def.iter_dir {
        IterationDirection::Forwards => program.emit_insn(Insn::Next {
            cursor_id: branch_cursor_id,
            pc_if_next: branch_loop_start,
            fullscan: false,
            is_index: false,
        }),
        IterationDirection::Backwards => program.emit_insn(Insn::Prev {
            cursor_id: branch_cursor_id,
            pc_if_prev: branch_loop_start,
            fullscan: false,
            is_index: false,
        }),
    }
    program.preassign_label_to_next_insn(branch_loop_end);

    Ok(())
}

fn emit_in_seek_multi_index_branch(
    program: &mut ProgramBuilder,
    t_ctx: &mut TranslateCtx,
    table: &JoinedTable,
    table_references: &TableReferences,
    branch: &MultiIndexBranch,
    table_cursor_id: CursorID,
    rowsets: &MultiIndexRowSets,
) -> Result<()> {
    let MultiIndexBranchAccess::InSeek { source } = &branch.access else {
        unreachable!("IN-seek branch helper called for non-IN branch");
    };
    let branch_cursor_id = branch.index.as_ref().map(|index| {
        program.resolve_cursor_id(&CursorKey::index(table.internal_id, index.clone()))
    });
    let ephemeral_cursor_id = open_in_seek_source_cursor(
        program,
        table_references,
        &t_ctx.resolver,
        branch.index.as_ref(),
        source,
        0,
    )?;

    let branch_loop_end = program.allocate_label();

    if let Some(r) = &branch.union_residuals {
        emit_multi_index_or_residual_filters(
            program,
            t_ctx,
            table_references,
            &r.pre_filter_exprs,
            branch_loop_end,
            None,
            table_cursor_id,
            false,
        )?;
    }

    program.emit_insn(Insn::NullRow {
        cursor_id: ephemeral_cursor_id,
    });
    // (As in SQLite, the values come in the order of the index.)
    let goes_back = (branch.index.as_ref())
        .is_some_and(|index| index.columns[0].order == crate::ast::SortOrder::Desc);
    program.emit_insn(if goes_back {
        Insn::Last {
            cursor_id: ephemeral_cursor_id,
            pc_if_empty: branch_loop_end,
        }
    } else {
        Insn::Rewind {
            cursor_id: ephemeral_cursor_id,
            pc_if_empty: branch_loop_end,
        }
    });

    let outer_loop_start = program.allocate_label();
    program.preassign_label_to_next_insn(outer_loop_start);
    let next_value_label = program.allocate_label();
    let num_regs = source.key_len();
    let seek_reg = program.alloc_registers(num_regs);
    emit_in_seek_key(
        program,
        ephemeral_cursor_id,
        next_value_label,
        seek_reg,
        num_regs,
    );

    if let Some(branch_cursor_id) = branch_cursor_id {
        let branch_loop_start = program.allocate_label();
        let branch_next = program.allocate_label();
        program.emit_insn(Insn::SeekGE {
            cursor_id: branch_cursor_id,
            start_reg: seek_reg,
            num_regs,
            target_pc: next_value_label,
            is_index: true,
            eq_only: false,
            null_matching_mask: Default::default(),
        });
        program.preassign_label_to_next_insn(branch_loop_start);
        program.emit_insn(Insn::IdxGT {
            cursor_id: branch_cursor_id,
            start_reg: seek_reg,
            num_regs,
            target_pc: next_value_label,
        });
        rowsets.emit_key(program, table, branch.index.as_deref(), branch_cursor_id)?;
        if let Some(r) = &branch.union_residuals {
            emit_multi_index_or_residual_filters(
                program,
                t_ctx,
                table_references,
                &r.post_filter_exprs,
                branch_next,
                Some(branch_cursor_id),
                table_cursor_id,
                r.requires_table_cursor,
            )?;
        }
        rowsets.emit_add(program, branch_next);
        program.preassign_label_to_next_insn(branch_next);
        program.emit_insn(Insn::Next {
            cursor_id: branch_cursor_id,
            pc_if_next: branch_loop_start,
            fullscan: false,
            is_index: false,
        });
    } else {
        program.emit_insn(Insn::SeekRowid {
            cursor_id: table_cursor_id,
            src_reg: seek_reg,
            target_pc: next_value_label,
        });
        rowsets.emit_key(program, table, None, table_cursor_id)?;
        if let Some(r) = &branch.union_residuals {
            emit_multi_index_or_residual_filters(
                program,
                t_ctx,
                table_references,
                &r.post_filter_exprs,
                next_value_label,
                None,
                table_cursor_id,
                r.requires_table_cursor,
            )?;
        }
        rowsets.emit_add(program, next_value_label);
    }

    program.preassign_label_to_next_insn(next_value_label);
    program.emit_insn(if goes_back {
        Insn::Prev {
            cursor_id: ephemeral_cursor_id,
            pc_if_prev: outer_loop_start,
            fullscan: false,
            is_index: false,
        }
    } else {
        Insn::Next {
            cursor_id: ephemeral_cursor_id,
            pc_if_next: outer_loop_start,
            fullscan: false,
            is_index: false,
        }
    });
    program.preassign_label_to_next_insn(branch_loop_end);

    Ok(())
}

pub(super) fn emit_multi_index_scan_loop(
    program: &mut ProgramBuilder,
    t_ctx: &mut TranslateCtx,
    table: &JoinedTable,
    table_references: &TableReferences,
    multi_idx_op: &MultiIndexScanOp,
    loop_start: BranchOffset,
    loop_end: BranchOffset,
) -> Result<()> {
    let table_cursor_id = program.resolve_cursor_id(&CursorKey::table(table.internal_id));
    let is_intersection = matches!(multi_idx_op.set_op, SetOperation::Intersection { .. });
    let mut rowsets = MultiIndexRowSets::new(program, table, is_intersection)?;

    for branch in &multi_idx_op.branches {
        rowsets.start_branch(program);
        match &branch.access {
            MultiIndexBranchAccess::Seek { .. } => emit_seek_multi_index_branch(
                program,
                t_ctx,
                table,
                table_references,
                branch,
                table_cursor_id,
                &rowsets,
            )?,
            MultiIndexBranchAccess::InSeek { .. } => emit_in_seek_multi_index_branch(
                program,
                t_ctx,
                table,
                table_references,
                branch,
                table_cursor_id,
                &rowsets,
            )?,
        }
    }

    program.preassign_label_to_next_insn(loop_start);
    rowsets.emit_read(program, loop_end);

    let skip_label = program.allocate_label();
    match rowsets.key {
        RowKey::Rowid(rowid_reg) => {
            program.emit_insn(Insn::SeekRowid {
                cursor_id: table_cursor_id,
                src_reg: rowid_reg,
                target_pc: skip_label,
            });
            let rowid_expr = Expr::RowId {
                database: None,
                table: table.internal_id,
            };
            t_ctx
                .resolver
                .cache_expr_reg(Cow::Owned(rowid_expr), rowid_reg);
        }
        RowKey::PrimaryKey { start_reg, count } => program.emit_insn(Insn::NotFound {
            cursor_id: table_cursor_id,
            target_pc: skip_label,
            record_reg: start_reg,
            num_regs: count,
        }),
    }

    program.preassign_label_to_next_insn(skip_label);
    Ok(())
}

/// The RowSets that collect the rowids of a multi-index scan.
///
/// A union adds the rowids of all branches to one RowSet, and those that no
/// branch before had to a list: SQLite gives the rows of one branch after the
/// other. An intersection
/// has two RowSets. The first branch adds its rowids to one RowSet. Each
/// branch after it adds a rowid to the other RowSet only if the RowSet of the
/// previous branch has the rowid. Then the two RowSets change roles.
struct MultiIndexRowSets {
    /// The registers that get the key of the current row of a branch.
    key: RowKey,
    /// The RowSet that the current branch adds rowids to. After the last
    /// branch, it holds the rowids of the scan.
    write: usize,
    /// For an intersection, the RowSet that is not `write`. From the second
    /// branch on, it holds the rowids of the previous branch. `None` for a
    /// union.
    read: Option<usize>,
    /// The number of branches that started.
    started: usize,
    /// For a union, the table with the rowids in the order in which they come
    /// out, and the register with the place in it that was read last.
    list: Option<(CursorID, usize)>,
    /// For a table without rowid, in place of `write`: the index with the keys
    /// that were added.
    keys: Option<CursorID>,
}

impl MultiIndexRowSets {
    /// Allocates the registers and emits the instructions that make the
    /// RowSets empty.
    fn new(
        program: &mut ProgramBuilder,
        table: &JoinedTable,
        is_intersection: bool,
    ) -> Result<Self> {
        let btree = table.btree().expect("only b-tree tables have indexes");
        let count = if btree.has_rowid {
            1
        } else {
            btree.stored_key_columns().count()
        };
        let key = RowKey::in_registers(&btree, program.alloc_registers(count));
        let write = program.alloc_register();
        let read = is_intersection.then(|| program.alloc_register());
        for rowset_reg in std::iter::once(write).chain(read) {
            program.emit_insn(Insn::Null {
                dest: rowset_reg,
                dest_end: None,
            });
        }
        let keys = match btree.has_rowid {
            true => None,
            false => Some(open_keys(program, &btree)?),
        };
        let list = (!is_intersection).then(|| {
            let columns = (0..count)
                .map(|_| Column::new_default_integer("rowid".to_string(), String::new(), None));
            let table = Arc::new(BTreeTable::new(
                program.ident_rules(),
                0,
                "rowids_of_or".to_string(),
                crate::alloc::vec![],
                columns.collect(),
                BTreeCharacteristics::HAS_ROWID,
                crate::alloc::vec![],
                crate::alloc::vec![],
                crate::alloc::vec![],
                None,
            ));
            let cursor_id = program.alloc_cursor_id(CursorType::BTreeTable(table));
            let place = program.alloc_register();
            program.emit_insn(Insn::OpenEphemeral {
                cursor_id,
                is_table: true,
            });
            program.emit_insn(Insn::Integer {
                value: 0,
                dest: place,
            });
            (cursor_id, place)
        });
        Ok(Self {
            key,
            write,
            read,
            started: 0,
            list,
            keys,
        })
    }

    /// Reads the key of the row that the cursor of a branch is on.
    fn emit_key(
        &self,
        program: &mut ProgramBuilder,
        table: &JoinedTable,
        index: Option<&Index>,
        cursor_id: CursorID,
    ) -> Result<()> {
        match (index, self.key) {
            (Some(index), key) => {
                let btree = table.btree().expect("only b-tree tables have indexes");
                key.emit_read_from_index(program, &btree, index, cursor_id)?;
            }
            (None, RowKey::Rowid(dest)) => program.emit_insn(Insn::RowId { cursor_id, dest }),
            (None, RowKey::PrimaryKey { .. }) => {
                unreachable!("a search for a PRIMARY KEY has the index of it")
            }
        }
        Ok(())
    }

    /// Makes the RowSets ready for the next branch.
    fn start_branch(&mut self, program: &mut ProgramBuilder) {
        if let Some(read) = &mut self.read {
            if self.started > 0 {
                std::mem::swap(read, &mut self.write);
            }
            // The second branch writes to a RowSet that no branch used.
            if self.started > 1 {
                program.emit_insn(Insn::Null {
                    dest: self.write,
                    dest_end: None,
                });
            }
        }
        self.started += 1;
    }

    /// Emits the instructions that add the rowid in `rowid_reg` to the RowSet
    /// of the current branch. From the second branch of an intersection on,
    /// if the RowSet of the previous branch does not have the rowid, the
    /// instructions go to `skip_label` and do not add it.
    fn emit_add(&self, program: &mut ProgramBuilder, skip_label: BranchOffset) {
        if let Some(read) = self.read.filter(|_| self.started > 1) {
            let found_label = program.allocate_label();
            program.emit_insn(Insn::RowSetTest {
                rowset_reg: read,
                pc_if_found: found_label,
                value_reg: self.key.start_reg(),
                batch: -1,
            });
            program.emit_insn(Insn::Goto {
                target_pc: skip_label,
            });
            program.preassign_label_to_next_insn(found_label);
        }
        let start_reg = self.key.start_reg();
        if let Some((cursor_id, _)) = self.list {
            match (self.keys, self.key) {
                (Some(keys), RowKey::PrimaryKey { count, .. }) => program.emit_insn(Insn::Found {
                    cursor_id: keys,
                    target_pc: skip_label,
                    record_reg: start_reg,
                    num_regs: count,
                }),
                _ => program.emit_insn(Insn::RowSetTest {
                    rowset_reg: self.write,
                    pc_if_found: skip_label,
                    value_reg: start_reg,
                    batch: self.started as i32 - 1,
                }),
            }
            let place = program.alloc_registers(2);
            program.emit_insn(Insn::NewRowid {
                cursor: cursor_id,
                rowid_reg: place,
                prev_largest_reg: 0,
            });
            program.emit_insn(Insn::MakeRecord {
                start_reg: to_u32(start_reg),
                count: to_u32(self.count()),
                dest_reg: to_u32(place + 1),
                index_name: None,
                affinity_str: None,
            });
            program.emit_insn(Insn::Insert {
                cursor: cursor_id,
                key_reg: place,
                record_reg: place + 1,
                flag: InsertFlags::new().is_ephemeral_table_insert(),
                table_name: Default::default(),
            });
        }
        if let (Some(keys), RowKey::PrimaryKey { count, .. }) = (self.keys, self.key) {
            let record_reg = program.alloc_register();
            program.emit_insn(Insn::MakeRecord {
                start_reg: to_u32(start_reg),
                count: to_u32(count),
                dest_reg: to_u32(record_reg),
                index_name: None,
                affinity_str: None,
            });
            program.emit_insn(Insn::IdxInsert {
                cursor_id: keys,
                record_reg,
                unpacked_start: Some(start_reg),
                unpacked_count: Some(to_u32(count)),
                flags: IdxInsertFlags::new().no_op_duplicate(),
            });
            return;
        }
        program.emit_insn(Insn::RowSetAdd {
            rowset_reg: self.write,
            value_reg: start_reg,
        });
    }

    fn count(&self) -> usize {
        match self.key {
            RowKey::Rowid(_) => 1,
            RowKey::PrimaryKey { count, .. } => count,
        }
    }

    /// Emits the instruction that moves the next rowid of the scan to
    /// `rowid_reg`, or goes to `pc_if_empty` when no rowid is left.
    fn emit_read(&self, program: &mut ProgramBuilder, pc_if_empty: BranchOffset) {
        if let Some((cursor_id, place)) = self.list {
            program.emit_insn(Insn::AddImm {
                register: place,
                value: 1,
            });
            program.emit_insn(Insn::SeekRowid {
                cursor_id,
                src_reg: place,
                target_pc: pc_if_empty,
            });
            for column in 0..self.count() {
                program.emit_column_or_rowid(cursor_id, column, self.key.start_reg() + column);
            }
            return;
        }
        program.emit_insn(Insn::RowSetRead {
            rowset_reg: self.write,
            pc_if_empty,
            dest_reg: self.key.start_reg(),
        });
    }
}

/// Opens the index for the keys of a table without rowid that a scan has found.
fn open_keys(program: &mut ProgramBuilder, table: &BTreeTable) -> Result<CursorID> {
    let mut columns = crate::alloc::Vec::new();
    for (at, key) in table.stored_key_columns().enumerate() {
        columns.try_push(IndexColumn {
            after_key: false,
            name: String::new(),
            order: key.order,
            nulls_order: None,
            pos_in_table: at,
            collation: key.collation,
            explicit_collation: None,
            default: None,
            expr: None,
        })?;
    }
    let index = Index {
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
    };
    let cursor_id = program.alloc_cursor_id(CursorType::BTreeIndex(Arc::new(index)));
    program.emit_insn(Insn::OpenEphemeral {
        cursor_id,
        is_table: false,
    });
    Ok(cursor_id)
}
