// Derived from SQLite 3.45.1 src/select.c, which is in the public domain:
//   The author disclaims copyright to this source code. In place of a legal
//   notice, here is a blessing: May you do good and not evil. May you find
//   forgiveness for yourself and forgive others. May you share freely, never
//   taking more than you give.
//! Subqueries and views in FROM that become part of the query around them.
//!
//! `SELECT a FROM (SELECT x + y AS a FROM t WHERE z < 100) WHERE a > 5` is
//! `SELECT x + y AS a FROM t WHERE z < 100 AND x + y > 5`. The indexes of `t` help then, and the
//! rows come in the order of that scan. With a LIMIT in the subquery, other rows can come. So this
//! merges what SQLite merges (flattenSubquery()), and leaves what it leaves.

use crate::ast::{self, Expr, TableInternalId};
use crate::schema::Table;
use crate::translate::collate::CollationSeq;
use crate::translate::emitter::Resolver;
use crate::translate::expr::{walk_expr, walk_expr_mut, WalkControl};
use crate::translate::expr_context::ExprContext;
use crate::translate::group_by::can_return_json_subtype;
use crate::translate::plan::{
    ColumnUsedMask, JoinOrderMember, JoinOrigin, JoinType, JoinedTable, NameSource, Operation,
    OuterQueryReference, Plan, Scan, Search, SelectPlan, SubqueryOrigin, SubqueryState,
    TableReferences, WhereTerm, WhereTermOrigin,
};
use crate::util::exprs_are_equivalent;
use crate::vdbe::builder::TableRefIdCounter;
use crate::Result;
use rustc_hash::FxHashMap as HashMap;

use super::{constraints, Optimizable};

/// How large the expressions can be that the merge of a subquery makes. Subqueries in each other
/// that have a column several times multiply them again and again: SQLite takes gigabytes then. Not
/// merged, such a subquery gives the same rows.
const MOST_MERGED: usize = 50_000;

/// Makes a UNION ALL of each query, here and within, that reads one in FROM: one query for each of
/// its parts.
pub(super) fn flatten_unions(
    plan: &mut Plan,
    ids: &mut TableRefIdCounter,
    resolver: &Resolver<'_>,
) -> Result<()> {
    if resolver.typing.has_typer() {
        return Ok(());
    }
    if let Plan::Select(select) = plan {
        merge_subqueries(select, false, resolver)?;
        if let Some(arms) = split(select, ids, resolver)? {
            *plan = compound_of(select, arms);
        }
    }
    if let Plan::CompoundSelect {
        left, right_most, ..
    } = plan
    {
        flatten_arms(left, right_most, ids, resolver)?;
    }
    for select in selects_of_mut(plan) {
        for sub in &mut select.non_from_clause_subqueries {
            if let SubqueryState::Unevaluated {
                plan: Some(plan), ..
            } = &mut sub.state
            {
                flatten_unions(plan, ids, resolver)?;
            }
        }
        for table in select.table_references.joined_tables_mut() {
            if let Table::FromClauseSubquery(sub) = &mut table.table {
                let sub = crate::sync::Arc::make_mut(sub);
                flatten_unions(&mut sub.plan, ids, resolver)?;
            }
        }
    }
    Ok(())
}

/// Does [flatten_unions] for the parts of a compound query. A part that becomes more than one is
/// followed by UNION ALL, so nothing but UNION ALL can be before it.
fn flatten_arms(
    left: &mut Vec<(SelectPlan, ast::CompoundOperator)>,
    right_most: &mut Box<SelectPlan>,
    ids: &mut TableRefIdCounter,
    resolver: &Resolver<'_>,
) -> Result<()> {
    let mut at = 0;
    while at <= left.len() {
        let can_be_split =
            (left[..at].iter()).all(|(_, operator)| *operator == ast::CompoundOperator::UnionAll);
        let arm = left.get_mut(at).map_or(&mut **right_most, |(arm, _)| arm);
        merge_subqueries(arm, true, resolver)?;
        let arms = if can_be_split {
            split(arm, ids, resolver)?
        } else {
            None
        };
        let Some(mut arms) = arms else {
            at += 1;
            continue;
        };
        let last = arms.pop().expect("a compound query has parts");
        let arms = arms.into_iter();
        let arms = arms.map(|arm| (arm, ast::CompoundOperator::UnionAll));
        *left.get_mut(at).map_or(&mut **right_most, |(arm, _)| arm) = last;
        left.splice(at..at, arms);
    }
    Ok(())
}

/// The compound query of `arms`, which `select` was split into.
fn compound_of(select: &mut SelectPlan, mut arms: Vec<SelectPlan>) -> Plan {
    let keys = select.order_by.iter().map(|(expr, order, nulls)| {
        let column = position_of(select, expr).expect("split() has looked at it");
        (column, *order, *nulls, None)
    });
    let keys: Vec<_> = keys.collect();
    let (limit, offset) = (select.limit.take(), select.offset.take());
    let right_most = Box::new(arms.pop().expect("a compound query has parts"));
    let left = arms.into_iter();
    Plan::CompoundSelect {
        left: (left.map(|arm| (arm, ast::CompoundOperator::UnionAll))).collect(),
        right_most,
        limit,
        offset,
        order_by: (!keys.is_empty()).then_some(keys),
    }
}

/// The result column that is `expr`.
fn position_of(select: &SelectPlan, expr: &Expr) -> Option<usize> {
    let mut columns = select.result_columns.iter();
    columns.position(|column| exprs_are_equivalent(&column.expr, expr))
}

/// Returns a query for each part of a UNION ALL that `select` has in FROM, without its ORDER BY
/// and LIMIT. None if it has no such one.
fn split(
    select: &SelectPlan,
    ids: &mut TableRefIdCounter,
    resolver: &Resolver<'_>,
) -> Result<Option<Vec<SelectPlan>>> {
    if is_aggregate(select)
        || select.distinctness.is_distinct()
        || !can_be_merged_into(select)
        || !is_copyable(select)
        || (select.order_by.iter()).any(|(expr, ..)| position_of(select, expr).is_none())
        || select.table_references.has_right_or_full_join()
    {
        return Ok(None);
    }
    for (at, table) in select.joined_tables().iter().enumerate() {
        let Table::FromClauseSubquery(sub) = &table.table else {
            continue;
        };
        let join = table.join_info.as_ref();
        if sub.requires_table_materialization()
            || join.is_some_and(|join| join.join_type != JoinType::Inner || join.lateral)
            || !is_mergeable_union(select, table.internal_id, &sub.plan, resolver)?
        {
            continue;
        }
        let mut arms = Vec::new();
        for arm in selects_of(&sub.plan) {
            let mut copy = select.clone();
            copy.has_reduced_joins = false;
            copy.order_by.clear();
            copy.limit = None;
            copy.offset = None;
            let mut new_ids = HashMap::default();
            add_new_ids(&copy, ids, &mut new_ids, resolver);
            set_ids(&mut copy, &new_ids);
            let tables = copy.table_references.joined_tables_mut();
            let Table::FromClauseSubquery(own) = &mut tables[at].table else {
                unreachable!("it is a copy");
            };
            let own = crate::sync::Arc::make_mut(own);
            own.cte = None;
            // (The ids of the part stay as they are.)
            *own.plan = Plan::Select(Box::new(arm.clone()));
            if !flatten(&mut copy, at, true, resolver)? {
                return Ok(None);
            }
            arms.push(copy);
        }
        return Ok(Some(arms));
    }
    Ok(None)
}

/// Whether a query is a UNION ALL whose parts can be merged into the query around it.
fn is_mergeable_union(
    select: &SelectPlan,
    id: TableInternalId,
    sub: &Plan,
    resolver: &Resolver<'_>,
) -> Result<bool> {
    let Plan::CompoundSelect {
        left,
        limit: None,
        offset: None,
        order_by: None,
        ..
    } = sub
    else {
        return Ok(false);
    };
    let arms = selects_of(sub);
    if !(left.iter()).all(|(_, operator)| *operator == ast::CompoundOperator::UnionAll)
        || !arms
            .iter()
            .all(|arm| can_be_merged(arm) && arm.limit.is_none())
    {
        return Ok(false);
    }
    // Each column has one affinity in all parts, and one collation if that matters.
    let is_compared = |column| {
        let is_it = |expr: &Expr| matches!(expr, Expr::Column { table, column: own, .. } if *table == id && *own == column);
        let mut values = select.result_columns.iter().filter(|own| !is_it(&own.expr));
        let mut is_used = values.any(|own| Uses::of_expr(&own.expr, id).columns.contains(&column));
        for term in &select.where_clause {
            is_used |= Uses::of_expr(&term.expr, id).columns.contains(&column);
        }
        for plan in plans_within(select) {
            let mut uses = Uses::default();
            uses.add_plan(plan, id);
            is_used |= uses.columns.contains(&column);
        }
        is_used
    };
    for column in 0..arms[0].result_columns.len() {
        let mut first = None;
        for arm in &arms {
            let expr = &arm.result_columns[column].expr;
            let context = ExprContext::new(Some(&arm.table_references), resolver);
            let affinity = crate::translate::expr::get_expr_affinity(expr, &context);
            let collation = context.expr_collation(expr)?;
            let (first, other) = first.get_or_insert_with(|| (affinity, collation.clone()));
            if *first != affinity || (*other != collation && is_compared(column)) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Whether a query can be there twice.
fn is_copyable(select: &SelectPlan) -> bool {
    select.window.is_none()
        && select
            .non_from_clause_subqueries
            .iter()
            .all(|sub| matches!(sub.state, SubqueryState::Unevaluated { plan: Some(_) }))
        && select
            .joined_tables()
            .iter()
            .all(|table| match &table.table {
                Table::FromClauseSubquery(sub) => {
                    !matches!(&*sub.plan, Plan::RecursiveCte(_))
                        && selects_of(&sub.plan).into_iter().all(is_copyable)
                }
                Table::BTree(_) | Table::Virtual(_) => true,
                Table::RecursiveCteInput(_) => false,
            })
}

/// Gives each table of a query, and of the queries in its FROM clause, a new id. The subqueries in
/// expressions get one too, but their tables keep theirs: the copies run one after another.
fn add_new_ids(
    select: &SelectPlan,
    ids: &mut TableRefIdCounter,
    new_ids: &mut HashMap<TableInternalId, TableInternalId>,
    resolver: &Resolver<'_>,
) {
    for sub in &select.non_from_clause_subqueries {
        let id = ids.next();
        new_ids.insert(sub.internal_id, id);
        if let Some(affinities) = resolver.subqueries.row_value(sub.internal_id) {
            resolver.subqueries.insert_row_value(id, affinities);
        }
    }
    for table in select.joined_tables() {
        new_ids.insert(table.internal_id, ids.next());
        if let Table::FromClauseSubquery(sub) = &table.table {
            for select in selects_of(&sub.plan) {
                add_new_ids(select, ids, new_ids, resolver);
            }
        }
    }
}

fn set_ids(select: &mut SelectPlan, new_ids: &HashMap<TableInternalId, TableInternalId>) {
    let set = |id: &mut TableInternalId| {
        if let Some(new) = new_ids.get(id) {
            *id = *new;
        }
    };
    for_each_expr_mut(select, &mut |expr| {
        let _ = walk_expr_mut(expr, &mut |expr| {
            if let Expr::Column { table, .. }
            | Expr::RowId { table, .. }
            | Expr::SubqueryResult {
                subquery_id: table, ..
            } = expr
            {
                set(table);
            }
            Ok(WalkControl::Continue)
        });
    });
    for term in &mut select.where_clause {
        if let WhereTermOrigin::Join(origin) | WhereTermOrigin::TableFunction(origin) =
            &mut term.origin
        {
            let (JoinOrigin::Inner(id) | JoinOrigin::Outer(id)) = origin;
            set(id);
        }
    }
    for member in &mut select.join_order {
        set(&mut member.table_id);
    }
    for reference in select.table_references.outer_query_refs_mut() {
        set(&mut reference.internal_id);
    }
    for sub in &mut select.non_from_clause_subqueries {
        let own = sub.internal_id;
        set(&mut sub.internal_id);
        if let Some(affinity) = select.table_references.scalar_subquery_affinity(own) {
            let tables = &mut select.table_references;
            tables.add_scalar_subquery_affinity(sub.internal_id, affinity);
        }
        sub.same_query = None;
        if let SubqueryState::Unevaluated {
            plan: Some(plan), ..
        } = &mut sub.state
        {
            for select in selects_of_mut(plan) {
                set_ids(select, new_ids);
            }
        }
    }
    for table in select.table_references.joined_tables_mut() {
        set(&mut table.internal_id);
        if let Table::FromClauseSubquery(sub) = &mut table.table {
            let sub = crate::sync::Arc::make_mut(sub);
            for select in selects_of_mut(&mut sub.plan) {
                set_ids(select, new_ids);
            }
        }
    }
}

fn selects_of_mut(plan: &mut Plan) -> Vec<&mut SelectPlan> {
    match plan {
        Plan::Select(plan) => vec![plan],
        Plan::CompoundSelect {
            left, right_most, ..
        } => {
            let left = left.iter_mut().map(|(plan, _)| plan);
            left.chain([right_most.as_mut()]).collect()
        }
        Plan::RecursiveCte(cte) => {
            let mut all = selects_of_mut(&mut cte.initial_query);
            all.extend(selects_of_mut(&mut cte.recursive_query));
            all
        }
        Plan::Delete(_) | Plan::Update(_) => Vec::new(),
    }
}

/// Merges the subqueries in FROM of `plan` into it, and puts its conditions into those that stay.
/// `is_arm` says whether it is a part of a compound query.
pub(super) fn flatten_subqueries(
    plan: &mut SelectPlan,
    is_arm: bool,
    resolver: &Resolver<'_>,
) -> Result<()> {
    if resolver.typing.has_typer() {
        return Ok(());
    }
    merge_subqueries(plan, is_arm, resolver)?;
    for at in 0..plan.joined_tables().len() {
        push_terms_down(plan, at, resolver)?;
        drop_unused_values(plan, at);
    }
    Ok(())
}

fn merge_subqueries(plan: &mut SelectPlan, is_arm: bool, resolver: &Resolver<'_>) -> Result<()> {
    if std::mem::replace(&mut plan.has_reduced_joins, true) {
        return Ok(());
    }
    let mut at = 0;
    while at < plan.joined_tables().len() {
        // (A LEFT JOIN that gives the same rows as a JOIN is one from here on.)
        super::reduce_outer_join(
            &mut plan.where_clause,
            &mut plan.table_references,
            at,
            resolver,
        );
        drop_order_without_use(plan, at);
        if flatten(plan, at, is_arm, resolver)? {
            at = 0;
        } else {
            at += 1;
        }
    }
    Ok(())
}

/// Removes the tables of LEFT JOINs that no result depends on (whereOmitNoopJoin()): the query
/// reads nothing of them, and each row finds at most one in them, or the query is DISTINCT. The
/// query has its plan already: as in SQLite, such a table counts for the order of the others.
pub(super) fn omit_joins_without_effect(plan: &mut SelectPlan) -> Result<()> {
    let is_hash_join = |table: &JoinedTable| {
        matches!(
            table.op,
            Operation::HashJoin(_) | Operation::MultiIndexScan(_)
        )
    };
    if is_aggregate(plan)
        || plan.window.is_some()
        || !plan.values.is_empty()
        || plan.distinctness.is_distinct_on()
        || plan.joined_tables().iter().any(is_hash_join)
        || !plan.joined_tables().iter().any(is_left_joined)
        || plan.table_references.has_right_or_full_join()
    {
        return Ok(());
    }
    let mut omitted: Vec<TableInternalId> = Vec::new();
    for member in plan.join_order[1..].iter().rev() {
        let table = &plan.joined_tables()[member.original_idx];
        if is_left_joined(table)
            && (plan.distinctness.is_distinct() || finds_one_row(table))
            && !is_read_outside_of_join(plan, table.internal_id)
        {
            omitted.push(table.internal_id);
        }
    }
    if omitted.is_empty() {
        return Ok(());
    }
    let mut dropped = Vec::new();
    plan.where_clause.retain(|term| {
        let is_dropped = omitted.iter().any(|id| is_of_join(term, *id));
        if is_dropped {
            dropped.extend(subqueries_of(&term.expr));
        }
        !is_dropped
    });
    // (Another subquery with the same text can use the result of this one.)
    let others = plan.non_from_clause_subqueries.iter();
    let others = others.filter(|subquery| !dropped.contains(&subquery.internal_id));
    let used: Vec<_> = others.filter_map(|subquery| subquery.same_query).collect();
    plan.non_from_clause_subqueries.retain(|subquery| {
        !dropped.contains(&subquery.internal_id) || used.contains(&subquery.internal_id)
    });
    for id in omitted {
        let all = plan.table_references.joined_tables_mut();
        let at = all.iter().position(|table| table.internal_id == id);
        let at = at.expect("the table is in the query");
        all.remove(at);
        plan.join_order.retain(|member| member.original_idx != at);
        for member in plan.join_order.iter_mut() {
            member.original_idx -= usize::from(member.original_idx > at);
        }
    }
    if !plan.non_from_clause_subqueries.is_empty() {
        crate::translate::subquery::assign_select_subquery_eval_phases(plan)?;
    }
    Ok(())
}

fn is_left_joined(table: &JoinedTable) -> bool {
    (table.join_info.as_ref()).is_some_and(|join| join.join_type == JoinType::LeftOuter)
}

/// Whether the condition is of the ON of the LEFT JOIN with this table.
fn is_of_join(term: &WhereTerm, id: TableInternalId) -> bool {
    matches!(term.origin, WhereTermOrigin::Join(JoinOrigin::Outer(own)) if own == id)
}

fn subqueries_of(expr: &Expr) -> Vec<TableInternalId> {
    let mut all = Vec::new();
    let _ = walk_expr(expr, &mut |expr| {
        if let Expr::SubqueryResult { subquery_id, .. } = expr {
            all.push(*subquery_id);
        }
        Ok(WalkControl::Continue)
    });
    all
}

/// Whether the query reads the table `id` outside of the conditions of its own join. (Those of
/// another join that is omitted count too.)
fn is_read_outside_of_join(plan: &SelectPlan, id: TableInternalId) -> bool {
    let reads = |expr: &Expr| {
        let uses = Uses::of_expr(expr, id);
        uses.has_rowid || !uses.columns.is_empty()
    };
    let own = plan.where_clause.iter().filter(|term| is_of_join(term, id));
    let own: Vec<_> = own.flat_map(|term| subqueries_of(&term.expr)).collect();
    let others = plan.non_from_clause_subqueries.iter();
    let others = others.filter(|subquery| !own.contains(&subquery.internal_id));
    let others = others.filter_map(|subquery| match &subquery.state {
        SubqueryState::Unevaluated { plan } => plan.as_deref(),
        SubqueryState::Evaluated { .. } => None,
    });
    let from = plan.joined_tables().iter();
    let from = from.filter_map(|table| match &table.table {
        Table::FromClauseSubquery(sub) => Some(&*sub.plan),
        _ => None,
    });
    plan.result_columns.iter().any(|column| reads(&column.expr))
        || plan.order_by.iter().any(|(expr, ..)| reads(expr))
        || (plan.where_clause.iter()).any(|term| !is_of_join(term, id) && reads(&term.expr))
        || others.chain(from).any(|within| {
            let mut uses = Uses::default();
            uses.add_plan(within, id);
            uses.has_rowid || uses.is_in_window || !uses.columns.is_empty()
        })
}

/// Whether the search in `table` finds at most one row (WHERE_ONEROW): with its rowid, or with all
/// columns of a UNIQUE index.
fn finds_one_row(table: &JoinedTable) -> bool {
    let (index, seek) = match &table.op {
        Operation::Search(Search::RowidEq { .. }) => return true,
        Operation::Search(Search::Seek { index, seek_def }) => (index, seek_def),
        _ => return false,
    };
    let Some(own) = table.table.btree() else {
        return false;
    };
    let is_equal = |key_len: usize| {
        seek.prefix.len() >= key_len
            && (0..key_len)
                .all(|at| !seek.is_in_key_component(at) && !seek.is_null_matching_key_component(at))
    };
    let Some(index) = index else {
        return own.has_rowid && is_equal(1);
    };
    if !own.has_rowid && index.root_page == own.root_page {
        // (The table itself, with its PRIMARY KEY.)
        return is_equal(own.stored_key_columns().count());
    }
    let key = &index.columns;
    index.unique
        && !index.ephemeral
        && is_equal(key.len())
        // (A UNIQUE of several columns can have rows with NULL twice.)
        && (key.len() == 1
            || (key.iter())
                .all(|key| key.expr.is_none() && own.columns()[key.pos_in_table].notnull()))
}

/// Removes the ORDER BY of a subquery if the query sorts anew, or joins it.
fn drop_order_without_use(plan: &mut SelectPlan, at: usize) {
    let is_join = plan.joined_tables().len() > 1;
    let has_order = !plan.order_by.is_empty();
    // (The subquery of a window function gives the rows of each partition after each other.)
    let needs_order = needs_ordered_rows(plan) || plan.window.is_some();
    let Some(sub) = subquery_mut(plan, at) else {
        return;
    };
    let is_used = (!has_order && !is_join) || needs_order || needs_ordered_rows(sub);
    if !is_used && sub.limit.is_none() && !sub.distinctness.is_distinct_on() {
        sub.order_by.clear();
    }
}

/// Whether the result has a function that gives something else for another order of the rows
/// (SF_OrderByReqd).
fn needs_ordered_rows(plan: &SelectPlan) -> bool {
    use crate::function::AggFunc;
    plan.aggregates.iter().any(|aggregate| {
        !matches!(
            aggregate.func,
            AggFunc::Count | AggFunc::Count0 | AggFunc::Min | AggFunc::Max
        )
    })
}

fn subquery(plan: &SelectPlan, at: usize) -> Option<&SelectPlan> {
    let Table::FromClauseSubquery(subquery) = &plan.joined_tables()[at].table else {
        return None;
    };
    match subquery.plan.as_ref() {
        Plan::Select(sub) if !subquery.materialize_hint() => Some(sub),
        _ => None,
    }
}

fn subquery_mut(plan: &mut SelectPlan, at: usize) -> Option<&mut SelectPlan> {
    subquery(plan, at)?;
    let Table::FromClauseSubquery(subquery) =
        &mut plan.table_references.joined_tables_mut()[at].table
    else {
        return None;
    };
    match crate::sync::Arc::make_mut(subquery).plan.as_mut() {
        Plan::Select(sub) => Some(sub),
        _ => None,
    }
}

fn is_aggregate(plan: &SelectPlan) -> bool {
    !plan.aggregates.is_empty() || plan.group_by.is_some()
}

/// flattenSubquery(). Returns whether the subquery was merged.
fn flatten(
    plan: &mut SelectPlan,
    at: usize,
    is_arm: bool,
    resolver: &Resolver<'_>,
) -> Result<bool> {
    let Some(sub) = subquery(plan, at) else {
        return Ok(false);
    };
    let join = plan.joined_tables()[at].join_info.as_ref();
    let is_outer = join.is_some_and(|join| join.join_type == JoinType::LeftOuter);
    let is_plain_join = matches!(
        join.map(|join| join.join_type),
        None | Some(JoinType::Inner | JoinType::LeftOuter)
    );
    let is_join = plan.joined_tables().len() > 1;
    let is_distinct = plan.distinctness.is_distinct();
    let stands_for_table = matches!(
        &plan.joined_tables()[at].table,
        Table::FromClauseSubquery(sub) if sub.stands_for_table
    );
    if !can_be_merged(sub)
        || (stands_for_table && is_join)
        || !can_be_merged_into(plan)
        || !is_plain_join
        || join.is_some_and(|join| join.lateral)
        || plan.table_references.has_right_or_full_join()
    {
        return Ok(false);
    }
    if sub.limit.is_some()
        && (plan.limit.is_some()
            || plan.offset.is_some()
            || is_arm
            || is_join
            || is_aggregate(plan)
            || !plan.where_clause.is_empty()
            || is_distinct)
    {
        return Ok(false);
    }
    if !sub.order_by.is_empty() && (!plan.order_by.is_empty() || is_aggregate(plan)) {
        return Ok(false);
    }
    // (As it runs as a coroutine, the functions of the result are called for sorted rows.)
    let is_simple = |expr: &Expr| {
        !crate::translate::expr::expr_references_any_subquery(expr) && !has_function_call(expr)
    };
    if !sub.order_by.is_empty()
        && at == 0
        && !is_join
        && !plan
            .result_columns
            .iter()
            .all(|column| is_simple(&column.expr))
    {
        return Ok(false);
    }
    if is_outer
        && (sub.joined_tables().len() > 1
            || matches!(sub.joined_tables()[0].table, Table::Virtual(_))
            || is_distinct)
    {
        return Ok(false);
    }
    let id = plan.joined_tables()[at].internal_id;
    let Some(columns) = values_of_columns(plan, at, id, is_outer, resolver)? else {
        return Ok(false);
    };
    if size_of_merged(plan, id, &columns) > MOST_MERGED {
        return Ok(false);
    }
    let has_value =
        |column: usize| !matches!(columns[column], Expr::Column { .. } | Expr::RowId { .. });
    name_collations(plan, id, &has_value, resolver)?;
    if is_outer {
        drop_settled_null_tests(plan, at);
    }
    merge(plan, at, id, is_outer, &columns)?;
    Ok(true)
}

/// How many parts the expressions have that come in place of the columns of a subquery.
fn size_of_merged(plan: &SelectPlan, id: TableInternalId, columns: &[Expr]) -> usize {
    let sizes: Vec<usize> = columns.iter().map(size_of_expr).collect();
    let used = Uses::of(plan, id).columns;
    used.iter().map(|column| sizes[*column]).sum()
}

fn size_of_expr(expr: &Expr) -> usize {
    let mut size = 0;
    let _ = walk_expr(expr, &mut |_| {
        size += 1;
        Ok(WalkControl::Continue)
    });
    size
}

/// Takes the tests for NOT NULL of columns that are NOT NULL out of the subquery. As conditions of
/// a LEFT JOIN they would read these columns.
fn drop_settled_null_tests(plan: &mut SelectPlan, at: usize) {
    let Some(sub) = subquery_mut(plan, at) else {
        return;
    };
    let Table::BTree(own) = &sub.joined_tables()[0].table else {
        return;
    };
    let own = own.clone();
    sub.where_clause
        .retain(|term| match constraints::null_test(&term.expr) {
            Some((Expr::Column { column, .. }, false)) => !own.columns()[*column].notnull(),
            _ => true,
        });
}

/// Whether a subquery can be merged as far as that depends on itself.
fn can_be_merged(sub: &SelectPlan) -> bool {
    let is_plain = |table: &JoinedTable| {
        matches!(
            table.table,
            Table::BTree(_) | Table::Virtual(_) | Table::FromClauseSubquery(_)
        ) && table.row_filter.is_none()
            && table.join_info.as_ref().is_none_or(|join| {
                matches!(join.join_type, JoinType::Inner | JoinType::LeftOuter) && !join.lateral
            })
    };
    !is_aggregate(sub)
        && !sub.distinctness.is_distinct()
        && sub.window.is_none()
        && sub.offset.is_none()
        && sub.values.is_empty()
        && !sub.joined_tables().is_empty()
        && sub.joined_tables().iter().all(is_plain)
        // Those in values would run for other rows.
        && sub.non_from_clause_subqueries.iter().all(|sub| {
            sub.origin == SubqueryOrigin::SelectWhere
                && matches!(sub.state, SubqueryState::Unevaluated { plan: Some(_) })
        })
        && sub.codegen_error.is_none()
}

fn can_be_merged_into(plan: &SelectPlan) -> bool {
    plan.window.is_none() && plan.values.is_empty() && plan.codegen_error.is_none()
}

fn has_function_call(expr: &Expr) -> bool {
    let mut has_one = false;
    let _ = walk_expr(expr, &mut |expr| {
        has_one |= matches!(
            expr,
            Expr::FunctionCall { .. } | Expr::FunctionCallStar { .. }
        );
        Ok(WalkControl::Continue)
    });
    has_one
}

/// What stands for each column of the subquery. None if one of those can't.
fn values_of_columns(
    plan: &SelectPlan,
    at: usize,
    id: TableInternalId,
    is_outer: bool,
    resolver: &Resolver<'_>,
) -> Result<Option<Vec<Expr>>> {
    let Some(sub) = subquery(plan, at) else {
        return Ok(None);
    };
    let used = Uses::of(plan, id);
    let mut is_there = false;
    for table in sub.joined_tables() {
        // (A query that is there twice was copied with its tables.)
        is_there |= plan
            .table_references
            .find_table_by_internal_id(table.internal_id)
            .is_some();
    }
    let is_known = |reference: &OuterQueryReference| {
        !reference.is_used()
            || plan
                .table_references
                .find_table_by_internal_id(reference.internal_id)
                .is_some()
    };
    let mut outside = sub.table_references.outer_query_refs().iter();
    if used.has_rowid || used.is_in_window || is_there || !outside.all(is_known) {
        return Ok(None);
    }
    let context = ExprContext::new(Some(&sub.table_references), resolver);
    let mut values = Vec::with_capacity(sub.result_columns.len());
    for (at, column) in sub.result_columns.iter().enumerate() {
        let is_column = matches!(column.expr, Expr::Column { .. } | Expr::RowId { .. });
        if is_column || !used.columns.contains(&at) {
            values.push(column.expr.clone());
            continue;
        }
        if can_return_json_subtype(&column.expr) && is_read_by_json_function(plan, id, at) {
            // (SQLite has OP_ClrSubtype for that: a value out of a subquery is only a text.)
            return Ok(None);
        }
        let collation = context.expr_collation(&column.expr)?;
        // It keeps its collation, without that being one that the query names. No expression can
        // say that, except for BINARY: see name_collations().
        if collation != CollationSeq::BINARY && is_compared_by_collation(plan, id, at, resolver) {
            return Ok(None);
        }
        if !is_outer {
            values.push(column.expr.clone());
            continue;
        }
        let Some(row) = column_of_any_row(&sub.joined_tables()[0]) else {
            return Ok(None);
        };
        values.push(null_without_row(row, &column.expr));
    }
    Ok(Some(values))
}

/// Something that is never NULL in a row of `table`.
fn column_of_any_row(table: &JoinedTable) -> Option<Expr> {
    let btree = table.table.btree()?;
    if btree.has_rowid {
        return Some(Expr::RowId {
            database: None,
            table: table.internal_id,
        });
    }
    let (key, _) = btree.primary_key_columns.first()?;
    Some(Expr::Column {
        database: None,
        table: table.internal_id,
        column: btree.get_column(key)?.0,
        is_rowid_alias: false,
    })
}

/// `value`, or NULL for the NULL row of an outer join (TK_IF_NULL_ROW).
fn null_without_row(rowid: Expr, value: &Expr) -> Expr {
    let null = || Box::new(Expr::Literal(ast::Literal::Null));
    Expr::Case {
        base: None,
        when_then_pairs: vec![(Box::new(Expr::IsNull(Box::new(rowid))), null())],
        else_expr: Some(Box::new(value.clone())),
    }
}

/// What `expr` compares with each other, or may compare, by a collation.
fn compared(expr: &Expr) -> Vec<&Expr> {
    match expr {
        Expr::Binary(left, operator, right) if operator.is_comparison() => vec![left, right],
        Expr::Between {
            lhs, start, end, ..
        } => vec![lhs, start, end],
        Expr::InList { lhs, rhs, .. } => {
            let rhs = rhs.iter().map(|value| &**value);
            std::iter::once(&**lhs).chain(rhs).collect()
        }
        Expr::Case {
            base: Some(base),
            when_then_pairs,
            ..
        } => {
            let when = when_then_pairs.iter().map(|(when, _)| &**when);
            std::iter::once(&**base).chain(when).collect()
        }
        Expr::FunctionCall { args, .. } => args.iter().map(|arg| &**arg).collect(),
        _ => Vec::new(),
    }
}

/// Whether the column `at` of the table `id` is compared with something that isn't constant.
fn is_compared_by_collation(
    plan: &SelectPlan,
    id: TableInternalId,
    at: usize,
    resolver: &Resolver<'_>,
) -> bool {
    let is_it = |expr: &Expr| matches!(without_plus(expr), Expr::Column { table, column, .. } if *table == id && *column == at);
    let mut is_compared = false;
    for_each_expr(plan, &mut |expr| {
        let _ = walk_expr(expr, &mut |expr| {
            if let Expr::InSelect { lhs, .. } | Expr::SubqueryResult { lhs: Some(lhs), .. } = expr {
                is_compared |= is_it(lhs);
            }
            let operands = match expr {
                Expr::InList { .. } => Vec::new(),
                expr => compared(expr),
            };
            is_compared |= operands.iter().any(|operand| is_it(operand))
                && operands
                    .iter()
                    .any(|operand| !is_it(operand) && !operand.is_constant(resolver));
            Ok(WalkControl::Continue)
        });
    });
    let mut within = plans_within(plan).flat_map(selects_of);
    is_compared || within.any(|plan| is_compared_by_collation(plan, id, at, resolver))
}

/// Whether a function that tells JSON from other texts reads the column `at` of the table `id`.
fn is_read_by_json_function(plan: &SelectPlan, id: TableInternalId, at: usize) -> bool {
    let mut is_read = false;
    for_each_expr(plan, &mut |expr| {
        is_read |= is_read_by_json_function_in(expr, id, at);
    });
    let mut within = plans_within(plan).flat_map(selects_of);
    is_read || within.any(|plan| is_read_by_json_function(plan, id, at))
}

fn is_read_by_json_function_in(expr: &Expr, id: TableInternalId, at: usize) -> bool {
    let is_it = |expr: &Expr| matches!(expr, Expr::Column { table, column, .. } if *table == id && *column == at);
    let mut is_read = false;
    let _ = walk_expr(expr, &mut |expr| {
        if let Expr::FunctionCall { name, args, .. } = expr {
            let name = name.as_str();
            let starts = name.get(..4).unwrap_or(name);
            if starts.eq_ignore_ascii_case("json") || name.eq_ignore_ascii_case("subtype") {
                for arg in args {
                    let _ = walk_expr(arg, &mut |expr| {
                        is_read |= is_it(expr);
                        Ok(WalkControl::Continue)
                    });
                }
            }
        }
        Ok(WalkControl::Continue)
    });
    is_read
}

/// Names BINARY as the collation of each column of the table `id` for which `has_value`, where a
/// comparison would take another one if the value of the column stood in its place. A column
/// decides over what is at its right, a value doesn't.
fn name_collations(
    plan: &mut SelectPlan,
    id: TableInternalId,
    has_value: &dyn Fn(usize) -> bool,
    resolver: &Resolver<'_>,
) -> Result<()> {
    let is_it = |expr: &Expr| matches!(without_plus(expr), Expr::Column { table, column, .. } if *table == id && has_value(*column));
    let tables = plan.table_references.clone();
    let context = ExprContext::new(Some(&tables), resolver);
    let name = |expr: &mut Expr| {
        let binary = ast::Name::exact(CollationSeq::BINARY.to_string());
        *expr = Expr::collate(expr.clone(), binary);
    };
    // Whether `right` has a collation that it doesn't name.
    let has_own = |right: &Expr| -> Result<bool> {
        Ok(!names_one(right) && context.expr_collation(right)? != CollationSeq::BINARY)
    };
    let mut result = Ok(());
    for_each_expr_mut(plan, &mut |expr| {
        let walked = walk_expr_mut(expr, &mut |expr| {
            match expr {
                Expr::Binary(left, operator, right) if operator.is_comparison() => {
                    if is_it(left) && has_own(right)? {
                        name(left);
                    }
                }
                Expr::Between {
                    lhs, start, end, ..
                } => {
                    if is_it(lhs) && (has_own(start)? || has_own(end)?) {
                        name(lhs);
                    }
                }
                Expr::InSelect { lhs, .. } | Expr::SubqueryResult { lhs: Some(lhs), .. } => {
                    if is_it(lhs) {
                        name(lhs);
                    }
                }
                Expr::Case {
                    base: Some(base),
                    when_then_pairs,
                    ..
                } => {
                    if is_it(base) {
                        for (when, _) in when_then_pairs {
                            if has_own(when)? {
                                name(base);
                                break;
                            }
                        }
                    }
                }
                Expr::FunctionCall { args, .. } if args.len() > 1 => {
                    if is_it(&args[0]) {
                        for at in 1..args.len() {
                            if has_own(&args[at])? {
                                name(&mut args[0]);
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
            Ok(WalkControl::Continue)
        });
        if let Err(error) = walked {
            result = Err(error);
        }
    });
    result?;
    for within in plans_within_mut(plan) {
        for plan in selects_of_mut(within) {
            name_collations(plan, id, has_value, resolver)?;
        }
    }
    Ok(())
}

/// Whether there is a COLLATE in `expr`.
fn names_one(expr: &Expr) -> bool {
    let mut names_one = false;
    let _ = walk_expr(expr, &mut |expr| {
        names_one |= matches!(expr, Expr::Collate(..));
        Ok(WalkControl::Continue)
    });
    names_one
}

/// What is in parentheses, or behind a `+`.
fn without_plus(expr: &Expr) -> &Expr {
    match expr {
        Expr::Unary(ast::UnaryOperator::Positive, inner) => without_plus(inner),
        Expr::Parenthesized(all) if all.len() == 1 => without_plus(&all[0]),
        expr => expr,
    }
}

/// The SELECTs that a query is made of.
fn selects_of(plan: &Plan) -> Vec<&SelectPlan> {
    match plan {
        Plan::Select(plan) => vec![plan],
        Plan::CompoundSelect {
            left, right_most, ..
        } => {
            let left = left.iter().map(|(plan, _)| plan);
            left.chain([right_most.as_ref()]).collect()
        }
        Plan::RecursiveCte(cte) => {
            let mut all = selects_of(&cte.initial_query);
            all.extend(selects_of(&cte.recursive_query));
            all
        }
        Plan::Delete(_) | Plan::Update(_) => Vec::new(),
    }
}

/// Which columns of a table a query has somewhere.
#[derive(Default)]
struct Uses {
    columns: Vec<usize>,
    has_rowid: bool,
    /// A window of a subquery isn't looked into.
    is_in_window: bool,
}

impl Uses {
    fn of(plan: &SelectPlan, id: TableInternalId) -> Self {
        let mut uses = Self::default();
        uses.add_select(plan, id);
        uses
    }

    fn of_expr(expr: &Expr, id: TableInternalId) -> Self {
        let mut uses = Self::default();
        uses.add_expr(expr, id);
        uses
    }

    fn add_expr(&mut self, expr: &Expr, id: TableInternalId) {
        let _ = walk_expr(expr, &mut |expr| {
            match expr {
                Expr::Column { table, column, .. } if *table == id => {
                    self.columns.push(*column);
                }
                Expr::RowId { table, .. } if *table == id => self.has_rowid = true,
                _ => {}
            }
            Ok(WalkControl::Continue)
        });
    }

    fn add_plan(&mut self, plan: &Plan, id: TableInternalId) {
        for plan in selects_of(plan) {
            self.add_select(plan, id);
        }
    }

    fn add_select(&mut self, plan: &SelectPlan, id: TableInternalId) {
        for_each_expr(plan, &mut |expr| self.add_expr(expr, id));
        let mut outside = plan.table_references.outer_query_refs().iter();
        let reads_it = outside.any(|own| own.internal_id == id && own.is_used())
            || (plan.joined_tables().iter()).any(|own| own.internal_id == id);
        self.is_in_window |= reads_it && plan.window.is_some();
        for plan in plans_within(plan) {
            self.add_plan(plan, id);
        }
    }
}

/// The queries in a query: those of its expressions, and those of its FROM clause.
fn plans_within(plan: &SelectPlan) -> impl Iterator<Item = &Plan> {
    let of_exprs = plan.non_from_clause_subqueries.iter().filter_map(|sub| {
        let SubqueryState::Unevaluated { plan, .. } = &sub.state else {
            return None;
        };
        plan.as_deref()
    });
    let of_from = plan.joined_tables().iter().filter_map(|table| {
        let Table::FromClauseSubquery(sub) = &table.table else {
            return None;
        };
        Some(&*sub.plan)
    });
    of_exprs.chain(of_from)
}

fn plans_within_mut(plan: &mut SelectPlan) -> impl Iterator<Item = &mut Plan> {
    let of_exprs = (plan.non_from_clause_subqueries.iter_mut()).filter_map(|sub| {
        let SubqueryState::Unevaluated { plan, .. } = &mut sub.state else {
            return None;
        };
        plan.as_deref_mut()
    });
    let tables = plan.table_references.joined_tables_mut();
    let of_from = tables.iter_mut().filter_map(|table| {
        let Table::FromClauseSubquery(sub) = &mut table.table else {
            return None;
        };
        Some(&mut *crate::sync::Arc::make_mut(sub).plan)
    });
    of_exprs.chain(of_from)
}

fn for_each_expr(plan: &SelectPlan, visit: &mut dyn FnMut(&Expr)) {
    plan.result_columns.iter().for_each(|c| visit(&c.expr));
    plan.where_clause.iter().for_each(|term| visit(&term.expr));
    if let Some(group) = &plan.group_by {
        group.exprs.iter().for_each(&mut *visit);
        group.having.iter().flatten().for_each(&mut *visit);
        group.exprs_saved_for_output.iter().for_each(&mut *visit);
    }
    plan.order_by.iter().for_each(|(expr, ..)| visit(expr));
    for aggregate in &plan.aggregates {
        aggregate.args.iter().for_each(&mut *visit);
        visit(&aggregate.original_expr);
        aggregate.filter_expr.iter().for_each(|expr| visit(expr));
    }
    plan.limit.iter().for_each(|expr| visit(expr));
    plan.offset.iter().for_each(|expr| visit(expr));
    plan.values.iter().flatten().for_each(|expr| visit(expr));
    for table in plan.joined_tables() {
        if let Operation::Scan(Scan::VirtualTable { constraints, .. }) = &table.op {
            constraints.iter().for_each(&mut *visit);
        }
    }
}

fn for_each_expr_mut(plan: &mut SelectPlan, visit: &mut dyn FnMut(&mut Expr)) {
    (plan.result_columns.iter_mut()).for_each(|c| visit(&mut c.expr));
    (plan.where_clause.iter_mut()).for_each(|term| visit(&mut term.expr));
    if let Some(group) = &mut plan.group_by {
        group.exprs.iter_mut().for_each(&mut *visit);
        group.having.iter_mut().flatten().for_each(&mut *visit);
        (group.exprs_saved_for_output.iter_mut()).for_each(&mut *visit);
    }
    plan.order_by.iter_mut().for_each(|(expr, ..)| visit(expr));
    for aggregate in &mut plan.aggregates {
        aggregate.args.iter_mut().for_each(&mut *visit);
        visit(&mut aggregate.original_expr);
        (aggregate.filter_expr.iter_mut()).for_each(|expr| visit(expr));
    }
    plan.limit.iter_mut().for_each(|expr| visit(expr));
    plan.offset.iter_mut().for_each(|expr| visit(expr));
    (plan.values.iter_mut().flatten()).for_each(|expr| visit(expr));
    for table in plan.table_references.joined_tables_mut() {
        if let Operation::Scan(Scan::VirtualTable { constraints, .. }) = &mut table.op {
            constraints.iter_mut().for_each(&mut *visit);
        }
    }
}

/// Copies the conditions that only read the subquery at `at` into it, where an index can help
/// (pushDownWhereTerms()).
fn push_terms_down(plan: &mut SelectPlan, at: usize, resolver: &Resolver<'_>) -> Result<()> {
    let table = &plan.joined_tables()[at];
    let Table::FromClauseSubquery(sub) = &table.table else {
        return Ok(());
    };
    let join = table.join_info.as_ref().map(|join| join.join_type);
    let is_left = join == Some(JoinType::LeftOuter);
    if !matches!(join, None | Some(JoinType::Inner | JoinType::LeftOuter))
        || sub.requires_table_materialization()
        || plan.table_references.has_right_or_full_join()
        || !takes_terms(&sub.plan, resolver)?
    {
        return Ok(());
    }
    let id = table.internal_id;
    let context = ExprContext::new(Some(&plan.table_references), resolver);
    let mut collations = Vec::with_capacity(sub.columns.len());
    let first = match sub.plan.as_ref() {
        Plan::Select(sub) => Some(&**sub),
        Plan::CompoundSelect { left, .. } => left.first().map(|(first, _)| first),
        _ => None,
    };
    let columns = first.into_iter().flat_map(|first| &first.result_columns);
    let rowids: Vec<bool> = columns.map(|column| is_rowid(&column.expr)).collect();
    for column in 0..sub.columns.len() {
        let column = Expr::Column {
            database: None,
            table: id,
            column,
            is_rowid_alias: false,
        };
        collations.push(context.expr_collation(&column)?);
    }
    let mut terms = Vec::new();
    for term in &plan.where_clause {
        let is_of_join = match term.origin {
            WhereTermOrigin::Join(JoinOrigin::Outer(own)) => is_left && own == id,
            _ => !is_left,
        };
        // (Its columns are constants within one row.)
        let mut constant = term.expr.clone();
        walk_expr_mut(&mut constant, &mut |expr| {
            if matches!(expr, Expr::Column { table, .. } if *table == id) {
                *expr = Expr::Literal(ast::Literal::Null);
            }
            Ok(WalkControl::Continue)
        })?;
        let reads_json = |at| is_read_by_json_function_in(&term.expr, id, at);
        if is_of_join
            && constant.is_constant(resolver)
            // (See values_of_columns().)
            && !(0..sub.columns.len()).any(reads_json)
        {
            terms.push(term.clone());
        }
    }
    let Table::FromClauseSubquery(sub) = &mut plan.table_references.joined_tables_mut()[at].table
    else {
        return Ok(());
    };
    if terms.is_empty() {
        return Ok(());
    }
    match crate::sync::Arc::make_mut(sub).plan.as_mut() {
        Plan::Select(sub) => add_terms(sub, id, &terms, &collations, &rowids, resolver),
        Plan::CompoundSelect {
            left, right_most, ..
        } => {
            let arms = left.iter_mut().map(|(arm, _)| arm);
            for arm in arms.chain(std::iter::once(right_most.as_mut())) {
                add_terms(arm, id, &terms, &collations, &rowids, resolver)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Makes each column of the subquery at `at` that the query doesn't read a NULL
/// (disableUnusedSubqueryResultColumns()).
fn drop_unused_values(plan: &mut SelectPlan, at: usize) {
    let table = &plan.joined_tables()[at];
    let Table::FromClauseSubquery(sub) = &table.table else {
        return;
    };
    let takes_values = |arm: &SelectPlan| {
        !is_aggregate(arm)
            && !arm.distinctness.is_distinct()
            && arm.window.is_none()
            && arm.values.is_empty()
    };
    let arms = selects_of(&sub.plan);
    if sub.cte_id().is_some()
        || matches!(&*sub.plan, Plan::RecursiveCte(_))
        || crate::translate::plan::plan_has_outer_scope_dependency(&sub.plan)
        || !arms.into_iter().all(takes_values)
    {
        return;
    }
    let uses = Uses::of(plan, table.internal_id);
    if uses.is_in_window {
        return;
    }
    let mut used = uses.columns;
    if let Plan::CompoundSelect { left, order_by, .. } = &*sub.plan {
        if !(left.iter()).all(|(_, operator)| *operator == ast::CompoundOperator::UnionAll) {
            return;
        }
        used.extend(order_by.iter().flatten().map(|key| key.0));
    }
    let Table::FromClauseSubquery(sub) = &mut plan.table_references.joined_tables_mut()[at].table
    else {
        return;
    };
    let drop_values = |arm: &mut SelectPlan| {
        for (at, column) in arm.result_columns.iter_mut().enumerate() {
            if !used.contains(&at) {
                column.expr = Expr::Literal(ast::Literal::Null);
            }
        }
        for at in 0..arm.joined_tables().len() {
            let uses = Uses::of(arm, arm.joined_tables()[at].internal_id).columns;
            let table = &mut arm.table_references.joined_tables_mut()[at];
            let mut read = ColumnUsedMask::default();
            table.column_use_counts.clear();
            for column in uses {
                // (The mask of all columns stays as it is, for SQLite's sake.)
                let used = table.col_used_mask.clone();
                table.mark_column_used(column);
                table.col_used_mask = used;
                let _ = read.set(column);
            }
            table.read_columns = Some(Box::new(read));
        }
    };
    match crate::sync::Arc::make_mut(sub).plan.as_mut() {
        Plan::Select(arm) => drop_values(arm),
        Plan::CompoundSelect {
            left, right_most, ..
        } => {
            left.iter_mut().for_each(|(arm, _)| drop_values(arm));
            drop_values(right_most);
        }
        _ => {}
    }
}

/// Whether the rows of a subquery can be filtered before the subquery works with them.
fn takes_terms(sub: &Plan, resolver: &Resolver<'_>) -> Result<bool> {
    let is_plain = |sub: &SelectPlan| {
        sub.window.is_none()
            && sub.limit.is_none()
            && sub.offset.is_none()
            && sub.values.is_empty()
            && !sub.distinctness.is_distinct_on()
            && sub.codegen_error.is_none()
    };
    match sub {
        Plan::Select(sub) => Ok(is_plain(sub)),
        Plan::CompoundSelect {
            left,
            right_most,
            limit,
            offset,
            ..
        } => {
            let is_union_all =
                (left.iter()).all(|(_, operator)| *operator == ast::CompoundOperator::UnionAll);
            for arm in (left.iter().map(|(arm, _)| arm)).chain([right_most.as_ref()]) {
                if !is_plain(arm) {
                    return Ok(false);
                }
                let context = ExprContext::new(Some(&arm.table_references), resolver);
                for column in &arm.result_columns {
                    if !is_union_all
                        && context.expr_collation(&column.expr)? != CollationSeq::BINARY
                    {
                        return Ok(false);
                    }
                }
            }
            Ok(limit.is_none() && offset.is_none())
        }
        _ => Ok(false),
    }
}

/// Adds conditions of the query around `sub` to it. As in SQLite, they compare with the affinity of
/// the values there, so a text '3' in the second part of a UNION ALL can be equal to 3. `id` is the id that it has there, and its
/// columns have `collations` there.
fn add_terms(
    sub: &mut SelectPlan,
    id: TableInternalId,
    terms: &[WhereTerm],
    collations: &[CollationSeq],
    rowids: &[bool],
    resolver: &Resolver<'_>,
) -> Result<()> {
    if std::mem::replace(&mut sub.has_pushed_terms, true) {
        return Ok(());
    }
    let has_groups = is_aggregate(sub);
    for term in terms {
        let mut expr = term.expr.clone();
        let context = ExprContext::new(Some(&sub.table_references), resolver);
        // Whether the value of a column has the collation of the column, or none if it has BINARY.
        let has_own = |expr: &Expr| -> Result<bool> {
            let Expr::Column { table, column, .. } = without_plus(expr) else {
                return Ok(true);
            };
            let value = &sub.result_columns[*column].expr;
            let own = context.expr_collation(value)?;
            let is_column = matches!(value, Expr::Column { .. } | Expr::RowId { .. });
            Ok(*table != id
                || own == collations[*column] && (is_column || own == CollationSeq::BINARY))
        };
        // Naming a collation is only the same as having it if nothing else in the comparison has
        // or names one.
        let mut can_be_named = true;
        walk_expr(&expr, &mut |expr| {
            let operands = compared(expr);
            for (at, operand) in operands.iter().enumerate() {
                let others = operands.iter().enumerate();
                let mut others = others.filter(|(other, _)| *other != at);
                can_be_named &= has_own(operand)?
                    || others.all(|(_, other)| other.is_constant(resolver) && !names_one(other));
            }
            Ok(WalkControl::Continue)
        })?;
        walk_expr_mut(&mut expr, &mut |expr| {
            if let Expr::Collate(inner, _) = expr {
                if let Expr::Column { table, column, .. } = without_plus(inner) {
                    if *table == id {
                        **inner = value_in_place(&sub.result_columns[*column].expr);
                        return Ok(WalkControl::SkipChildren);
                    }
                }
            }
            if let Expr::Column { table, column, .. } = expr {
                if *table == id {
                    let value = &sub.result_columns[*column].expr;
                    let wanted = &collations[*column];
                    // (A rowid has no collation for SQLite, not even BINARY. That shows where a
                    // named one is in the way, as in a comparison of rows.)
                    let is_wanted = context.expr_collation(value)? == *wanted
                        && is_rowid(value) == rowids.get(*column).copied().unwrap_or(false);
                    *expr = value_in_place(value);
                    if !is_wanted {
                        let name = ast::Name::exact(wanted.to_string());
                        *expr = Expr::collate(expr.clone(), name);
                    }
                    return Ok(WalkControl::SkipChildren);
                }
            }
            Ok(WalkControl::Continue)
        })?;
        if !can_be_named || crate::translate::expr::expr_references_any_subquery(&expr) {
            continue;
        }
        // (One on the result of a group removes no rows before they are grouped. The query around
        // it has it still.)
        if has_groups {
            let Some(group) = &sub.group_by else {
                continue;
            };
            if !crate::translate::select::is_constant_or_group_by(
                &expr,
                &group.exprs,
                &sub.aggregates,
                &sub.table_references,
                resolver,
            )? {
                continue;
            }
        }
        sub.where_clause.push(WhereTerm {
            source: term.source,
            ..WhereTerm::from(expr)
        });
    }
    Ok(())
}

/// Puts the subquery at `at`, whose id is `id`, in the query.
fn merge(
    plan: &mut SelectPlan,
    at: usize,
    id: TableInternalId,
    is_outer: bool,
    columns: &[Expr],
) -> Result<()> {
    let join_info = plan.joined_tables()[at].join_info.clone();
    let sub = subquery_mut(plan, at).expect("the caller has looked at it");
    let mut tables = std::mem::take(sub.table_references.joined_tables_mut());
    let where_clause = std::mem::take(&mut sub.where_clause);
    let order_by = std::mem::take(&mut sub.order_by);
    let limit = sub.limit.take();
    let mut subqueries = std::mem::take(&mut sub.non_from_clause_subqueries);
    let mut references = sub.table_references.clone();
    let outside: Vec<OuterQueryReference> = (sub.table_references.outer_query_refs().iter())
        .filter(|reference| reference.is_used())
        .cloned()
        .collect();

    tables[0].join_info = join_info;
    let last = tables[tables.len() - 1].internal_id;
    let merged: Vec<TableInternalId> = tables.iter().map(|table| table.internal_id).collect();
    for table in &mut tables {
        // (What the query uses of it is counted anew below.)
        table.col_used_mask = Default::default();
        table.column_use_counts.clear();
    }

    // The conditions of the subquery come first: those of its WHERE clause, and those of ON.
    let (own, of_joins): (Vec<WhereTerm>, Vec<WhereTerm>) =
        (where_clause.into_iter()).partition(|term| term.origin.join_origin().is_none());
    let mut terms: Vec<WhereTerm> = own.into_iter().chain(of_joins).collect();
    let merges = plan.where_clause.iter().map(|term| term.merge).max();
    for term in &mut terms {
        term.merge = merges.unwrap_or(0) + 1;
        if is_outer {
            term.origin = WhereTermOrigin::Join(JoinOrigin::Outer(last));
        } else if matches!(term.origin, WhereTermOrigin::Join(JoinOrigin::Inner(_))) {
            term.origin = WhereTermOrigin::Where;
        }
    }
    for term in &mut plan.where_clause {
        term.origin = match term.origin {
            WhereTermOrigin::Join(JoinOrigin::Inner(own)) if own == id => {
                WhereTermOrigin::Join(JoinOrigin::Inner(last))
            }
            WhereTermOrigin::Join(JoinOrigin::Outer(own)) if own == id => {
                WhereTermOrigin::Join(JoinOrigin::Outer(last))
            }
            origin => origin,
        };
    }
    terms.append(&mut plan.where_clause);
    if !is_outer {
        // A column that is needed for nothing else need not be in an index (recomputeColumnsUsed()).
        terms.retain(|term| !is_always_true(&term.expr, &tables));
    }
    plan.where_clause = terms;
    if !order_by.is_empty() {
        plan.order_by = order_by;
    }
    if limit.is_some() {
        plan.limit = limit;
    }

    for column in &mut plan.result_columns {
        keep_name(column, id, columns, &plan.table_references);
    }
    let all = plan.table_references.joined_tables_mut();
    all.splice(at..=at, tables);
    for reference in outside {
        let found = plan
            .table_references
            .find_outer_query_ref_by_internal_id_mut(reference.internal_id);
        if let Some(own) = found {
            own.col_used_mask.union_with(&reference.col_used_mask)?;
            own.rowid_referenced |= reference.rowid_referenced;
        }
    }
    let sources: Vec<OuterQueryReference> = plan.joined_tables()[at..at + merged.len()]
        .iter()
        .map(|table| as_outer_reference(table, is_outer))
        .collect();
    replace_in_select(plan, id, columns, &sources)?;
    plan.join_order = (plan.joined_tables().iter().enumerate())
        .map(|(at, table)| JoinOrderMember {
            table_id: table.internal_id,
            original_idx: at,
            is_outer: table.join_info.as_ref().is_some_and(|j| j.is_outer()),
        })
        .collect();
    if !subqueries.is_empty() {
        plan.non_from_clause_subqueries.append(&mut subqueries);
        let own = &mut plan.table_references;
        own.take_scalar_subquery_affinities_from(&mut references);
        crate::translate::subquery::assign_select_subquery_eval_phases(plan)?;
    }
    count_uses(plan, &merged)
}

/// Whether `expr` says that a NOT NULL column of `tables` is not NULL.
fn is_always_true(expr: &Expr, tables: &[JoinedTable]) -> bool {
    let Some((
        Expr::Column {
            table,
            column,
            is_rowid_alias,
            ..
        },
        false,
    )) = constraints::null_test(expr)
    else {
        return false;
    };
    tables.iter().any(|own| {
        own.internal_id == *table
            && !own.join_info.as_ref().is_some_and(|join| join.is_outer())
            && (*is_rowid_alias || own.table.columns()[*column].notnull())
    })
}

/// A result column that is a column of the subquery has the name that it has there.
fn keep_name(
    column: &mut crate::translate::plan::ResultSetColumn,
    id: TableInternalId,
    values: &[Expr],
    tables: &TableReferences,
) {
    let at = match without_plus(&column.expr) {
        Expr::Column { table, column, .. } if *table == id => *column,
        _ => return,
    };
    if column.alias.is_some() || matches!(column.expr, Expr::Unary(..)) {
        return;
    }
    if matches!(values[at], Expr::Column { .. } | Expr::RowId { .. }) {
        if matches!(column.name_source, NameSource::Expression) {
            column.name_source = NameSource::of(&column.expr, Some(tables));
        }
    } else {
        column.alias = column.name(tables).map(Into::into);
    }
}

fn as_outer_reference(table: &JoinedTable, is_outer: bool) -> OuterQueryReference {
    OuterQueryReference {
        identifier: table.identifier.clone(),
        has_alias: table.has_alias,
        internal_id: table.internal_id,
        table: table.table.clone(),
        namespace: table.namespace,
        join_info: table.join_info.clone(),
        col_used_mask: Default::default(),
        rowid_referenced: false,
        outer_join_may_null_extend: is_outer
            || table.join_info.as_ref().is_some_and(|join| join.is_outer()),
        scope_depth: 0,
        permissions: table.permissions.clone(),
    }
}

fn replace_in_plan(
    plan: &mut Plan,
    id: TableInternalId,
    columns: &[Expr],
    sources: &[OuterQueryReference],
) -> Result<()> {
    match plan {
        Plan::Select(plan) => replace_in_subquery(plan, id, columns, sources),
        Plan::CompoundSelect {
            left, right_most, ..
        } => {
            for (plan, _) in left {
                replace_in_subquery(plan, id, columns, sources)?;
            }
            replace_in_subquery(right_most, id, columns, sources)
        }
        Plan::RecursiveCte(cte) => {
            replace_in_plan(&mut cte.initial_query, id, columns, sources)?;
            replace_in_plan(&mut cte.recursive_query, id, columns, sources)
        }
        Plan::Delete(_) | Plan::Update(_) => Ok(()),
    }
}

/// Replaces the columns in a query within the query, which then reads the merged tables in place
/// of the subquery.
fn replace_in_subquery(
    plan: &mut SelectPlan,
    id: TableInternalId,
    columns: &[Expr],
    sources: &[OuterQueryReference],
) -> Result<()> {
    let references = plan.table_references.outer_query_refs();
    let Some(own) = references.iter().find(|own| own.internal_id == id) else {
        return Ok(());
    };
    let (depth, is_used) = (own.scope_depth, own.is_used());
    plan.table_references
        .outer_query_refs_mut()
        .retain(|own| own.internal_id != id);
    replace_in_select(plan, id, columns, sources)?;
    if !is_used {
        return Ok(());
    }
    for source in sources {
        let uses = Uses::of(plan, source.internal_id);
        let mut own = source.clone();
        own.scope_depth = depth;
        own.rowid_referenced = uses.has_rowid;
        for column in uses.columns {
            own.col_used_mask.set(column)?;
        }
        plan.table_references.add_outer_query_reference(own);
    }
    Ok(())
}

fn replace_in_select(
    plan: &mut SelectPlan,
    id: TableInternalId,
    columns: &[Expr],
    sources: &[OuterQueryReference],
) -> Result<()> {
    for_each_expr_mut(plan, &mut |expr| {
        let _ = walk_expr_mut(expr, &mut |expr| {
            if let Expr::Column { table, column, .. } = expr {
                if *table == id {
                    *expr = value_in_place(&columns[*column]);
                    return Ok(WalkControl::SkipChildren);
                }
            }
            Ok(WalkControl::Continue)
        });
    });
    for sub in &mut plan.non_from_clause_subqueries {
        if let SubqueryState::Unevaluated {
            plan: Some(plan), ..
        } = &mut sub.state
        {
            replace_in_plan(plan, id, columns, sources)?;
        }
    }
    for table in plan.table_references.joined_tables_mut() {
        if let Table::FromClauseSubquery(sub) = &mut table.table {
            let sub = crate::sync::Arc::make_mut(sub);
            replace_in_plan(&mut sub.plan, id, columns, sources)?;
        }
    }
    Ok(())
}

/// The value of a column as it stands in an expression in place of the column.
fn is_rowid(value: &Expr) -> bool {
    matches!(
        value,
        Expr::RowId { .. }
            | Expr::Column {
                is_rowid_alias: true,
                ..
            }
    )
}

fn value_in_place(value: &Expr) -> Expr {
    match value {
        Expr::Column { .. } | Expr::RowId { .. } | Expr::Literal(_) | Expr::Parenthesized(_) => {
            value.clone()
        }
        value => Expr::Parenthesized(vec![Box::new(value.clone())]),
    }
}

/// Notes which columns of the tables `merged` the query reads (recomputeColumnsUsed()).
fn count_uses(plan: &mut SelectPlan, merged: &[TableInternalId]) -> Result<()> {
    let mut reads = Vec::new();
    for_each_expr(plan, &mut |expr| {
        let _ = walk_expr(expr, &mut |expr| {
            if let Expr::Column { table, column, .. } = expr {
                if merged.contains(table) {
                    reads.push((*table, *column));
                }
            }
            Ok(WalkControl::Continue)
        });
    });
    for within in plans_within(plan) {
        for id in merged {
            let mut uses = Uses::default();
            uses.add_plan(within, *id);
            reads.extend(uses.columns.into_iter().map(|column| (*id, column)));
        }
    }
    for (table, column) in reads {
        plan.table_references.mark_column_used(table, column);
    }
    Ok(())
}
