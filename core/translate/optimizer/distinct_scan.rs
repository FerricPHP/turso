//! Which table or index SQLite reads for a DISTINCT, MIN() or MAX() on one table.
//!
//! An index gives the rows of DISTINCT in its order, and then no row has to be
//! compared with all before it. SQLite counts that as it counts a sort, so it also
//! reads an index that hasn't all columns, or one that puts only the first term in
//! order. The order of the rows that come out depends on that choice. For MIN() it
//! is the same, and there the row that an index gives first is all it reads, and
//! the one that has the other columns of the result. This is the
//! part of its where.c for such a query: whereLoopAddBtree(),
//! whereLoopAddBtreeIndex() without STAT4 data, whereRangeScanEst(),
//! whereLoopOutputAdjust() and whereSortingCost(). All numbers are 10 times a
//! logarithm to the base 2.

use super::constraints::{Constraint, ConstraintOperator, RangeConstraintRef, TableConstraints};
use super::cost::log_est;
use super::order::{ColumnTarget, OrderTarget, OrderTargetPurpose};
use crate::ast::{Expr, Literal, Operator, UnaryOperator};
use crate::schema::{BTreeTable, Index};
use crate::translate::plan::WhereTerm;

/// The rows that a table has as long as nothing is known of it.
const ROWS: i32 = 200;

/// What ANALYZE has found out: how many rows the table has, and how many of an index have the
/// same values in so many of its first columns.
pub(super) struct Counts<'a> {
    pub table: Option<u64>,
    pub of_index: &'a dyn Fn(&Index, usize) -> Option<u64>,
}

impl Counts<'_> {
    fn rows(&self) -> i32 {
        self.table.map_or(ROWS, log_est_of)
    }

    /// (sqlite3DefaultRowEst() without data)
    fn of_key(&self, index: &Index, columns: usize) -> i32 {
        if let Some(rows) = (self.of_index)(index, columns) {
            return log_est_of(rows);
        }
        match columns {
            0 if index.where_clause.is_some() => self.rows().max(99) - 10,
            0 => self.rows().max(99),
            n if index.unique && n >= index.columns.len() => 0,
            n => [33, 32, 30, 28, 27].get(n - 1).copied().unwrap_or(23),
        }
    }
}

fn log_est_of(rows: u64) -> i32 {
    log_est(u32::try_from(rows).unwrap_or(u32::MAX))
}

/// A way to read the table.
struct Scan {
    /// What it costs to read the rows.
    cost: i32,
    /// How many rows come out.
    rows: i32,
    /// How many terms of DISTINCT have their order, counted from the first.
    ordered: usize,
}

/// sqlite3LogEstAdd()
fn add(a: i32, b: i32) -> i32 {
    const MORE: [i32; 32] = [
        10, 10, 9, 9, 8, 8, 7, 7, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2,
        2, 2,
    ];
    let (most, least) = (a.max(b), a.min(b));
    match most - least {
        by @ 0..=31 => most + MORE[by as usize],
        32..=49 => most + 1,
        _ => most,
    }
}

/// estLog()
fn log_of(rows: i32) -> i32 {
    if rows <= 10 {
        0
    } else {
        log_est(rows as u32) - 33
    }
}

/// By how much `column = value` makes a guess of the rows smaller.
fn reduction_by(value: &Expr) -> i32 {
    let is = |expr: &Expr, all: &[&str]| matches!(expr, Expr::Literal(Literal::Numeric(text)) if all.contains(&text.as_str()));
    let is_small = match value {
        Expr::Unary(UnaryOperator::Negative, inner) => is(inner, &["1"]),
        other => is(other, &["0", "1"]),
    };
    if is_small {
        10
    } else {
        20
    }
}

/// The rows that are left after the WHERE terms that the scan doesn't use itself.
/// (whereLoopOutputAdjust())
fn filtered(rows: i32, all: i32, unused: &[&WhereTerm]) -> i32 {
    let mut least = 0;
    for term in unused {
        if let Expr::Binary(_, Operator::Equals | Operator::Is, value) = &term.expr {
            least = least.max(reduction_by(value));
        }
    }
    (rows - unused.len() as i32).min(all - least)
}

fn is_rowid(table: &BTreeTable, target: &ColumnTarget) -> bool {
    match target {
        ColumnTarget::RowId => true,
        ColumnTarget::Column(column) => table
            .get_rowid_alias_column()
            .is_some_and(|(at, _)| at == *column),
        ColumnTarget::Expr(_) => false,
    }
}

/// How many of the terms, from the first on, come in an order that the rest of `index` gives
/// after the `equal` columns that have one value. (wherePathSatisfiesOrderBy() with
/// WHERE_DISTINCTBY)
fn ordered_terms(table: &BTreeTable, index: &Index, equal: usize, target: &OrderTarget) -> usize {
    let is = |position: usize, column: usize| matches!(&target.columns[position].target, ColumnTarget::Column(c) if *c == column);
    let mut found = vec![false; target.columns.len()];
    for (at, column) in index.columns.iter().enumerate() {
        let term = (0..found.len()).find(|term| {
            let collation = &target.columns[*term].collation;
            !found[*term] && is(*term, column.pos_in_table) && column.collation == *collation
        });
        match term {
            Some(term) if column.expression().is_none() => found[term] = true,
            _ if at < equal => {}
            _ => return found.iter().take_while(|found| **found).count(),
        }
    }
    // Entries with the same key are in the order of their rowids.
    for (found, term) in found.iter_mut().zip(&target.columns) {
        *found |= is_rowid(table, &term.target);
    }
    found.iter().take_while(|found| **found).count()
}

/// Whether a term of DISTINCT is a column of `index`. (indexMightHelpWithOrderBy())
fn might_help(table: &BTreeTable, index: &Index, target: &OrderTarget) -> bool {
    target.columns.iter().any(|term| {
        if is_rowid(table, &term.target) {
            return true;
        }
        let ColumnTarget::Column(column) = term.target else {
            return false;
        };
        let mut all = index.columns.iter();
        all.any(|c| c.expression().is_none() && c.pos_in_table == column)
    })
}

/// whereSortingCost()
fn sorting(rows: i32, target: &OrderTarget, ordered: usize) -> i32 {
    let terms = target.columns.len();
    let mut cost = rows + log_est(((terms + 59) / 30) as u32);
    if ordered > 0 {
        cost += log_est(((terms - ordered) * 100 / terms) as u32) - 66;
    }
    let mut kept = rows;
    if let Some(limit) = target.limit {
        cost += if ordered > 0 { 16 } else { 10 };
        kept = kept.min(log_est(limit));
    } else if target.purpose == OrderTargetPurpose::Distinct && rows > 10 {
        kept -= 10;
    }
    cost + log_of(kept)
}

/// What `keys`, the constraints on the columns of `index` or on the rowid, make of a scan.
fn scan(
    table: &BTreeTable,
    counts: &Counts<'_>,
    (index, is_covering): (Option<&Index>, bool),
    keys: &[RangeConstraintRef],
    constraints: &[Constraint],
    where_clause: &[WhereTerm],
    target: &OrderTarget,
) -> Option<Scan> {
    let mut used = Vec::new();
    let mut equal = 0;
    let (mut lower, mut upper) = (false, false);
    for key in keys {
        if let Some(eq) = &key.eq {
            equal += 1;
            used.push(eq.constraint_pos);
        } else {
            (lower, upper) = (key.lower_bound.is_some(), key.upper_bound.is_some());
            used.extend(key.lower_bound);
            used.extend(key.upper_bound);
        }
    }
    let used: Vec<usize> = used
        .into_iter()
        .map(|at| constraints[at].where_clause_pos.0)
        .collect();
    let unused: Vec<&WhereTerm> = where_clause
        .iter()
        .enumerate()
        .filter(|(at, _)| !used.contains(at))
        .map(|(_, term)| term)
        .collect();
    let all = index.map_or_else(|| counts.rows(), |index| counts.of_key(index, 0));
    let mut rows = all;
    if equal > 0 {
        rows = match index {
            Some(index) => counts.of_key(index, equal),
            None => 0,
        };
    }
    if lower || upper {
        let bounds = i32::from(lower) + i32::from(upper);
        let both = if lower && upper { 20 } else { 0 };
        let less = (rows - 20 * bounds - both).max(10);
        rows = less.min(rows - bounds);
    }
    let step = match index {
        None => 16,
        Some(index) => {
            let (own, whole) = (table.entry_width(index), table.row_width());
            1 + 15 * log_est(4 * own) / log_est(4 * whole).max(1)
        }
    };
    let ordered = match index {
        Some(index) => ordered_terms(table, index, equal, target),
        // The rowid is different in each row, and so are all terms with it.
        None if is_rowid(table, &target.columns[0].target) => target.columns.len(),
        None => 0,
    };
    let cost = if used.is_empty() {
        let mut cost = all + step;
        if let Some(index) = index.filter(|_| !is_covering) {
            if !might_help(table, index, target) {
                return None;
            }
            // (Terms that need only the index spare the row.)
            let has_all = |term: &WhereTerm| columns_are_in(&term.expr, index);
            let mut lookups = all + 16;
            for term in where_clause.iter().take_while(|term| has_all(term)) {
                lookups -= 1;
                if matches!(
                    term.expr,
                    Expr::Binary(_, Operator::Equals | Operator::Is, _)
                ) {
                    lookups -= 19;
                }
            }
            cost = add(cost, lookups);
        }
        cost
    } else {
        let mut cost = add(log_of(all), rows + step);
        if index.is_some() && !is_covering {
            cost = add(cost, rows + 16);
        }
        cost
    };
    Some(Scan {
        cost,
        rows: filtered(rows, all, &unused),
        ordered,
    })
}

/// Whether all columns in `expr` are columns of `index`.
fn columns_are_in(expr: &Expr, index: &Index) -> bool {
    let mut all = true;
    let _ = crate::translate::expr::walk_expr(expr, &mut |expr| {
        if let Expr::Column { column, .. } = expr {
            let mut columns = index.columns.iter();
            all &= columns.any(|c| c.expression().is_none() && c.pos_in_table == *column);
        }
        Ok(crate::translate::expr::WalkControl::Continue)
    });
    all
}

/// The place of the candidate that SQLite reads, if this is a query of the kind above.
/// `keys_of` has the constraints that each can use, and `is_covering` tells whether an index has
/// all columns of the query.
pub(super) fn choice(
    table: &BTreeTable,
    counts: &Counts<'_>,
    constraints: &TableConstraints,
    where_clause: &[WhereTerm],
    target: &OrderTarget,
    is_covering: impl Fn(&Index) -> bool,
    mut keys_of: impl FnMut(usize) -> Vec<RangeConstraintRef>,
) -> Option<usize> {
    let is_simple = |c: &Constraint| !matches!(c.operator, ConstraintOperator::In { .. });
    let is_column = |target: &ColumnTarget| !matches!(target, ColumnTarget::Expr(_));
    let has_or = |term: &WhereTerm| {
        matches!(
            &term.expr,
            Expr::Binary(_, Operator::Or, _) | Expr::InList { .. }
        )
    };
    if matches!(target.purpose, OrderTargetPurpose::EliminatesSort(_))
        || !table.has_rowid
        || !constraints.constraints.iter().all(is_simple)
        || !target.columns.iter().all(|c| is_column(&c.target))
        || where_clause.iter().any(has_or)
    {
        return None;
    }
    let mut scans = Vec::new();
    for (at, candidate) in constraints.candidates.iter().enumerate() {
        let index = candidate.index.as_deref();
        let covering = index.is_some_and(&is_covering);
        let keys = keys_of(at);
        let found = scan(
            table,
            counts,
            (index, covering),
            &keys,
            &constraints.constraints,
            where_clause,
            target,
        );
        scans.extend(found.map(|scan| (at, scan)));
    }
    // The table comes before its indexes: of two that cost the same the first one counts.
    scans.sort_by_key(|(at, _)| constraints.candidates[*at].index.is_some());
    let rows = scans.iter().min_by_key(|(_, scan)| scan.cost)?.1.rows + 1;
    let terms = target.columns.len();
    let whole = |scan: &Scan| {
        if scan.ordered >= terms {
            (scan.cost, scan.cost - 2)
        } else {
            (
                add(scan.cost, sorting(rows, target, scan.ordered)) + 3,
                scan.cost,
            )
        }
    };
    let best = scans.iter().min_by_key(|(_, scan)| whole(scan))?;
    Some(best.0)
}
