// Derived from SQLite 3.45.1 src/where.c, which is in the public domain:
//   The author disclaims copyright to this source code. In place of a legal
//   notice, here is a blessing: May you do good and not evil. May you find
//   forgiveness for yourself and forgive others. May you share freely, never
//   taking more than you give.
//! Which table SQLite reads first, and which index of each.
//!
//! The rows of a query without ORDER BY come out in the order of the scans, and
//! applications see it. So this makes the choice as SQLite makes it: it finds the
//! ways to read each table (whereLoopAddBtree(), whereLoopAddOr()) with their
//! costs, and the cheapest order of the tables (wherePathSolver()). The planner
//! then only makes the access methods for that.
//!
//! All numbers are 10 times a logarithm to the base 2. SQLite is taken as it is
//! without SQLITE_ENABLE_STAT4.

use super::constraints::{BinaryExprSide, Constraint, ConstraintOperator, TableConstraints};
use super::cost::log_est;
use super::lift_common_subexpressions::{add_first_of_rows, first_of_rows};
use super::order::{ColumnTarget, OrderTarget, OrderTargetPurpose};
use super::{constraints, cost_params::CostModelParams, AvailableIndexes};
use crate::ast::{
    self, CompoundOperator, Expr, Literal, Operator, SortOrder, TableInternalId, UnaryOperator,
};
use crate::schema::{ident::Ident, BTreeTable, Index, Schema, Table};
use crate::stats::TableStat;
use crate::sync::Arc;
use crate::translate::collate::CollationSeq;
use crate::translate::expr::{
    expr_references_any_subquery, get_expr_affinity, unwrap_parens, walk_expr, WalkControl,
};
use crate::translate::expr_context::{ExprContext, TableMetadata};
use crate::translate::expression_index::index_expression_position;
use crate::translate::integrity_check::place_of_primary_key;
use crate::translate::plan::{
    JoinType, JoinedTable, NonFromClauseSubquery, Plan as QueryPlan, SelectPlan, SqliteEstimate,
    TableReferences, TermSource, WhereTerm, WhereTermOrigin,
};
use crate::translate::planner::{
    between_ends, break_predicate_at_and_boundaries, table_mask_from_expr,
};
use crate::translate::Resolver;
use crate::util::exprs_are_equivalent;
use crate::vdbe::affinity::Affinity;
use crate::vtab::{VirtualTable, VirtualTableType};
use crate::LikeRules;
use crate::Result;
use std::cell::{Cell, OnceCell};

/// The rows that a table has as long as nothing is known of it.
const ROWS: i32 = 200;
/// How many ways to run a disjunct are kept (N_OR_COST).
const MOST_OF_OR: usize = 3;
/// How many columns that are equal are looked at.
const MOST_EQUAL_COLUMNS: usize = 11;

/// A set of tables: bit n is the n-th one of the FROM clause.
type Mask = u64;

/// How a table is read.
#[derive(Debug, Clone)]
pub(super) enum Access {
    /// With an index, or the table itself. A search or a scan of all.
    Index {
        index: Option<Arc<Index>>,
        /// Whether it searches for each value of an IN.
        searches_in: bool,
        goes_back: bool,
    },
    /// With an index that is made for the query, with the columns of these constraints as its key.
    Automatic(Vec<usize>),
    /// With a search for each part of an OR.
    Or(Vec<Option<PartOfOr>>),
    /// A virtual table or a query, as the planner finds best.
    Other,
}

/// How the rows for a part of an OR are searched for.
#[derive(Debug, Clone)]
pub(super) struct PartOfOr {
    pub(super) index: Option<Arc<Index>>,
    /// Whether the search is for each value of an IN.
    pub(super) searches_in: bool,
    /// Whether it goes to each value of the first columns of the index (WHERE_SKIPSCAN).
    pub(super) skips: bool,
}

/// A table of the plan.
#[derive(Debug, Clone)]
pub(super) struct Planned {
    /// Its place in the FROM clause.
    pub(super) table: usize,
    pub(super) access: Access,
}

/// The order that the query wants, and what for.
pub(super) struct Wanted<'a> {
    pub(super) target: Option<&'a OrderTarget>,
    /// How many terms it has, also if there is no target because no index has one of them.
    pub(super) terms: usize,
    /// The number in LIMIT.
    pub(super) limit: Option<u32>,
    pub(super) is_distinct: bool,
    /// Whether it is that of the argument of an aggregate function with DISTINCT.
    pub(super) is_of_aggregate: bool,
    /// How many columns the result has.
    pub(super) columns: usize,
}

pub(super) struct Query<'a> {
    pub(super) tables: &'a TableReferences,
    pub(super) constraints: &'a [TableConstraints],
    pub(super) available_indexes: &'a AvailableIndexes,
    pub(super) where_clause: &'a [WhereTerm],
    pub(super) subqueries: &'a [NonFromClauseSubquery],
    pub(super) schema: &'a Schema,
    pub(super) resolver: &'a Resolver<'a>,
    pub(super) params: &'a CostModelParams,
    pub(super) wanted: Wanted<'a>,
    /// How often the query runs.
    pub(super) runs: f64,
    pub(super) allows_automatic_index: bool,
    pub(super) is_for_write: bool,
    pub(super) like_rules: LikeRules,
}

/// What SQLite makes of a query.
pub(super) struct Plan {
    /// The tables in the order in which they are read.
    pub(super) tables: Vec<Planned>,
    pub(super) estimate: SqliteEstimate,
    /// Whether the rows come in the order that is wanted.
    pub(super) is_ordered: bool,
    /// Conditions that follow from others, which the searches of the plan need.
    pub(super) implied: Vec<WhereTerm>,
}

/// Plans a query as SQLite does. None if the query has something that isn't planned here.
pub(super) fn plan(query: &Query<'_>) -> Result<Option<Plan>> {
    let joined = query.tables.joined_tables();
    let is_known = |table: &JoinedTable| {
        let join = table.join_info.as_ref().map(|info| info.join_type);
        let is_planned = match &table.table {
            Table::BTree(_) => true,
            Table::Virtual(table) => !matches!(table.vtab_type, VirtualTableType::Function(_)),
            Table::FromClauseSubquery(_) => true,
            Table::RecursiveCteInput(_) => false,
        };
        is_planned
            && matches!(join, None | Some(JoinType::Inner | JoinType::LeftOuter))
            && table.row_filter.is_none()
    };
    if joined.len() >= Mask::BITS as usize
        || !joined.iter().all(is_known)
        || query.resolver.catalog.typer_if_any().is_some()
    {
        return Ok(None);
    }
    let mut tables = Vec::with_capacity(joined.len());
    for (at, table) in joined.iter().enumerate() {
        tables.push(table_info(query, at, table)?);
    }
    let numbers = Cell::new(0);
    let fixed = fixed_columns(query)?;
    let terms = terms_of(query, &fixed, query.where_clause, &numbers)?;
    let constraints = query.constraints.iter().enumerate();
    let constraints: Vec<_> = constraints
        .map(|(at, all)| (at, &*all.constraints))
        .collect();
    let main = Clause {
        searches: searches_of(
            query,
            &fixed,
            &tables,
            &terms,
            &constraints,
            query.where_clause,
            &numbers,
        )?,
        terms,
        where_clause: query.where_clause,
        outer: None,
    };
    let mut builder = Builder {
        query,
        tables,
        lookups: lookups_of(&main),
        main: &main,
        fixed: &fixed,
        numbers: &numbers,
        loops: Vec::new(),
        last_sorts: 0,
        part: None,
        is_settled_distinct: false,
    };
    builder.is_settled_distinct = builder.is_distinct_redundant();
    if joined.len() != 1 || !builder.short_cut(&main, 0, 0) {
        builder.add_all()?;
    }
    let Some(mut best) = builder.solve(None) else {
        return Ok(None);
    };
    if query.wanted.terms > 0 && !builder.is_settled_distinct {
        let rows = best.rows + 1;
        match builder.solve(Some(rows)) {
            Some(found) => best = builder.with_ordered_last(found),
            None => return Ok(None),
        }
    }
    // (DISTINCT takes the order that the scan has.)
    let is_for_distinct =
        (query.wanted.target).is_some_and(|target| target.purpose == OrderTargetPurpose::Distinct);
    let mut ready = 0;
    let mut planned = Vec::with_capacity(best.loops.len());
    for at in &best.loops {
        let scan = builder.loops[*at].clone();
        let before = ready;
        ready |= 1 << scan.table;
        let access = if scan.is(AUTOMATIC) {
            Access::Automatic(builder.automatic_keys(scan.table, before))
        } else if scan.is(MULTI_OR) {
            Access::Or(builder.plan_parts(&scan, before)?)
        } else if scan.is(VIRTUAL) || builder.tables[scan.table].is_query {
            Access::Other
        } else {
            let index = scan.index.and_then(|at| {
                let all = &builder.tables[scan.table].indexes;
                all[at].index.clone()
            });
            Access::Index {
                index,
                searches_in: scan.is(COLUMN_IN),
                goes_back: !is_for_distinct && best.reversed & (1 << scan.table) != 0,
            }
        };
        planned.push(Planned {
            table: scan.table,
            access,
        });
    }
    let mut implied = Vec::new();
    for at in &best.loops {
        builder.add_implied(&builder.loops[*at], &mut implied);
    }
    // (A virtual table, and a row of an ordinary one for each of its rows.)
    let first = best.loops.first().map(|at| &builder.loops[*at]);
    let rest = best.loops.iter().skip(1).map(|at| &builder.loops[*at]);
    let only = first
        .filter(|first| first.is(VIRTUAL))
        .filter(|_| rest.clone().count() <= 1 && rest.clone().all(|scan| scan.is(ONE_ROW)));
    let estimate = match only {
        Some(first) => SqliteEstimate {
            rows: first.out,
            cost: first.run,
            is_virtual: true,
        },
        None => SqliteEstimate {
            rows: best.rows,
            cost: best.cost,
            is_virtual: false,
        },
    };
    Ok(Some(Plan {
        tables: planned,
        estimate,
        is_ordered: best.ordered == Some(query.wanted.terms),
        implied,
    }))
}

/// A condition of the WHERE clause or of ON, as it is written (WhereTerm).
struct Term {
    /// Its number, which no other term and no search has.
    id: usize,
    /// The tables that it needs.
    tables: Mask,
    /// By how much it makes a guess of the rows smaller, if it is `column = value`.
    reduces: i32,
    /// Its place in the WHERE clause, and that of its second half if it is a BETWEEN.
    at: usize,
    second: Option<usize>,
    /// Of an OR: its parts, and the place of the IN that is made of it.
    parts: Vec<Expr>,
    list: Option<usize>,
    /// Whether SQLite has it once more the other way around, as both sides can have an index.
    is_mirrored: bool,
    /// Whether SQLite sees from the table that it is always true, or never.
    is_settled: bool,
    /// Of a LIKE or GLOB: the range of the texts that begin as its pattern does.
    prefix: Option<Prefix>,
    /// How often it holds, if the query says it (truthProb).
    truth: Option<i32>,
    /// Whether the query has it only in another one (TERM_SLICE).
    is_part: bool,
}

/// The left side of a condition.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Left {
    Rowid,
    Column(usize),
    /// Something that an index has.
    Expression,
}

/// A condition that a search can use: a term, or one of those that SQLite makes of it.
struct Search<'c> {
    id: usize,
    /// The term that it is from.
    term: usize,
    table: usize,
    left: Left,
    op: Option<Op>,
    /// The tables that its value needs.
    needs: Mask,
    /// A column on its right side, and whether it is the same as the left side in all rows.
    right: Option<(usize, Left)>,
    is_equivalence: bool,
    is_of_outer_join: bool,
    /// Its place in the WHERE clause. None for the constraint of an IS NOT NULL.
    at: usize,
    constraint: Option<&'c Constraint>,
    /// That of its term.
    truth: Option<i32>,
}

/// What a part of the WHERE clause has: the whole clause, or a disjunct of an OR.
struct Clause<'c> {
    terms: Vec<Term>,
    searches: Vec<Search<'c>>,
    where_clause: &'c [WhereTerm],
    /// Of a disjunct: the clause that the OR is in.
    outer: Option<&'c Clause<'c>>,
}

fn mask_of(query: &Query<'_>, expr: &Expr) -> Result<Mask> {
    let settled = without_null_tests(query, expr);
    let expr = settled.as_ref().unwrap_or(expr);
    let tables = table_mask_from_expr(expr, query.tables, query.subqueries)?;
    Ok(tables.iter().fold(0, |mask, table| mask | 1 << table))
}

fn next(numbers: &Cell<usize>) -> usize {
    numbers.set(numbers.get() + 1);
    numbers.get()
}

/// The conditions in the order that SQLite has them in: first those of WHERE.
fn terms_of(
    query: &Query<'_>,
    fixed: &Fixed,
    where_clause: &[WhereTerm],
    numbers: &Cell<usize>,
) -> Result<Vec<Term>> {
    let mut all: Vec<Term> = Vec::new();
    let is_of_join = |term: &WhereTerm| term.origin.join_origin().is_some();
    let order = (where_clause.iter().enumerate()).filter(|(_, term)| !is_of_join(term));
    let joins = (where_clause.iter().enumerate()).filter(|(_, term)| is_of_join(term));
    for (at, term) in order.chain(joins) {
        let expr = unwrap_parens(&term.expr)?;
        let is_settled = is_null_test_of_not_null(query, expr);
        // (Those that follow from others are consumed from the beginning.)
        if term.consumed && !is_settled {
            continue;
        }
        let with_values = fixed.replace(query, term, at);
        let mut tables = if is_settled {
            0
        } else {
            mask_of(query, with_values.as_ref().unwrap_or(expr))?
        };
        if let Some(own) = term
            .origin
            .join_origin()
            .and_then(|origin| origin.outer_table())
        {
            // A term of ON is tested when the right table of the join is read.
            tables |= table_bit(query, own);
        }
        if let Some(first) = all
            .last_mut()
            .filter(|_| term.source == TermSource::EndOfBetween)
        {
            first.second = Some(at);
            first.tables |= tables;
            continue;
        }
        if let Some(or) = or_of_list(&all, expr) {
            all[or].list = Some(at);
            continue;
        }
        let (mut reduces, mut is_mirrored) = (0, false);
        match expr {
            Expr::Binary(..) if first_of_rows(expr).is_some() => {
                if let Some(Expr::Binary(a, _, b)) = first_of_rows(expr) {
                    let is_indexed = |side: &Expr| is_indexed(query, without_collation(side));
                    is_mirrored = is_indexed(&a) && is_indexed(&b);
                }
            }
            Expr::Binary(a, op, b_side) if is_search(*op) => {
                let b = b_side;
                let (a, b) = (without_collation(a), without_collation(b));
                let is_fixed =
                    matches!(&with_values, Some(Expr::Binary(_, _, value)) if value != b_side);
                let (left, right) = (is_indexed(query, a), !is_fixed && is_indexed(query, b));
                is_mirrored = left && right;
                if matches!(op, Operator::Equals | Operator::Is)
                    && mask_of(query, a)? & mask_of(query, b)? == 0
                    && !(*op == Operator::Is && matches!(b, Expr::Literal(Literal::Null)))
                {
                    reduces = match (left, right) {
                        (true, _) => reduction_by(b),
                        (_, true) => reduction_by(a),
                        _ => 0,
                    };
                }
            }
            Expr::InList { rhs, not, .. } => {
                if let (false, [value]) = (*not, &rhs[..]) {
                    if is_constant(value) {
                        reduces = reduction_by(value);
                    }
                }
            }
            _ => {}
        }
        let parts = match expr {
            Expr::Binary(_, Operator::Or, _) => parts_of_or(expr)?,
            _ => Vec::new(),
        };
        all.push(Term {
            id: next(numbers),
            tables,
            reduces,
            at,
            second: None,
            parts,
            list: None,
            is_mirrored,
            is_settled,
            prefix: prefix_of(query.tables, query.like_rules, expr)?,
            truth: match term.source {
                TermSource::Guessed(truth) => Some(truth),
                _ => None,
            },
            is_part: term.source == TermSource::PartOfRows,
        });
    }
    Ok(all)
}

/// The ranges of an index that a condition means without saying so: those of a LIKE or GLOB, that
/// of an IS NOT NULL, and that of two rows that are compared. They are for a part of an OR that is searched for by itself.
pub(super) fn ranges_of(
    tables: &TableReferences,
    rules: LikeRules,
    expr: &Expr,
) -> Result<Vec<WhereTerm>> {
    let expr = unwrap_parens(expr)?;
    if let (Expr::Like { lhs, .. }, Some(prefix)) = (expr, prefix_of(tables, rules, expr)?) {
        return Ok(prefix.terms(unwrap_parens(lhs)?.clone()).into());
    }
    let of_rows = first_of_rows(expr);
    let is_not_null = not_null_column(expr).is_some();
    let term = (is_not_null || of_rows.is_some()).then(|| WhereTerm {
        expr: of_rows.unwrap_or_else(|| expr.clone()),
        origin: WhereTermOrigin::Where,
        consumed: true,
        source: TermSource::Query,
        merge: 0,
    });
    Ok(term.into_iter().collect())
}

/// The texts that begin as the pattern of a LIKE or GLOB does.
struct Prefix {
    table: TableInternalId,
    column: usize,
    collation: CollationSeq,
    from: String,
    /// The first text after them.
    to: String,
    /// Whether all of them match.
    is_all: bool,
}

/// isLikeOrGlob()
fn prefix_of(tables: &TableReferences, rules: LikeRules, expr: &Expr) -> Result<Option<Prefix>> {
    let Expr::Like {
        lhs,
        not: false,
        op,
        rhs,
        escape,
    } = expr
    else {
        return Ok(None);
    };
    let is_like = match op {
        ast::LikeOperator::Like => true,
        ast::LikeOperator::Glob => false,
        _ => return Ok(None),
    };
    let any_case = match rules {
        LikeRules::AnyCase => is_like,
        LikeRules::ExactCase => false,
        LikeRules::Unknown => return Ok(None),
    };
    let (Expr::Column { table, column, .. }, Expr::Literal(Literal::String(pattern))) =
        (without_collation(lhs), without_collation(rhs))
    else {
        return Ok(None);
    };
    let Some(joined) = tables.find_joined_table_by_internal_id(*table) else {
        return Ok(None);
    };
    let pattern = crate::translate::expr::sanitize_string(pattern);
    let escape = match escape.as_deref().map(without_collation) {
        None => None,
        Some(Expr::Literal(Literal::String(text))) if is_like => {
            let text = crate::translate::expr::sanitize_string(text);
            match *text.as_bytes() {
                [one] if one != b'%' && one != b'_' => Some(one),
                _ => return Ok(None),
            }
        }
        Some(_) => return Ok(None),
    };
    let bytes = pattern.as_bytes();
    let (all, others): (u8, &[u8]) = if is_like { (b'%', b"_") } else { (b'*', b"?[") };
    let mut letters = Vec::new();
    let mut at = 0;
    while let Some(byte) = bytes.get(at).copied() {
        if byte == 0 || byte == all || others.contains(&byte) {
            break;
        }
        at += 1;
        if Some(byte) == escape {
            if let Some(next) = bytes.get(at) {
                letters.push(*next);
                at += 1;
                continue;
            }
        }
        letters.push(byte);
    }
    let Some(last) = letters.last().copied() else {
        return Ok(None);
    };
    if at == 1 && bytes.first().copied() == escape {
        return Ok(None);
    }
    let mut is_all = bytes.get(at) == Some(&all) && at + 1 == bytes.len();
    let own = &joined.table.columns()[*column];
    let is_text = own.affinity() == Affinity::Text && !matches!(joined.table, Table::Virtual(_));
    if !is_text {
        let mut next = letters.clone();
        *next.last_mut().expect("there is a letter") += 1;
        if letters == b"-" || is_number(&letters) || is_number(&next) {
            return Ok(None);
        }
    }
    let (mut from, mut to) = (letters.clone(), letters);
    let mut next = last;
    if any_case {
        from.make_ascii_uppercase();
        to.make_ascii_lowercase();
        // (`@` would become a letter.)
        is_all &= last != b'A' - 1;
        next = last.to_ascii_lowercase();
    }
    *to.last_mut().expect("there is a letter") = next + 1;
    let (Ok(from), Ok(to)) = (String::from_utf8(from), String::from_utf8(to)) else {
        // The bytes of the limit are no text that a literal can have.
        return Ok(None);
    };
    Ok(Some(Prefix {
        table: *table,
        column: *column,
        collation: if any_case {
            CollationSeq::NOCASE
        } else {
            CollationSeq::BINARY
        },
        from,
        to,
        is_all,
    }))
}

impl Prefix {
    /// The range as conditions on `column`. SQLite reads the BLOBs that begin with the same bytes
    /// in a second scan. Here the range goes on to the end of those, and the LIKE or GLOB, which
    /// is still tested, leaves out what is between.
    fn terms(&self, column: Expr) -> [WhereTerm; 2] {
        let column = match column {
            Expr::Collate(column, _) => *column,
            column => column,
        };
        let name = ast::Name::exact_str(&self.collation.name());
        let column = Expr::Collate(Box::new(column), name);
        let from = Literal::String(format!("'{}'", self.from.replace('\'', "''")));
        let to: String = self.to.bytes().map(|byte| format!("{byte:02x}")).collect();
        let to = Literal::Blob(format!("x'{to}'"));
        let limits = [(Operator::GreaterEquals, from), (Operator::Less, to)];
        limits.map(|(operator, limit)| WhereTerm {
            expr: Expr::Binary(
                Box::new(column.clone()),
                operator,
                Box::new(Expr::Literal(limit)),
            ),
            origin: WhereTermOrigin::Where,
            consumed: true,
            source: Default::default(),
            merge: 0,
        })
    }
}

/// Whether sqlite3AtoF() takes the whole text as a number.
fn is_number(text: &[u8]) -> bool {
    let text = String::from_utf8_lossy(text);
    let text = text.trim();
    let is_digit = text.bytes().any(|byte| byte.is_ascii_digit());
    is_digit && text.parse::<f64>().is_ok()
}

/// An expression that has tests for NULL of columns that are NOT NULL, without them.
fn without_null_tests(query: &Query<'_>, expr: &Expr) -> Option<Expr> {
    use crate::translate::expr::{walk_expr, walk_expr_mut, WalkControl};
    let mut has_one = false;
    let _ = walk_expr(expr, &mut |expr| {
        has_one |= is_null_test_of_not_null(query, expr);
        Ok(WalkControl::Continue)
    });
    if !has_one {
        return None;
    }
    let mut expr = expr.clone();
    let _ = walk_expr_mut(&mut expr, &mut |expr| {
        if is_null_test_of_not_null(query, expr) {
            *expr = Expr::Literal(Literal::Numeric("1".to_string()));
        }
        Ok(WalkControl::Continue)
    });
    Some(expr)
}

/// Whether SQLite has replaced a test for NULL because its column is NOT NULL.
fn is_null_test_of_not_null(query: &Query<'_>, expr: &Expr) -> bool {
    let Some((Expr::Column { table, column, .. }, _)) = constraints::null_test(expr) else {
        return false;
    };
    let Some(joined) = query.tables.find_joined_table_by_internal_id(*table) else {
        return false;
    };
    let join = joined.join_info.as_ref();
    let can_be_null = join.is_some_and(|join| join.is_outer() || join.was_outer);
    let column = &joined.table.columns()[*column];
    !can_be_null && matches!(joined.table, Table::BTree(_)) && column.notnull()
}

/// The columns that the WHERE clause sets to a value, as in `a = 5 AND b = a`. SQLite takes the
/// value in the other conditions (propagateConstants()).
#[derive(Default)]
struct Fixed {
    columns: Vec<FixedColumn>,
    /// Whether one of them has a type that converts nothing. Those count only where they are
    /// compared.
    has_blob: bool,
    /// Whether the conditions that are asked for aren't those of the query itself.
    is_for_part: bool,
}

#[derive(Clone)]
struct FixedColumn {
    table: TableInternalId,
    /// None for the rowid.
    column: Option<usize>,
    affinity: Affinity,
    /// The condition that sets it.
    at: usize,
    value: Expr,
}

fn fixed_columns(query: &Query<'_>) -> Result<Fixed> {
    let mut fixed = Fixed::default();
    let is_own = |term: &&WhereTerm| {
        !term.consumed
            && !matches!(
                term.source,
                TermSource::EndOfBetween | TermSource::PartOfRows
            )
    };
    if query.where_clause.iter().filter(is_own).count() < 2 {
        return Ok(fixed);
    }
    let affinities = TableMetadata::new(Some(query.tables));
    let collations = ExprContext::new(Some(query.tables), query.resolver);
    for (at, term) in query.where_clause.iter().enumerate() {
        let is_part = term.source == TermSource::PartOfRows;
        if term.consumed || is_part || term.origin.is_outer_join() {
            continue;
        }
        let sides = match unwrap_parens(&term.expr)? {
            Expr::Binary(a, Operator::Equals, b) => [(&**b, &**a), (&**a, &**b)],
            Expr::InList {
                lhs,
                not: false,
                rhs,
            } if rhs.len() == 1 => [(&**lhs, &*rhs[0]), (&**lhs, &*rhs[0])],
            _ => continue,
        };
        for (column, value) in sides {
            let (table, place) = match unwrap_parens(column)? {
                Expr::Column {
                    table,
                    column,
                    is_rowid_alias,
                    ..
                } => (*table, (!is_rowid_alias).then_some(*column)),
                Expr::RowId { table, .. } => (*table, None),
                _ => continue,
            };
            let is_there = |other: &FixedColumn| other.table == table && other.column == place;
            if !is_constant(value)
                || get_expr_affinity(value, &affinities) != Affinity::None
                || collations.expr_collation(column)? != CollationSeq::BINARY
                || collations.expr_collation(value)? != CollationSeq::BINARY
                || fixed.columns.iter().any(is_there)
            {
                continue;
            }
            let affinity = get_expr_affinity(column, &affinities);
            fixed.has_blob |= matches!(affinity, Affinity::Blob | Affinity::None);
            fixed.columns.push(FixedColumn {
                table,
                column: place,
                affinity,
                at,
                value: value.clone(),
            });
        }
    }
    Ok(fixed)
}

impl Fixed {
    fn of_part(&self) -> Self {
        Self {
            columns: self.columns.clone(),
            has_blob: self.has_blob,
            is_for_part: true,
        }
    }

    fn find(&self, expr: &Expr, at: usize) -> Option<&FixedColumn> {
        let (table, place) = match expr {
            Expr::Column {
                table,
                column,
                is_rowid_alias,
                ..
            } => (*table, (!is_rowid_alias).then_some(*column)),
            Expr::RowId { table, .. } => (*table, None),
            _ => return None,
        };
        let mut all = self.columns.iter();
        all.find(|own| {
            own.table == table && own.column == place && (self.is_for_part || own.at != at)
        })
    }

    /// The condition with the values in it, if it has one of the columns.
    fn replace(&self, query: &Query<'_>, term: &WhereTerm, at: usize) -> Option<Expr> {
        if self.columns.is_empty() || term.origin.is_outer_join() {
            return None;
        }
        let is_blob = |own: &FixedColumn| matches!(own.affinity, Affinity::Blob | Affinity::None);
        let mut expr = term.expr.clone();
        let mut has_one = false;
        if let Expr::Binary(a, op, b) = &mut expr {
            if self.has_blob && (is_search(*op) || *op == Operator::NotEquals) {
                let affinities = TableMetadata::new(Some(query.tables));
                let is_text = get_expr_affinity(a, &affinities) == Affinity::Text;
                for side in [Some(a), Some(b).filter(|_| !is_text)]
                    .into_iter()
                    .flatten()
                {
                    if let Some(own) = self.find(side, at) {
                        **side = own.value.clone();
                        has_one = true;
                    }
                }
            }
        }
        let _ = crate::translate::expr::walk_expr_mut(&mut expr, &mut |expr| {
            if let Some(own) = self.find(expr, at).filter(|own| !is_blob(own)) {
                *expr = own.value.clone();
                has_one = true;
                return Ok(crate::translate::expr::WalkControl::SkipChildren);
            }
            Ok(crate::translate::expr::WalkControl::Continue)
        });
        has_one.then_some(expr)
    }
}

fn is_search(operator: Operator) -> bool {
    matches!(
        operator,
        Operator::Equals
            | Operator::Is
            | Operator::Less
            | Operator::LessEquals
            | Operator::Greater
            | Operator::GreaterEquals
    )
}

fn without_collation(mut expr: &Expr) -> &Expr {
    loop {
        expr = match expr {
            Expr::Collate(inner, _) => inner,
            Expr::Parenthesized(inner) if inner.len() == 1 => &inner[0],
            _ => return expr,
        };
    }
}

/// Whether an index can have the expression (exprMightBeIndexed()).
fn is_indexed(query: &Query<'_>, expr: &Expr) -> bool {
    if matches!(expr, Expr::Column { .. } | Expr::RowId { .. }) {
        return true;
    }
    query.tables.joined_tables().iter().any(|table| {
        let all = query.available_indexes.indexes_for_table(table.internal_id);
        all.into_iter()
            .flat_map(|all| all.iter())
            .any(|index| index_expression_position(index, expr, table).is_some())
    })
}

/// sqlite3ExprIsConstant()
fn is_constant(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(_) | Expr::Parameter(_) => true,
        Expr::Unary(_, inner) | Expr::Collate(inner, _) => is_constant(inner),
        Expr::Parenthesized(inner) => inner.iter().all(|e| is_constant(e)),
        Expr::Binary(a, _, b) => is_constant(a) && is_constant(b),
        Expr::Cast { expr, .. } => is_constant(expr),
        _ => false,
    }
}

/// The IN that SQLite makes of an OR (case 1 of exprAnalyzeOrTerm()) is a term of its own in
/// the WHERE clause here. Returns the OR that `list` is from.
fn or_of_list(terms: &[Term], list: &Expr) -> Option<usize> {
    let Expr::InList {
        lhs,
        not: false,
        rhs,
    } = list
    else {
        return None;
    };
    let is_it = |term: &Term| {
        let is_part = |part: &Expr| match part {
            Expr::Binary(a, Operator::Equals, b) => {
                [(a, b), (b, a)].iter().any(|(column, value)| {
                    exprs_are_equivalent(without_collation(column), lhs)
                        && rhs.iter().any(|one| exprs_are_equivalent(one, value))
                })
            }
            _ => false,
        };
        !term.parts.is_empty() && term.parts.iter().all(is_part)
    };
    terms.iter().position(is_it)
}

/// What a search can use of the terms, in the order of SQLite: the terms, and then what it
/// makes of them, from the last term to the first.
fn searches_of<'c>(
    query: &Query<'_>,
    fixed: &Fixed,
    tables: &[TableInfo],
    terms: &[Term],
    constraints: &[(usize, &'c [Constraint])],
    where_clause: &[WhereTerm],
    numbers: &Cell<usize>,
) -> Result<Vec<Search<'c>>> {
    let left_of = |constraint: &Constraint, table: usize| {
        let info = &tables[table];
        match constraint.table_col_pos {
            _ if constraint.is_rowid => Left::Rowid,
            Some(at) if info.has_rowid && info.rowid_column == Some(at) => Left::Rowid,
            Some(at) => Left::Column(at),
            None => Left::Expression,
        }
    };
    // (A disjunct that is only `(a, b) IN (SELECT ...)` isn't searched for.)
    let is_only_part = where_clause.len() == 1 && !std::ptr::eq(where_clause, query.where_clause);
    // (Each with what it is made of: nothing, or the how manieth of a term.)
    let mut all: Vec<((bool, usize, usize), Search<'c>)> = Vec::new();
    for (table, list) in constraints {
        for constraint in *list {
            let (at, side) = constraint.where_clause_pos;
            let found = terms
                .iter()
                .position(|t| t.at == at || t.second == Some(at) || t.list == Some(at));
            let of_or = where_clause[at].source == TermSource::Or;
            let found = found.or_else(|| match where_clause[at].source {
                TermSource::FirstOfRows(whole) => terms.iter().position(|t| t.at == whole),
                _ => None,
            });
            let of_rows = matches!(where_clause[at].source, TermSource::FirstOfRows(_));
            let Some(place) = found.or_else(|| of_or.then_some(0)) else {
                continue;
            };
            let term = &terms[place];
            let expr = &where_clause[at].expr;
            let with_values = fixed.replace(query, &where_clause[at], at);
            let value_of = |expr: &Expr| match (expr, side) {
                (Expr::Binary(a, _, _), BinaryExprSide::Lhs) => Some((**a).clone()),
                (Expr::Binary(_, _, b), BinaryExprSide::Rhs) => Some((**b).clone()),
                _ => None,
            };
            let origin = where_clause[at].origin.join_origin();
            let outer = origin.and_then(|origin| origin.outer_table());
            let needs = match with_values.as_ref().and_then(value_of) {
                Some(value) => mask_of(query, &value)?,
                None => constraint.lhs_mask.iter().fold(0, |mask, t| mask | 1 << t),
            };
            let (right, is_equivalence) =
                right_side(query, tables, constraint, expr, outer.is_some())?;
            let is_fixed = (with_values.as_ref().and_then(value_of))
                .is_some_and(|value| Some(value) != value_of(expr));
            let (right, is_equivalence) = match is_fixed {
                true => (None, false),
                false => (right, is_equivalence),
            };
            if constraint.row.is_some() && is_only_part {
                continue;
            }
            let order = if of_or {
                (true, usize::MAX, 0)
            } else if let Some(row) = &constraint.row {
                (true, usize::MAX - place, row.column)
            } else if term.second.is_some() {
                (true, usize::MAX - place, usize::from(term.at != at))
            } else if (term.at != at && !of_rows)
                || (side == BinaryExprSide::Lhs && term.is_mirrored)
            {
                (true, usize::MAX - place, 0)
            } else {
                (false, place, 0)
            };
            let search = Search {
                id: next(numbers),
                term: if of_or { 0 } else { term.id },
                table: *table,
                left: left_of(constraint, *table),
                op: op_of(constraint, where_clause),
                needs,
                right,
                is_equivalence,
                is_of_outer_join: outer.is_some(),
                at,
                constraint: Some(constraint),
                truth: if of_or { None } else { term.truth },
            };
            all.push((order, search));
        }
    }
    for (place, term) in terms.iter().enumerate() {
        let origin = where_clause[term.at].origin.join_origin();
        let is_of_outer_join = origin.is_some_and(|origin| origin.is_outer());
        let prefix = term
            .prefix
            .as_ref()
            .map(|prefix| (prefix.table, prefix.column));
        let not_null = not_null_column(&where_clause[term.at].expr).filter(|_| !term.is_settled);
        let Some((table, column)) = prefix.or(not_null.filter(|_| !is_of_outer_join)) else {
            continue;
        };
        let mut joined = query.tables.joined_tables().iter();
        let Some(table) = joined.position(|joined| joined.internal_id == table) else {
            continue;
        };
        let info = &tables[table];
        if constraints.iter().all(|(at, _)| *at != table)
            || (info.has_rowid && info.rowid_column == Some(column))
        {
            continue;
        }
        let search = Search {
            id: next(numbers),
            // (The term is still tested if it is more than the range.)
            term: match &term.prefix {
                Some(prefix) if !prefix.is_all => 0,
                _ => term.id,
            },
            table,
            left: Left::Column(column),
            op: Some(if prefix.is_some() {
                Op::Prefix
            } else {
                Op::NotNull
            }),
            needs: 0,
            right: None,
            is_equivalence: false,
            is_of_outer_join,
            at: term.at,
            constraint: None,
            truth: term.truth,
        };
        all.push(((true, usize::MAX - place, 0), search));
    }
    all.sort_by_key(|(order, _)| *order);
    Ok(all.into_iter().map(|(_, search)| search).collect())
}

/// The column that `column IS NOT NULL` tests.
fn not_null_column(expr: &Expr) -> Option<(TableInternalId, usize)> {
    match constraints::null_test(expr)? {
        (Expr::Column { table, column, .. }, false) => Some((*table, *column)),
        _ => None,
    }
}

/// The column on the right side of a condition, and whether it has the value of the left side
/// in every row of the result (termIsEquivalence()).
fn right_side(
    query: &Query<'_>,
    tables: &[TableInfo],
    constraint: &Constraint,
    expr: &Expr,
    is_of_outer_join: bool,
) -> Result<(Option<(usize, Left)>, bool)> {
    let Expr::Binary(a, op, b) = unwrap_parens(expr)? else {
        return Ok((None, false));
    };
    let value = match constraint.where_clause_pos.1 {
        BinaryExprSide::Lhs => a,
        BinaryExprSide::Rhs => b,
    };
    let place = |id: &TableInternalId| {
        let mut all = query.tables.joined_tables().iter();
        all.position(|table| table.internal_id == *id)
    };
    let right = match without_collation(value) {
        Expr::RowId { table, .. } => place(table).map(|at| (at, Left::Rowid)),
        Expr::Column { table, column, .. } => place(table).map(|at| {
            let is_rowid = tables[at].has_rowid && tables[at].rowid_column == Some(*column);
            (
                at,
                if is_rowid {
                    Left::Rowid
                } else {
                    Left::Column(*column)
                },
            )
        }),
        _ => None,
    };
    if right.is_none() || is_of_outer_join || !matches!(op, Operator::Equals | Operator::Is) {
        return Ok((right, false));
    }
    let affinities = TableMetadata::new(Some(query.tables));
    let (one, other) = (
        get_expr_affinity(a, &affinities),
        get_expr_affinity(b, &affinities),
    );
    if one != other && !(one.is_numeric() && other.is_numeric()) {
        return Ok((right, false));
    }
    let collations = ExprContext::new(Some(query.tables), query.resolver);
    let is_same = constraint.collation == Some(CollationSeq::BINARY)
        || collations.expr_collation(a)? == collations.expr_collation(b)?;
    Ok((right, is_same))
}

/// Whether conditions can be tested without the row of a table, in their order: each with its
/// places in the WHERE clause, and whether it is an equality.
fn lookups_of(main: &Clause<'_>) -> Vec<([Option<usize>; 2], bool)> {
    let whole = |term: &Term| {
        let places = if term.is_settled {
            [None, None]
        } else {
            [Some(term.at), term.second]
        };
        (places, term.reduces > 0)
    };
    let mut all: Vec<_> = main.terms.iter().map(whole).collect();
    for term in main.terms.iter().rev() {
        let one = |at| ([Some(at), None], false);
        if term.prefix.is_some() {
            all.extend([one(term.at); 2]);
        } else if let Some(second) = term.second {
            all.extend([one(term.at), one(second)]);
        } else if let Some(list) = term.list {
            all.push(one(list));
        } else if term.is_mirrored || main.searches.iter().any(|s| s.is_not_null_of(term)) {
            all.push(whole(term));
        }
    }
    let of_or = main.where_clause.iter().enumerate();
    let of_or = of_or.filter(|(_, term)| term.source == TermSource::Or);
    all.extend(of_or.map(|(at, _)| ([Some(at), None], false)));
    all
}

fn op_of(constraint: &Constraint, where_clause: &[WhereTerm]) -> Option<Op> {
    let expr = &where_clause.get(constraint.where_clause_pos.0)?.expr;
    let is_null = || match unwrap_parens(expr) {
        Ok(Expr::IsNull(_)) => true,
        Ok(Expr::Binary(_, _, value)) => {
            matches!(unwrap_parens(value), Ok(Expr::Literal(Literal::Null)))
        }
        _ => false,
    };
    match constraint.operator {
        ConstraintOperator::In { not: false, .. } => Some(match unwrap_parens(expr) {
            Ok(Expr::InList { rhs, .. }) if rhs.len() == 1 && is_constant(&rhs[0]) => Op::Equal,
            Ok(Expr::InList { rhs, .. }) => Op::In {
                values: log_est(rhs.len() as u32),
                is_query: false,
            },
            // A query gives 25 rows.
            _ => Op::In {
                values: 46,
                is_query: true,
            },
        }),
        ConstraintOperator::In { .. } | ConstraintOperator::Like { .. } => None,
        ConstraintOperator::AstNativeOperator(operator) => match operator {
            Operator::Equals => Some(Op::Equal),
            Operator::Is if is_null() => Some(Op::IsNull),
            Operator::Is => Some(Op::Is),
            Operator::Greater | Operator::GreaterEquals => Some(Op::Above),
            Operator::Less | Operator::LessEquals => Some(Op::Below),
            _ => None,
        },
    }
}

fn table_bit(query: &Query<'_>, id: TableInternalId) -> Mask {
    let mut all = query.tables.joined_tables().iter();
    all.position(|table| table.internal_id == id)
        .map_or(0, |at| 1 << at)
}

fn parts_of_or(expr: &Expr) -> Result<Vec<Expr>> {
    let mut parts = Vec::new();
    let mut rest = vec![expr];
    while let Some(next) = rest.pop() {
        match unwrap_parens(next)? {
            Expr::Binary(a, Operator::Or, b) => rest.extend([&**b, &**a]),
            part => parts.push(part.clone()),
        }
    }
    Ok(parts)
}

/// By how much `column = value` makes a guess of the rows smaller.
fn reduction_by(value: &Expr) -> i32 {
    let is = |expr: &Expr, all: &[&str]| matches!(expr, Expr::Literal(Literal::Numeric(text)) if all.contains(&text.as_str()));
    let is_small = match value {
        Expr::Unary(UnaryOperator::Negative, inner) => is(inner, &["0", "1"]),
        other => is(other, &["0", "1"]),
    };
    if is_small {
        10
    } else {
        20
    }
}

/// A column of an index.
struct KeyColumn {
    /// Its place in the table, or None for an expression.
    column: Option<usize>,
    /// Whether it is the rowid, also as an INTEGER PRIMARY KEY that is a column of the index.
    is_rowid: bool,
    descends: bool,
    collation: CollationSeq,
}

/// An index of a table, or the table itself.
struct IndexInfo {
    /// None for the table.
    index: Option<Arc<Index>>,
    /// Whether the rows of the table are in the order of the rowid here.
    is_rowid: bool,
    /// The columns that the entries are ordered by, and how many of them are the key.
    columns: Vec<KeyColumn>,
    keys: usize,
    is_unique: bool,
    /// Whether it is unique, and no column of its key can be NULL.
    is_unique_not_null: bool,
    is_primary_key: bool,
    is_partial: bool,
    is_covering: bool,
    has_stats: bool,
    /// Whether a search for a whole key finds too many rows (bLowQual).
    is_useless_for_equality: bool,
    /// How many rows it has, and how many have the same values in the first columns
    /// (aiRowLogEst).
    rows: Vec<i32>,
    /// What it costs to go to the next entry, next to what the table costs.
    step: i32,
    /// Whether an entry is smaller than a row.
    is_smaller: bool,
}

impl IndexInfo {
    fn rows_of_key(&self, columns: usize) -> i32 {
        self.rows.get(columns).copied().unwrap_or(0)
    }
}

struct TableInfo {
    indexes: Vec<IndexInfo>,
    /// The tables that have to be read before it.
    needs: Mask,
    has_rowid: bool,
    rows: i32,
    is_left_joined: bool,
    /// Of each column whether it can't be NULL.
    not_null: Vec<bool>,
    rowid_column: Option<usize>,
    /// Whether it is a query in FROM, and what SQLite thinks of that.
    is_query: bool,
    estimate: Option<SqliteEstimate>,
}

const COLUMN_EQ: u32 = 1;
const COLUMN_RANGE: u32 = 2;
const COLUMN_IN: u32 = 4;
const COLUMN_NULL: u32 = 8;
const TOP_LIMIT: u32 = 16;
const BOTTOM_LIMIT: u32 = 32;
const ONLY_INDEX: u32 = 64;
const ROWID: u32 = 128;
const INDEXED: u32 = 256;
const ONE_ROW: u32 = 512;
const MULTI_OR: u32 = 1024;
const AUTOMATIC: u32 = 2048;
const SKIP_SCAN: u32 = 4096;
const VIRTUAL: u32 = 8192;
const IS_ORDERED: u32 = 16384;
/// The lower limit is that the value isn't NULL.
const ABOVE_NULL: u32 = 32768;

/// A way to read a table (WhereLoop).
#[derive(Clone)]
struct Loop {
    table: usize,
    needs: Mask,
    /// Which index can give the order that is wanted, if this is a scan for that.
    sorts: usize,
    setup: i32,
    run: i32,
    out: i32,
    flags: u32,
    index: Option<usize>,
    equal: usize,
    skipped: usize,
    /// What it uses. None for a column that is skipped.
    terms: Vec<Option<Used>>,
}

/// A condition that a loop uses.
#[derive(Clone, Copy)]
struct Used {
    search: usize,
    term: usize,
    op: Option<Op>,
    truth: Option<i32>,
}

impl Loop {
    fn is(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }

    fn uses(&self, term: usize) -> bool {
        self.terms.iter().flatten().any(|used| used.term == term)
    }
}

/// The conditions of a part of an OR.
fn terms_of_part(part: &Expr, origin: WhereTermOrigin) -> Vec<WhereTerm> {
    let mut exprs: Vec<Expr> = Vec::new();
    let between = between_ends(part);
    break_predicate_at_and_boundaries(part.clone(), &mut exprs);
    let terms = exprs.into_iter().zip(between);
    let terms = terms.map(|(expr, ends_between)| WhereTerm {
        expr,
        origin,
        consumed: false,
        source: if ends_between {
            TermSource::EndOfBetween
        } else {
            TermSource::Query
        },
        merge: 0,
    });
    let mut terms: Vec<WhereTerm> = terms.collect();
    add_first_of_rows(&mut terms);
    terms
}

/// An order of some tables (WherePath).
#[derive(Clone, Default)]
struct Path {
    tables: Mask,
    rows: i32,
    cost: i32,
    /// The cost without a sort.
    unsorted: i32,
    /// How many terms of the order that is wanted it has, or None if that isn't known yet.
    ordered: Option<usize>,
    /// The tables that are read from the end for that.
    reversed: Mask,
    loops: Vec<usize>,
}

/// The ways to run a disjunct: what each needs, its cost and its rows (WhereOrSet).
type OrSet = Vec<(Mask, i32, i32)>;

/// whereOrInsert()
fn insert_into(set: &mut OrSet, (needs, run, out): (Mask, i32, i32)) {
    for found in set.iter_mut() {
        if run <= found.1 && found.0 & needs == needs {
            *found = (needs, run, found.2.min(out));
            return;
        }
        if found.1 <= run && found.0 & needs == found.0 {
            return;
        }
    }
    if set.len() < MOST_OF_OR {
        set.push((needs, run, out));
        return;
    }
    let Some(least) = set.iter_mut().min_by_key(|found| found.1) else {
        return;
    };
    if least.1 > run {
        *least = (needs, run, least.2.min(out));
    }
}

struct Builder<'a, 'q> {
    query: &'a Query<'q>,
    tables: Vec<TableInfo>,
    main: &'a Clause<'a>,
    fixed: &'a Fixed,
    lookups: Vec<([Option<usize>; 2], bool)>,
    numbers: &'a Cell<usize>,
    loops: Vec<Loop>,
    /// The `sorts` of the loop that was made last. SQLite doesn't reset it for an automatic index.
    last_sorts: usize,
    /// The conditions, if the query is that for a part of an OR. It has no order.
    part: Option<Vec<Expr>>,
    /// Whether the rows are distinct by themselves, so that no order helps with that.
    is_settled_distinct: bool,
}

impl Search<'_> {
    fn is_not_null_of(&self, term: &Term) -> bool {
        self.term == term.id && self.op == Some(Op::NotNull)
    }

    fn used(&self) -> Used {
        Used {
            search: self.id,
            term: self.term,
            op: self.op,
            truth: self.truth,
        }
    }
}

/// An operator of a constraint (WO_EQ and its like).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Equal,
    Is,
    IsNull,
    In {
        /// The logarithm of how many values the list has.
        values: i32,
        is_query: bool,
    },
    Above,
    Below,
    /// `column IS NOT NULL`, which SQLite takes as `column > NULL`.
    NotNull,
    /// A LIKE or GLOB with a pattern that begins with letters, as the range of the texts that
    /// begin with them.
    Prefix,
}

impl Builder<'_, '_> {
    /// A search for one row needs no comparison (whereShortCut()).
    fn short_cut(&mut self, clause: &Clause<'_>, at: usize, ready: Mask) -> bool {
        let table = &self.query.tables.joined_tables()[at];
        if table.indexed.is_some() || table.btree().is_none() {
            return false;
        }
        let of = at;
        let info = &self.tables[of];
        let mut found = None;
        let order = info.indexes.iter().enumerate();
        for (at, index) in order {
            let of_key = |position: usize| {
                let all = self.scan_terms(clause, of, at, position);
                all.into_iter().find(|search| {
                    let is_op = search.op == Some(Op::Equal)
                        || (search.op == Some(Op::Is) && index.is_unique_not_null);
                    is_op && search.needs & !ready == 0
                })
            };
            if index.is_partial || !(index.is_unique || index.is_rowid) || index.keys > 3 {
                continue;
            }
            let terms: Option<Vec<_>> = (0..index.keys).map(of_key).collect();
            if let Some(terms) = terms {
                found = Some((at, terms));
                break;
            }
        }
        let Some((at, terms)) = found else {
            return false;
        };
        let index = &info.indexes[at];
        self.loops.push(Loop {
            table: of,
            needs: 0,
            sorts: 0,
            setup: 0,
            run: if index.is_rowid { 33 } else { 39 },
            out: 1,
            flags: COLUMN_EQ | ONE_ROW | if index.is_rowid { ROWID } else { INDEXED },
            index: Some(at),
            equal: terms.len(),
            skipped: 0,
            terms: terms.iter().map(|search| Some(search.used())).collect(),
        });
        true
    }

    /// whereLoopAddAll()
    fn add_all(&mut self) -> Result<()> {
        for table in 0..self.tables.len() {
            let joined = &self.query.tables.joined_tables()[table];
            if let Table::Virtual(of) = &joined.table {
                self.add_virtual(table, of)?;
                continue;
            }
            self.add_table(table, self.main, &mut None);
            self.add_or(table, self.main, &mut None)?;
        }
        Ok(())
    }

    /// The conditions for a column of an index, in the order that SQLite finds them in.
    fn scan_terms<'c>(
        &self,
        clause: &'c Clause<'c>,
        table: usize,
        index: usize,
        position: usize,
    ) -> Vec<&'c Search<'c>> {
        let info = &self.tables[table];
        let index = &info.indexes[index];
        let Some(key) = index.columns.get(position) else {
            return Vec::new();
        };
        let joined = &self.query.tables.joined_tables()[table];
        if key.is_rowid {
            return self.scan(clause, (table, Left::Rowid), |_| true, |_| true);
        }
        let Some(own) = index.index.as_deref() else {
            // (The table without rowid, which has no index in the plan then.)
            return Vec::new();
        };
        let left = key.column.map_or(Left::Expression, Left::Column);
        let affinity = key.column.map(|at| joined.table.columns()[at].affinity());
        let serves = |search: &Search<'_>| {
            let Some(constraint) = search.constraint else {
                let Left::Column(column) = search.left else {
                    return false;
                };
                if search.op == Some(Op::Prefix) {
                    return self
                        .prefix(clause, search)
                        .is_some_and(|prefix| prefix.collation == key.collation);
                }
                let other = &self.query.tables.joined_tables()[search.table];
                return other.table.columns()[column].collation() == key.collation;
            };
            constraint.is_served_in_sqlite(affinity, &key.collation)
        };
        let is_key = |search: &Search<'_>| {
            let expr = search.constraint.and_then(|c| c.expr.as_ref());
            expr.is_some_and(|e| index_expression_position(own, e, joined) == Some(position))
        };
        self.scan(clause, (table, left), serves, is_key)
    }

    /// The range that a search for the beginning of a text is for.
    fn prefix<'c>(&self, clause: &'c Clause<'c>, search: &Search<'_>) -> Option<&'c Prefix> {
        let mut next = Some(clause);
        while let Some(clause) = next {
            if clause.searches.iter().any(|own| own.id == search.id) {
                let term = clause.terms.iter().find(|term| term.at == search.at);
                return term.and_then(|term| term.prefix.as_ref());
            }
            next = clause.outer;
        }
        None
    }

    /// The conditions on a column, and on those that are equal to it (whereScanNext()).
    /// `serves` says whether an index can use one, and `is_key` whether an expression is the
    /// one that is asked for.
    fn scan<'c>(
        &self,
        clause: &'c Clause<'c>,
        wanted: (usize, Left),
        serves: impl Fn(&Search<'_>) -> bool,
        is_key: impl Fn(&Search<'_>) -> bool,
    ) -> Vec<&'c Search<'c>> {
        let mut found = Vec::new();
        let mut same = vec![wanted];
        let mut at = 0;
        while let Some((table, left)) = same.get(at).copied() {
            let mut next = Some(clause);
            while let Some(clause) = next {
                for search in &clause.searches {
                    if search.table != table
                        || search.left != left
                        || (left == Left::Expression && !is_key(search))
                        || (at > 0 && search.is_of_outer_join)
                    {
                        continue;
                    }
                    if let Some(right) = search.right.filter(|_| search.is_equivalence) {
                        if same.len() < MOST_EQUAL_COLUMNS && !same.contains(&right) {
                            same.push(right);
                        }
                    }
                    let Some(op) = search.op else {
                        continue;
                    };
                    let is_equality = matches!(op, Op::Equal | Op::Is);
                    if (op != Op::IsNull && !serves(search))
                        || (is_equality && search.right == Some(wanted))
                    {
                        continue;
                    }
                    found.push(search);
                }
                next = clause.outer;
            }
            at += 1;
        }
        found
    }

    /// The constraints for the key of an automatic index (constructAutomaticIndex()).
    fn automatic_keys(&self, table: usize, ready: Mask) -> Vec<usize> {
        let constraints = &self.query.constraints[table].constraints;
        let mut columns = Vec::new();
        let mut keys = Vec::new();
        for search in &self.main.searches {
            let Left::Column(column) = search.left else {
                continue;
            };
            if !self.drives_index(self.main, search, table)
                || search.needs & !ready != 0
                || columns.contains(&column)
            {
                continue;
            }
            let own = search.constraint;
            let at = constraints
                .iter()
                .position(|c| own.is_some_and(|own| std::ptr::eq(own, c)));
            if let Some(at) = at {
                columns.push(column);
                keys.push(at);
            }
        }
        keys
    }

    /// Whether an automatic index can be made for a condition (termCanDriveIndex()).
    fn drives_index(&self, clause: &Clause<'_>, search: &Search<'_>, table: usize) -> bool {
        let Left::Column(column) = search.left else {
            return false;
        };
        search.table == table
            && matches!(search.op, Some(Op::Equal | Op::Is))
            && self.is_fit_for_join(clause, search, table)
            && search.constraint.is_some_and(|c| {
                let joined = &self.query.tables.joined_tables()[table];
                c.satisfies_index_affinity(joined.table.columns()[column].affinity())
            })
    }

    /// Whether a term can be used before the NULL row of an outer join is made
    /// (constraintCompatibleWithOuterJoin()).
    fn is_fit_for_join(&self, clause: &Clause<'_>, search: &Search<'_>, table: usize) -> bool {
        if !self.tables[table].is_left_joined {
            return true;
        }
        let mut next = Some(clause);
        while let Some(clause) = next {
            if clause.searches.iter().any(|own| own.id == search.id) {
                let origin = clause.where_clause[search.at].origin.join_origin();
                let own = self.query.tables.joined_tables()[table].internal_id;
                return origin.and_then(|origin| origin.outer_table()) == Some(own);
            }
            next = clause.outer;
        }
        false
    }

    /// whereLoopAddBtree()
    fn add_table(&mut self, table: usize, clause: &Clause<'_>, or_set: &mut Option<OrSet>) {
        let joined = &self.query.tables.joined_tables()[table];
        let rows = self.tables[table].rows;
        let needs = self.tables[table].needs;
        let own = 1 << table;
        let automatic = self.query.allows_automatic_index
            && self.part.is_none()
            && clause.outer.is_none()
            && or_set.is_none()
            && joined.indexed.is_none()
            && self.tables[table].has_rowid;
        if automatic {
            let info = &self.tables[table];
            let mut made = Vec::new();
            for search in &clause.searches {
                if search.needs & own != 0 || !self.drives_index(clause, search, table) {
                    continue;
                }
                // (An index of a query costs less: nobody can make one for it.)
                let more = if info.is_query { -25 } else { 28 };
                made.push(Loop {
                    table,
                    needs: needs | search.needs,
                    sorts: self.last_sorts,
                    setup: (log_of(rows) + rows + more).max(0),
                    run: add(log_of(rows), 43),
                    out: 43,
                    flags: AUTOMATIC,
                    index: None,
                    equal: 1,
                    skipped: 0,
                    terms: vec![Some(search.used())],
                });
            }
            for scan in made {
                self.insert(scan, or_set);
            }
        }
        for at in 0..self.tables[table].indexes.len() {
            let info = &self.tables[table].indexes[at];
            let rows = info.rows_of_key(0);
            let helps = self.might_help_order(table, info);
            self.last_sorts = if helps { at + 1 } else { 0 };
            let mut scan = Loop {
                table,
                needs,
                sorts: if helps { at + 1 } else { 0 },
                setup: 0,
                run: 0,
                out: rows,
                flags: if info.is_rowid { ROWID } else { INDEXED },
                index: Some(at),
                equal: 0,
                skipped: 0,
                terms: Vec::new(),
            };
            if info.is_covering && !info.is_rowid {
                scan.flags |= ONLY_INDEX;
            }
            let is_forced = matches!(&joined.indexed, Some(ast::Indexed::IndexedBy(_)));
            let whole = if info.is_rowid {
                Some(rows + 16)
            } else if helps
                || !self.tables[table].has_rowid
                || info.is_partial
                || is_forced
                || (info.is_covering && info.is_smaller && !self.query.is_for_write)
            {
                let mut run = rows + info.step;
                if !info.is_covering {
                    // Terms that need only the index spare the row.
                    let mut lookups = rows + 16;
                    for (places, is_equality) in &self.lookups {
                        let mut both = places.iter().flatten().copied();
                        if !both.all(|at| self.is_in_index(table, info, at)) {
                            break;
                        }
                        lookups -= if *is_equality { 20 } else { 1 };
                    }
                    run = add(run, lookups);
                }
                Some(run)
            } else {
                None
            };
            if let Some(run) = whole {
                let mut whole = scan.clone();
                whole.run = run;
                let stands_for = self.tables[table].estimate.filter(|e| e.is_virtual);
                if let Some(estimate) = stands_for {
                    (whole.run, whole.out) = (estimate.cost, estimate.rows);
                    self.insert(whole, or_set);
                    continue;
                }
                self.adjust_output(clause, &mut whole, rows);
                self.insert(whole, or_set);
            }
            scan.sorts = if helps { at + 1 } else { 0 };
            self.add_search(clause, &mut scan, 0, or_set);
        }
    }

    /// whereLoopAddVirtual()
    fn add_virtual(&mut self, table: usize, of: &VirtualTable) -> Result<()> {
        let constraints = &self.query.constraints[table].constraints;
        let mut all = constraints::virtual_table_constraints(constraints, table);
        all.retain(|(info, _)| {
            let at = constraints[info.index].where_clause_pos.0;
            !self.query.where_clause[at].consumed
        });
        let needs_of = |at: usize| {
            let mask = &constraints[at].lhs_mask;
            mask.iter().fold(0, |mask: Mask, table| mask | 1 << table)
        };
        let needs = self.tables[table].needs;
        // The first time all tables can be before this one.
        let best = self.add_virtual_one(table, of, &all, Mask::MAX)?;
        if best.is_none_or(|best| best & !needs != 0) {
            let mut masks: Vec<Mask> = all.iter().map(|(info, _)| needs_of(info.index)).collect();
            masks.iter_mut().for_each(|mask| *mask &= !needs);
            masks.sort_unstable();
            masks.dedup();
            let mut has_none = false;
            for mask in masks.into_iter().filter(|mask| *mask != 0) {
                if best.is_some_and(|best| best & !needs == mask) {
                    continue;
                }
                let found = self.add_virtual_one(table, of, &all, mask | needs)?;
                has_none |= found == Some(needs);
            }
            if !has_none {
                self.add_virtual_one(table, of, &all, needs)?;
            }
        }
        Ok(())
    }

    /// Asks the virtual table for a plan that uses constraints on the tables `usable`. Returns the
    /// tables that the plan needs (whereLoopAddVirtualOne()).
    fn add_virtual_one(
        &mut self,
        table: usize,
        of: &VirtualTable,
        all: &[(turso_ext::ConstraintInfo, Mask)],
        usable: Mask,
    ) -> Result<Option<Mask>> {
        let infos: Vec<_> = (all.iter())
            .map(|(info, needs)| turso_ext::ConstraintInfo {
                usable: needs & !usable == 0,
                ..*info
            })
            .collect();
        let found = match of.best_index(&infos, &[]) {
            Ok(found) => found,
            Err(turso_ext::ResultCode::ConstraintViolation) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut scan = Loop {
            table,
            needs: self.tables[table].needs,
            sorts: 0,
            setup: 0,
            run: log_est_of_cost(found.estimated_cost),
            out: log_est(found.estimated_rows),
            flags: VIRTUAL,
            index: None,
            equal: 0,
            skipped: 0,
            terms: Vec::new(),
        };
        for ((info, needs), usage) in all.iter().zip(&found.constraint_usages) {
            if usage.argv_index.is_some() {
                scan.needs |= needs;
                let constraint = &self.query.constraints[table].constraints[info.index];
                let (at, _) = constraint.where_clause_pos;
                let term = self.main.terms.iter().find(|term| term.at == at);
                scan.terms.push(term.map(|term| Used {
                    search: usize::MAX,
                    term: term.id,
                    op: None,
                    truth: None,
                }));
            }
        }
        let needs = scan.needs;
        self.insert(scan, &mut None);
        Ok(Some(needs))
    }

    /// Whether an index has all columns that a term of the WHERE clause needs
    /// (sqlite3ExprCoveredByIndex()).
    fn is_in_index(&self, table: usize, info: &IndexInfo, term: usize) -> bool {
        let joined = &self.query.tables.joined_tables()[table];
        let id = joined.internal_id;
        let mut all = true;
        let expr = match &self.part {
            Some(part) => &part[term],
            None => &self.query.where_clause[term].expr,
        };
        let _ = crate::translate::expr::walk_expr(expr, &mut |expr| {
            if let Expr::Column { table, column, .. } = expr {
                let has = |key: &KeyColumn| key.column == Some(*column);
                let is_rowid = self.tables_rowid(id) == Some(*column);
                all &= *table != id || is_rowid || info.columns.iter().any(has);
            }
            Ok(crate::translate::expr::WalkControl::Continue)
        });
        all
    }

    fn tables_rowid(&self, id: TableInternalId) -> Option<usize> {
        let mut all = self.query.tables.joined_tables().iter();
        let at = all.position(|table| table.internal_id == id)?;
        self.tables.get(at)?.rowid_column
    }

    /// whereLoopAddBtreeIndex()
    fn add_search(
        &mut self,
        clause: &Clause<'_>,
        scan: &mut Loop,
        times: i32,
        or_set: &mut Option<OrSet>,
    ) {
        let saved = scan.clone();
        let (table, at) = (scan.table, scan.index.unwrap_or(0));
        let info = &self.tables[table].indexes[at];
        if saved.equal >= info.columns.len() {
            return;
        }
        let rows = info.rows_of_key(0);
        let log_rows = log_of(rows);
        let found = self.scan_terms(clause, table, at, saved.equal);
        for search in found {
            let info = &self.tables[table].indexes[at];
            let key = &info.columns[saved.equal];
            let Some(op) = search.op else {
                continue;
            };
            if saved.is(BOTTOM_LIMIT) && op != Op::Below {
                continue;
            }
            if search.needs & (1 << table) != 0 || !self.is_fit_for_join(clause, search, table) {
                continue;
            }
            if info.is_useless_for_equality && matches!(op, Op::Equal | Op::In { .. } | Op::Is) {
                continue;
            }
            // (The rowid at the end of an entry, or the one of the table.)
            let is_real_rowid = key.is_rowid && key.column.is_none();
            let is_not_null = is_real_rowid
                || key
                    .column
                    .is_some_and(|column| self.tables[table].not_null[column]);
            if matches!(op, Op::IsNull | Op::NotNull) && is_not_null {
                continue;
            }
            *scan = saved.clone();
            scan.terms.push(Some(search.used()));
            scan.needs = (saved.needs | search.needs) & !(1 << table);
            let mut more = 0;
            match op {
                Op::In { values, is_query } => {
                    // (A rowid can be two columns of an index.)
                    let is_used = saved.terms.iter().flatten().any(|u| u.term == search.term);
                    more = if is_query && is_used { 0 } else { values };
                    if info.has_stats && log_rows >= 10 {
                        // A scan of the rows that the columns before it find can be cheaper than
                        // a search for each value.
                        let seen = info.rows_of_key(saved.equal);
                        let x = seen + log_of(more) + 10 - (more + log_rows);
                        if x < 0 && times >= 2 {
                            continue;
                        }
                    }
                    scan.flags |= COLUMN_IN;
                }
                Op::Equal | Op::Is => {
                    scan.flags |= COLUMN_EQ;
                    let is_last = times == 0 && saved.equal + 1 == info.keys;
                    if is_real_rowid || (key.column.is_some() && is_last) {
                        let is_single = is_real_rowid
                            || info.is_unique_not_null
                            || (info.keys == 1 && info.is_unique && op == Op::Equal);
                        if is_single {
                            scan.flags |= ONE_ROW;
                        }
                    }
                }
                Op::IsNull => scan.flags |= COLUMN_NULL,
                Op::Above => scan.flags |= COLUMN_RANGE | BOTTOM_LIMIT,
                Op::NotNull => scan.flags |= COLUMN_RANGE | BOTTOM_LIMIT | ABOVE_NULL,
                Op::Below => scan.flags |= COLUMN_RANGE | TOP_LIMIT,
                Op::Prefix => {
                    scan.terms.push(Some(search.used()));
                    scan.flags |= COLUMN_RANGE | BOTTOM_LIMIT | TOP_LIMIT;
                }
            }
            if scan.is(COLUMN_RANGE) {
                // whereRangeScanEst()
                let bounds = i32::from(scan.is(BOTTOM_LIMIT)) + i32::from(scan.is(TOP_LIMIT));
                let other = saved.terms.last().copied().flatten();
                let other = other.filter(|_| saved.is(BOTTOM_LIMIT));
                let other = match op {
                    Op::Prefix => Some(search.used()),
                    _ => other,
                };
                let limits = [Some(search.used()), other];
                // whereRangeAdjust()
                let of_limit = |limit: Used| match (limit.truth, limit.op) {
                    (Some(truth), _) => truth,
                    (None, Some(Op::NotNull)) => 0,
                    _ => -20,
                };
                let is_given = limits.iter().flatten().any(|limit| limit.truth.is_some());
                let both = if bounds == 2 && !is_given { 20 } else { 0 };
                let of_limits: i32 = limits.into_iter().flatten().map(of_limit).sum();
                let less = (saved.out + of_limits - both).max(10);
                scan.out = less.min(saved.out - bounds);
            } else {
                scan.equal += 1;
                match search.truth.filter(|_| key.column.is_some()) {
                    Some(truth) => scan.out += truth - more,
                    None => {
                        scan.out += info.rows_of_key(scan.equal) - info.rows_of_key(scan.equal - 1);
                        if op == Op::IsNull {
                            scan.out += 10;
                        }
                    }
                }
            }
            let step = if info.is_rowid { 16 } else { info.step };
            scan.run = add(log_rows, scan.out + step);
            if !scan.is(ONLY_INDEX | ROWID) {
                scan.run = add(scan.run, scan.out + 16);
            }
            let unadjusted = scan.out;
            scan.run += times + more;
            scan.out += times + more;
            self.adjust_output(clause, scan, rows);
            self.insert(scan.clone(), or_set);
            scan.out = if scan.is(COLUMN_RANGE) {
                saved.out
            } else {
                unadjusted
            };
            let info = &self.tables[table].indexes[at];
            if !scan.is(TOP_LIMIT)
                && scan.equal < info.columns.len()
                && (scan.equal < info.keys || !info.is_primary_key)
            {
                self.add_search(clause, scan, times + more, or_set);
            }
        }
        *scan = saved.clone();
        // A scan that goes to each value of the first column.
        let info = &self.tables[table].indexes[at];
        if saved.equal == saved.skipped
            && saved.equal + 1 < info.keys
            && saved.equal == saved.terms.len()
            && info.has_stats
            && info.rows_of_key(saved.equal + 1) >= 42
        {
            let times_more = info.rows_of_key(saved.equal) - info.rows_of_key(saved.equal + 1);
            scan.equal += 1;
            scan.skipped += 1;
            scan.terms.push(None);
            scan.flags |= SKIP_SCAN;
            scan.out -= times_more;
            self.add_search(clause, scan, times_more + 5 + times, or_set);
            *scan = saved;
        }
    }

    /// whereLoopOutputAdjust()
    fn adjust_output(&self, clause: &Clause<'_>, scan: &mut Loop, rows: i32) {
        let own = 1 << scan.table;
        let allowed = scan.needs | own;
        let mut least = 0;
        for term in &clause.terms {
            if term.is_part
                || term.tables & !allowed != 0
                || term.tables & own == 0
                || scan.uses(term.id)
            {
                continue;
            }
            if let Some(truth) = term.truth {
                scan.out += truth;
                continue;
            }
            scan.out -= 1;
            least = least.max(term.reduces);
        }
        scan.out = scan.out.min(rows - least);
    }

    /// sqlite3WhereFindTerm()
    fn find_equality(
        &self,
        wanted: (usize, Left),
        ready: Mask,
        allows_in: bool,
    ) -> Option<&Search<'_>> {
        let found = self.scan(self.main, wanted, |_| true, |_| false);
        let mut all = found.into_iter().filter(|search| {
            let is_op = match search.op {
                Some(Op::Equal | Op::Is | Op::IsNull) => true,
                Some(Op::In { .. }) => allows_in,
                _ => false,
            };
            is_op && search.needs & !ready == 0
        });
        let first = all.next()?;
        let is_best = |search: &&Search<'_>| {
            search.needs == 0 && matches!(search.op, Some(Op::Equal | Op::Is))
        };
        if is_best(&first) {
            return Some(first);
        }
        all.find(is_best).or(Some(first))
    }

    /// The condition of a search with the value of a column in it that the WHERE clause sets, if
    /// the comparison is the same then.
    fn value_of_fixed(&self, search: &Search<'_>, term: &WhereTerm) -> Option<Expr> {
        let changed = self.fixed.replace(self.query, term, search.at)?;
        let (Expr::Binary(a, _, b), Expr::Binary(new_a, _, new_b)) = (&term.expr, &changed) else {
            return None;
        };
        let (own, value, new) = match search.constraint?.where_clause_pos.1 {
            BinaryExprSide::Lhs => (b, a, new_a),
            BinaryExprSide::Rhs => (a, b, new_b),
        };
        let fixed = self.fixed.find(value, search.at).filter(|_| value != new)?;
        let affinities = TableMetadata::new(Some(self.query.tables));
        let own = get_expr_affinity(own, &affinities);
        let is_same = match fixed.affinity {
            Affinity::Blob | Affinity::None => true,
            Affinity::Text => own == Affinity::Text,
            _ => own.is_numeric(),
        };
        is_same.then_some(changed)
    }

    /// Adds the conditions that a search uses and that the WHERE clause doesn't have: one on a
    /// column that is equal to another one, and an IS NOT NULL as the range that it is.
    fn add_implied(&self, scan: &Loop, implied: &mut Vec<WhereTerm>) {
        let Some(index) = scan.index.filter(|_| !scan.is(VIRTUAL)) else {
            return;
        };
        let info = &self.tables[scan.table].indexes[index];
        let joined = &self.query.tables.joined_tables()[scan.table];
        for (at, used) in scan.terms.iter().enumerate() {
            let found = used.and_then(|used| {
                let mut all = self.main.searches.iter();
                all.find(|search| search.id == used.search)
            });
            let Some(search) = found else {
                continue;
            };
            let is_virtual = matches!(search.op, Some(Op::NotNull | Op::Prefix));
            let term = &self.query.where_clause[search.at];
            let with_values = self.value_of_fixed(search, term);
            if (search.table == scan.table && !is_virtual && with_values.is_none())
                || (search.op == Some(Op::Prefix) && at > scan.equal)
            {
                continue;
            }
            let Some(key) = info.columns.get(at.min(scan.equal)) else {
                continue;
            };
            let mut column = match key.column.or(self.tables[scan.table].rowid_column) {
                Some(column) => Expr::Column {
                    database: None,
                    table: joined.internal_id,
                    column,
                    is_rowid_alias: key.is_rowid,
                },
                None if key.is_rowid => Expr::RowId {
                    database: None,
                    table: joined.internal_id,
                },
                None => continue,
            };
            let own = key.column.map(|at| joined.table.columns()[at].collation());
            if !key.is_rowid && own.is_some_and(|own| own != key.collation) {
                let name = ast::Name::exact_str(&key.collation.name());
                column = Expr::Collate(Box::new(column), name);
            }
            if let Some(prefix) = self.prefix(self.main, search) {
                implied.extend(prefix.terms(column));
                continue;
            }
            let side = search.constraint.map(|c| c.where_clause_pos.1);
            let mut expr = with_values.unwrap_or_else(|| term.expr.clone());
            while let Expr::Parenthesized(inner) = &mut expr {
                expr = match inner.pop() {
                    Some(inner) => *inner,
                    None => return,
                };
            }
            match &mut expr {
                Expr::Binary(_, _, right) if side == Some(BinaryExprSide::Lhs) => **right = column,
                Expr::Binary(left, ..)
                | Expr::InList { lhs: left, .. }
                | Expr::SubqueryResult {
                    lhs: Some(left), ..
                }
                | Expr::IsNull(left)
                | Expr::NotNull(left) => **left = column,
                _ => continue,
            }
            implied.push(WhereTerm {
                expr,
                origin: WhereTermOrigin::Where,
                consumed: true,
                source: Default::default(),
                merge: 0,
            });
        }
    }

    /// The clause that `where_clause` is for one table.
    fn clause_of<'c>(
        &self,
        table: usize,
        where_clause: &'c [WhereTerm],
        found: &'c OnceCell<TableConstraints>,
        outer: Option<&'c Clause<'c>>,
    ) -> Result<Clause<'c>> {
        let query = self.query;
        let mut collations = vec![None; where_clause.len()];
        let all = constraints::table_constraints_from_where_clause(
            &query.tables.joined_tables()[table],
            where_clause,
            &mut collations,
            query.tables,
            query.available_indexes,
            query.subqueries,
            query.schema,
            query.params,
            query.resolver,
        )?;
        let found = found.get_or_init(|| all);
        let fixed = self.fixed.of_part();
        let terms = terms_of(query, &fixed, where_clause, self.numbers)?;
        let own = [(table, &*found.constraints)];
        Ok(Clause {
            searches: searches_of(
                query,
                &fixed,
                &self.tables,
                &terms,
                &own,
                where_clause,
                self.numbers,
            )?,
            terms,
            where_clause,
            outer,
        })
    }

    /// How each part of an OR is searched for. SQLite plans each as a query of its own, with the
    /// other conditions that an index can help with. None for a part that isn't planned here.
    fn plan_parts(&mut self, scan: &Loop, ready: Mask) -> Result<Vec<Option<PartOfOr>>> {
        let main = self.main;
        let term = scan.terms.first().copied().flatten().map(|used| used.term);
        let Some(or) = main.terms.iter().find(|own| Some(own.id) == term) else {
            return Ok(Vec::new());
        };
        let is_for_index = |term: &&Term| {
            let helps = |search: &Search<'_>| {
                search.term == term.id && search.at == term.at && search.constraint.is_some()
            };
            let expr = &main.where_clause[term.at].expr;
            term.id != or.id
                && term.second.is_none()
                && (!term.parts.is_empty() || main.searches.iter().any(helps))
                && !expr_references_any_subquery(expr)
        };
        let others = main.terms.iter().filter(is_for_index);
        let others: Vec<WhereTerm> = others
            .map(|term| main.where_clause[term.at].clone())
            .collect();
        let origin = main.where_clause[or.at].origin;
        let mut all = Vec::with_capacity(or.parts.len());
        for part in &or.parts {
            let mut where_clause = terms_of_part(part, origin);
            where_clause.extend(others.iter().cloned());
            let found = OnceCell::new();
            let clause = self.clause_of(scan.table, &where_clause, &found, None)?;
            all.push(self.plan_part(scan.table, &clause, ready)?);
        }
        Ok(all)
    }

    fn plan_part(
        &mut self,
        table: usize,
        clause: &Clause<'_>,
        ready: Mask,
    ) -> Result<Option<PartOfOr>> {
        let loops = std::mem::take(&mut self.loops);
        let lookups = std::mem::replace(&mut self.lookups, lookups_of(clause));
        let exprs = clause.where_clause.iter().map(|term| term.expr.clone());
        self.part = Some(exprs.collect());
        let mut done = Ok(());
        if !self.short_cut(clause, table, ready) {
            self.add_table(table, clause, &mut None);
            done = self.add_or(table, clause, &mut None);
        }
        self.part = None;
        self.lookups = lookups;
        let found = std::mem::replace(&mut self.loops, loops);
        done?;
        let usable = found.iter().filter(|scan| scan.needs & !ready == 0);
        let best = usable.min_by_key(|scan| (scan.run, scan.out));
        let best = best.filter(|scan| !scan.is(MULTI_OR));
        Ok(best.map(|scan| PartOfOr {
            index: (scan.index).and_then(|at| self.tables[table].indexes[at].index.clone()),
            searches_in: scan.is(COLUMN_IN),
            skips: scan.is(SKIP_SCAN),
        }))
    }

    /// isDistinctRedundant()
    fn is_distinct_redundant(&self) -> bool {
        let Some(target) = self.query.wanted.target else {
            return false;
        };
        let [info] = &self.tables[..] else {
            return false;
        };
        if target.purpose != OrderTargetPurpose::Distinct || info.is_query {
            return false;
        }
        let has = |wanted: usize, collation: &CollationSeq| {
            target.columns.iter().any(|column| match column.target {
                ColumnTarget::Column(at) => at == wanted && column.collation == *collation,
                _ => false,
            })
        };
        let is_rowid = |column: &ColumnTarget| match column {
            ColumnTarget::RowId => true,
            ColumnTarget::Column(at) => info.has_rowid && info.rowid_column == Some(*at),
            ColumnTarget::Expr(_) => false,
        };
        if target.columns.iter().any(|own| is_rowid(&own.target)) {
            return true;
        }
        info.indexes.iter().enumerate().any(|(at, index)| {
            let is_there = |position: usize| {
                let key = &index.columns[position];
                let all = self.scan_terms(self.main, 0, at, position);
                let is_fixed = |s: &&Search<'_>| s.op == Some(Op::Equal) && s.needs == 0;
                all.iter().any(is_fixed)
                    || key
                        .column
                        .is_some_and(|at| info.not_null[at] && has(at, &key.collation))
            };
            !index.is_rowid && index.is_unique && !index.is_partial && (0..index.keys).all(is_there)
        })
    }

    /// whereLoopAddOr()
    fn add_or(
        &mut self,
        table: usize,
        clause: &Clause<'_>,
        or_set: &mut Option<OrSet>,
    ) -> Result<()> {
        for term in clause.terms.iter().filter(|term| !term.parts.is_empty()) {
            if term.tables & (1 << table) == 0 {
                continue;
            }
            let origin = clause.where_clause[term.at].origin;
            let mut sum: Option<OrSet> = None;
            // (An IS NOT NULL is there twice: as it is, and as the range that it is.)
            let twice = term.parts.iter().rev();
            let twice = twice.filter(|part| not_null_column(part).is_some());
            for part in term.parts.iter().chain(twice) {
                let found = OnceCell::new();
                let where_clause = terms_of_part(part, origin);
                let part = self.clause_of(table, &where_clause, &found, Some(clause))?;
                let mut ways = Some(OrSet::new());
                if !part.searches.is_empty() {
                    self.add_table(table, &part, &mut ways);
                    self.add_or(table, &part, &mut ways)?;
                }
                let ways = ways.unwrap_or_default();
                if ways.is_empty() {
                    sum = None;
                    break;
                }
                sum = Some(match sum {
                    None => ways,
                    Some(before) => {
                        let mut both = OrSet::new();
                        for a in &before {
                            for b in &ways {
                                let way = (a.0 | b.0, add(a.1, b.1), add(a.2, b.2));
                                insert_into(&mut both, way);
                            }
                        }
                        both
                    }
                });
            }
            self.last_sorts = 0;
            for (needs, run, out) in sum.unwrap_or_default() {
                let scan = Loop {
                    table,
                    needs,
                    sorts: 0,
                    setup: 0,
                    run: run + 1,
                    out,
                    flags: MULTI_OR,
                    index: None,
                    equal: 0,
                    skipped: 0,
                    terms: vec![Some(Used {
                        search: term.id,
                        term: term.id,
                        op: None,
                        truth: None,
                    })],
                };
                self.insert(scan, or_set);
            }
        }
        Ok(())
    }

    /// whereLoopInsert()
    fn insert(&mut self, mut scan: Loop, or_set: &mut Option<OrSet>) {
        self.adjust_cost(&mut scan);
        if let Some(set) = or_set {
            if !scan.terms.is_empty() {
                insert_into(set, (scan.needs, scan.run, scan.out));
            }
            return;
        }
        let Some(place) = self.find_lesser(0, &scan) else {
            return;
        };
        if place == self.loops.len() {
            self.loops.push(scan);
            return;
        }
        // (Others that it is better than go too.)
        let mut next = place + 1;
        while let Some(other) = self.find_lesser(next, &scan) {
            if other >= self.loops.len() {
                break;
            }
            self.loops.remove(other);
            next = other;
        }
        self.loops[place] = scan;
    }

    /// The place of the loop from `from` on that `scan` replaces, the end of the list if it is
    /// another one, or None if it isn't worth it (whereLoopFindLesser()).
    fn find_lesser(&self, from: usize, scan: &Loop) -> Option<usize> {
        for (at, found) in self.loops.iter().enumerate().skip(from) {
            if found.table != scan.table || found.sorts != scan.sorts {
                continue;
            }
            if found.is(AUTOMATIC)
                && scan.skipped == 0
                && scan.is(INDEXED)
                && scan.is(COLUMN_EQ)
                && found.needs & scan.needs == scan.needs
            {
                return Some(at);
            }
            if found.needs & scan.needs == found.needs
                && found.setup <= scan.setup
                && found.run <= scan.run
                && found.out <= scan.out
            {
                return None;
            }
            if found.needs & scan.needs == scan.needs
                && found.run >= scan.run
                && found.out >= scan.out
            {
                return Some(at);
            }
        }
        Some(self.loops.len())
    }

    /// A search that uses more terms than another one has to cost less (whereLoopAdjustCost()).
    fn adjust_cost(&self, scan: &mut Loop) {
        if !scan.is(INDEXED) {
            return;
        }
        for other in &self.loops {
            if other.table != scan.table || !other.is(INDEXED) {
                continue;
            }
            if is_cheaper_subset(other, scan) {
                scan.run = scan.run.min(other.run);
                scan.out = scan.out.min(other.out - 1);
            } else if is_cheaper_subset(scan, other) {
                scan.run = scan.run.max(other.run);
                scan.out = scan.out.max(other.out + 1);
            }
        }
    }

    /// indexMightHelpWithOrderBy()
    fn might_help_order(&self, table: usize, info: &IndexInfo) -> bool {
        let has_order = self.part.is_none() && !self.is_settled_distinct;
        let Some(target) = self.query.wanted.target.filter(|_| has_order) else {
            return false;
        };
        let joined = &self.query.tables.joined_tables()[table];
        let keys = || info.columns.iter().take(info.keys).enumerate();
        target.columns.iter().any(|term| {
            if term.table_id != joined.internal_id {
                return false;
            }
            match &term.target {
                // (A column of an aggregate function is no longer a TK_COLUMN there.)
                ColumnTarget::RowId | ColumnTarget::Column(_)
                    if self.query.wanted.is_of_aggregate =>
                {
                    false
                }
                ColumnTarget::RowId => true,
                ColumnTarget::Column(column) => {
                    (self.tables[table].has_rowid
                        && self.tables[table].rowid_column == Some(*column))
                        || keys().any(|(_, key)| key.column == Some(*column))
                }
                ColumnTarget::Expr(expr) => self.is_key(table, info, *expr).is_some(),
            }
        })
    }

    /// The column of an index that is the expression.
    fn is_key(&self, table: usize, info: &IndexInfo, expr: *const Expr) -> Option<usize> {
        let joined = &self.query.tables.joined_tables()[table];
        let index = info.index.as_deref()?;
        // SAFETY: the target of an order lives only as long as the expressions of the query
        // that it points to, and nothing changes them while the query is planned.
        let expr = unsafe { &*expr };
        index_expression_position(index, expr, joined)
    }

    /// whereSortingCost()
    fn sorting(&self, rows: i32, ordered: usize) -> i32 {
        let wanted = &self.query.wanted;
        let terms = wanted.terms;
        let mut cost = rows + log_est((wanted.columns as u32 + 59) / 30);
        if ordered > 0 {
            cost += log_est(((terms - ordered) * 100 / terms) as u32) - 66;
        }
        let mut kept = rows;
        if let Some(limit) = wanted.limit {
            cost += if ordered > 0 { 16 } else { 10 };
            kept = kept.min(log_est(limit));
        } else if wanted.is_distinct && rows > 10 {
            kept -= 10;
        }
        cost + log_of(kept)
    }

    /// The best order of the tables. `sorted` is how many rows have to be sorted, if that counts.
    /// (wherePathSolver())
    fn solve(&self, sorted: Option<i32>) -> Option<Path> {
        let count = self.tables.len();
        let most = match count {
            0 | 1 => 1,
            2 => 5,
            _ => 10,
        };
        let terms = sorted.map_or(0, |_| self.query.wanted.terms);
        let is_extremum = (self.query.wanted.target)
            .is_some_and(|target| target.purpose == OrderTargetPurpose::Extremum);
        let runs = log_est_of(self.query.runs.max(1.0) as u64);
        let mut from = vec![Path {
            rows: runs.min(48),
            ordered: (terms == 0).then_some(0),
            ..Path::default()
        }];
        for _ in 0..count {
            let mut to: Vec<Path> = Vec::new();
            // The worst of them, when there are as many as are kept.
            let (mut worst, mut worst_cost, mut worst_unsorted) = (0, 0, 0);
            for path in &from {
                for (at, scan) in self.loops.iter().enumerate() {
                    let own = 1 << scan.table;
                    if scan.needs & !path.tables != 0 || own & path.tables != 0 {
                        continue;
                    }
                    if scan.is(AUTOMATIC) && path.rows < 3 {
                        continue;
                    }
                    let mut unsorted = add(add(scan.setup, scan.run + path.rows), path.unsorted);
                    let rows = path.rows + scan.out;
                    let tables = path.tables | own;
                    let (ordered, reversed) = match path.ordered {
                        Some(known) => (Some(known), path.reversed),
                        None => self.ordered_terms(&path.loops, scan, is_extremum),
                    };
                    let cost = match (ordered, sorted) {
                        (Some(ordered), Some(sorted)) if ordered < terms => {
                            add(unsorted, self.sorting(sorted, ordered)) + 3
                        }
                        _ => {
                            let cost = unsorted;
                            unsorted -= 2;
                            cost
                        }
                    };
                    let is_same =
                        |p: &Path| p.tables == tables && p.ordered.is_none() == ordered.is_none();
                    let place = match to.iter().position(is_same) {
                        Some(same) => {
                            let other = &to[same];
                            if (other.cost, other.rows, other.unsorted) <= (cost, rows, unsorted) {
                                continue;
                            }
                            same
                        }
                        None if to.len() < most => {
                            to.push(Path::default());
                            to.len() - 1
                        }
                        None if (cost, unsorted) >= (worst_cost, worst_unsorted) => continue,
                        None => worst,
                    };
                    let mut loops = path.loops.clone();
                    loops.push(at);
                    to[place] = Path {
                        tables,
                        rows,
                        cost,
                        unsorted,
                        ordered,
                        reversed,
                        loops,
                    };
                    if to.len() >= most {
                        // (SQLite begins with the rows of the first one here.)
                        (worst, worst_cost, worst_unsorted) = (0, to[0].cost, to[0].rows);
                        for (at, path) in to.iter().enumerate().skip(1) {
                            if (path.cost, path.unsorted) > (worst_cost, worst_unsorted) {
                                (worst, worst_cost, worst_unsorted) =
                                    (at, path.cost, path.unsorted);
                            }
                        }
                    }
                }
            }
            from = to;
        }
        let mut best: Option<Path> = None;
        for path in from {
            if best.as_ref().is_none_or(|best| best.cost > path.cost) {
                best = Some(path);
            }
        }
        best
    }

    /// Has the last table read in the direction of the order, if the rows that it has for each row
    /// before it, and for each value of an IN, are in order then. SQLite can stop early there.
    fn with_ordered_last(&self, mut path: Path) -> Path {
        let is_for_distinct = (self.query.wanted.target)
            .is_some_and(|target| target.purpose == OrderTargetPurpose::Distinct);
        let is_unordered = path.ordered.unwrap_or(0) == 0;
        let Some((last, before)) = path.loops.split_last().filter(|_| !is_for_distinct) else {
            return path;
        };
        let scan = &self.loops[*last];
        let is_in_of_rowid = scan.is(ROWID) && scan.is(COLUMN_IN);
        if is_unordered && !scan.is(ONE_ROW) && !is_in_of_rowid {
            let (ordered, reversed) = self.ordered_terms(before, scan, true);
            if ordered == Some(self.query.wanted.terms) {
                path.reversed = reversed;
            }
        }
        path
    }

    /// How many terms of the order that is wanted the rows have that `path` gives with `last`,
    /// or None if that depends on the tables after it, and the tables that are read from the
    /// end. (wherePathSatisfiesOrderBy())
    fn ordered_terms(&self, path: &[usize], last: &Loop, allows_in: bool) -> (Option<usize>, Mask) {
        let mut all_reversed: Mask = 0;
        let Some(target) = self.query.wanted.target else {
            return (Some(0), 0);
        };
        let (is_group, is_distinct) = match &target.purpose {
            OrderTargetPurpose::EliminatesSort(by) => {
                (!matches!(by, super::order::EliminatesSortBy::Order), false)
            }
            OrderTargetPurpose::Distinct | OrderTargetPurpose::EqualKeys => (false, true),
            OrderTargetPurpose::Extremum => (false, false),
        };
        let terms = &target.columns;
        let mut done = vec![false; terms.len()];
        let mut distinct_tables: Mask = 0;
        let mut ready: Mask = 0;
        let mut is_order_distinct = true;
        let joined = self.query.tables.joined_tables();
        let loops = path.iter().map(|at| &self.loops[*at]);
        for scan in loops.chain([last]) {
            if !is_order_distinct || done.iter().all(|done| *done) {
                break;
            }
            let id = joined[scan.table].internal_id;
            let table = &self.tables[scan.table];
            // Terms that have one value in all rows of this loop.
            for (term, done) in terms.iter().zip(&mut done) {
                if *done || term.table_id != id {
                    continue;
                }
                let left = match &term.target {
                    ColumnTarget::RowId => Left::Rowid,
                    ColumnTarget::Column(at)
                        if table.has_rowid && table.rowid_column == Some(*at) =>
                    {
                        Left::Rowid
                    }
                    ColumnTarget::Column(at) => Left::Column(*at),
                    ColumnTarget::Expr(_) => continue,
                };
                let Some(search) = self.find_equality((scan.table, left), ready, allows_in) else {
                    continue;
                };
                *done = match search.op {
                    Some(Op::In { .. }) => scan
                        .terms
                        .iter()
                        .flatten()
                        .any(|used| used.search == search.id),
                    Some(Op::Equal | Op::Is) if left != Left::Rowid => {
                        let collation = search.constraint.and_then(|c| c.collation.as_ref());
                        collation == Some(&term.collation)
                    }
                    _ => true,
                };
            }
            if scan.is(VIRTUAL) {
                if scan.is(IS_ORDERED) && !is_distinct {
                    return (Some(terms.len()), all_reversed);
                }
                is_order_distinct = false;
                break;
            }
            if !scan.is(ONE_ROW) {
                if scan.index.is_none() {
                    return (Some(0), 0);
                }
                let info = &table.indexes[scan.index.unwrap_or(0)];
                is_order_distinct = info.is_rowid || (info.is_unique && !scan.is(SKIP_SCAN));
                let mut reversed: Option<bool> = None;
                let mut has_distinct_column = false;
                for (position, key) in info.columns.iter().enumerate() {
                    // (Whether the rows come in the order of a row of several columns.)
                    let mut is_of_row = false;
                    if position < scan.equal && position >= scan.skipped {
                        let used = scan.terms[position];
                        let later = scan.terms[position + 1..scan.equal].iter().flatten();
                        is_of_row = used.is_some_and(|used| {
                            let mut later = later;
                            matches!(used.op, Some(Op::In { .. }))
                                && later.any(|other| other.term == used.term)
                        });
                        match used.and_then(|used| used.op) {
                            Some(Op::Equal) => continue,
                            Some(Op::Is | Op::IsNull) => {
                                is_order_distinct = false;
                                continue;
                            }
                            Some(Op::In { .. }) if allows_in => continue,
                            _ => {}
                        }
                    }
                    if is_order_distinct && !key.is_rowid {
                        let can_be_null = key.column.is_none_or(|at| !table.not_null[at]);
                        if position >= scan.equal && can_be_null {
                            is_order_distinct = false;
                        }
                    }
                    let mut found = None;
                    for (at, term) in terms.iter().enumerate().filter(|_| !is_of_row) {
                        if done[at] {
                            continue;
                        }
                        let is_it = term.table_id == id
                            && match &term.target {
                                ColumnTarget::RowId => key.is_rowid,
                                ColumnTarget::Column(column) if key.is_rowid => {
                                    table.rowid_column == Some(*column)
                                }
                                ColumnTarget::Column(column) => key.column == Some(*column),
                                ColumnTarget::Expr(expr) => {
                                    !key.is_rowid
                                        && self.is_key(scan.table, info, *expr) == Some(position)
                                }
                            };
                        if is_it && (key.is_rowid || term.collation == key.collation) {
                            found = Some(at);
                            break;
                        }
                        if !is_group && !is_distinct {
                            break;
                        }
                    }
                    if let Some(at) = found.filter(|_| !is_group) {
                        let goes_back = key.descends != (terms[at].order == SortOrder::Desc);
                        if *reversed.get_or_insert(goes_back) != goes_back {
                            found = None;
                        }
                    }
                    let big_null = found.is_some_and(|at| {
                        let descends = terms[at].order == SortOrder::Desc;
                        let usual = if descends {
                            ast::NullsOrder::Last
                        } else {
                            ast::NullsOrder::First
                        };
                        terms[at].nulls_order.is_some_and(|nulls| nulls != usual)
                    });
                    if big_null && position != scan.equal {
                        found = None;
                    }
                    let Some(at) = found else {
                        if position == 0 || position < info.keys {
                            is_order_distinct = false;
                        }
                        break;
                    };
                    has_distinct_column |= key.is_rowid;
                    done[at] = true;
                }
                is_order_distinct |= has_distinct_column;
                if reversed == Some(true) {
                    all_reversed |= 1 << scan.table;
                }
            }
            if is_order_distinct {
                distinct_tables |= 1 << scan.table;
                for (term, done) in terms.iter().zip(&mut done) {
                    let at = joined.iter().position(|t| t.internal_id == term.table_id);
                    *done |= at.is_some_and(|at| distinct_tables & (1 << at) != 0);
                }
            }
            ready |= 1 << scan.table;
        }
        if done.iter().all(|done| *done) {
            return (Some(terms.len()), all_reversed);
        }
        if is_order_distinct {
            return (None, all_reversed);
        }
        let count = done.iter().take_while(|done| **done).count();
        (Some(count), all_reversed)
    }
}

/// What is known of a table of the query, and its indexes.
fn table_info(query: &Query<'_>, at: usize, table: &JoinedTable) -> Result<TableInfo> {
    let Some(btree) = table.btree() else {
        return Ok(other_table(at, table));
    };
    let stats = query
        .schema
        .analyze_stats
        .table_stats(table.namespace.id, table.table.name());
    // (A partial index doesn't tell how many rows the table has.)
    let count = |stats: &TableStat| {
        let of_index = |index: &Arc<Index>| {
            let stat = stats.index_stat(&index.name)?;
            stat.total_rows.filter(|_| index.where_clause.is_none())
        };
        let mut all = query.available_indexes.indexes_for_table(table.internal_id);
        let mut all = all.iter_mut().flat_map(|all| all.iter());
        all.find_map(of_index).or(stats.row_count)
    };
    let known = stats.and_then(count);
    let rows = known.map_or(ROWS, log_est_of);
    let is_left_joined = (table.join_info.as_ref()).is_some_and(|info| info.is_outer());
    let is_fixed = table
        .join_info
        .as_ref()
        .is_some_and(|info| info.is_ordering_constrained());
    let mut made = TableInfo {
        indexes: Vec::new(),
        needs: if is_fixed { (1 << at) - 1 } else { 0 },
        has_rowid: btree.has_rowid,
        rows,
        is_left_joined,
        not_null: btree.columns().iter().map(|c| c.notnull()).collect(),
        rowid_column: btree.get_rowid_alias_column().map(|(at, _)| at),
        is_query: false,
        estimate: None,
    };
    let forced = match &table.indexed {
        Some(ast::Indexed::IndexedBy(name)) => Some(name.as_str().to_string()),
        _ => None,
    };
    let ignores_indexes = matches!(&table.indexed, Some(ast::Indexed::NotIndexed));
    let mut primary_key = None;
    for candidate in &query.constraints[at].candidates {
        let Some(index) = &candidate.index else {
            if forced.is_none() && btree.has_rowid {
                made.indexes.insert(0, rowid_index(rows));
            } else if forced.is_none() {
                primary_key.get_or_insert(None);
            }
            continue;
        };
        if !btree.has_rowid && index.root_page == btree.root_page {
            primary_key = Some(Some(Arc::clone(index)));
            continue;
        }
        // (NOT INDEXED means nothing to a table without rowid.)
        if ignores_indexes && btree.has_rowid {
            continue;
        }
        made.indexes
            .push(index_info(table, &btree, index, stats, rows));
    }
    if let Some(index) = primary_key {
        let info = primary_key_info(&btree, index, stats, rows);
        // (It is as old as its constraint is, and the newest index comes first.)
        let others = made.indexes.iter().filter_map(|info| info.index.as_ref());
        let place = place_of_primary_key(others.map(|index| index.name.as_str()));
        made.indexes.insert(place, info);
    }
    if query.is_for_write {
        // (What UPDATE sets and what RETURNING gives is not read in the loop.)
        let mut read = Vec::new();
        for term in query.where_clause {
            walk_expr(&term.expr, &mut |expr| {
                if let Expr::Column {
                    table: id, column, ..
                } = expr
                {
                    if *id == table.internal_id {
                        read.push(*column);
                    }
                }
                Ok(WalkControl::Continue)
            })?;
        }
        for info in made.indexes.iter_mut().filter(|info| !info.is_primary_key) {
            if let Some(index) = &info.index {
                let has = |column: &usize| {
                    made.rowid_column == Some(*column)
                        || JoinedTable::index_provides_column(index, &btree, *column)
                };
                info.is_covering = read.iter().all(has);
            }
        }
    }
    Ok(made)
}

/// whereLoopCheaperProperSubset()
fn is_cheaper_subset(x: &Loop, y: &Loop) -> bool {
    if x.run > y.run && x.out > y.out {
        return false;
    }
    if x.equal < y.equal && x.index == y.index && x.skipped == 0 && y.skipped == 0 {
        return true;
    }
    if x.terms.len() - x.skipped >= y.terms.len() - y.skipped || y.skipped > x.skipped {
        return false;
    }
    let has = |used: &Used| (y.terms.iter().flatten()).any(|other| other.search == used.search);
    x.terms.iter().flatten().all(has) && !(x.is(ONLY_INDEX) && !y.is(ONLY_INDEX))
}

/// A virtual table, or a query in FROM.
fn other_table(at: usize, table: &JoinedTable) -> TableInfo {
    let is_fixed = (table.join_info.as_ref()).is_some_and(|info| info.is_ordering_constrained());
    let estimate = match &table.table {
        Table::FromClauseSubquery(query) => match &*query.plan {
            QueryPlan::Select(plan) => plan.sqlite_estimate,
            _ => None,
        },
        _ => None,
    };
    let rows = match &table.table {
        Table::FromClauseSubquery(query) => rows_of_plan(&query.plan),
        _ => None,
    };
    let rows = rows.unwrap_or(ROWS);
    let is_query = matches!(table.table, Table::FromClauseSubquery(_));
    TableInfo {
        indexes: if is_query {
            vec![rowid_index(rows)]
        } else {
            Vec::new()
        },
        needs: if is_fixed { (1 << at) - 1 } else { 0 },
        has_rowid: true,
        rows,
        is_left_joined: (table.join_info.as_ref()).is_some_and(|info| info.is_outer()),
        not_null: vec![false; table.columns().len()],
        rowid_column: None,
        is_query,
        estimate,
    }
}

/// How many rows a query gives (Select.nSelectRow).
fn rows_of_plan(plan: &QueryPlan) -> Option<i32> {
    let of_select = |plan: &SelectPlan| {
        if !plan.values.is_empty() {
            // (This is the number itself, not a logarithm.)
            return i32::try_from(plan.values.len()).ok();
        }
        let has_tables = !plan.joined_tables().is_empty();
        let rows = plan.sqlite_estimate.map(|estimate| estimate.rows);
        rows.or((!has_tables).then_some(0))
    };
    let QueryPlan::CompoundSelect {
        left,
        right_most,
        limit,
        ..
    } = plan
    else {
        return match plan {
            QueryPlan::Select(plan) => of_select(plan),
            _ => None,
        };
    };
    let mut arms = left.iter();
    let (first, mut operator) = arms.next()?;
    let mut rows = of_select(first)?;
    let others = arms.map(|(arm, operator)| (arm, Some(operator)));
    for (arm, next) in others.chain([(&**right_most, None)]) {
        let own = of_select(arm)?;
        rows = match operator {
            CompoundOperator::UnionAll | CompoundOperator::Union => add(rows, own),
            CompoundOperator::Except => own,
            CompoundOperator::Intersect => rows.min(own),
        };
        operator = *next.unwrap_or(&operator);
    }
    let limit = limit.as_deref().and_then(|limit| match limit {
        Expr::Literal(Literal::Numeric(number)) => number.parse::<u32>().ok(),
        _ => None,
    });
    let limit = limit.filter(|limit| *limit > 0);
    Some(limit.map_or(rows, |limit| rows.min(log_est(limit))))
}

/// sqlite3LogEstFromDouble()
fn log_est_of_cost(cost: f64) -> i32 {
    if cost <= 1.0 {
        return 0;
    }
    if cost <= 2_000_000_000.0 {
        return log_est(cost as u32);
    }
    10 * ((cost.to_bits() >> 52) as i32 - 1022)
}

fn rowid_index(rows: i32) -> IndexInfo {
    IndexInfo {
        index: None,
        is_rowid: true,
        columns: vec![rowid_column()],
        keys: 1,
        is_unique: true,
        is_unique_not_null: true,
        is_primary_key: false,
        is_partial: false,
        is_covering: true,
        has_stats: false,
        is_useless_for_equality: false,
        rows: vec![rows, 0],
        step: 16,
        is_smaller: false,
    }
}

fn rowid_column() -> KeyColumn {
    KeyColumn {
        column: None,
        is_rowid: true,
        descends: false,
        collation: CollationSeq::BINARY,
    }
}

fn key_column(column: &crate::schema::IndexColumn) -> KeyColumn {
    KeyColumn {
        column: (column.expression().is_none()).then_some(column.pos_in_table),
        is_rowid: false,
        descends: column.order == SortOrder::Desc,
        collation: column.collation.clone(),
    }
}

/// What SQLite guesses of an index, or what ANALYZE has found (sqlite3DefaultRowEst()).
fn rows_of(
    (name, columns, is_partial, is_unique): (&Ident, usize, bool, bool),
    stats: Option<&TableStat>,
    rows: i32,
) -> (Vec<i32>, bool, bool) {
    let stat = stats.and_then(|stats| stats.index_stat(name));
    if let Some((stat, total)) = stat.and_then(|stat| Some((stat, stat.total_rows?))) {
        let of_keys = stat.avg_rows_per_distinct_prefix.iter();
        let mut all = vec![log_est_of(total)];
        all.extend(of_keys.map(|rows| log_est_of(*rows)));
        let is_useless = all[0] > 66 && all.last().is_some_and(|last| all[0] <= *last);
        return (all, true, is_useless);
    }
    let mut all = vec![rows.max(99) - if is_partial { 10 } else { 0 }];
    let usual = [33, 32, 30, 28, 27];
    all.extend((0..columns).map(|at| usual.get(at).copied().unwrap_or(23)));
    if is_unique {
        all[columns] = 0;
    }
    (all, false, false)
}

fn index_info(
    table: &JoinedTable,
    btree: &BTreeTable,
    index: &Arc<Index>,
    stats: Option<&TableStat>,
    rows: i32,
) -> IndexInfo {
    let is_partial = index.where_clause.is_some();
    let what = (&index.name, index.columns.len(), is_partial, index.unique);
    let (rows, has_stats, is_useless_for_equality) = rows_of(what, stats, rows);
    let mut columns: Vec<KeyColumn> = index.entry_columns().map(key_column).collect();
    let alias = btree.get_rowid_alias_column().map(|(at, _)| at);
    for column in &mut columns {
        column.is_rowid = btree.has_rowid && alias.is_some() && column.column == alias;
    }
    let keys = index.columns.len();
    if btree.has_rowid {
        columns.push(rowid_column());
    }
    let is_not_null = |column: &KeyColumn| {
        let at = column.column.and_then(|at| btree.columns().get(at));
        at.is_some_and(|column| column.notnull())
    };
    let (own, whole) = (
        log_est(4 * btree.entry_width(index)),
        log_est(4 * btree.row_width()),
    );
    IndexInfo {
        index: Some(Arc::clone(index)),
        is_rowid: false,
        is_unique: index.unique,
        is_unique_not_null: index.unique && columns[..keys].iter().all(is_not_null),
        keys,
        columns,
        is_primary_key: false,
        is_partial: index.where_clause.is_some(),
        is_covering: table.index_is_covering(index),
        has_stats,
        is_useless_for_equality,
        rows,
        step: 1 + 15 * own / whole.max(1),
        is_smaller: own < whole,
    }
}

/// The rows of a table without rowid, which are an index on its PRIMARY KEY.
fn primary_key_info(
    btree: &BTreeTable,
    index: Option<Arc<Index>>,
    stats: Option<&TableStat>,
    rows: i32,
) -> IndexInfo {
    let mut columns: Vec<KeyColumn> = (btree.primary_key_columns.iter())
        .filter_map(|(name, order)| {
            let (at, column) = btree.get_column(name)?;
            Some(KeyColumn {
                column: Some(at),
                is_rowid: false,
                descends: *order == SortOrder::Desc,
                collation: column.collation().clone(),
            })
        })
        .collect();
    let keys = columns.len();
    // The other columns are in it after the key.
    let all = btree.columns().iter().enumerate();
    for (at, _) in all.filter(|(_, column)| !column.is_virtual_generated()) {
        if !columns.iter().any(|key| key.column == Some(at)) {
            columns.push(KeyColumn {
                column: Some(at),
                is_rowid: false,
                descends: false,
                collation: CollationSeq::BINARY,
            });
        }
    }
    let (own, whole) = (
        log_est(4 * (btree.row_width() - 1)),
        log_est(4 * btree.row_width()),
    );
    // (ANALYZE gives it the name of the table.)
    let what = (&btree.name, keys, false, true);
    let (rows, has_stats, is_useless_for_equality) = rows_of(what, stats, rows);
    IndexInfo {
        index,
        is_rowid: false,
        columns,
        keys,
        is_unique: true,
        is_unique_not_null: true,
        is_primary_key: true,
        is_partial: false,
        is_covering: true,
        has_stats,
        is_useless_for_equality,
        rows,
        step: 1 + 15 * own / whole.max(1),
        is_smaller: own < whole,
    }
}

fn log_est_of(rows: u64) -> i32 {
    log_est(u32::try_from(rows).unwrap_or(u32::MAX))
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
