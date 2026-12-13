//! The two sumchecks of one iteration, run with common round challenges (paper, Section 4.3,
//! Fig. 5-7): over $\mathbf x \in \lbrace 0, 1 \rbrace^L$,
//! - the range check $F_0(\mathbf x) = \widetilde{eq}(\tau_0, \mathbf x) \cdot P(\tilde w(\mathbf
//!   x))$ with $P(y) = \prod_{c \in D} (y - c)$ over the digit set $D$ of base $b$, claimed sum
//!   $0$. It runs over every entry of the table, the zeros that pad it to $2^L$ included, with no
//!   indicator: the reduction between levels (`hachi-pcs.tex`, `lem:hachi-transition`) relies on
//!   every entry of the next witness being range-checked;
//! - the linear check $F_\alpha(\mathbf x) = \tilde w(\mathbf x) \cdot \tilde g(\mathbf x)$, where
//!   $\tilde g$ is the public multilinear table $g(u \Vert \ell) = m^\ast(u) \alpha^\ell$
//!   (`crate::relation`), claimed sum $\sum_i \widetilde{eq}(\tau_1, i) y_i(\alpha)$.
//!
//! **Digit set, a deviation from `hachi-pcs.tex`.** $D$ is the set of the $b$ balanced digits
//! $\[-\lfloor b/2 \rfloor, \lceil b/2 \rceil - 1\]$ of
//! [`hachi_co_math::decompose::digit_range`], which holds every digit of an honest prover
//! ($\mathbf G^{-1}$ and $\mathbf J^{-1}$ decompose into it). The appendix's range polynomial, that
//! of Hachi's Eq. (23), runs over $\lbrace -b+1, \dots, b-1 \rbrace$ instead. With the smaller set
//! $F_0$ has degree $b + 1$ in place of $2b$, and the digits that the range check lets through lie
//! in the balanced range, which is the range the norm bounds of binding use
//! (`scripts/hachi-parameters/choose.py`). The final witness is held to the same set
//! ([`crate::pcs`], "Encodings").
//!
//! Each round the prover sends both round polynomials as their values at $t = 0, 1, \dots$,
//! $\deg$: $|D| + 2$ values for $F_0$ (degree $|D| + 1$) and 3 for $F_\alpha$ (degree 2). After
//! the last round it holds $\tilde w(\mathbf a)$ at the point $\mathbf a$ of the round
//! challenges, bound in order from the first (most significant) variable.
//!
//! **Prover's cost.** The values of a table at consecutive nodes are formed by additions, and
//! `RangeFactors` groups the digits $\pm c$, so that $P$ takes about $|D|/2$ products. In the
//! first round the witness is a table of digits, half of the whole work: its node values are
//! small integers, whose $P$ comes from a table (`SmallValues`), and the table stays in
//! $\mathbb Z_q$ until the first challenge. In the second round the node values of a pair of
//! digits are $x_t + r y_t$ for the first challenge $r$ and small integers $x_t, y_t$, so that
//! their $P$ comes from a table of $P(x + r y)$ formed once $r$ is drawn (`PlaneValues`): each
//! node takes one product in place of about $|D|/2$. The pairs of points run on the Rayon pool;
//! field sums do not depend on the order, so the messages do not depend on the number of threads.
//!
//! **Prover's memory.** Both weight tables are products of a row and a column factor
//! ([`Tensor`]): $\tilde g(u \Vert \ell) = m^\ast(u) \alpha^\ell$, and $\widetilde{eq}(\tau_0,
//! \cdot)$ split after the same variable. While a row variable is left, the prover sums each row
//! over its columns first, multiplies the sums by the row factors at $t$, and binds only the row
//! factors, so that it holds $2^r + 2^s$ values of each weight table in place of $2^{r+s}$. The
//! sums are exact, so the messages are those of the dense tables; once the rows are bound, the
//! $2^s$ remaining values of each table are formed and the rounds go on as before. When the second
//! round reads the table of digits (`second_round_rows`), the witness is bound after the second
//! challenge, to $n/4$ values formed from the table (`bind_two`), and the $n/2$ values bound to the
//! first challenge alone are never formed.

use crate::error::VerifyError;
use crate::fs::Fs;
use crate::mle::{fold_top, interpolate};
use crate::table::ResidueTable;
use crate::{Error, Result};
use hachi_co_math::montgomery::{Arith, Montgomery};
use hachi_co_math::{Ext, Fqk};
use rayon::prelude::*;

/// One round's messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundMessage<const K: usize> {
    /// $F_0$'s round polynomial at $t = 0, \dots, |D| + 1$.
    pub h0: Vec<Ext<K>>,
    /// $F_\alpha$'s round polynomial at $t = 0, 1, 2$.
    pub h_alpha: Vec<Ext<K>>,
}

/// A table of $2^{r + s}$ values whose entry $u 2^s + j$ is `rows[u]` · `cols[j]`, the first $r$
/// variables indexing the rows: the form of both weight tables of an iteration, $\tilde g(u
/// \Vert \ell) = m^\ast(u) \alpha^\ell$ (`crate::relation`) and $\widetilde{eq}(\tau_0, u \Vert
/// j) = \widetilde{eq}(\tau_{0,U}, u)\,\widetilde{eq}(\tau_{0,L}, j)$ for $\tau_0 = (\tau_{0,U},
/// \tau_{0,L})$ split after its first $r$ coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor<const K: usize> {
    /// The $2^r$ row factors.
    pub rows: Vec<Ext<K>>,
    /// The $2^s$ column factors.
    pub cols: Vec<Ext<K>>,
}

impl<const K: usize> Tensor<K> {
    /// Whether the factors have power-of-two lengths whose product is `n`.
    fn fits(&self, n: usize) -> bool {
        self.rows.len().is_power_of_two()
            && self.cols.len().is_power_of_two()
            && self.rows.len().checked_mul(self.cols.len()) == Some(n)
    }

    /// The $2^{r + s}$ values, row by row.
    pub fn dense(&self, field: &Fqk<K>) -> Vec<Ext<K>> {
        self.rows
            .iter()
            .flat_map(|row| self.cols.iter().map(move |col| field.mul(row, col)))
            .collect()
    }
}

/// The weight tables of [`prove`]: as [`Tensor`]s while a row variable is left, then dense.
enum Weights<const K: usize> {
    /// $\widetilde{eq}(\tau_0, \cdot)$ and $\tilde g$ as row and column factors of one split.
    Split { eq0: Tensor<K>, g: Tensor<K> },
    /// The values of both tables.
    Dense { eq0: Vec<Ext<K>>, g: Vec<Ext<K>> },
}

impl<const K: usize> Weights<K> {
    /// The same tables, dense once every row variable is bound.
    fn settle(self, field: &Fqk<K>) -> Self {
        match self {
            Self::Split { eq0, g } if eq0.rows.len() == 1 => Self::Dense {
                eq0: eq0.dense(field),
                g: g.dense(field),
            },
            other => other,
        }
    }

    /// Binds the first variable to `r`.
    fn fold(&mut self, field: &Fqk<K>, r: &Ext<K>) {
        match self {
            Self::Split { eq0, g } => {
                fold_top(field, &mut eq0.rows, r);
                fold_top(field, &mut g.rows, r);
            }
            Self::Dense { eq0, g } => {
                fold_top(field, eq0, r);
                fold_top(field, g, r);
            }
        }
    }
}

/// $P(y) = \prod_{c \in D} (y - c)$, with the digits given as residues.
pub fn range_poly<const K: usize>(field: &Fqk<K>, digits: &[u64], y: &Ext<K>) -> Ext<K> {
    digits.iter().fold(field.one(), |acc, c| {
        field.mul(&acc, &field.sub(y, &field.from_base(*c)))
    })
}

/// $P(y) = \prod_{c \in D} (y - c)$ as $\prod_a (v - a) \prod_e (y - e)$ for $v = y (y - s)$:
/// the digits $c$ and $s - c$ paired about the middle $s/2$ of the set ($s$ the sum of its least
/// and largest centered digits), $(y - c)(y - s + c) = v - a$ with $a = c (c - s)$, and the
/// digits $e$ without a partner. The balanced set of an even base is symmetric about $-1/2$ ($v =
/// y^2 + y$, every digit paired), that of an odd base about 0 ($v = y^2$, and 0 left): the same
/// polynomial as [`range_poly`], with one product for $v$ in place of half the products.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RangeFactors {
    /// The residue $s$.
    center: u64,
    /// The residues $a$ of the pairs.
    pairs: Vec<u64>,
    /// The residues $e$ of the digits without a partner.
    single: Vec<u64>,
    /// Whether the nodes' products may take Montgomery's form ([`node_montgomery`]); `false` for
    /// the canonical products only.
    montgomery: bool,
}

impl RangeFactors {
    fn new<const K: usize>(field: &Fqk<K>, digits: &[u64]) -> Self {
        let zq = field.zq();
        let mut left: Vec<u64> = digits.iter().map(|c| zq.reduce(*c)).collect();
        let centered = || left.iter().map(|c| zq.to_centered(*c));
        let center = match (centered().min(), centered().max()) {
            (Some(lo), Some(hi)) => zq.from_i64(lo + hi),
            _ => 0,
        };
        let mut pairs = Vec::new();
        let mut single = Vec::new();
        while let Some(c) = left.pop() {
            let partner = zq.sub(center, c);
            match left.iter().position(|x| *x == partner) {
                Some(index) => {
                    left.swap_remove(index);
                    pairs.push(zq.mul(c, zq.sub(c, center)));
                }
                None => single.push(c),
            }
        }
        Self {
            center,
            pairs,
            single,
            montgomery: true,
        }
    }

    /// The same factors for the canonical products only (for the tests of both paths).
    #[cfg(test)]
    fn canonical(mut self) -> Self {
        self.montgomery = false;
        self
    }

    /// $P(y)$.
    #[inline]
    fn eval<const K: usize>(&self, field: &Fqk<K>, y: &Ext<K>) -> Ext<K> {
        let mut acc = field.one();
        if !self.pairs.is_empty() {
            let v = field.mul(y, &field.sub(y, &field.from_base(self.center)));
            for a in &self.pairs {
                acc = field.mul(&acc, &field.sub(&v, &field.from_base(*a)));
            }
        }
        for e in &self.single {
            acc = field.mul(&acc, &field.sub(y, &field.from_base(*e)));
        }
        acc
    }
}

/// Montgomery's form ($\phi(x) = xR$, [`Montgomery`]) for the products of a round's nodes, where
/// the modulus admits it for $K$ and `range` allows it (item 139): a pair's nodes $w + t\,dw$
/// enter it through $w$ and $dw$ ($\phi$ is additive, so the nodes follow by additions), $P$'s
/// factors are multiplied in it ($\phi(x) \phi(y) = \phi(xy)$), and the products by the canonical
/// weights leave it ($\phi(x) y = xy$): the same field elements as the canonical products, without
/// `Fqk::mul`'s divisions.
fn node_montgomery<const K: usize>(field: &Fqk<K>, range: &RangeFactors) -> Option<Montgomery<K>> {
    if range.montgomery {
        Montgomery::new(field.modulus())
    } else {
        None
    }
}

/// Evaluates `$body` with `$arith` the arithmetic of the nodes' products ([`node_montgomery`]):
/// Montgomery's form with its lazy representation where the modulus admits it
/// ([`Montgomery::lazy`]), Montgomery's form, or the canonical field, as types apart, so that the
/// inner loops have no test of the case.
macro_rules! with_node_arith {
    ($field:expr, $range:expr, |$arith:ident| $body:expr) => {
        match node_montgomery($field, $range) {
            Some(montgomery) => match montgomery.lazy() {
                Some(lazy) => {
                    let $arith = &lazy;
                    $body
                }
                None => {
                    let $arith = &montgomery;
                    $body
                }
            },
            None => {
                let $arith = $field;
                $body
            }
        }
    };
}

/// The products of a factor's value at a node in units of an addition of $\mathbb F_{q^K}$, for
/// [`RangeNodes::cost`]: a product is about 18 multiplications of words and their additions, an
/// addition four additions of words and their comparisons.
const PRODUCT_COST: usize = 4;

/// A block of [`RangeNodes`]: factors $v - a$ (`pairs`, $\phi(a)$) and $w - e$ (`single`,
/// $\phi(e)$), of `degree` in $t$, formed by products at the first `direct` nodes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Block {
    pairs: Vec<u64>,
    single: Vec<u64>,
    degree: usize,
    direct: usize,
}

/// $P$ at the nodes $w_t = w + t\,dw$, $t \lt$ `nodes`, of a pair, in the working representation
/// of an [`Arith`] (item 208). In $t$ the factors of [`RangeFactors`] are polynomials, $v_t - a$
/// of degree 2 and $w_t - e$ of degree 1, and they are multiplied in blocks: a block of degree
/// $d$ is formed by products at the nodes $t \le d$ only and extended to the others by its
/// differences (its $(d + 1)$-th difference vanishes), $d$ additions per node, and $P$ is the
/// product of the blocks. $v_t$ is formed at $t \le 2$ and extended likewise. The blocks are
/// chosen by a count of products and additions ([`RangeNodes::cost`]). Every step is an identity
/// of the field, so the values are those of the products node by node.
#[derive(Clone, Debug)]
struct RangeNodes<const K: usize> {
    /// $\phi(s)$, for $v = w (w - s)$.
    center: u64,
    blocks: Vec<Block>,
    nodes: usize,
    /// The nodes at which $v$ is needed.
    v_nodes: usize,
    /// $\phi(1)$, the product of no factors.
    one: Ext<K>,
    /// The modulus, for the additions of the nodes and the differences ([`add_mod`]).
    q: u64,
}

/// The working space of [`RangeNodes::values`]: $w_t$, $v_t$, a block's values, its differences,
/// and the values of $P$.
struct NodeScratch<const K: usize> {
    w: Vec<Ext<K>>,
    v: Vec<Ext<K>>,
    block: Vec<Ext<K>>,
    diff: Vec<Ext<K>>,
    values: Vec<Ext<K>>,
}

impl<const K: usize> RangeNodes<K> {
    /// The blocks of least [`RangeNodes::cost`] for `nodes` nodes.
    fn new<A: Arith<K>>(arith: &A, field: &Fqk<K>, range: &RangeFactors, nodes: usize) -> Self {
        let factors = range.pairs.len() + range.single.len();
        let count = (1..=factors.max(1))
            .min_by_key(|count| Self::cost(&Self::partition(range, nodes, *count), nodes))
            .unwrap_or(1);
        Self::with_blocks(arith, field, range, nodes, count)
    }

    /// The factors of `range` in `count` blocks (fewer if there are fewer factors), with their
    /// constants in the representation of `arith`.
    fn with_blocks<A: Arith<K>>(
        arith: &A,
        field: &Fqk<K>,
        range: &RangeFactors,
        nodes: usize,
        count: usize,
    ) -> Self {
        let mut blocks = Self::partition(range, nodes, count);
        for block in &mut blocks {
            for c in block.pairs.iter_mut().chain(&mut block.single) {
                *c = arith.enter_base(*c);
            }
        }
        Self {
            center: arith.enter_base(range.center),
            v_nodes: Self::v_nodes(&blocks),
            blocks,
            nodes,
            one: arith.enter(&field.one()),
            q: field.modulus(),
        }
    }

    /// The factors in `count` blocks of about equal degrees, in order (the pairs, of degree 2,
    /// then the single digits, of degree 1), with their residues; no empty block.
    fn partition(range: &RangeFactors, nodes: usize, count: usize) -> Vec<Block> {
        let factors = range.pairs.iter().map(|a| (*a, 2));
        let factors: Vec<(u64, usize)> = factors
            .chain(range.single.iter().map(|e| (*e, 1)))
            .collect();
        let total: usize = factors.iter().map(|(_, degree)| degree).sum();
        let mut blocks = vec![Block::default(); count.max(1)];
        let mut start = 0;
        for (c, degree) in factors {
            let block = &mut blocks[start * count.max(1) / total];
            if degree == 2 {
                block.pairs.push(c);
            } else {
                block.single.push(c);
            }
            block.degree += degree;
            start += degree;
        }
        blocks.retain(|block| block.degree > 0);
        for block in &mut blocks {
            block.direct = nodes.min(block.degree + 1);
        }
        blocks
    }

    /// The nodes at which $v_t$ is needed: the direct nodes of the blocks with pairs.
    fn v_nodes(blocks: &[Block]) -> usize {
        blocks
            .iter()
            .filter(|block| !block.pairs.is_empty())
            .map(|block| block.direct)
            .max()
            .unwrap_or(0)
    }

    /// The cost of `blocks` at `nodes` nodes, in additions, a product taken as [`PRODUCT_COST`]
    /// of them: the products of $v_t$, of the blocks at their direct nodes and of the blocks
    /// together at every node, and the additions of the differences.
    fn cost(blocks: &[Block], nodes: usize) -> usize {
        let v_nodes = Self::v_nodes(blocks);
        let mut products = v_nodes.min(3) + nodes * blocks.len().saturating_sub(1);
        let mut additions = 2 * v_nodes.saturating_sub(3);
        for block in blocks {
            products += block.direct * (block.pairs.len() + block.single.len() - 1);
            if block.direct < nodes {
                additions += block.degree * (block.degree + 1) / 2;
                additions += (nodes - block.direct) * block.degree;
            }
        }
        PRODUCT_COST * products + additions
    }

    /// The working space of [`RangeNodes::values`].
    fn scratch(&self) -> NodeScratch<K> {
        let degree = self.blocks.iter().map(|b| b.degree).max().unwrap_or(0);
        let zero = Ext([0; K]);
        NodeScratch {
            w: vec![zero; self.nodes],
            v: vec![zero; self.v_nodes],
            block: vec![zero; self.nodes],
            diff: vec![zero; degree + 1],
            values: vec![zero; self.nodes],
        }
    }

    /// $\phi(P(w_t))$ for $t \lt$ `nodes` into `scratch.values`, and $\phi(w_t)$ into
    /// `scratch.w`, for $\phi(w)$ and $\phi(dw)$ canonical: canonical values.
    #[inline(always)]
    fn values<A: Arith<K>>(
        &self,
        arith: &A,
        w: &Ext<K>,
        dw: &Ext<K>,
        scratch: &mut NodeScratch<K>,
    ) {
        let n = self.nodes;
        let NodeScratch {
            w: wt,
            v,
            block: other,
            diff,
            values,
        } = scratch;
        if n == 0 {
            return;
        }
        let q = self.q;
        wt[0] = *w;
        for t in 1..n {
            wt[t] = add_mod(&wt[t - 1], dw, q);
        }
        // v_t = w_t (w_t - s) at t <= 2, then by its first and (constant) second differences.
        for t in 0..self.v_nodes.min(3) {
            v[t] = arith.mul(&wt[t], &sub_base_mod(&wt[t], self.center, q));
        }
        if self.v_nodes > 3 {
            let mut d1 = sub_mod(&v[2], &v[1], q);
            let d2 = sub_mod(&d1, &sub_mod(&v[1], &v[0], q), q);
            for t in 3..self.v_nodes {
                d1 = add_mod(&d1, &d2, q);
                v[t] = add_mod(&v[t - 1], &d1, q);
            }
        }
        if self.blocks.is_empty() {
            values[..n].fill(self.one);
            return;
        }
        for (index, block) in self.blocks.iter().enumerate() {
            let out = if index == 0 {
                &mut values[..n]
            } else {
                &mut other[..n]
            };
            for t in 0..block.direct {
                let factors = block
                    .pairs
                    .iter()
                    .map(|a| sub_base_mod(&v[t], *a, q))
                    .chain(block.single.iter().map(|e| sub_base_mod(&wt[t], *e, q)));
                out[t] = arith.settle(&lazy_product(arith, factors).unwrap_or(self.one));
            }
            if block.direct < n {
                extend(out, block.degree, diff, q);
            }
            if index > 0 {
                for (p, b) in values[..n].iter_mut().zip(&other[..n]) {
                    *p = arith.mul_lazy(p, b);
                }
            }
        }
        if self.blocks.len() > 1 {
            for p in &mut values[..n] {
                *p = arith.settle(p);
            }
        }
    }
}

/// The product of `factors`, lazy ([`Arith::mul_lazy`]), in two chains (the factors of even and
/// of odd rank) that the processor can run side by side: the field is commutative, so the same
/// element as one chain. `None` for no factors.
#[inline(always)]
fn lazy_product<const K: usize, A: Arith<K>>(
    arith: &A,
    mut factors: impl Iterator<Item = Ext<K>>,
) -> Option<Ext<K>> {
    let mut even = factors.next()?;
    let Some(mut odd) = factors.next() else {
        return Some(even);
    };
    while let Some(x) = factors.next() {
        even = arith.mul_lazy(&even, &x);
        let Some(x) = factors.next() else { break };
        odd = arith.mul_lazy(&odd, &x);
    }
    Some(arith.mul_lazy(&even, &odd))
}

/// $x + y$ for residues below $q$, coordinatewise, without a branch: the residues of the nodes and
/// differences are random, so a branch on the comparison would be mispredicted half the time
/// (item 208). The same residues as the additions of every working representation.
#[inline(always)]
fn add_mod<const K: usize>(x: &Ext<K>, y: &Ext<K>, q: u64) -> Ext<K> {
    Ext(core::array::from_fn(|m| {
        let s = x.0[m] + y.0[m];
        core::hint::select_unpredictable(s >= q, s.wrapping_sub(q), s)
    }))
}

/// $x - y$ for residues below $q$, coordinatewise, without a branch ([`add_mod`]).
#[inline(always)]
fn sub_mod<const K: usize>(x: &Ext<K>, y: &Ext<K>, q: u64) -> Ext<K> {
    Ext(core::array::from_fn(|m| {
        let d = x.0[m].wrapping_sub(y.0[m]);
        core::hint::select_unpredictable(x.0[m] >= y.0[m], d, d.wrapping_add(q))
    }))
}

/// $x - c$ for a residue $c$ and $x$ with residues below $q$, without a branch ([`add_mod`]): only
/// coordinate 0 changes (Hachi Eq. (7)).
#[inline(always)]
fn sub_base_mod<const K: usize>(x: &Ext<K>, c: u64, q: u64) -> Ext<K> {
    let mut out = *x;
    let d = x.0[0].wrapping_sub(c);
    out.0[0] = core::hint::select_unpredictable(x.0[0] >= c, d, d.wrapping_add(q));
    out
}

/// Extends the values of a polynomial of degree `degree` at the nodes $0, \dots, d$ in `values`
/// to the others, by its differences: with $D_k = \Delta^k y_{t - k}$, the next node's are
/// $D'_d = D_d$ and $D'_k = D_k + D'_{k + 1}$, and $y_{t + 1} = D'_0$. `diff` holds the $D_k$ at
/// index $d - k$. The values are residues below `q` in any working representation (additive).
#[inline(always)]
fn extend<const K: usize>(values: &mut [Ext<K>], degree: usize, diff: &mut [Ext<K>], q: u64) {
    let d = degree;
    let diff = &mut diff[..=d];
    diff.copy_from_slice(&values[..=d]);
    // After pass k, diff[i] = Delta^k y_i for i <= d - k: so diff[i] = Delta^(d - i) y_i.
    for k in 1..=d {
        for i in 0..=d - k {
            diff[i] = sub_mod(&diff[i + 1], &diff[i], q);
        }
    }
    for y in &mut values[d + 1..] {
        for i in 1..=d {
            diff[i] = add_mod(&diff[i], &diff[i - 1], q);
        }
        *y = diff[d];
    }
}

/// A row's sums over its columns $j$ (item 208): $\sum_j e_j P(w_t)$ at each node and $\sum_j
/// g_j w_0$ and $\sum_j g_j\,dw$, so that $F_\alpha$'s sum at $t$ is the first plus $t$ times the
/// second ($w_t$ is affine in $t$), for the column factors $e_j$ and $g_j$ of the weights. The
/// products go into the `_wide` sums unreduced ([`Arith::mul_wide`]) and are reduced once per
/// [`Arith::wide_capacity`] pairs: canonical sums, the same field elements as the products
/// reduced one by one.
struct RowSums<const K: usize> {
    range: Vec<Ext<K>>,
    range_wide: Vec<[u128; K]>,
    linear: [Ext<K>; 2],
    linear_wide: [[u128; K]; 2],
    pending: usize,
    capacity: usize,
    scratch: NodeScratch<K>,
}

impl<const K: usize> RowSums<K> {
    fn new<A: Arith<K>>(arith: &A, range: &RangeNodes<K>) -> Self {
        Self {
            range: vec![Ext([0; K]); range.nodes],
            range_wide: vec![[0; K]; range.nodes],
            linear: [Ext([0; K]); 2],
            linear_wide: [[0; K]; 2],
            pending: 0,
            capacity: arith.wide_capacity(),
            scratch: range.scratch(),
        }
    }

    fn clear(&mut self) {
        self.range.fill(Ext([0; K]));
        self.range_wide.fill([0; K]);
        self.linear = [Ext([0; K]); 2];
        self.linear_wide = [[0; K]; 2];
        self.pending = 0;
    }

    /// Adds the pair of $\phi(w)$ and $\phi(dw)$, both canonical, with the column factors `e` and
    /// `g`: $e P(w_t)$ at the nodes evaluated, $g w$ and $g\,dw$.
    #[allow(clippy::too_many_arguments)] // the pair, its column factors and the round's nodes
    #[inline(always)]
    fn add_pair<A: Arith<K>>(
        &mut self,
        arith: &A,
        range: &RangeNodes<K>,
        nodes: Nodes,
        w: &Ext<K>,
        dw: &Ext<K>,
        e: &Ext<K>,
        g: &Ext<K>,
    ) {
        range.values(arith, w, dw, &mut self.scratch);
        for (t, (wide, p)) in self
            .range_wide
            .iter_mut()
            .zip(&self.scratch.values)
            .enumerate()
        {
            if nodes.evaluates(t) {
                arith.mul_wide(wide, p, e);
            }
        }
        arith.mul_wide(&mut self.linear_wide[0], w, g);
        arith.mul_wide(&mut self.linear_wide[1], dw, g);
        self.added(arith);
    }

    /// Counts a pair added to the `_wide` sums, and reduces them when they are full.
    #[inline(always)]
    fn added<A: Arith<K>>(&mut self, arith: &A) {
        self.pending += 1;
        if self.pending >= self.capacity {
            self.flush(arith);
        }
    }

    /// Reduces the `_wide` sums into the sums ([`Arith::reduce_wide`]).
    fn flush<A: Arith<K>>(&mut self, arith: &A) {
        if self.pending == 0 {
            return;
        }
        let sums = self.range.iter_mut().chain(&mut self.linear);
        let wides = self.range_wide.iter_mut().chain(&mut self.linear_wide);
        for (x, wide) in sums.zip(wides) {
            *x = arith.add(x, &arith.reduce_wide(wide));
            *wide = [0; K];
        }
        self.pending = 0;
    }

    /// The row's sums of $F_\alpha$ at the first three of `count` nodes, $\sum_j g_j w_0 + t
    /// \sum_j g_j\,dw$, after the last [`RowSums::flush`]; zero beyond `count`.
    fn linear_at(&self, field: &Fqk<K>, count: usize) -> [Ext<K>; 3] {
        core::array::from_fn(|t| {
            if t < count {
                field.add(&self.linear[0], &field.scale(&self.linear[1], t as u64))
            } else {
                field.zero()
            }
        })
    }
}

/// The range polynomial at the small integers that the first round's nodes reach: for a pair of
/// digits $u, v$ of absolute value at most `digit`, the node values $u + t (v - u)$ with $t \le$
/// `degree` lie within `reach` $= (2\,\mathrm{degree} + 1)\,\mathrm{digit}$.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SmallValues {
    /// The largest absolute value of a digit.
    digit: i64,
    /// The largest absolute value of a node value.
    reach: i64,
    /// The residue of $c$, at index $c +$ `reach`.
    value: Vec<u64>,
    /// $P(c)$ as a residue, at index $c +$ `reach`.
    range: Vec<u64>,
}

impl SmallValues {
    fn new<const K: usize>(
        field: &Fqk<K>,
        range: &RangeFactors,
        digits: &[u64],
        degree: usize,
    ) -> Self {
        let zq = field.zq();
        let digit = digits
            .iter()
            .map(|c| zq.to_centered(*c).abs())
            .max()
            .unwrap_or(0);
        let reach = (2 * degree as i64 + 1) * digit;
        let value: Vec<u64> = (-reach..=reach).map(|c| zq.from_i64(c)).collect();
        let range = value
            .iter()
            .map(|c| range.eval(field, &field.from_base(*c)).0[0])
            .collect();
        Self {
            digit,
            reach,
            value,
            range,
        }
    }

    /// The centered value of the residue `x`, if it has the size of a digit.
    #[inline(always)]
    fn small<const K: usize>(&self, field: &Fqk<K>, x: u64) -> Option<i64> {
        let c = field.zq().to_centered(x);
        (c.abs() <= self.digit).then_some(c)
    }

    /// The number of values of $P$ in the [`PlaneValues`] of this reach.
    fn plane_entries(&self) -> usize {
        let reach = self.reach as usize;
        (2 * reach + 1).saturating_mul(4 * reach + 1)
    }
}

/// The range polynomial at the node values of the second round for pairs of digits. After the
/// first challenge $r$, entry $i$ of the bound witness is $a + r (b - a)$ for the entries $a$ and
/// $b$ at $i$ and $i + n/2$ of the table, so that at the second round's pair $(i, i + n/4)$ the
/// node values are $x_t + r y_t$ with $x_t = a + t (c - a)$ and $y_t = (b - a) + t ((e - c) - (b -
/// a))$, where $c$ and $e$ are the entries at $i + n/4$ and $i + 3n/4$. For digits of absolute
/// value at most `digit` and $t \le \deg F_0$ these are integers with $|x_t| \le$ `reach` and
/// $|y_t| \le 2\,$`reach`, the reach of [`SmallValues`].
struct PlaneValues<const K: usize> {
    /// The first challenge $r$.
    r: Ext<K>,
    /// The reach of $x$, that of [`SmallValues`]: $y$ reaches twice as far.
    reach: i64,
    /// The number of values of $y$, $4\,$`reach` $+ 1$.
    width: usize,
    /// $P(x + r y)$ at index $(x + \mathrm{reach})\,\mathrm{width} + y + 2\,\mathrm{reach}$, in
    /// the working representation of the nodes' products ([`with_node_arith`]).
    range: Vec<Ext<K>>,
    /// Montgomery's form of `range`, or `None` for canonical values.
    #[cfg(test)]
    mont: Option<Montgomery<K>>,
    /// The residue of $v$ for $|v| \le 2\,$`reach`, at index $v + 2\,$`reach`.
    value: Vec<u64>,
}

impl<const K: usize> PlaneValues<K> {
    fn new(field: &Fqk<K>, range: &RangeFactors, small: &SmallValues, r: &Ext<K>) -> Self {
        let zq = field.zq();
        let reach = small.reach;
        let value: Vec<u64> = (-2 * reach..=2 * reach).map(|v| zq.from_i64(v)).collect();
        let width = value.len();
        // Row x + reach holds P(x + r y) for every y; small.value holds x for |x| <= reach. Along
        // a row the node values x + r y are those of a pair, w = x - 2 reach r and dw = r.
        let start = field.scale(r, value[0]);
        let mut values = vec![field.zero(); small.value.len() * width];
        with_node_arith!(field, range, |arith| {
            let nodes = RangeNodes::new(arith, field, range, width);
            let dw = arith.enter(r);
            values
                .par_chunks_mut(width)
                .zip(small.value.par_iter())
                .for_each_init(
                    || nodes.scratch(),
                    |scratch, (row, x)| {
                        let w = arith.enter(&field.add(&field.from_base(*x), &start));
                        nodes.values(arith, &w, &dw, scratch);
                        row.copy_from_slice(&scratch.values);
                    },
                );
        });
        Self {
            r: *r,
            reach,
            width,
            range: values,
            #[cfg(test)]
            mont: node_montgomery(field, range),
            value,
        }
    }

    /// $P(x + r y)$, canonical, at `index`.
    #[cfg(test)]
    fn value_at(&self, index: usize) -> Ext<K> {
        match &self.mont {
            Some(m) => m.leave(&self.range[index]),
            None => self.range[index],
        }
    }
}

/// The values of one round's polynomials at $t = 0, \dots, \deg F_0$ and $t = 0, 1, 2$ with the
/// witness table `w` of the first round, over $\mathbb Z_q$: [`round_values`] with the node
/// values of a pair of digits read from `small`, so that each is a product of a field element
/// by a residue.
#[allow(clippy::too_many_arguments)] // the tables, the round's nodes and the factored eq
fn first_round_values<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    range: &RangeFactors,
    small: &SmallValues,
    nodes: Nodes,
    w: &T,
    eq0: &[Ext<K>],
    g: &[Ext<K>],
) -> (Vec<Ext<K>>, Vec<Ext<K>>) {
    with_node_arith!(field, range, |arith| {
        let range = RangeNodes::new(arith, field, range, nodes.count);
        let half = w.len() / 2;
        let zeros = || (vec![field.zero(); nodes.count], vec![field.zero(); 3]);
        (0..half)
            .into_par_iter()
            .fold(
                || (zeros(), range.scratch()),
                |((mut h0, mut h_alpha), mut scratch), i| {
                    let (mut et, de) = eq_weight(field, nodes.factored, &eq0[i], &eq0[i + half]);
                    let mut gt = g[i];
                    let dg = field.sub(&g[i + half], &gt);
                    let pair = small
                        .small(field, w[i])
                        .zip(small.small(field, w[i + half]));
                    if let Some((lo, hi)) = pair {
                        let (mut wt, step) = (lo, hi - lo);
                        for (t, h) in h0.iter_mut().enumerate() {
                            let index = (wt + small.reach) as usize;
                            if nodes.evaluates(t) {
                                *h = field.add(h, &field.scale(&et, small.range[index]));
                            }
                            if t < 3 {
                                let product = field.scale(&gt, small.value[index]);
                                h_alpha[t] = field.add(&h_alpha[t], &product);
                            }
                            wt += step;
                            et = field.add(&et, &de);
                            gt = field.add(&gt, &dg);
                        }
                    } else {
                        let wt = arith.enter(&field.from_base(w[i]));
                        let dw = arith.sub(&arith.enter(&field.from_base(w[i + half])), &wt);
                        add_dense_pair(
                            field,
                            arith,
                            &range,
                            nodes,
                            (&wt, &dw),
                            (et, de),
                            (gt, dg),
                            &mut scratch,
                            (&mut h0, &mut h_alpha),
                        );
                    }
                    ((h0, h_alpha), scratch)
                },
            )
            .map(|(sums, _)| sums)
            .reduce(zeros, |x, y| add_values(field, x, &y))
    })
}

/// Adds a pair of the dense rounds to `h0` and `h_alpha`: $e_t P(w_t)$ at the nodes evaluated and
/// $g_t w_t$ at $t \lt 3$, for $\phi(w)$ and $\phi(dw)$ canonical and the weights $e_t$ and $g_t$
/// affine in $t$, given by their values at 0 and their steps.
#[allow(clippy::too_many_arguments)] // the pair, its weights, the nodes and the sums
#[inline(always)]
fn add_dense_pair<const K: usize, A: Arith<K>>(
    field: &Fqk<K>,
    arith: &A,
    range: &RangeNodes<K>,
    nodes: Nodes,
    (w, dw): (&Ext<K>, &Ext<K>),
    (mut et, de): (Ext<K>, Ext<K>),
    (mut gt, dg): (Ext<K>, Ext<K>),
    scratch: &mut NodeScratch<K>,
    (h0, h_alpha): (&mut [Ext<K>], &mut [Ext<K>]),
) {
    range.values(arith, w, dw, scratch);
    for (t, h) in h0.iter_mut().enumerate() {
        if nodes.evaluates(t) {
            *h = field.add(h, &arith.mul(&scratch.values[t], &et));
        }
        if t < 3 {
            h_alpha[t] = field.add(&h_alpha[t], &arith.mul(&scratch.w[t], &gt));
        }
        et = field.add(&et, &de);
        gt = field.add(&gt, &dg);
    }
}

/// The nodes at which a round computes its range part: `count` of them from node 0, the weight of
/// $\widetilde{eq}$ factored or not ([`eq_weight`]), and with `skip` one node left out, which the
/// prover forms from the round's claim ([`claim_node`]).
#[derive(Clone, Copy, Debug)]
struct Nodes {
    count: usize,
    factored: bool,
    skip: Option<usize>,
}

impl Nodes {
    /// `count` nodes, each weighed and evaluated.
    #[cfg(test)]
    fn plain(count: usize) -> Self {
        Self {
            count,
            factored: false,
            skip: None,
        }
    }

    /// Whether the range part is evaluated at node `t`.
    #[inline(always)]
    fn evaluates(&self, t: usize) -> bool {
        self.skip != Some(t)
    }
}

/// The weight of $\widetilde{eq}$ at a round's nodes for the entries `lo` and `hi` of a pair
/// (or the row factors of a row and its partner): its value at node 0 and its step, the affine
/// function through `lo` and `hi`, or with `factored` their sum at every node, as the rounds
/// whose $\widetilde{eq}$ factor of the round's variable is taken out ([`unfactor`]) weigh them.
#[inline(always)]
fn eq_weight<const K: usize>(
    field: &Fqk<K>,
    factored: bool,
    lo: &Ext<K>,
    hi: &Ext<K>,
) -> (Ext<K>, Ext<K>) {
    if factored {
        (field.add(lo, hi), field.zero())
    } else {
        (*lo, field.sub(hi, lo))
    }
}

/// The sums of two parts of a round.
fn add_values<const K: usize>(
    field: &Fqk<K>,
    (mut h0, mut h_alpha): (Vec<Ext<K>>, Vec<Ext<K>>),
    (x0, x_alpha): &(Vec<Ext<K>>, Vec<Ext<K>>),
) -> (Vec<Ext<K>>, Vec<Ext<K>>) {
    for (h, x) in h0.iter_mut().zip(x0) {
        *h = field.add(h, x);
    }
    for (h, x) in h_alpha.iter_mut().zip(x_alpha) {
        *h = field.add(h, x);
    }
    (h0, h_alpha)
}

/// The values of one round's polynomials at $t = 0, \dots, \deg F_0$ and $t = 0, 1, 2$, for the
/// tables `w`, `eq0` and `g` of equal even length.
#[allow(clippy::too_many_arguments)] // the tables, the round's nodes and the factored eq
fn round_values<const K: usize>(
    field: &Fqk<K>,
    range: &RangeFactors,
    nodes: Nodes,
    w: &[Ext<K>],
    eq0: &[Ext<K>],
    g: &[Ext<K>],
) -> (Vec<Ext<K>>, Vec<Ext<K>>) {
    with_node_arith!(field, range, |arith| {
        let range = RangeNodes::new(arith, field, range, nodes.count);
        let half = w.len() / 2;
        let zeros = || (vec![field.zero(); nodes.count], vec![field.zero(); 3]);
        (0..half)
            .into_par_iter()
            .fold(
                || (zeros(), range.scratch()),
                |((mut h0, mut h_alpha), mut scratch), i| {
                    let wt = arith.enter(&w[i]);
                    let dw = arith.sub(&arith.enter(&w[i + half]), &wt);
                    let eq = eq_weight(field, nodes.factored, &eq0[i], &eq0[i + half]);
                    let gs = (g[i], field.sub(&g[i + half], &g[i]));
                    add_dense_pair(
                        field,
                        arith,
                        &range,
                        nodes,
                        (&wt, &dw),
                        eq,
                        gs,
                        &mut scratch,
                        (&mut h0, &mut h_alpha),
                    );
                    ((h0, h_alpha), scratch)
                },
            )
            .map(|(sums, _)| sums)
            .reduce(zeros, |x, y| add_values(field, x, &y))
    })
}

/// Adds the sums of row $u$ over its columns, times the row factors at $t$: `s0[t]`
/// $e_t(u)$ to `h0[t]` and `sa[t]` $m_t(u)$ to `h_alpha[t]`, where $e_t(u)$ and $m_t(u)$ are the
/// affine functions of $t$ through the row factors of $u$ ($t = 0$) and $u +$ `half` ($t = 1$)
/// of `eq_rows` and `g_rows`; with `factored`, $e_t(u)$ is the sum of the two at every $t$
/// ([`eq_weight`]).
#[allow(clippy::too_many_arguments)]
fn add_row<const K: usize>(
    field: &Fqk<K>,
    factored: bool,
    eq_rows: &[Ext<K>],
    g_rows: &[Ext<K>],
    u: usize,
    half: usize,
    s0: &[Ext<K>],
    sa: &[Ext<K>],
    (h0, h_alpha): &mut (Vec<Ext<K>>, Vec<Ext<K>>),
) {
    let (mut et, de) = eq_weight(field, factored, &eq_rows[u], &eq_rows[u + half]);
    for (h, s) in h0.iter_mut().zip(s0) {
        *h = field.add(h, &field.mul(&et, s));
        et = field.add(&et, &de);
    }
    let mut gt = g_rows[u];
    let dg = field.sub(&g_rows[u + half], &gt);
    for (h, s) in h_alpha.iter_mut().zip(sa) {
        *h = field.add(h, &field.mul(&gt, s));
        gt = field.add(&gt, &dg);
    }
}

/// [`first_round_values`] with the weights as [`Tensor`]s of at least two rows: for each row $u$
/// of the lower half, the sums over its columns $j$ of $\widetilde{eq}_L[j] P(w_t)$ and
/// $g_L[j] w_t$ (by residues where the pair is small), times the row factors at $t$
/// ([`add_row`]). Exact, so it returns what [`first_round_values`] returns on the dense tables.
#[allow(clippy::too_many_arguments)] // the tables, the round's nodes and the factored eq
fn first_round_rows<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    range: &RangeFactors,
    small: &SmallValues,
    nodes: Nodes,
    w: &T,
    eq0: &Tensor<K>,
    g: &Tensor<K>,
) -> (Vec<Ext<K>>, Vec<Ext<K>>) {
    with_node_arith!(field, range, |arith| {
        let range = RangeNodes::new(arith, field, range, nodes.count);
        let (cols, half_rows) = (eq0.cols.len(), eq0.rows.len() / 2);
        let half = half_rows * cols;
        let zeros = || (vec![field.zero(); nodes.count], vec![field.zero(); 3]);
        (0..half_rows)
            .into_par_iter()
            .fold(
                || (zeros(), RowSums::new(arith, &range)),
                |(mut sums, mut row), u| {
                    row.clear();
                    let mut small_sa = [field.zero(); 3];
                    for j in 0..cols {
                        let i = u * cols + j;
                        let (ce, cg) = (&eq0.cols[j], &g.cols[j]);
                        let pair = small
                            .small(field, w[i])
                            .zip(small.small(field, w[i + half]));
                        if let Some((lo, hi)) = pair {
                            let (mut wt, step) = (lo, hi - lo);
                            for (t, s) in row.range.iter_mut().enumerate() {
                                let index = (wt + small.reach) as usize;
                                if nodes.evaluates(t) {
                                    *s = field.add(s, &field.scale(ce, small.range[index]));
                                }
                                if t < 3 {
                                    let product = field.scale(cg, small.value[index]);
                                    small_sa[t] = field.add(&small_sa[t], &product);
                                }
                                wt += step;
                            }
                        } else {
                            let wt = arith.enter(&field.from_base(w[i]));
                            let dw = arith.sub(&arith.enter(&field.from_base(w[i + half])), &wt);
                            row.add_pair(arith, &range, nodes, &wt, &dw, ce, cg);
                        }
                    }
                    row.flush(arith);
                    let linear = row.linear_at(field, nodes.count);
                    let sa: [Ext<K>; 3] =
                        core::array::from_fn(|t| field.add(&small_sa[t], &linear[t]));
                    add_row(
                        field,
                        nodes.factored,
                        &eq0.rows,
                        &g.rows,
                        u,
                        half_rows,
                        &row.range,
                        &sa,
                        &mut sums,
                    );
                    (sums, row)
                },
            )
            .map(|(sums, _)| sums)
            .reduce(zeros, |x, y| add_values(field, x, &y))
    })
}

/// [`round_values`] with the weights as [`Tensor`]s of at least two rows, as in
/// [`first_round_rows`].
#[allow(clippy::too_many_arguments)] // the tables, the round's nodes and the factored eq
fn round_rows<const K: usize>(
    field: &Fqk<K>,
    range: &RangeFactors,
    nodes: Nodes,
    w: &[Ext<K>],
    eq0: &Tensor<K>,
    g: &Tensor<K>,
) -> (Vec<Ext<K>>, Vec<Ext<K>>) {
    with_node_arith!(field, range, |arith| {
        let range = RangeNodes::new(arith, field, range, nodes.count);
        let (cols, half_rows) = (eq0.cols.len(), eq0.rows.len() / 2);
        let half = half_rows * cols;
        rows_of_pairs(field, arith, &range, nodes, eq0, g, |j, u| {
            let i = u * cols + j;
            let wt = arith.enter(&w[i]);
            (wt, arith.sub(&arith.enter(&w[i + half]), &wt))
        })
    })
}

/// The sums of the rounds over the rows (`round_rows`, `third_round_rows`): for each row $u$ of
/// the lower half, the [`RowSums`] of its pairs, $\phi(w)$ and $\phi(dw)$ of column $j$ given by
/// `pair(j, u)`, times the row factors at $t$ ([`add_row`]).
fn rows_of_pairs<
    const K: usize,
    A: Arith<K> + Sync,
    P: Fn(usize, usize) -> (Ext<K>, Ext<K>) + Sync,
>(
    field: &Fqk<K>,
    arith: &A,
    range: &RangeNodes<K>,
    nodes: Nodes,
    eq0: &Tensor<K>,
    g: &Tensor<K>,
    pair: P,
) -> (Vec<Ext<K>>, Vec<Ext<K>>) {
    let half_rows = eq0.rows.len() / 2;
    let zeros = || (vec![field.zero(); nodes.count], vec![field.zero(); 3]);
    (0..half_rows)
        .into_par_iter()
        .fold(
            || (zeros(), RowSums::new(arith, range)),
            |(mut sums, mut row), u| {
                row.clear();
                for (j, (ce, cg)) in eq0.cols.iter().zip(&g.cols).enumerate() {
                    let (wt, dw) = pair(j, u);
                    row.add_pair(arith, range, nodes, &wt, &dw, ce, cg);
                }
                row.flush(arith);
                add_row(
                    field,
                    nodes.factored,
                    &eq0.rows,
                    &g.rows,
                    u,
                    half_rows,
                    &row.range,
                    &row.linear_at(field, nodes.count),
                    &mut sums,
                );
                (sums, row)
            },
        )
        .map(|(sums, _)| sums)
        .reduce(zeros, |x, y| add_values(field, x, &y))
}

/// [`round_rows`] in the second round, from the table of residues and the first challenge in
/// place of the bound witness: where the four entries of a pair are digits, the node values come
/// from `plane` ([`PlaneValues`]), each node taking one product by the column factor of
/// $\widetilde{eq}$, and $F_\alpha$'s sums over the columns are formed from the integers $x_0$,
/// $x_1 - x_0$, $y_0$ and $y_1 - y_0$ (its node values are affine in $t$); other pairs are formed
/// in $\mathbb F_{q^K}$ as the bound witness has them. Exact, so it returns what [`round_rows`]
/// returns on the witness bound to the first challenge.
#[allow(clippy::too_many_arguments)]
fn second_round_rows<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    range: &RangeFactors,
    small: &SmallValues,
    plane: &PlaneValues<K>,
    nodes: Nodes,
    table: &T,
    eq0: &Tensor<K>,
    g: &Tensor<K>,
) -> (Vec<Ext<K>>, Vec<Ext<K>>) {
    with_node_arith!(field, range, |arith| {
        let range = RangeNodes::new(arith, field, range, nodes.count);
        let zq = field.zq();
        let (cols, half_rows) = (eq0.cols.len(), eq0.rows.len() / 2);
        // The pairs of the bound witness are (i, i + n/4), and its entry i is formed from the
        // entries i and i + n/2 of the table.
        let quarter = half_rows * cols;
        let half = 2 * quarter;
        debug_assert_eq!(table.len(), 2 * half);
        let r = &plane.r;
        let (reach, width) = (plane.reach, plane.width as i64);
        let value = |v: i64| plane.value[(v + 2 * reach) as usize];
        let zeros = || (vec![field.zero(); nodes.count], vec![field.zero(); 3]);
        (0..half_rows)
            .into_par_iter()
            .fold(
                || (zeros(), RowSums::new(arith, &range)),
                |(mut sums, mut row), u| {
                    row.clear();
                    // F_alpha's sums over the pairs of digits, of g_L[j] times x_0, x_1 - x_0,
                    // y_0 and y_1 - y_0; the other pairs' go to the row's sums.
                    let mut ints = [field.zero(); 4];
                    for j in 0..cols {
                        let i = u * cols + j;
                        let (ce, cg) = (&eq0.cols[j], &g.cols[j]);
                        let (a, b) = (table[i], table[i + half]);
                        let (c, e) = (table[i + quarter], table[i + quarter + half]);
                        let four = small
                            .small(field, a)
                            .zip(small.small(field, b))
                            .zip(small.small(field, c).zip(small.small(field, e)));
                        if let Some(((a, b), (c, e))) = four {
                            let (x0, dx) = (a, c - a);
                            let (y0, dy) = (b - a, (e - c) - (b - a));
                            let mut index = (x0 + reach) * width + y0 + 2 * reach;
                            let step = dx * width + dy;
                            for (t, wide) in row.range_wide.iter_mut().enumerate() {
                                if nodes.evaluates(t) {
                                    arith.mul_wide(wide, &plane.range[index as usize], ce);
                                }
                                index += step;
                            }
                            row.added(arith);
                            for (sum, v) in ints.iter_mut().zip([x0, dx, y0, dy]) {
                                *sum = field.add(sum, &field.scale(cg, value(v)));
                            }
                        } else {
                            let lo = field.add(&field.from_base(a), &field.scale(r, zq.sub(b, a)));
                            let next =
                                field.add(&field.from_base(c), &field.scale(r, zq.sub(e, c)));
                            let wt = arith.enter(&lo);
                            let dw = arith.sub(&arith.enter(&next), &wt);
                            row.add_pair(arith, &range, nodes, &wt, &dw, ce, cg);
                        }
                    }
                    row.flush(arith);
                    let other = row.linear_at(field, nodes.count);
                    // At t the pairs of digits give (X_0 + t DX) + r (Y_0 + t DY).
                    let sa: [Ext<K>; 3] = core::array::from_fn(|t| {
                        let x = field.add(&ints[0], &field.scale(&ints[1], t as u64));
                        let y = field.add(&ints[2], &field.scale(&ints[3], t as u64));
                        field.add(&other[t], &field.add(&x, &field.mul(r, &y)))
                    });
                    add_row(
                        field,
                        nodes.factored,
                        &eq0.rows,
                        &g.rows,
                        u,
                        half_rows,
                        &row.range,
                        &sa,
                        &mut sums,
                    );
                    (sums, row)
                },
            )
            .map(|(sums, _)| sums)
            .reduce(zeros, |x, y| add_values(field, x, &y))
    })
}

/// Entry `i` of the table bound to the first two challenges `r0` and `r1` ([`bind_two`]), from
/// the table of residues whose quarter is `quarter`, with `r01` $= r_0 r_1$.
#[allow(clippy::too_many_arguments)] // the table, its quarter, the challenges and the entry
fn bound_two_at<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    table: &T,
    quarter: usize,
    r0: &Ext<K>,
    r1: &Ext<K>,
    r01: &Ext<K>,
    i: usize,
) -> Ext<K> {
    let quad = (
        table[i],
        table[i + 2 * quarter],
        table[i + quarter],
        table[i + 3 * quarter],
    );
    bound_two_of(field, quad, r0, r1, r01)
}

/// The value bound to `r0` and `r1` of the residues $(a, b, c, e)$ at $i$, $i + n/2$, $i + n/4$
/// and $i + 3n/4$ ([`bound_two_at`]): $a + r_0 (b - a) + r_1 (c - a) + r_0 r_1 ((e - c) - (b - a))$.
#[inline(always)]
fn bound_two_of<const K: usize>(
    field: &Fqk<K>,
    (a, b, c, e): (u64, u64, u64, u64),
    r0: &Ext<K>,
    r1: &Ext<K>,
    r01: &Ext<K>,
) -> Ext<K> {
    let zq = field.zq();
    let ba = zq.sub(b, a);
    let ca = zq.sub(c, a);
    let cross = zq.sub(zq.sub(e, c), ba);
    let v = field.add(&field.from_base(a), &field.scale(r0, ba));
    let v = field.add(&v, &field.scale(r1, ca));
    field.add(&v, &field.scale(r01, cross))
}

/// The values bound to the first two challenges ([`bound_two_of`]) of every quadruple of entries
/// whose centered values are at most `digit` in absolute value, as the third round and
/// [`bind_three`] read them instead of forming them: the table of an iteration holds digits only.
/// Each is formed from the residues of its integers, those of the table, so it is the same value.
struct QuadValues<const K: usize> {
    digit: i64,
    width: usize,
    values: Vec<Ext<K>>,
}

impl<const K: usize> QuadValues<K> {
    fn new(field: &Fqk<K>, digit: i64, r0: &Ext<K>, r1: &Ext<K>) -> Self {
        let zq = field.zq();
        let width = (2 * digit + 1) as usize;
        let r01 = field.mul(r0, r1);
        let residue = |k: usize| zq.from_i64(k as i64 - digit);
        let values = (0..width.pow(4))
            .into_par_iter()
            .map(|index| {
                let (ab, ce) = (index / (width * width), index % (width * width));
                let quad = (
                    residue(ab / width),
                    residue(ab % width),
                    residue(ce / width),
                    residue(ce % width),
                );
                bound_two_of(field, quad, r0, r1, &r01)
            })
            .collect();
        Self {
            digit,
            width,
            values,
        }
    }

    /// Entry `i` of [`bind_two`]'s table, if its four entries are small.
    #[inline(always)]
    fn at<T: ResidueTable + ?Sized>(
        &self,
        field: &Fqk<K>,
        table: &T,
        quarter: usize,
        i: usize,
    ) -> Option<Ext<K>> {
        let zq = field.zq();
        let mut index = 0usize;
        for x in [
            table[i],
            table[i + 2 * quarter],
            table[i + quarter],
            table[i + 3 * quarter],
        ] {
            let c = zq.to_centered(x);
            if c.abs() > self.digit {
                return None;
            }
            index = index * self.width + (c + self.digit) as usize;
        }
        Some(self.values[index])
    }
}

/// Entry `i` of [`bind_two`]'s table: from `quads` where its entries are small, formed otherwise.
#[allow(clippy::too_many_arguments)] // the table, its quarter, the challenges and the entry
#[inline(always)]
fn bound_two<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    quads: Option<&QuadValues<K>>,
    table: &T,
    quarter: usize,
    r0: &Ext<K>,
    r1: &Ext<K>,
    r01: &Ext<K>,
    i: usize,
) -> Ext<K> {
    quads
        .and_then(|q| q.at(field, table, quarter, i))
        .unwrap_or_else(|| bound_two_at(field, table, quarter, r0, r1, r01, i))
}

/// The table bound to the first two challenges $r_0$ and $r_1$, from the table of residues:
/// entry $i$ is $a + r_0 (b - a) + r_1 (c - a) + r_0 r_1 ((e - c) - (b - a))$ for the entries $a$,
/// $b$, $c$, $e$ at $i$, $i + n/2$, $i + n/4$ and $i + 3n/4$, the value that binding the first
/// variable to $r_0$ and then the next to $r_1$ ([`fold_top`]) gives.
fn bind_two<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    table: &T,
    r0: &Ext<K>,
    r1: &Ext<K>,
) -> Vec<Ext<K>> {
    let quarter = table.len() / 4;
    let r01 = field.mul(r0, r1);
    (0..quarter)
        .into_par_iter()
        .map(|i| bound_two_at(field, table, quarter, r0, r1, &r01, i))
        .collect()
}

/// The table bound to the first three challenges, from the table of residues: entry $i$ is
/// $w_2(i) + r_2 (w_2(i + n/8) - w_2(i))$ for the entries $w_2$ of [`bind_two`], formed from the
/// residues as they are read, so that the table bound to two challenges is never held: the value
/// that binding the three variables one after the other gives.
fn bind_three<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    quads: Option<&QuadValues<K>>,
    table: &T,
    r0: &Ext<K>,
    r1: &Ext<K>,
    r2: &Ext<K>,
) -> Vec<Ext<K>> {
    let quarter = table.len() / 4;
    let eighth = quarter / 2;
    let r01 = field.mul(r0, r1);
    (0..eighth)
        .into_par_iter()
        .map(|i| {
            let low = bound_two(field, quads, table, quarter, r0, r1, &r01, i);
            let high = bound_two(field, quads, table, quarter, r0, r1, &r01, i + eighth);
            field.add(&low, &field.mul(r2, &field.sub(&high, &low)))
        })
        .collect()
}

/// [`round_rows`] in the third round, from the table of residues and the first two challenges in
/// place of the witness bound to them: each entry of a pair is formed as [`bind_two`] forms it
/// when the round reads it, so that the bound table is not held. Exact, so it returns what
/// [`round_rows`] returns on the witness of [`bind_two`].
#[allow(clippy::too_many_arguments)] // the round's inputs and the two challenges
fn third_round_rows<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    range: &RangeFactors,
    nodes: Nodes,
    quads: Option<&QuadValues<K>>,
    table: &T,
    r0: &Ext<K>,
    r1: &Ext<K>,
    eq0: &Tensor<K>,
    g: &Tensor<K>,
) -> (Vec<Ext<K>>, Vec<Ext<K>>) {
    with_node_arith!(field, range, |arith| {
        let range = RangeNodes::new(arith, field, range, nodes.count);
        let (cols, half_rows) = (eq0.cols.len(), eq0.rows.len() / 2);
        let half = half_rows * cols;
        let quarter = table.len() / 4;
        debug_assert_eq!(quarter, 2 * half);
        let r01 = field.mul(r0, r1);
        rows_of_pairs(field, arith, &range, nodes, eq0, g, |j, u| {
            let i = u * cols + j;
            let lo = bound_two(field, quads, table, quarter, r0, r1, &r01, i);
            let next = bound_two(field, quads, table, quarter, r0, r1, &r01, i + half);
            let wt = arith.enter(&lo);
            (wt, arith.sub(&arith.enter(&next), &wt))
        })
    })
}

/// The second round reads the table of residues ([`second_round_rows`]) when the values of
/// [`PlaneValues`] are at most $n /$ `PLANE_SHARE` for a table of $n$ values: forming them then
/// costs a small part of the products they save, and holding them a small part of the bound copy.
const PLANE_SHARE: usize = 16;

/// The round labels of the transcript.
const LABEL_H0: &[u8] = b"hachi/sumcheck/h0";
const LABEL_HA: &[u8] = b"hachi/sumcheck/h_alpha";
const LABEL_ROUND: &[u8] = b"hachi/sumcheck/round";

/// Runs the prover on the table of $\tilde w$ ($2^L$ values over $\mathbb Z_q$) and the weight
/// tables $\widetilde{eq}(\tau_0, \cdot)$ and $\tilde g$, given as [`Tensor`]s of one split, and
/// returns the round messages, the point $\mathbf a$ and $\tilde w(\mathbf a)$.
///
/// # Errors
/// [`Error::Shape`] if the table's length is not a power of two, or the weights do not split it
/// in one way.
pub fn prove<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    digits: &[u64],
    table: &T,
    eq0: Tensor<K>,
    g: Tensor<K>,
    fs: &mut Fs,
) -> Result<(Vec<RoundMessage<K>>, Vec<Ext<K>>, Ext<K>)> {
    prove_rounds(field, digits, table, eq0, g, fs, PLANE_SHARE, None)
}

/// [`prove`] for weights whose $\widetilde{eq}$ table is that of the point `tau` $=
/// (\tau_{0,U}, \tau_{0,L})$: `eq0.rows` $= \widetilde{eq}(\tau_{0,U}, \cdot)$ and `eq0.cols`
/// $= \widetilde{eq}(\tau_{0,L}, \cdot)$, as an iteration forms them. Each round takes the
/// factor $\widetilde{eq}(\tau_k, t)$ of its variable out of the range part, which it then
/// computes at one node fewer (`unfactor`), and where $\tau_k \ne 0$ forms node 1 from the
/// round's claim (`claim_node`) rather than computing it: the same messages, transcript and
/// point for a table of digits, an honest prover's, whose range part sums to the claims the
/// verifier keeps (0 before the first round). For a table with other entries the rounds still
/// match the claims, and the verifier's last check refuses the proof.
///
/// # Errors
/// As [`prove`], and [`Error::Shape`] unless `tau` has one coordinate per variable.
pub fn prove_at<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    digits: &[u64],
    table: &T,
    tau: &[Ext<K>],
    eq0: Tensor<K>,
    g: Tensor<K>,
    fs: &mut Fs,
) -> Result<(Vec<RoundMessage<K>>, Vec<Ext<K>>, Ext<K>)> {
    prove_rounds_with(
        field,
        digits,
        table,
        eq0,
        g,
        fs,
        PLANE_SHARE,
        Some(tau),
        true,
    )
}

/// $Q(1)$ from the round's claim: $h_0(0) + h_0(1) = \widetilde{eq}(\tau_k, 0) Q(0) +
/// \widetilde{eq}(\tau_k, 1) Q(1)$ is the running claim, so $Q(1) = (\mathrm{claim} - (1 - \tau_k)
/// Q(0)) / \tau_k$ for $\tau_k \neq 0$.
///
/// # Errors
/// [`Error::Shape`] for $\tau_k = 0$ (the caller computes that node directly).
fn claim_node<const K: usize>(
    field: &Fqk<K>,
    claim: &Ext<K>,
    q0: &Ext<K>,
    tau: &Ext<K>,
) -> Result<Ext<K>> {
    let inv = field
        .inv(tau)
        .ok_or_else(|| Error::Shape("the claim's node needs tau_k != 0".into()))?;
    let rest = field.sub(claim, &field.mul(&field.sub(&field.one(), tau), q0));
    Ok(field.mul(&rest, &inv))
}

/// $\binom{m}{j} \bmod q$ for $j \le m$, by Pascal's rule: exact for any $m$.
fn binomial_row(zq: &hachi_co_math::Zq, m: usize) -> Vec<u64> {
    let mut row = vec![1u64];
    for i in 1..=m {
        for j in (1..i).rev() {
            row[j] = zq.add(row[j], row[j - 1]);
        }
        row.push(1);
    }
    row
}

/// The range part's values at the nodes $0, \dots, m$ from `q`, its values without the
/// $\widetilde{eq}$ factor of the round's variable at the nodes $0, \dots, m - 1$: the rows of
/// $\widetilde{eq}(\tau_0, \cdot)$ at the round are $c\,\widetilde{eq}(\tau', u)$ times
/// $1 - \tau_k$ and $\tau_k$ for the two halves, so the weight of row $u$ at node $t$ is
/// $\widetilde{eq}(\tau_k, t)$ times the sum of the two ([`eq_weight`]), and the range part is
/// $h_0(t) = \widetilde{eq}(\tau_k, t) Q(t)$ with $Q$ of degree $m - 1$. Its $m$-th difference
/// vanishes, so $Q(m) = \sum_{j < m} (-1)^{m - 1 - j} \binom{m}{j} Q(j)$ (`binomials` the row of
/// $m$). Exact, so the same values as the rounds that weigh each node.
fn unfactor<const K: usize>(
    field: &Fqk<K>,
    q: &[Ext<K>],
    tau: &Ext<K>,
    binomials: &[u64],
) -> Vec<Ext<K>> {
    let m = q.len();
    let mut last = field.zero();
    for (j, qj) in q.iter().enumerate() {
        let term = field.scale(qj, binomials[j]);
        last = if (m - 1 - j).is_multiple_of(2) {
            field.add(&last, &term)
        } else {
            field.sub(&last, &term)
        };
    }
    let one = field.one();
    let mut et = field.sub(&one, tau);
    let de = field.sub(&field.add(tau, tau), &one);
    q.iter()
        .chain(core::iter::once(&last))
        .map(|qt| {
            let v = field.mul(&et, qt);
            et = field.add(&et, &de);
            v
        })
        .collect()
}

/// [`prove`], with the second round read from the table when [`PlaneValues`] has at most $n /$
/// `plane_share` values (and the weights are still split then), and with `tau` the point of
/// $\widetilde{eq}$ ([`prove_at`]).
#[allow(clippy::too_many_arguments)] // the inputs of prove, the plane's share and the point
fn prove_rounds<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    digits: &[u64],
    table: &T,
    eq0: Tensor<K>,
    g: Tensor<K>,
    fs: &mut Fs,
    plane_share: usize,
    tau: Option<&[Ext<K>]>,
) -> Result<(Vec<RoundMessage<K>>, Vec<Ext<K>>, Ext<K>)> {
    prove_rounds_with(field, digits, table, eq0, g, fs, plane_share, tau, false)
}

/// [`prove_rounds`], with `claim` the factored rounds leaving node 1 out of the range part and
/// forming it from the round's claim ([`claim_node`]), as [`prove_at`] does: the same messages
/// for a table of digits, whose range part sums to 0 over the hypercube.
#[allow(clippy::too_many_arguments)] // the inputs of prove_rounds and the claim's use
fn prove_rounds_with<const K: usize, T: ResidueTable + ?Sized>(
    field: &Fqk<K>,
    digits: &[u64],
    table: &T,
    eq0: Tensor<K>,
    g: Tensor<K>,
    fs: &mut Fs,
    plane_share: usize,
    tau: Option<&[Ext<K>]>,
    claim: bool,
) -> Result<(Vec<RoundMessage<K>>, Vec<Ext<K>>, Ext<K>)> {
    let n = table.len();
    if !n.is_power_of_two() || !eq0.fits(n) || !g.fits(n) || eq0.cols.len() != g.cols.len() {
        return Err(Error::Shape(
            "the sumcheck tables must have one power-of-two length and the weights one split"
                .into(),
        ));
    }
    let rounds = n.trailing_zeros() as usize;
    let deg0 = digits.len() + 1;
    if tau.is_some_and(|tau| tau.len() != rounds) {
        return Err(Error::Shape(
            "the point of eq0 must have one coordinate per variable".into(),
        ));
    }
    // With the point of eq0, the range part is computed at deg0 nodes and extended ([`unfactor`]);
    // the linear part needs three nodes, so deg0 >= 3 (two digits or more).
    let factor = tau.filter(|_| deg0 >= 3);
    let binomials = binomial_row(field.zq(), deg0);
    let (count, factored) = if factor.is_some() {
        (deg0, true)
    } else {
        (deg0 + 1, false)
    };
    // The range part's running claim, 0 before the first round, as the verifier keeps it.
    let mut claim0 = field.zero();
    let range = RangeFactors::new(field, digits);
    let small = SmallValues::new(field, &range, digits, deg0);
    let mut messages = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    let mut weights = Weights::Split { eq0, g };
    // The second round reads the table and the first challenge, and the witness is first bound
    // after the second challenge, when the weights are still split then (four rows or more now)
    // and the plane of values of P is small next to the table.
    let from_table = rounds >= 2
        && matches!(&weights, Weights::Split { eq0, .. } if eq0.rows.len() >= 4)
        && small.plane_entries().saturating_mul(plane_share) <= n;
    let mut plane: Option<PlaneValues<K>> = None;
    // The first two challenges, while the witness bound to them is not formed: the third round
    // reads the table too, and the three variables are bound at once after it.
    let mut two: Option<(Ext<K>, Ext<K>)> = None;
    // The values bound to those two challenges of the quadruples of digits (`QuadValues`).
    let mut quads: Option<QuadValues<K>> = None;
    // Empty until the first challenge (or the second or third, with `from_table`), which takes
    // it out of Z_q.
    let mut w: Vec<Ext<K>> = Vec::new();
    for round in 0..rounds {
        // Node 1 from the claim where tau_k is invertible.
        let skip = factor
            .filter(|tau| claim && !field.is_zero(&tau[round]))
            .map(|_| 1usize);
        let nodes = Nodes {
            count,
            factored,
            skip,
        };
        weights = weights.settle(field);
        if let (Some((r0, r1)), Weights::Dense { .. }) = (&two, &weights) {
            // The weights are dense already: the third round reads the bound witness.
            w = bind_two(field, table, r0, r1);
            two = None;
        }
        let (mut h0, h_alpha) = match (&weights, round, &plane, &two) {
            (Weights::Split { eq0, g }, 0, _, _) => {
                first_round_rows(field, &range, &small, nodes, table, eq0, g)
            }
            (Weights::Split { eq0, g }, 1, Some(plane), _) => {
                second_round_rows(field, &range, &small, plane, nodes, table, eq0, g)
            }
            (Weights::Split { eq0, g }, 2, _, Some((r0, r1))) => {
                third_round_rows(field, &range, nodes, quads.as_ref(), table, r0, r1, eq0, g)
            }
            (Weights::Split { eq0, g }, _, _, _) => round_rows(field, &range, nodes, &w, eq0, g),
            (Weights::Dense { eq0, g }, 0, _, _) => {
                first_round_values(field, &range, &small, nodes, table, eq0, g)
            }
            (Weights::Dense { eq0, g }, _, _, _) => round_values(field, &range, nodes, &w, eq0, g),
        };
        if let Some(tau) = factor {
            if skip.is_some() {
                h0[1] = claim_node(field, &claim0, &h0[0], &tau[round])?;
            }
            h0 = unfactor(field, &h0, &tau[round], &binomials);
        }
        fs.exts(LABEL_H0, &h0);
        fs.exts(LABEL_HA, &h_alpha);
        let r = fs.field_coins::<K>(LABEL_ROUND, field.modulus(), 1)?[0];
        if claim {
            claim0 = interpolate(field, &h0, &r);
        }
        if round == 0 && from_table {
            plane = Some(PlaneValues::new(field, &range, &small, &r));
        } else if round == 0 {
            let half = n / 2;
            let zq = field.zq();
            w = (0..half)
                .into_par_iter()
                .map(|i| {
                    let (a, b) = (table[i], table[i + half]);
                    field.add(&field.from_base(a), &field.scale(&r, zq.sub(b, a)))
                })
                .collect();
        } else if let Some(first) = plane.take() {
            // The second round read the table: both variables are bound at once, or with the
            // third one after the third round if there is one.
            if rounds >= 3 {
                quads = Some(QuadValues::new(field, small.digit, &first.r, &r));
                two = Some((first.r, r));
            } else {
                w = bind_two(field, table, &first.r, &r);
            }
        } else if let Some((r0, r1)) = two.take() {
            // The third round read the table: the three variables are bound at once.
            w = bind_three(field, quads.take().as_ref(), table, &r0, &r1, &r);
        } else {
            fold_top(field, &mut w, &r);
        }
        weights.fold(field, &r);
        messages.push(RoundMessage { h0, h_alpha });
        point.push(r);
    }
    let value = w
        .first()
        .copied()
        .unwrap_or_else(|| field.from_base(table[0]));
    Ok((messages, point, value))
}

/// What the verifier is left with: the point $\mathbf a$ and the claims on $F_0(\mathbf a)$ and
/// $F_\alpha(\mathbf a)$.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reduced<const K: usize> {
    /// The point of the round challenges.
    pub point: Vec<Ext<K>>,
    /// The claimed $F_0(\mathbf a)$.
    pub claim0: Ext<K>,
    /// The claimed $F_\alpha(\mathbf a)$.
    pub claim_alpha: Ext<K>,
}

/// Verifies the rounds against the claimed sums $0$ and `claim_alpha`, absorbing the messages
/// and drawing the coins as [`prove`] does.
///
/// # Errors
/// [`VerifyError::Malformed`] for messages of the wrong number or length;
/// [`VerifyError::Check`] if a round's values do not add up to the running claim.
pub fn verify<const K: usize>(
    field: &Fqk<K>,
    digits: usize,
    rounds: &[RoundMessage<K>],
    expected_rounds: usize,
    claim_alpha: Ext<K>,
    fs: &mut Fs,
) -> core::result::Result<Reduced<K>, VerifyError> {
    if rounds.len() != expected_rounds {
        return Err(VerifyError::Malformed(format!(
            "{} sumcheck rounds, {expected_rounds} expected",
            rounds.len()
        )));
    }
    let deg0 = digits + 1;
    let mut claim0 = field.zero();
    let mut claim_a = claim_alpha;
    let mut point = Vec::with_capacity(rounds.len());
    for (i, msg) in rounds.iter().enumerate() {
        if msg.h0.len() != deg0 + 1 || msg.h_alpha.len() != 3 {
            return Err(VerifyError::Malformed(format!(
                "round {}: {} and {} values, {} and 3 expected",
                i + 1,
                msg.h0.len(),
                msg.h_alpha.len(),
                deg0 + 1
            )));
        }
        if field.add(&msg.h0[0], &msg.h0[1]) != field.reduce(&claim0) {
            return Err(VerifyError::Check(format!(
                "range sumcheck, round {}",
                i + 1
            )));
        }
        if field.add(&msg.h_alpha[0], &msg.h_alpha[1]) != field.reduce(&claim_a) {
            return Err(VerifyError::Check(format!(
                "linear sumcheck, round {}",
                i + 1
            )));
        }
        fs.exts(LABEL_H0, &msg.h0);
        fs.exts(LABEL_HA, &msg.h_alpha);
        let r = fs.field_coins::<K>(LABEL_ROUND, field.modulus(), 1)?[0];
        claim0 = interpolate(field, &msg.h0, &r);
        claim_a = interpolate(field, &msg.h_alpha, &r);
        point.push(r);
    }
    Ok(Reduced {
        point,
        claim0,
        claim_alpha: claim_a,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: usize = 4;
    const Q: u64 = 8_388_637;

    #[test]
    fn the_range_factors_are_the_range_polynomial() {
        // Balanced digit sets of even and odd bases, sets without pairs, and repeated residues.
        let field = Fqk::<K>::new(Q).unwrap();
        let zq = field.zq();
        let digits = |lo: i64, hi: i64| -> Vec<u64> { (lo..=hi).map(|c| zq.from_i64(c)).collect() };
        for (case, set) in [
            digits(-2, 1),
            digits(-8, 7),
            digits(-3, 3),
            digits(-1, 0),
            digits(0, 5),
            vec![],
            vec![7],
            vec![0, 0, 1, Q - 1, 1, Q - 1],
        ]
        .into_iter()
        .enumerate()
        {
            let range = RangeFactors::new(&field, &set);
            let mut y = Ext([3, 141, 59, 26]);
            for i in 0..20u64 {
                assert_eq!(
                    range.eval(&field, &y),
                    range_poly(&field, &set, &y),
                    "case {case}, point {i}"
                );
                y = field.add(&field.mul(&y, &y), &field.from_base(i));
            }
            for c in &set {
                let at_digit = field.from_base(*c);
                assert!(field.is_zero(&range.eval(&field, &at_digit)), "case {case}");
            }
        }
        // The balanced set of base 16 is symmetric about -1/2: 8 pairs (y - c)(y + 1 + c) = v - c(c + 1)
        // with v = y^2 + y, and no digit left; that of base 7 about 0: 3 pairs and 0 left.
        let range = RangeFactors::new(&field, &digits(-8, 7));
        assert_eq!(
            (range.center, range.pairs.len(), range.single.len()),
            (Q - 1, 8, 0)
        );
        let range = RangeFactors::new(&field, &digits(-3, 3));
        assert_eq!(
            (range.center, range.pairs.len(), range.single.len()),
            (0, 3, 1)
        );
    }

    /// `RangeNodes`' values of P along a pair, in every number of blocks and at the blocks it
    /// chooses, and a row's sums (`RowSums`), against the canonical products of `range_poly`.
    #[allow(clippy::too_many_arguments)] // the field, the arithmetic, the digits and the values
    fn range_nodes_against<A: Arith<K>>(
        field: &Fqk<K>,
        arith: &A,
        digits: &[u64],
        ext: &mut impl FnMut() -> Ext<K>,
        what: &str,
    ) {
        let range = RangeFactors::new(field, digits);
        let factors = range.pairs.len() + range.single.len();
        let check = |plan: &RangeNodes<K>, ext: &mut dyn FnMut() -> Ext<K>, case: &str| {
            let mut scratch = plan.scratch();
            for _ in 0..12 {
                let (lo, hi) = (ext(), ext());
                let w = arith.enter(&lo);
                let dw = arith.sub(&arith.enter(&hi), &w);
                plan.values(arith, &w, &dw, &mut scratch);
                let step = field.sub(&hi, &lo);
                let mut y = lo;
                for t in 0..plan.nodes {
                    let want = range_poly(field, digits, &y);
                    assert_eq!(arith.leave(&scratch.values[t]), want, "{case}, t {t}");
                    assert_eq!(arith.leave(&scratch.w[t]), y, "{case}, t {t}");
                    y = field.add(&y, &step);
                }
            }
        };
        for nodes in [1usize, 2, 3, digits.len() + 1, digits.len() + 2, 40] {
            for count in 1..=factors + 1 {
                let plan = RangeNodes::with_blocks(arith, field, &range, nodes, count);
                let case = format!(
                    "{what}, |D| {}, {nodes} nodes, {count} blocks",
                    digits.len()
                );
                check(&plan, ext, &case);
            }
            let plan = RangeNodes::new(arith, field, &range, nodes);
            let case = format!("{what}, |D| {}, {nodes} nodes, chosen", digits.len());
            check(&plan, ext, &case);
        }
        // A row of 300 pairs (beyond the capacity of the wide sums at the secure modulus), with
        // node 1 left out.
        let count = digits.len() + 2;
        let nodes = Nodes {
            count,
            factored: false,
            skip: Some(1),
        };
        let plan = RangeNodes::new(arith, field, &range, count);
        let mut row = RowSums::new(arith, &plan);
        row.clear();
        let (mut range_sums, mut linear) = (vec![field.zero(); count], [field.zero(); 3]);
        for _ in 0..300 {
            let (lo, hi, e, g) = (ext(), ext(), ext(), ext());
            let w = arith.enter(&lo);
            let dw = arith.sub(&arith.enter(&hi), &w);
            row.add_pair(arith, &plan, nodes, &w, &dw, &e, &g);
            let mut y = lo;
            for t in 0..count {
                if t != 1 {
                    let product = field.mul(&e, &range_poly(field, digits, &y));
                    range_sums[t] = field.add(&range_sums[t], &product);
                }
                if t < 3 {
                    linear[t] = field.add(&linear[t], &field.mul(&g, &y));
                }
                y = field.add(&y, &field.sub(&hi, &lo));
            }
        }
        row.flush(arith);
        assert_eq!(row.range, range_sums, "{what}, row sums");
        assert_eq!(row.linear_at(field, count), linear, "{what}, row sums");
    }

    #[test]
    fn the_range_at_the_nodes_is_the_canonical_products() {
        // For digit sets of bases 2 to 16, a set without a center and the empty set, at the test
        // modulus, at secure-l24's, at one with Montgomery's form but not its lazy one at K = 4,
        // and at one without Montgomery's form, in each arithmetic it admits, on random and
        // boundary values.
        use hachi_co_math::montgomery::LazyMontgomery;
        use hachi_co_math::zq::is_prime;
        let prime_from = |mut p: u64| {
            while !is_prime(p) {
                p += 8;
            }
            p
        };
        let (middle, large) = (prime_from((1 << 60) + 5), prime_from((1 << 62) + 5));
        assert!(Montgomery::<K>::new(middle).is_some_and(|m| m.lazy().is_none()));
        assert!(Montgomery::<K>::new(large).is_none());
        for q in [Q, 15395032342003157, middle, large] {
            let field = Fqk::<K>::new(q).unwrap();
            let zq = field.zq();
            let special = [0, 1, q - 1, (q - 1) / 2, q / 3];
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ q;
            let mut i = 0usize;
            let mut ext = || {
                i += 1;
                Ext::<K>(core::array::from_fn(|c| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    if i.is_multiple_of(3) {
                        special[(i / 3 + c) % special.len()]
                    } else {
                        state % q
                    }
                }))
            };
            let mut sets: Vec<Vec<u64>> = [0i64, 2, 3, 4, 8, 16]
                .iter()
                .map(|b| (-(b / 2)..(b - b / 2)).map(|c| zq.from_i64(c)).collect())
                .collect();
            sets.push(
                [-3i64, 0, 1, 5, 9]
                    .iter()
                    .map(|c| zq.from_i64(*c))
                    .collect(),
            );
            for digits in &sets {
                range_nodes_against(
                    &field,
                    &field,
                    digits,
                    &mut ext,
                    &format!("q {q} canonical"),
                );
                let montgomery = Montgomery::<K>::new(q);
                if let Some(m) = montgomery {
                    range_nodes_against(&field, &m, digits, &mut ext, &format!("q {q} Montgomery"));
                }
                if let Some(lazy) = montgomery.and_then(|m| m.lazy()) {
                    let lazy: LazyMontgomery<K> = lazy;
                    range_nodes_against(&field, &lazy, digits, &mut ext, &format!("q {q} lazy"));
                }
                // The rounds take Montgomery's form where it exists, unless asked not to.
                let range = RangeFactors::new(&field, digits);
                assert_eq!(node_montgomery(&field, &range).is_some(), q != large);
                assert!(node_montgomery(&field, &range.canonical()).is_none());
            }
        }
    }

    #[test]
    fn the_round_values_are_the_direct_sums() {
        // The incremental nodes and the parallel sums against the definition, node by node.
        let field = Fqk::<K>::new(Q).unwrap();
        let zq = field.zq();
        let digits: Vec<u64> = (-2..=1).map(|c| zq.from_i64(c)).collect();
        let deg0 = digits.len() + 1;
        let table = |seed: u64| -> Vec<Ext<K>> {
            (0..64u64)
                .map(|i| {
                    let x = (i + 1)
                        .wrapping_mul(seed)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    Ext(core::array::from_fn(|c| (x >> (8 * c)) % Q))
                })
                .collect()
        };
        let (w, eq0, g) = (table(1), table(2), table(3));
        let range = RangeFactors::new(&field, &digits);
        let (h0, h_alpha) = round_values(&field, &range, Nodes::plain(deg0 + 1), &w, &eq0, &g);
        // The first round's kernel: digits only, then a pair outside the digit set.
        let small = SmallValues::new(&field, &range, &digits, deg0);
        for wild in [false, true] {
            let mut base: Vec<u64> = (0..64u64)
                .map(|i| digits[(i.wrapping_mul(0x9e37_79b9) >> 7) as usize % digits.len()])
                .collect();
            if wild {
                base[5] = 1_234_567;
                base[32 + 5] = Q - 7;
            }
            let lifted: Vec<Ext<K>> = base.iter().map(|x| field.from_base(*x)).collect();
            assert_eq!(
                first_round_values(
                    &field,
                    &range,
                    &small,
                    Nodes::plain(deg0 + 1),
                    &base,
                    &eq0,
                    &g
                ),
                round_values(&field, &range, Nodes::plain(deg0 + 1), &lifted, &eq0, &g),
                "wild {wild}"
            );
        }
        let half = w.len() / 2;
        let at = |tab: &[Ext<K>], x: usize, t: u64| {
            field.add(
                &tab[x],
                &field.scale(&field.sub(&tab[x + half], &tab[x]), t),
            )
        };
        for (t, value) in h0.iter().enumerate() {
            let want = (0..half).fold(field.zero(), |acc, x| {
                let (wt, et) = (at(&w, x, t as u64), at(&eq0, x, t as u64));
                let p = range_poly(&field, &digits, &wt);
                field.add(&acc, &field.mul(&et, &p))
            });
            assert_eq!(*value, want, "F_0 at {t}");
        }
        for (t, value) in h_alpha.iter().enumerate() {
            let want = (0..half).fold(field.zero(), |acc, x| {
                let (wt, gt) = (at(&w, x, t as u64), at(&g, x, t as u64));
                field.add(&acc, &field.mul(&wt, &gt))
            });
            assert_eq!(*value, want, "F_alpha at {t}");
        }
    }

    /// `n` pseudorandom elements of $\mathbb F_{q^K}$.
    fn exts(n: usize, seed: u64) -> Vec<Ext<K>> {
        (0..n as u64)
            .map(|i| {
                let x = (i + 1)
                    .wrapping_mul(seed)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                Ext(core::array::from_fn(|c| (x >> (8 * c)) % Q))
            })
            .collect()
    }

    /// A table of `n` pseudorandom digits of `digits`, with residues outside the digit set at the
    /// indices `wild` (modulo `n`).
    fn digit_table(n: usize, digits: &[u64], wild: &[usize]) -> Vec<u64> {
        let mut table: Vec<u64> = (0..n as u64)
            .map(|i| digits[(i.wrapping_mul(0x9e37_79b9) >> 7) as usize % digits.len()])
            .collect();
        for (k, i) in wild.iter().enumerate() {
            table[i % n] = 1_234_567 + k as u64;
        }
        table
    }

    /// The balanced digits of base 8 as residues.
    fn base8(field: &Fqk<K>) -> Vec<u64> {
        (-4..=3).map(|c| field.zq().from_i64(c)).collect()
    }

    /// The prover on the dense weight tables, as it was before [`Tensor`], with the canonical
    /// products ([`RangeFactors::canonical`]): the reference of the split prover and of its
    /// products in Montgomery's form.
    fn prove_dense(
        field: &Fqk<K>,
        digits: &[u64],
        table: &[u64],
        mut eq0: Vec<Ext<K>>,
        mut g: Vec<Ext<K>>,
        fs: &mut Fs,
    ) -> (Vec<RoundMessage<K>>, Vec<Ext<K>>, Ext<K>) {
        let n = table.len();
        let deg0 = digits.len() + 1;
        let range = RangeFactors::new(field, digits).canonical();
        let small = SmallValues::new(field, &range, digits, deg0);
        let (mut messages, mut point) = (Vec::new(), Vec::new());
        let mut w: Vec<Ext<K>> = Vec::new();
        for round in 0..n.trailing_zeros() {
            let (h0, h_alpha) = if round == 0 {
                first_round_values(
                    field,
                    &range,
                    &small,
                    Nodes::plain(deg0 + 1),
                    table,
                    &eq0,
                    &g,
                )
            } else {
                round_values(field, &range, Nodes::plain(deg0 + 1), &w, &eq0, &g)
            };
            fs.exts(LABEL_H0, &h0);
            fs.exts(LABEL_HA, &h_alpha);
            let r = fs
                .field_coins::<K>(LABEL_ROUND, field.modulus(), 1)
                .unwrap()[0];
            if round == 0 {
                let (lo, hi) = table.split_at(n / 2);
                let zq = field.zq();
                w = lo
                    .iter()
                    .zip(hi)
                    .map(|(a, b)| field.add(&field.from_base(*a), &field.scale(&r, zq.sub(*b, *a))))
                    .collect();
            } else {
                fold_top(field, &mut w, &r);
            }
            fold_top(field, &mut eq0, &r);
            fold_top(field, &mut g, &r);
            messages.push(RoundMessage { h0, h_alpha });
            point.push(r);
        }
        let value = w
            .first()
            .copied()
            .unwrap_or_else(|| field.from_base(table[0]));
        (messages, point, value)
    }

    #[test]
    fn the_split_kernels_are_the_dense_ones() {
        // Each row's sums times its row factors against the kernels on the products, for digit
        // tables with and without residues outside the digit set, and for field tables, with a
        // zero row of g as m* has after its columns.
        let field = Fqk::<K>::new(Q).unwrap();
        let digits = base8(&field);
        let deg0 = digits.len() + 1;
        let range = RangeFactors::new(&field, &digits);
        let small = SmallValues::new(&field, &range, &digits, deg0);
        for (rows, cols) in [(2, 1), (2, 8), (4, 4), (8, 2), (16, 1), (32, 8)] {
            let n = rows * cols;
            let eq0 = Tensor {
                rows: exts(rows, 2),
                cols: exts(cols, 3),
            };
            let mut g = Tensor {
                rows: exts(rows, 4),
                cols: exts(cols, 5),
            };
            g.rows[rows - 1] = field.zero();
            let (eq_dense, g_dense) = (eq0.dense(&field), g.dense(&field));
            for wild in [&[][..], &[0, n / 2 + 1, n - 1][..]] {
                let w = digit_table(n, &digits, wild);
                assert_eq!(
                    first_round_rows(&field, &range, &small, Nodes::plain(deg0 + 1), &w, &eq0, &g),
                    first_round_values(
                        &field,
                        &range,
                        &small,
                        Nodes::plain(deg0 + 1),
                        &w,
                        &eq_dense,
                        &g_dense
                    ),
                    "first round, {rows} x {cols}, wild {wild:?}"
                );
            }
            let w = exts(n, 6);
            assert_eq!(
                round_rows(&field, &range, Nodes::plain(deg0 + 1), &w, &eq0, &g),
                round_values(
                    &field,
                    &range,
                    Nodes::plain(deg0 + 1),
                    &w,
                    &eq_dense,
                    &g_dense
                ),
                "later round, {rows} x {cols}"
            );
        }
    }

    #[test]
    fn the_prover_is_the_dense_prover() {
        // Messages, point, value and transcript of the prover on split weights against the prover
        // on their products: splits without rows (dense from the start), without columns, and
        // with both, a table of one value (no round), and tables with residues outside the digit
        // set.
        let field = Fqk::<K>::new(Q).unwrap();
        let digits = base8(&field);
        for (rows, cols) in [
            (1, 1),
            (1, 16),
            (2, 8),
            (4, 4),
            (16, 2),
            (32, 1),
            (8, 8),
            (64, 16),
        ] {
            let n = rows * cols;
            for wild in [&[][..], &[1, 3, n / 2][..]] {
                let w = digit_table(n, &digits, wild);
                let eq0 = Tensor {
                    rows: exts(rows, 7),
                    cols: exts(cols, 8),
                };
                let g = Tensor {
                    rows: exts(rows, 9),
                    cols: exts(cols, 10),
                };
                let mut fs_dense = Fs::new(&[3; 32]);
                let mut fs_split = fs_dense.clone();
                let (eq_dense, g_dense) = (eq0.dense(&field), g.dense(&field));
                let dense = prove_dense(&field, &digits, &w, eq_dense, g_dense, &mut fs_dense);
                let split = prove(&field, &digits, &w, eq0, g, &mut fs_split).unwrap();
                assert_eq!(split, dense, "{rows} x {cols}, wild {wild:?}");
                assert_eq!(fs_split.digest(), fs_dense.digest(), "{rows} x {cols}");
            }
        }
    }

    /// The balanced digits of base `b` as residues.
    fn balanced(field: &Fqk<K>, b: i64) -> Vec<u64> {
        (-(b / 2)..b - b / 2)
            .map(|c| field.zq().from_i64(c))
            .collect()
    }

    /// A table of `n` pseudorandom digits with, if `wild`, residues outside the digit set in each
    /// quarter of the table and a residue of the size of a digit that is not one (`outside`).
    fn second_round_table(n: usize, digits: &[u64], wild: bool, outside: u64) -> Vec<u64> {
        let mut table = if wild {
            digit_table(n, digits, &[0, n / 4 + 1, n / 2 + 2, 3 * n / 4 + 3, n - 1])
        } else {
            digit_table(n, digits, &[])
        };
        if wild && n >= 8 {
            table[n / 2 + n / 8] = outside;
        }
        table
    }

    #[test]
    fn the_plane_holds_the_range_polynomial() {
        let field = Fqk::<K>::new(Q).unwrap();
        let zq = field.zq();
        for b in [2, 4, 8] {
            let digits = balanced(&field, b);
            let deg0 = digits.len() + 1;
            let range = RangeFactors::new(&field, &digits);
            let small = SmallValues::new(&field, &range, &digits, deg0);
            let r = exts(1, 21)[0];
            let plane = PlaneValues::new(&field, &range, &small, &r);
            assert_eq!(plane.range.len(), small.plane_entries());
            let reach = small.reach;
            for (x, y) in [
                (0, 0),
                (-reach, -2 * reach),
                (reach, 2 * reach),
                (1, -3),
                (-reach, 7),
            ] {
                let node = field.add(
                    &field.from_base(zq.from_i64(x)),
                    &field.scale(&r, zq.from_i64(y)),
                );
                let index = ((x + reach) * plane.width as i64 + y + 2 * reach) as usize;
                assert_eq!(
                    plane.value_at(index),
                    range_poly(&field, &digits, &node),
                    "b {b}, ({x}, {y})"
                );
                // The canonical plane holds the same values.
                let plain = PlaneValues::new(&field, &range.clone().canonical(), &small, &r);
                assert!(plain.mont.is_none() && plane.mont.is_some());
                assert_eq!(plain.value_at(index), plane.value_at(index), "b {b}");
            }
        }
    }

    #[test]
    fn the_second_round_from_the_table_is_the_round_on_the_bound_witness() {
        // Against `round_rows` on the witness bound to the first challenge and the weights bound
        // to it, for digit sets of bases 2, 4 and 8, tables with and without residues outside the
        // digit set (and one of the size of a digit that is not one), and a zero row of g.
        let field = Fqk::<K>::new(Q).unwrap();
        let zq = field.zq();
        for b in [2, 4, 8] {
            let digits = balanced(&field, b);
            let deg0 = digits.len() + 1;
            let range = RangeFactors::new(&field, &digits);
            let small = SmallValues::new(&field, &range, &digits, deg0);
            let outside = zq.from_i64(b / 2);
            for (rows, cols) in [(4, 1), (4, 8), (8, 2), (16, 4), (32, 8), (64, 1)] {
                let n = rows * cols;
                let r = exts(1, 22 + rows as u64)[0];
                let plane = PlaneValues::new(&field, &range, &small, &r);
                let mut eq0 = Tensor {
                    rows: exts(rows, 23),
                    cols: exts(cols, 24),
                };
                let mut g = Tensor {
                    rows: exts(rows, 25),
                    cols: exts(cols, 26),
                };
                g.rows[rows - 1] = field.zero();
                fold_top(&field, &mut eq0.rows, &r);
                fold_top(&field, &mut g.rows, &r);
                for wild in [false, true] {
                    let table = second_round_table(n, &digits, wild, outside);
                    let (lo, hi) = table.split_at(n / 2);
                    let bound: Vec<Ext<K>> = lo
                        .iter()
                        .zip(hi)
                        .map(|(a, b)| {
                            field.add(&field.from_base(*a), &field.scale(&r, zq.sub(*b, *a)))
                        })
                        .collect();
                    assert_eq!(
                        second_round_rows(
                            &field,
                            &range,
                            &small,
                            &plane,
                            Nodes::plain(deg0 + 1),
                            &table,
                            &eq0,
                            &g
                        ),
                        round_rows(&field, &range, Nodes::plain(deg0 + 1), &bound, &eq0, &g),
                        "b {b}, {rows} x {cols}, wild {wild}"
                    );
                }
            }
        }
    }

    #[test]
    fn binding_two_variables_is_binding_one_after_the_other() {
        let field = Fqk::<K>::new(Q).unwrap();
        for n in [4usize, 8, 64, 1024] {
            // Residues of every size, not only digits.
            let table: Vec<u64> = exts(n, 27).iter().map(|x| x.0[1]).collect();
            let (r0, r1) = (exts(2, 28)[0], exts(2, 28)[1]);
            let mut lifted: Vec<Ext<K>> = table.iter().map(|x| field.from_base(*x)).collect();
            fold_top(&field, &mut lifted, &r0);
            fold_top(&field, &mut lifted, &r1);
            assert_eq!(bind_two(&field, &table, &r0, &r1), lifted, "n {n}");
        }
    }

    #[test]
    fn the_rounds_with_the_eq_factor_taken_out_are_the_rounds() {
        // `prove_rounds` with the point of eq0 (the range part at one node fewer, `unfactor`)
        // against the same prover without it: the same messages, point, value and transcript,
        // for bases 2, 4 and 8, split weights of several shapes and dense weights from the start,
        // the second round from the table or not, and tables of digits with and without entries
        // outside the digit set.
        let field = Fqk::<K>::new(Q).unwrap();
        for b in [2, 4, 8] {
            let digits = balanced(&field, b);
            let outside = field.zq().from_i64(b + 3);
            for (rows, cols) in [
                (4usize, 1usize),
                (4, 4),
                (16, 2),
                (8, 8),
                (8, 1),
                (64, 16),
                (1, 8),
            ] {
                let n = rows * cols;
                let (vu, vl) = (
                    rows.trailing_zeros() as usize,
                    cols.trailing_zeros() as usize,
                );
                for wild in [false, true] {
                    let w = second_round_table(n, &digits, wild, outside);
                    let tau = exts(vu + vl, 41 + n as u64);
                    let eq0 = Tensor {
                        rows: crate::mle::eq_table(&field, &tau[..vu]),
                        cols: crate::mle::eq_table(&field, &tau[vu..]),
                    };
                    let g = Tensor {
                        rows: exts(rows, 42),
                        cols: exts(cols, 43),
                    };
                    for share in [0, usize::MAX] {
                        let mut fs_plain = Fs::new(&[7; 32]);
                        let mut fs_factored = fs_plain.clone();
                        let plain = prove_rounds(
                            &field,
                            &digits,
                            &w,
                            eq0.clone(),
                            g.clone(),
                            &mut fs_plain,
                            share,
                            None,
                        )
                        .unwrap();
                        let factored = prove_rounds(
                            &field,
                            &digits,
                            &w,
                            eq0.clone(),
                            g.clone(),
                            &mut fs_factored,
                            share,
                            Some(&tau),
                        )
                        .unwrap();
                        assert_eq!(factored, plain, "b {b}, {rows} x {cols}, wild {wild}");
                        assert_eq!(fs_factored.digest(), fs_plain.digest(), "b {b}");
                    }
                    // A point of the wrong length is refused.
                    let short = prove_rounds(
                        &field,
                        &digits,
                        &w,
                        eq0.clone(),
                        g.clone(),
                        &mut Fs::new(&[7; 32]),
                        0,
                        Some(&tau[1..]),
                    );
                    assert!(matches!(short, Err(Error::Shape(_))), "b {b}");
                }
            }
        }
    }

    #[test]
    fn the_rounds_with_the_claim_s_node_are_the_rounds() {
        // Item 142: the factored rounds with node 1 formed from the round's claim against those
        // without, on tables of digits (the range part sums to 0): the same messages, point,
        // value and transcript.
        let field = Fqk::<K>::new(Q).unwrap();
        for b in [2, 4, 8] {
            let digits = balanced(&field, b);
            let outside = field.zq().from_i64(b + 3);
            for (rows, cols) in [(4usize, 1usize), (16, 2), (8, 8), (64, 16), (1, 8)] {
                let n = rows * cols;
                let (vu, vl) = (
                    rows.trailing_zeros() as usize,
                    cols.trailing_zeros() as usize,
                );
                let w = second_round_table(n, &digits, false, outside);
                let tau = exts(vu + vl, 90 + n as u64);
                let eq0 = Tensor {
                    rows: crate::mle::eq_table(&field, &tau[..vu]),
                    cols: crate::mle::eq_table(&field, &tau[vu..]),
                };
                let g = Tensor {
                    rows: exts(rows, 91),
                    cols: exts(cols, 92),
                };
                for share in [0, usize::MAX] {
                    let mut fs_plain = Fs::new(&[9; 32]);
                    let mut fs_claim = fs_plain.clone();
                    let plain = prove_rounds_with(
                        &field,
                        &digits,
                        &w,
                        eq0.clone(),
                        g.clone(),
                        &mut fs_plain,
                        share,
                        Some(&tau),
                        false,
                    )
                    .unwrap();
                    let claim = prove_rounds_with(
                        &field,
                        &digits,
                        &w,
                        eq0.clone(),
                        g.clone(),
                        &mut fs_claim,
                        share,
                        Some(&tau),
                        true,
                    )
                    .unwrap();
                    assert_eq!(claim, plain, "b {b}, {rows} x {cols}, share {share}");
                    assert_eq!(fs_claim.digest(), fs_plain.digest(), "b {b}");
                }
                // prove_at, which forms the claim's node, is prove.
                let mut fs_at = Fs::new(&[9; 32]);
                let mut fs_prove = fs_at.clone();
                let at = prove_at(
                    &field,
                    &digits,
                    &w,
                    &tau,
                    eq0.clone(),
                    g.clone(),
                    &mut fs_at,
                );
                let plain = prove(&field, &digits, &w, eq0, g, &mut fs_prove);
                assert_eq!(at.unwrap(), plain.unwrap(), "b {b}, {rows} x {cols}");
                assert_eq!(fs_at.digest(), fs_prove.digest(), "b {b}");
            }
        }
    }

    /// Item 142's measurement: the iteration sumcheck at b = 4 on a table of 2^22 digits, split
    /// after 2^14 rows, with and without the claim's node, best of 3. Run with
    /// `RAYON_NUM_THREADS=5 cargo test --release -p hachi --lib timings_claim -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing"]
    fn timings_claim_node() {
        use std::time::Instant;
        let field = Fqk::<K>::new(15395032342003157).unwrap();
        let digits = balanced(&field, 4);
        let (vu, vl) = (14usize, 8usize);
        let n = 1usize << (vu + vl);
        let outside = field.zq().from_i64(7);
        let w = second_round_table(n, &digits, false, outside);
        let tau = exts(vu + vl, 93);
        let eq0 = Tensor {
            rows: crate::mle::eq_table(&field, &tau[..vu]),
            cols: crate::mle::eq_table(&field, &tau[vu..]),
        };
        let g = Tensor {
            rows: exts(1 << vu, 94),
            cols: exts(1 << vl, 95),
        };
        let mut results = Vec::new();
        for claim in [false, true, false, true, false, true] {
            let start = Instant::now();
            let out = prove_rounds_with(
                &field,
                &digits,
                &w,
                eq0.clone(),
                g.clone(),
                &mut Fs::new(&[1; 32]),
                PLANE_SHARE,
                Some(&tau),
                claim,
            )
            .unwrap();
            println!("claim {claim}: {:.3} s", start.elapsed().as_secs_f64());
            results.push(out);
        }
        assert!(
            results.windows(2).all(|x| x[0] == x[1]),
            "the same messages"
        );
    }

    /// Item 139's measurement: the kernels of rounds 3 and later (`third_round_rows` from the
    /// table, `round_rows` on the witness bound to one challenge, `round_values` on dense
    /// weights) with the node products in Montgomery's form against the canonical ones, at b = 4
    /// on a table of 2^22 digits at secure-l24's modulus, split after 2^14 rows, alternating,
    /// best of 3. Run with
    /// `RAYON_NUM_THREADS=5 cargo test --release -p hachi --lib timings_node -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing"]
    fn timings_node_products() {
        use std::time::Instant;
        let field = Fqk::<K>::new(15395032342003157).unwrap();
        let digits = balanced(&field, 4);
        let deg0 = digits.len() + 1;
        let (vu, vl) = (14usize, 8usize);
        let n = 1usize << (vu + vl);
        let outside = field.zq().from_i64(7);
        let table = second_round_table(n, &digits, false, outside);
        let tau = exts(vu + vl, 96);
        let eq0 = Tensor {
            rows: crate::mle::eq_table(&field, &tau[..vu]),
            cols: crate::mle::eq_table(&field, &tau[vu..]),
        };
        let g = Tensor {
            rows: exts(1 << vu, 97),
            cols: exts(1 << vl, 98),
        };
        let (r0, r1) = (exts(1, 99)[0], exts(1, 100)[0]);
        // The weights bound to r0, and to r0 and r1 (their row factors folded).
        let fold_rows = |t: &Tensor<K>, r: &Ext<K>| {
            let mut t = t.clone();
            fold_top(&field, &mut t.rows, r);
            t
        };
        let (bound, gb) = (fold_rows(&eq0, &r0), fold_rows(&g, &r0));
        let (bound2, gb2) = (fold_rows(&bound, &r1), fold_rows(&gb, &r1));
        let half = n / 2;
        let zq = field.zq();
        let w: Vec<Ext<K>> = (0..half)
            .map(|i| {
                let (a, b) = (table[i], table[i + half]);
                field.add(&field.from_base(a), &field.scale(&r0, zq.sub(b, a)))
            })
            .collect();
        let (dense_eq, dense_g) = (bound.dense(&field), gb.dense(&field));
        let quads = QuadValues::new(&field, 2, &r0, &r1);
        let nodes = Nodes {
            count: deg0,
            factored: true,
            skip: Some(1),
        };
        let range = RangeFactors::new(&field, &digits);
        let canonical = range.clone().canonical();
        let best = |run: &dyn Fn() -> (Vec<Ext<K>>, Vec<Ext<K>>)| {
            let mut out = None;
            let mut best = f64::MAX;
            for _ in 0..3 {
                let start = Instant::now();
                out = Some(run());
                best = best.min(start.elapsed().as_secs_f64());
            }
            (best, out.unwrap())
        };
        for (name, montgomery, plain) in [
            (
                "third_round_rows",
                best(&|| {
                    third_round_rows(
                        &field,
                        &range,
                        nodes,
                        Some(&quads),
                        &table,
                        &r0,
                        &r1,
                        &bound2,
                        &gb2,
                    )
                }),
                best(&|| {
                    third_round_rows(
                        &field,
                        &canonical,
                        nodes,
                        Some(&quads),
                        &table,
                        &r0,
                        &r1,
                        &bound2,
                        &gb2,
                    )
                }),
            ),
            (
                "round_rows",
                best(&|| round_rows(&field, &range, nodes, &w, &bound, &gb)),
                best(&|| round_rows(&field, &canonical, nodes, &w, &bound, &gb)),
            ),
            (
                "round_values",
                best(&|| round_values(&field, &range, nodes, &w, &dense_eq, &dense_g)),
                best(&|| round_values(&field, &canonical, nodes, &w, &dense_eq, &dense_g)),
            ),
        ] {
            assert_eq!(montgomery.1, plain.1, "{name}: the same values");
            println!(
                "{name}: {:.3} s Montgomery, {:.3} s canonical ({:.2}x)",
                montgomery.0,
                plain.0,
                plain.0 / montgomery.0
            );
        }
    }

    #[test]
    fn the_extension_by_differences_is_the_polynomial() {
        // unfactor's Q(m) against a polynomial of degree m - 1 evaluated at m, for m = 3 to 9,
        // and its values against eq(tau, t) Q(t).
        let field = Fqk::<K>::new(Q).unwrap();
        for m in 3..=9usize {
            let coeffs = exts(m, 50 + m as u64);
            let at = |t: u64| {
                let x = field.from_base(t);
                coeffs
                    .iter()
                    .rev()
                    .fold(field.zero(), |acc, c| field.add(&field.mul(&acc, &x), c))
            };
            let q: Vec<Ext<K>> = (0..m as u64).map(at).collect();
            let tau = exts(1, 60 + m as u64)[0];
            let got = unfactor(&field, &q, &tau, &binomial_row(field.zq(), m));
            for (t, v) in got.iter().enumerate() {
                let x = field.from_base(t as u64);
                let eq = field.add(
                    &field.mul(&field.sub(&field.one(), &tau), &field.sub(&field.one(), &x)),
                    &field.mul(&tau, &x),
                );
                assert_eq!(*v, field.mul(&eq, &at(t as u64)), "m {m}, t {t}");
            }
        }
    }

    #[test]
    fn the_two_coin_values_from_the_quadruples_are_the_values_formed() {
        // `bound_two` with the values of the quadruples of digits (`QuadValues`) against
        // `bound_two_at`, and `bind_three` and the third round with them against those without,
        // for bases 2, 4 and 8 and tables of digits with and without entries outside the digit
        // set (those take the formed values).
        let field = Fqk::<K>::new(Q).unwrap();
        for b in [2, 4, 8] {
            let digits = balanced(&field, b);
            let range = RangeFactors::new(&field, &digits);
            let deg0 = digits.len() + 1;
            let small = SmallValues::new(&field, &range, &digits, deg0);
            let outside = field.zq().from_i64(b + 3);
            for (rows, cols) in [(8usize, 1usize), (8, 4), (64, 8)] {
                let n = rows * cols;
                for wild in [false, true] {
                    let table = second_round_table(n, &digits, wild, outside);
                    let r = exts(3, 70 + n as u64);
                    let quads = QuadValues::new(&field, small.digit, &r[0], &r[1]);
                    let (quarter, r01) = (n / 4, field.mul(&r[0], &r[1]));
                    for i in 0..quarter {
                        assert_eq!(
                            bound_two(&field, Some(&quads), &table, quarter, &r[0], &r[1], &r01, i),
                            bound_two_at(&field, &table, quarter, &r[0], &r[1], &r01, i),
                            "b {b}, entry {i}"
                        );
                    }
                    assert_eq!(
                        bind_three(&field, Some(&quads), &table, &r[0], &r[1], &r[2]),
                        bind_three(&field, None, &table, &r[0], &r[1], &r[2]),
                        "b {b}, n {n}, wild {wild}"
                    );
                    let tensor = |seed: u64| Tensor {
                        rows: exts(rows / 4, seed),
                        cols: exts(cols, seed + 1),
                    };
                    let (eq0, g) = (tensor(80), tensor(82));
                    if rows >= 8 {
                        assert_eq!(
                            third_round_rows(
                                &field,
                                &range,
                                Nodes::plain(deg0 + 1),
                                Some(&quads),
                                &table,
                                &r[0],
                                &r[1],
                                &eq0,
                                &g
                            ),
                            third_round_rows(
                                &field,
                                &range,
                                Nodes::plain(deg0 + 1),
                                None,
                                &table,
                                &r[0],
                                &r[1],
                                &eq0,
                                &g
                            ),
                            "b {b}, n {n}, wild {wild}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn binding_three_variables_is_binding_one_after_the_other() {
        let field = Fqk::<K>::new(Q).unwrap();
        for n in [8usize, 16, 64, 1024] {
            let table: Vec<u64> = exts(n, 33).iter().map(|x| x.0[2]).collect();
            let r = exts(3, 34);
            let mut lifted: Vec<Ext<K>> = table.iter().map(|x| field.from_base(*x)).collect();
            for ri in &r {
                fold_top(&field, &mut lifted, ri);
            }
            assert_eq!(
                bind_three(&field, None, &table, &r[0], &r[1], &r[2]),
                lifted,
                "n {n}"
            );
        }
    }

    #[test]
    fn the_third_round_from_the_table_is_the_round_on_the_bound_witness() {
        // Against `round_rows` on the witness of `bind_two` and the weights bound to the first two
        // challenges, for digit sets of bases 2, 4 and 8 and residues of every size.
        let field = Fqk::<K>::new(Q).unwrap();
        for b in [2, 4, 8] {
            let digits = balanced(&field, b);
            let deg0 = digits.len() + 1;
            let range = RangeFactors::new(&field, &digits);
            for (rows, cols) in [(8, 1), (8, 4), (16, 2), (64, 8)] {
                let n = rows * cols;
                let table: Vec<u64> = exts(n, 35 + rows as u64).iter().map(|x| x.0[3]).collect();
                let r = exts(2, 36 + cols as u64);
                let mut eq0 = Tensor {
                    rows: exts(rows, 37),
                    cols: exts(cols, 38),
                };
                let mut g = Tensor {
                    rows: exts(rows, 39),
                    cols: exts(cols, 40),
                };
                for ri in &r {
                    fold_top(&field, &mut eq0.rows, ri);
                    fold_top(&field, &mut g.rows, ri);
                }
                let bound = bind_two(&field, &table, &r[0], &r[1]);
                assert_eq!(
                    third_round_rows(
                        &field,
                        &range,
                        Nodes::plain(deg0 + 1),
                        None,
                        &table,
                        &r[0],
                        &r[1],
                        &eq0,
                        &g
                    ),
                    round_rows(&field, &range, Nodes::plain(deg0 + 1), &bound, &eq0, &g),
                    "b {b}, {rows} x {cols}"
                );
            }
        }
    }

    #[test]
    fn the_prover_reading_the_table_is_the_dense_prover() {
        // `prove_rounds` with every plane allowed against the prover on dense weights: splits
        // with four rows or more (the second round reads the table), the smallest such table (two
        // rounds), digit sets of bases 2, 4 and 8, and tables with residues outside the digit set.
        let field = Fqk::<K>::new(Q).unwrap();
        for b in [2, 4, 8] {
            let digits = balanced(&field, b);
            let outside = field.zq().from_i64(b / 2);
            // Four rows: the weights are dense at the third round; eight or more: it reads the
            // table too.
            for (rows, cols) in [(4, 1), (4, 4), (16, 2), (8, 8), (8, 1), (64, 16), (256, 1)] {
                let n = rows * cols;
                for wild in [false, true] {
                    let w = second_round_table(n, &digits, wild, outside);
                    let eq0 = Tensor {
                        rows: exts(rows, 29),
                        cols: exts(cols, 30),
                    };
                    let g = Tensor {
                        rows: exts(rows, 31),
                        cols: exts(cols, 32),
                    };
                    let mut fs_dense = Fs::new(&[4; 32]);
                    let mut fs_table = fs_dense.clone();
                    let (eq_dense, g_dense) = (eq0.dense(&field), g.dense(&field));
                    let dense = prove_dense(&field, &digits, &w, eq_dense, g_dense, &mut fs_dense);
                    let mut fs_bytes = fs_table.clone();
                    let (eq0_bytes, g_bytes) = (eq0.clone(), g.clone());
                    let table =
                        prove_rounds(&field, &digits, &w, eq0, g, &mut fs_table, 0, None).unwrap();
                    assert_eq!(table, dense, "b {b}, {rows} x {cols}, wild {wild}");
                    assert_eq!(
                        fs_table.digest(),
                        fs_dense.digest(),
                        "b {b}, {rows} x {cols}"
                    );
                    // The same table as bytes, where its entries are digits: the same prover.
                    let mut bytes = crate::table::DigitTable::zeros(field.zq(), n);
                    if bytes.set_residues(field.zq(), 0, &w).is_ok() {
                        let from_bytes = prove_rounds(
                            &field,
                            &digits,
                            &bytes,
                            eq0_bytes,
                            g_bytes,
                            &mut fs_bytes,
                            0,
                            None,
                        )
                        .unwrap();
                        assert_eq!(from_bytes, table, "b {b}, {rows} x {cols}, as bytes");
                        assert_eq!(fs_bytes.digest(), fs_table.digest(), "as bytes");
                    } else {
                        assert!(
                            wild,
                            "b {b}: only a wild table has entries that are not bytes"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_prover_rejects_weights_of_another_shape() {
        let field = Fqk::<K>::new(Q).unwrap();
        let digits = base8(&field);
        let w = vec![0u64; 16];
        let tensor = |rows, cols| Tensor {
            rows: exts(rows, 1),
            cols: exts(cols, 2),
        };
        // Two splits, a product other than the table's length, a factor of another length.
        for (case, (eq0, g)) in [
            (tensor(4, 4), tensor(2, 8)),
            (tensor(4, 2), tensor(4, 2)),
            (tensor(3, 4), tensor(4, 4)),
        ]
        .into_iter()
        .enumerate()
        {
            let result = prove(&field, &digits, &w, eq0, g, &mut Fs::new(&[0; 32]));
            assert!(matches!(result, Err(Error::Shape(_))), "case {case}");
        }
        // One column is a split too.
        let one_column = prove(
            &field,
            &digits,
            &w,
            tensor(16, 1),
            tensor(16, 1),
            &mut Fs::new(&[0; 32]),
        );
        assert!(one_column.is_ok());
    }

    #[test]
    #[ignore = "timing: cargo test --release -p hachi --lib timings_second -- --ignored --nocapture"]
    fn timings_second_round_from_the_table() {
        // The prover with the second round on the bound witness and read from the table, on
        // HACHI_SUMCHECK_VARS (default 24) variables, 2^6 columns and the digits of bases 4, 8 and
        // 16; one run each, on the Rayon pool.
        use crate::mle::{eq_table, powers};
        use std::time::Instant;
        let vars: usize = std::env::var("HACHI_SUMCHECK_VARS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24);
        let field = Fqk::<K>::new(Q).unwrap();
        let (n, s) = (1usize << vars, 6);
        let tau0 = exts(vars, 33);
        let (tau_u, tau_l) = tau0.split_at(vars - s);
        let m = exts(n >> s, 34);
        let alpha_pows = powers(&field, &exts(1, 35)[0], 1 << s);
        let weights = || {
            (
                Tensor {
                    rows: eq_table(&field, tau_u),
                    cols: eq_table(&field, tau_l),
                },
                Tensor {
                    rows: m.clone(),
                    cols: alpha_pows.clone(),
                },
            )
        };
        for b in [4, 8, 16] {
            let digits = balanced(&field, b);
            let w = digit_table(n, &digits, &[]);
            let mut times = Vec::new();
            let mut results = Vec::new();
            for share in [usize::MAX, PLANE_SHARE] {
                let (eq0, g) = weights();
                let start = Instant::now();
                let result = prove_rounds(
                    &field,
                    &digits,
                    &w,
                    eq0,
                    g,
                    &mut Fs::new(&[6; 32]),
                    share,
                    None,
                )
                .unwrap();
                times.push(start.elapsed().as_secs_f64());
                results.push(result);
            }
            assert_eq!(results[0], results[1]);
            let range = RangeFactors::new(&field, &digits);
            let small = SmallValues::new(&field, &range, &digits, digits.len() + 1);
            println!(
                "{vars} variables, base {b}, {} threads, plane of {} values ({}): bound copy {:.2} s, from the table {:.2} s",
                rayon::current_num_threads(),
                small.plane_entries(),
                if small.plane_entries().saturating_mul(PLANE_SHARE) <= n {
                    "used"
                } else {
                    "not used"
                },
                times[0],
                times[1]
            );
        }
    }

    #[test]
    #[ignore = "timing: cargo test --release -p hachi --lib timings_split -- --ignored --nocapture"]
    fn timings_split_against_dense() {
        // The prover of an iteration with its weights built as before (the full eq table and g
        // as the products m* ⊗ powers of alpha) and as factors, on HACHI_SUMCHECK_VARS (default
        // 24) variables, 2^8 columns and digits of base 8; one run each, on the Rayon pool.
        use crate::mle::{eq_table, powers};
        use std::time::Instant;
        let vars: usize = std::env::var("HACHI_SUMCHECK_VARS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24);
        let field = Fqk::<K>::new(Q).unwrap();
        let digits = base8(&field);
        let (n, s) = (1usize << vars, 8);
        let w = digit_table(n, &digits, &[]);
        let tau0 = exts(vars, 11);
        let m = exts(n >> s, 12);
        let alpha_pows = powers(&field, &exts(1, 13)[0], 1 << s);
        let start = Instant::now();
        let eq_dense = eq_table(&field, &tau0);
        let f = &field;
        let g_dense: Vec<Ext<K>> = m
            .iter()
            .flat_map(|mu| alpha_pows.iter().map(move |ap| f.mul(mu, ap)))
            .collect();
        let mut fs_dense = Fs::new(&[5; 32]);
        let dense = prove_dense(&field, &digits, &w, eq_dense, g_dense, &mut fs_dense);
        let t_dense = start.elapsed();
        let start = Instant::now();
        let (tau_u, tau_l) = tau0.split_at(vars - s);
        let eq0 = Tensor {
            rows: eq_table(&field, tau_u),
            cols: eq_table(&field, tau_l),
        };
        let g = Tensor {
            rows: m,
            cols: alpha_pows,
        };
        let mut fs_split = Fs::new(&[5; 32]);
        let split = prove(&field, &digits, &w, eq0, g, &mut fs_split).unwrap();
        let t_split = start.elapsed();
        assert_eq!(split, dense);
        println!(
            "{vars} variables, {} threads: dense {:.2} s, split {:.2} s",
            rayon::current_num_threads(),
            t_dense.as_secs_f64(),
            t_split.as_secs_f64()
        );
    }
}
