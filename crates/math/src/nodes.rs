//! A range polynomial at the nodes of a sumcheck round's pair, by blocks of its factors and their
//! finite differences (items 208 and 215).
//!
//! A round's pair of table entries gives the node values $w_t = w + t\,dw$, and the round needs
//! $P(w_t)$ at $t = 0, \dots, N - 1$ for a range polynomial $P(y) = \prod_a (v - a) \prod_e (y -
//! e)$ with $v = y (y - s)$: a product of factors of degree 2 in $y$ (a digit set's pairs about the
//! middle $s/2$, or its squares for $s = 0$) and of degree 1 (the digits without a partner). Along
//! the pair each factor is a polynomial in $t$, of degree 2 or 1, so a block of factors of degree
//! $d$ in all is a polynomial of degree $d$ in $t$: [`RangeNodes`] forms it by products at its
//! first $d + 1$ nodes only and extends it to the others by its differences (its $(d + 1)$-th
//! difference vanishes), $d$ additions per node, and $P$ is the product of the blocks. $v_t$ is
//! formed at $t \le 2$ and extended likewise. The blocks are chosen by a count of products and
//! additions ([`RangeNodes::new`]). Every step is an identity of the field, so the values are the
//! products node by node, in every working representation of [`Arith`].
//!
//! The additions take the residues of the nodes and differences, which are random: written as a
//! comparison choosing between two expressions they compile to branches that are mispredicted half
//! the time, which made a first version slower than the products it saved in the provers' binary
//! (entry 78). [`add_mod`], [`sub_mod`] and [`sub_base_mod`] select without a branch.

use crate::fqk::{Ext, Fqk};
use crate::montgomery::Arith;

/// A product in units of an addition of $\mathbb F_{q^K}$, for the choice of the blocks: a product
/// is about 18 multiplications of words and their additions, an addition four additions of words
/// and their selections. Measured at $N = 17$ (entry 78): the count picks the fastest blocks.
const PRODUCT_COST: usize = 4;

/// The largest degree of a block when the factors allow it: two blocks of degree 8 for Hachi's 8
/// pairs at 17 nodes and four of degree 8, 8, 8 and 6 for Hachi-Co's 15 squares at 33 nodes were
/// the fastest counts measured (entries 78 and 82), where the count alone picks three blocks of
/// degree 10 for the latter. (A guess at the reason: a table of differences of degree 8 holds 9
/// values, which stay in the registers.)
const MAX_BLOCK_DEGREE: usize = 8;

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
/// of an [`Arith`] (module documentation).
#[derive(Clone, Debug)]
pub struct RangeNodes<const K: usize> {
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
#[derive(Clone, Debug)]
pub struct NodeScratch<const K: usize> {
    w: Vec<Ext<K>>,
    v: Vec<Ext<K>>,
    block: Vec<Ext<K>>,
    diff: Vec<Ext<K>>,
    values: Vec<Ext<K>>,
}

impl<const K: usize> NodeScratch<K> {
    /// $\phi(P(w_t))$ from the last [`RangeNodes::values`], one per node.
    #[inline(always)]
    pub fn values(&self) -> &[Ext<K>] {
        &self.values
    }

    /// $\phi(w_t)$ from the last [`RangeNodes::values`], one per node.
    #[inline(always)]
    pub fn w(&self) -> &[Ext<K>] {
        &self.w
    }
}

impl<const K: usize> RangeNodes<K> {
    /// $P(y) = \prod_a (v - a) \prod_e (y - e)$ with $v = y (y - s)$, for the residues $s$
    /// (`center`), $a$ (`pairs`) and $e$ (`single`), at `nodes` nodes, in the blocks of least cost
    /// among those of degree at most 8 (`MAX_BLOCK_DEGREE`) if the factors allow any:
    /// a product as `PRODUCT_COST` additions (four), counting the products of $v_t$, of the blocks at
    /// their direct nodes and of the blocks together at every node, and the additions of the
    /// differences.
    pub fn new<A: Arith<K>>(
        arith: &A,
        field: &Fqk<K>,
        center: u64,
        pairs: &[u64],
        single: &[u64],
        nodes: usize,
    ) -> Self {
        let factors = pairs.len() + single.len();
        let partitions =
            (1..=factors.max(1)).map(|count| (count, Self::partition(pairs, single, nodes, count)));
        let small = |blocks: &Vec<Block>| blocks.iter().all(|b| b.degree <= MAX_BLOCK_DEGREE);
        let any_small =
            (1..=factors.max(1)).any(|count| small(&Self::partition(pairs, single, nodes, count)));
        let count = partitions
            .filter(|(_, blocks)| small(blocks) || !any_small)
            .min_by_key(|(_, blocks)| Self::cost(blocks, nodes))
            .map_or(1, |(count, _)| count);
        Self::with_blocks(arith, field, center, pairs, single, nodes, count)
    }

    /// [`RangeNodes::new`] in `count` blocks (fewer if there are fewer factors), with the constants
    /// in the representation of `arith`.
    pub fn with_blocks<A: Arith<K>>(
        arith: &A,
        field: &Fqk<K>,
        center: u64,
        pairs: &[u64],
        single: &[u64],
        nodes: usize,
        count: usize,
    ) -> Self {
        let mut blocks = Self::partition(pairs, single, nodes, count);
        for block in &mut blocks {
            for c in block.pairs.iter_mut().chain(&mut block.single) {
                *c = arith.enter_base(*c);
            }
        }
        Self {
            center: arith.enter_base(center),
            v_nodes: Self::v_nodes(&blocks),
            blocks,
            nodes,
            one: arith.enter(&field.one()),
            q: field.modulus(),
        }
    }

    /// The number of nodes.
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// The number of blocks.
    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The factors in `count` blocks of about equal degrees, in order (the pairs, of degree 2,
    /// then the single digits, of degree 1), with their residues; no empty block.
    fn partition(pairs: &[u64], single: &[u64], nodes: usize, count: usize) -> Vec<Block> {
        let factors = pairs.iter().map(|a| (*a, 2));
        let factors: Vec<(u64, usize)> = factors.chain(single.iter().map(|e| (*e, 1))).collect();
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

    /// The cost of `blocks` at `nodes` nodes ([`RangeNodes::new`]).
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
    pub fn scratch(&self) -> NodeScratch<K> {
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

    /// $\phi(P(w_t))$ for $t \lt$ `nodes` into the values of `scratch`, and $\phi(w_t)$ into its
    /// nodes ([`NodeScratch::values`], [`NodeScratch::w`]), for $\phi(w)$ and $\phi(dw)$ canonical:
    /// canonical values.
    #[inline(always)]
    pub fn values<A: Arith<K>>(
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

/// $x + y$ for residues below $q$, coordinatewise, without a branch (module documentation). The
/// same residues as the additions of every working representation of [`Arith`].
#[inline(always)]
pub fn add_mod<const K: usize>(x: &Ext<K>, y: &Ext<K>, q: u64) -> Ext<K> {
    Ext(core::array::from_fn(|m| {
        let s = x.0[m] + y.0[m];
        core::hint::select_unpredictable(s >= q, s.wrapping_sub(q), s)
    }))
}

/// $x - y$ for residues below $q$, coordinatewise, without a branch ([`add_mod`]).
#[inline(always)]
pub fn sub_mod<const K: usize>(x: &Ext<K>, y: &Ext<K>, q: u64) -> Ext<K> {
    Ext(core::array::from_fn(|m| {
        let d = x.0[m].wrapping_sub(y.0[m]);
        core::hint::select_unpredictable(x.0[m] >= y.0[m], d, d.wrapping_add(q))
    }))
}

/// $x - c$ for a residue $c$ and $x$ with residues below $q$, without a branch ([`add_mod`]): only
/// coordinate 0 changes (Hachi Eq. (7)).
#[inline(always)]
pub fn sub_base_mod<const K: usize>(x: &Ext<K>, c: u64, q: u64) -> Ext<K> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::montgomery::Montgomery;
    use crate::zq::is_prime;

    const K: usize = 4;

    /// $P$ at `y` from its definition, canonically.
    fn direct(field: &Fqk<K>, center: u64, pairs: &[u64], single: &[u64], y: &Ext<K>) -> Ext<K> {
        let v = field.mul(y, &field.sub(y, &field.from_base(center)));
        let mut acc = field.one();
        for a in pairs {
            acc = field.mul(&acc, &field.sub(&v, &field.from_base(*a)));
        }
        for e in single {
            acc = field.mul(&acc, &field.sub(y, &field.from_base(*e)));
        }
        acc
    }

    fn against<A: Arith<K>>(
        field: &Fqk<K>,
        arith: &A,
        (center, pairs, single): (u64, &[u64], &[u64]),
        ext: &mut impl FnMut() -> Ext<K>,
        what: &str,
    ) {
        let factors = pairs.len() + single.len();
        let degree = 2 * pairs.len() + single.len();
        for nodes in [
            1usize,
            2,
            3,
            degree,
            degree + 1,
            degree + 2,
            2 * degree + 3,
            40,
        ] {
            let mut plans: Vec<RangeNodes<K>> = (1..=factors + 1)
                .map(|count| {
                    RangeNodes::with_blocks(arith, field, center, pairs, single, nodes, count)
                })
                .collect();
            plans.push(RangeNodes::new(arith, field, center, pairs, single, nodes));
            for plan in &plans {
                let mut scratch = plan.scratch();
                for _ in 0..6 {
                    let (lo, hi) = (ext(), ext());
                    let w = arith.enter(&lo);
                    let dw = arith.sub(&arith.enter(&hi), &w);
                    plan.values(arith, &w, &dw, &mut scratch);
                    let step = field.sub(&hi, &lo);
                    let mut y = lo;
                    for t in 0..nodes {
                        let want = direct(field, center, pairs, single, &y);
                        let case = format!("{what}, {factors} factors, {nodes} nodes, t {t}");
                        assert_eq!(arith.leave(&scratch.values()[t]), want, "{case}");
                        assert_eq!(arith.leave(&scratch.w()[t]), y, "{case}");
                        y = field.add(&y, &step);
                    }
                }
            }
        }
    }

    /// The values against $P$ from its definition, in every number of blocks and at the chosen
    /// ones, for Hachi's pairs about $-1/2$ at base 16, Hachi-Co's squares with the factor $w$ at
    /// base 16 (degree 31), sets with single digits only and none, at the test modulus, at
    /// secure-l24's, at one with Montgomery's form but not its lazy one, and at one without, in each
    /// arithmetic they admit, on random and boundary values.
    #[test]
    fn the_values_at_the_nodes_are_the_products() {
        let prime_from = |mut p: u64| {
            while !is_prime(p) {
                p += 8;
            }
            p
        };
        let (middle, large) = (prime_from((1 << 60) + 5), prime_from((1 << 62) + 5));
        for q in [8_388_637u64, 15_395_032_342_003_157, middle, large] {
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
            let hachi: Vec<u64> = (0..8).map(|c: u64| c * (c + 1)).collect();
            let squares: Vec<u64> = (1..16).map(|c: u64| c * c).collect();
            let singles: Vec<u64> = [3i64, -5, 0].iter().map(|c| zq.from_i64(*c)).collect();
            let cases: [(u64, &[u64], &[u64]); 5] = [
                (q - 1, &hachi, &[]),
                (0, &squares, &[0]),
                (0, &squares[..3], &singles),
                (7, &[], &singles),
                (0, &[], &[]),
            ];
            for case in cases {
                against(&field, &field, case, &mut ext, &format!("q {q} canonical"));
                let montgomery = Montgomery::<K>::new(q);
                if let Some(m) = montgomery {
                    against(&field, &m, case, &mut ext, &format!("q {q} Montgomery"));
                }
                if let Some(lazy) = montgomery.and_then(|m| m.lazy()) {
                    against(&field, &lazy, case, &mut ext, &format!("q {q} lazy"));
                }
            }
        }
    }

    /// The branch-free additions against those of the canonical field at the residues' ends.
    #[test]
    fn the_branch_free_additions_are_the_field_additions() {
        let q = 15_395_032_342_003_157u64;
        let field = Fqk::<K>::new(q).unwrap();
        let ends = [0, 1, 2, q / 2, q - 2, q - 1];
        for a in ends {
            for b in ends {
                let (x, y) = (Ext([a, b, q - 1 - a, 0]), Ext([b, a, a, q - 1]));
                assert_eq!(add_mod(&x, &y, q), field.add(&x, &y));
                assert_eq!(sub_mod(&x, &y, q), field.sub(&x, &y));
                assert_eq!(sub_base_mod(&x, b, q), field.sub(&x, &field.from_base(b)));
            }
        }
    }
}
