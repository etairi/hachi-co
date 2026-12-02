//! The provers' quotient shares (`5_Building_Blocks.tex`:227-229; oracle
//! `sumcheck.quotient_shares`).

use crate::error::{Error, Result, check_len};
use crate::tables::{ZRows, check_terms};
use hachi_co_core::{Context, LinearShare, Poly, RowPart, RowTerms};
use hachi_co_math::Zq;
use rayon::prelude::*;
use std::borrow::Cow;

/// How many products [`quotient_share`] hands to one exact inner product of
/// $\mathbb Z\_q\[X\]/(X^{2d} + 1)$ (bounds the memory of the zero-padded operands).
const CHUNK: usize = 1024;

/// Whether every residue of `p` is $0 \bmod q$.
fn is_zero(p: &Poly, q: u64) -> bool {
    p.0.iter().all(|x| x % q == 0)
}

/// `p` (with $d$ coefficients) as an element of $\mathbb Z\_q\[X\]/(X^{2d} + 1)$: its $d$ residues
/// followed by $d$ zeros.
fn pad(p: &Poly, two_d: usize) -> Poly {
    let mut out = p.0.clone();
    out.resize(two_d, 0);
    Poly(out)
}

/// Party $p$'s share of the quotient,
/// $$\langle \mathbf r \rangle\_p = \tfrac12 (1 - X^d) \bigl(\mathbf M \langle \mathbf z' \rangle\_p -
/// \lbrace \mathbf y \rbrace\_p\bigr) \bmod X^{2d} + 1$$
/// (`5_Building_Blocks.tex`:227-229, with $\tfrac12 (1 - X^d) = (X^d + 1)^{-1}$ in
/// $\mathbb Z\_q\[X\]/(X^{2d} + 1)$, footnote at line 227), where the entries of $\mathbf M$,
/// $\langle \mathbf z' \rangle\_p$ and $\lbrace \mathbf y \rbrace\_p$ are read as polynomials of
/// degree below $d$ (fixture convention `quotient`). Returns $n'$ polynomials of $2d$ residues
/// (`ref/README.md`, "Encodings": a quotient share is a list of $2d$ residues).
///
/// **Computation.** Row $i$ of $P = \mathbf M \langle \mathbf z' \rangle\_p - \lbrace \mathbf y
/// \rbrace\_p$ is a polynomial of degree at most $2d - 2$; it is formed exactly in
/// $\mathbb Z\_q\[X\]/(X^{2d} + 1)$ (`ctx.ring2`, where a product of two zero-padded polynomials
/// of degree below $d$ does not wrap), skipping the pairs $(i, j)$ where $M\_{ij}$ or
/// $\langle z'\_j \rangle\_p$ is zero. With $P = P\_{\mathrm{lo}} + X^d P\_{\mathrm{hi}}$, the product
/// is $\tfrac12 (1 - X^d) P = \tfrac12 (P\_{\mathrm{lo}} + P\_{\mathrm{hi}}) + X^d \cdot \tfrac12
/// (P\_{\mathrm{hi}} - P\_{\mathrm{lo}}) \bmod X^{2d} + 1$, as in the oracle. The tests compare this
/// closed form with the literal product in `ctx.ring2`.
///
/// Summed over the parties, $\mathbf r = \sum\_p \langle \mathbf r \rangle\_p$ satisfies
/// $(X^d + 1) \mathbf r = \mathbf M \mathbf z' - \mathbf y$ over $\mathbb Z\_q\[X\]$, and its high
/// halves vanish iff $\mathbf M \mathbf z' = \mathbf y$ in $\mathcal R\_q$.
///
/// # Errors
/// [`Error::Shape`] unless $\mathbf M$ has $n'$ rows of $\mu - 1$ polynomials and the share has the
/// shape of [`LinearShare::validate`], every polynomial with $d$ coefficients.
pub fn quotient_share<const K: usize>(
    ctx: &Context<K>,
    m: &[Vec<Poly>],
    share: &LinearShare,
) -> Result<Vec<Poly>> {
    let l = &ctx.layout;
    check_matrix(m, l.n_prime, l.len_z, l.d)?;
    quotient_share_rows(ctx, |i| Ok(Cow::Borrowed(&m[i][..])), share)
}

/// [`quotient_share`] with the rows of $\mathbf M$ read one at a time from `rows` (row $i$ of the
/// $n'$, each read once, in order), so that $\mathbf M$ need not be held whole
/// ([`hachi_co_core::MRows`]). Each row of the result depends on its row of $\mathbf M$ only, so
/// it is the result of [`quotient_share`].
///
/// # Errors
/// As [`quotient_share`], for a row of the wrong shape when it is read, and those of `rows`.
pub fn quotient_share_rows<'m, const K: usize>(
    ctx: &Context<K>,
    rows: impl FnMut(usize) -> Result<Cow<'m, [Poly]>>,
    share: &LinearShare,
) -> Result<Vec<Poly>> {
    share.validate(&ctx.layout)?;
    let mut rows = rows;
    quotient_rows(
        ctx,
        |i| rows(i).map(RowTerms::whole),
        &share.z_prime[..],
        &share.y,
    )
}

/// [`quotient_share_rows`] on a share of the shape [`LinearShare::validate`] checks, with
/// $\langle \mathbf z' \rangle\_p$ as [`ZRows`] (the rows not held are zero, and skipped as
/// the zero rows are) and $\lbrace \mathbf y \rbrace\_p$ as `y_share`: the same quotient.
///
/// # Errors
/// As [`quotient_share_rows`], but for the share's shape, which the caller checks.
pub(crate) fn quotient_rows<'m, const K: usize, Z: ZRows + ?Sized>(
    ctx: &Context<K>,
    mut rows: impl FnMut(usize) -> Result<RowTerms<'m>>,
    z_share: &Z,
    y_share: &[Poly],
) -> Result<Vec<Poly>> {
    let l = &ctx.layout;
    let (d, q) = (l.d, ctx.q());
    let two_d = 2 * d;
    let zq = ctx.ring.zq();
    let inv2 = zq
        .inv(2)
        .ok_or_else(|| Error::Parameter("q must be odd".into()))?;
    // The held nonzero columns of <z'>_p, as a set and in order.
    let used: Vec<bool> = (0..l.len_z)
        .into_par_iter()
        .map(|j| z_share.held(j) && !is_zero(z_share.row(j), q))
        .collect();
    let nonzero: Vec<usize> = (0..l.len_z).filter(|j| used[*j]).collect();
    let mut out = Vec::with_capacity(l.n_prime);
    for (i, y) in y_share.iter().enumerate() {
        let terms = rows(i)?;
        check_terms(&terms, l.len_z, d)?;
        // P = M_i <z'>_p over Z_q[X], degree <= 2d - 2, part by part (exact modulo q).
        let mut full = vec![0u64; two_d];
        for part in terms.parts() {
            match part {
                RowPart::Entries { start, entries } => {
                    // The used columns of the part in order, filtered in parallel; the chunks'
                    // products in parallel, added in order.
                    let lo = nonzero.partition_point(|j| *j < start);
                    let hi = nonzero.partition_point(|j| *j < start + entries.len());
                    let columns: Vec<usize> = nonzero[lo..hi]
                        .par_iter()
                        .copied()
                        .filter(|j| !is_zero(&entries[*j - start], q))
                        .collect();
                    let parts = columns
                        .par_chunks(CHUNK)
                        .map(|chunk| {
                            let a: Vec<Poly> = chunk
                                .iter()
                                .map(|j| pad(&entries[*j - start], two_d))
                                .collect();
                            let b: Vec<Poly> =
                                chunk.iter().map(|j| pad(z_share.row(*j), two_d)).collect();
                            Ok(ctx.ring2.inner(&a, &b)?)
                        })
                        .collect::<Result<Vec<Poly>>>()?;
                    add_all(zq, &mut full, &parts);
                }
                RowPart::Blocks {
                    start,
                    width,
                    offset,
                    x,
                    values,
                    negate,
                } => {
                    // Group j holds +-v_k x_j at its columns, so its products sum to
                    // x_j (sum_k +-v_k <z'_{column k}>_p): one product per group, of x_j by a
                    // combination of the used columns (exact modulo q).
                    let groups: Vec<(usize, Poly)> = (0..x.len())
                        .into_par_iter()
                        .filter_map(|j| {
                            if is_zero(&x[j], q) {
                                return None;
                            }
                            let first = start + j * width + offset;
                            let mut sum = vec![0u64; d];
                            let mut any = false;
                            for (k, v) in values.iter().enumerate() {
                                let column = first + k;
                                let v = if negate { zq.neg(*v) } else { *v };
                                if v != 0 && used[column] {
                                    add_scaled(zq, &mut sum, v, z_share.row(column));
                                    any = true;
                                }
                            }
                            any.then_some((j, Poly(sum)))
                        })
                        .collect();
                    let parts = groups
                        .par_chunks(CHUNK)
                        .map(|chunk| {
                            let a: Vec<Poly> =
                                chunk.iter().map(|(j, _)| pad(&x[*j], two_d)).collect();
                            let b: Vec<Poly> =
                                chunk.iter().map(|(_, sum)| pad(sum, two_d)).collect();
                            Ok(ctx.ring2.inner(&a, &b)?)
                        })
                        .collect::<Result<Vec<Poly>>>()?;
                    add_all(zq, &mut full, &parts);
                }
                RowPart::Constant { column, value } => {
                    // A constant times <z'_column>_p, of degree below d.
                    if value != 0 && used[column] {
                        add_scaled(zq, &mut full[..d], value, z_share.row(column));
                    }
                }
            }
        }
        drop(terms);
        for (acc, yj) in full.iter_mut().zip(&y.0) {
            *acc = zq.sub(*acc, *yj);
        }
        let (lo, hi) = full.split_at(d);
        let mut r = vec![0u64; two_d];
        for j in 0..d {
            r[j] = zq.mul(zq.add(lo[j], hi[j]), inv2);
            r[d + j] = zq.mul(zq.sub(hi[j], lo[j]), inv2);
        }
        out.push(Poly(r));
    }
    Ok(out)
}

/// Adds the polynomials `parts` to `acc`, residue by residue modulo $q$.
fn add_all(zq: &Zq, acc: &mut [u64], parts: &[Poly]) {
    for part in parts {
        for (a, x) in acc.iter_mut().zip(&part.0) {
            *a = zq.add(*a, *x);
        }
    }
}

/// `acc += v p` residue by residue modulo $q$, for a canonical `v` and any residues of `p`.
fn add_scaled(zq: &Zq, acc: &mut [u64], v: u64, p: &Poly) {
    for (a, x) in acc.iter_mut().zip(&p.0) {
        *a = zq.add(*a, zq.mul(v, zq.reduce(*x)));
    }
}

/// Checks that `m` has `rows` rows of `cols` polynomials with `d` coefficients each.
pub(crate) fn check_matrix(m: &[Vec<Poly>], rows: usize, cols: usize, d: usize) -> Result<()> {
    check_len("M (rows)", rows, m.len())?;
    for row in m {
        check_row(row, cols, d)?;
    }
    Ok(())
}

/// Checks that a row of $\mathbf M$ has `cols` polynomials with `d` coefficients each.
pub(crate) fn check_row(row: &[Poly], cols: usize, d: usize) -> Result<()> {
    check_len("M (columns)", cols, row.len())?;
    for p in row {
        check_len("M (coefficients)", d, p.0.len())?;
    }
    Ok(())
}
