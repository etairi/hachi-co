//! The ring $\mathcal R_q = \mathbb Z_q\[X\]/(X^d + 1)$ (draft `4_preliminaries.tex`:67) for a
//! runtime prime $q < 2^{63}$ and a power of two $2 \le d \le 4096$.
//!
//! A ring element is the vector of its $d$ coefficients, index $j$ for $X^j$ ([`Poly`]). Products
//! are exact: [`Ring::mul`], [`Ring::inner`] and [`Ring::mat_vec`] run on the RNS plan of
//! [`crate::rns`], and [`Ring::mul_schoolbook`] is the quadratic reference they are tested
//! against. Every method reads coefficients modulo $q$ and returns reduced coefficients; the
//! only errors are polynomials of the wrong length and invalid exponents.

use crate::{
    arith::{add_mod, reduce, shoup, shoup_mul, sub_mod},
    error::{Error, Result},
    rns::{Plan, Prepared},
    zq::Zq,
};
use std::{borrow::Cow, sync::Arc};

/// A ring element as its coefficients: entry $j$ is the coefficient of $X^j$, a residue in
/// $[0, q)$ in canonical form (`docs/m0-spec.md`, "Conventions").
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Poly(pub Vec<u64>);

impl Poly {
    /// The coefficients, index $j$ for $X^j$ (draft `4_preliminaries.tex`:67).
    pub fn coeffs(&self) -> &[u64] {
        &self.0
    }
}

impl AsRef<[u64]> for Poly {
    fn as_ref(&self) -> &[u64] {
        &self.0
    }
}

/// A ring element by its nonzero coefficients, for products without a transform
/// ([`Ring::add_sparse_product`]): a folding challenge has a few small ones.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sparse {
    /// The exponent $j$, the residue of $|c_j|$ with its Shoup constant, and whether $c_j \lt 0$.
    terms: Vec<(usize, u64, u64, bool)>,
}

impl Sparse {
    /// $\Vert c \Vert_1 = \sum_j |c_j|$ over the residues of $|c_j|$ (saturating), the most that
    /// [`Ring::add_sparse_product_signed`] changes an entry per unit of $\max_j |a_j|$.
    pub fn l1_norm(&self) -> u64 {
        self.terms
            .iter()
            .fold(0u64, |s, (_, w, _, _)| s.saturating_add(*w))
    }
}

/// The entries of the sums that [`Ring::add_sparse_product_signed_with`] keeps in registers while it
/// adds every term of the challenge: four 256-bit vectors of `i32`, eight of `i64`.
const SPARSE_BLOCK: usize = 32;

/// The ring $\mathcal R_q = \mathbb Z_q\[X\]/(X^d + 1)$ (draft `4_preliminaries.tex`:67) with its
/// exact multiplication plan. Cloning is cheap (the plan is shared).
#[derive(Clone, Debug)]
pub struct Ring {
    zq: Zq,
    d: usize,
    plan: Arc<Plan>,
}

impl PartialEq for Ring {
    fn eq(&self, rhs: &Self) -> bool {
        self.zq == rhs.zq && self.d == rhs.d
    }
}
impl Eq for Ring {}

impl Ring {
    /// $\mathcal R_q$ for an odd prime $q < 2^{63}$ and a power of two $d = 2^\alpha$,
    /// $2 \le d \le 4096$ (draft `4_preliminaries.tex`:61, 67: ring degrees up to 2048 and the
    /// ring of degree $2d$ used for quotients).
    ///
    /// # Errors
    /// [`Error::Modulus`] for an invalid $q$ and [`Error::Parameter`] for an invalid $d$.
    pub fn new(q: u64, d: usize) -> Result<Self> {
        let zq = Zq::new(q)?;
        let plan = Plan::new(q, d)?;
        Ok(Self {
            zq,
            d,
            plan: Arc::new(plan),
        })
    }

    /// The coefficient ring $\mathbb Z_q$ (draft `4_preliminaries.tex`:67).
    pub fn zq(&self) -> &Zq {
        &self.zq
    }

    /// The modulus $q$ (draft `4_preliminaries.tex`:61).
    pub fn modulus(&self) -> u64 {
        self.zq.modulus()
    }

    /// The degree $d = 2^\alpha$ (draft `4_preliminaries.tex`:61).
    pub fn degree(&self) -> usize {
        self.d
    }

    /// The exact multiplication plan ([`crate::rns`]) behind the products in $\mathcal R_q$ (draft
    /// `4_preliminaries.tex`:67).
    pub fn rns(&self) -> &Plan {
        &self.plan
    }

    fn check(&self, a: &Poly) -> Result<()> {
        if a.0.len() != self.d {
            return Err(Error::Length {
                expected: self.d,
                actual: a.0.len(),
            });
        }
        Ok(())
    }

    /// The zero element of $\mathcal R_q$ (draft `4_preliminaries.tex`:67).
    pub fn zero(&self) -> Poly {
        Poly(vec![0; self.d])
    }

    /// The monomial $X^e$, for any integer $e$ (taken modulo $2d$, as $X^d = -1$ and
    /// $X^{2d} = 1$ in $\mathcal R_q$, draft `4_preliminaries.tex`:67).
    pub fn monomial(&self, e: i64) -> Poly {
        let mut out = self.zero();
        let e = e.rem_euclid(2 * self.d as i64) as usize;
        if e < self.d {
            out.0[e] = 1;
        } else {
            out.0[e - self.d] = self.modulus() - 1;
        }
        out
    }

    /// The polynomial with these coefficients, reduced modulo $q$ (index $j$ for $X^j$, draft
    /// `4_preliminaries.tex`:67).
    ///
    /// # Errors
    /// [`Error::Length`] unless there are $d$ coefficients.
    pub fn from_coeffs(&self, coeffs: &[u64]) -> Result<Poly> {
        let a = Poly(coeffs.iter().map(|x| self.zq.reduce(*x)).collect());
        self.check(&a)?;
        Ok(a)
    }

    /// The polynomial with these signed integer coefficients, reduced modulo $q$: the image of an
    /// element of $\mathcal R = \mathbb Z\[X\]/(X^d + 1)$ in $\mathcal R_q$ (draft
    /// `4_preliminaries.tex`:67).
    ///
    /// # Errors
    /// [`Error::Length`] unless there are $d$ coefficients.
    pub fn from_i64(&self, coeffs: &[i64]) -> Result<Poly> {
        let a = Poly(coeffs.iter().map(|x| self.zq.from_i64(*x)).collect());
        self.check(&a)?;
        Ok(a)
    }

    /// The centered representatives $a_j \bmod^{\pm} q$ of the coefficients (draft
    /// `4_preliminaries.tex`:86).
    ///
    /// # Errors
    /// [`Error::Length`] unless `a` has $d$ coefficients.
    pub fn to_centered(&self, a: &Poly) -> Result<Vec<i64>> {
        self.check(a)?;
        Ok(a.0.iter().map(|x| self.zq.to_centered(*x)).collect())
    }

    /// $a + b$ in $\mathcal R_q$ (draft `4_preliminaries.tex`:67).
    ///
    /// # Errors
    /// [`Error::Length`] unless both operands have $d$ coefficients.
    pub fn add(&self, a: &Poly, b: &Poly) -> Result<Poly> {
        self.check(a)?;
        self.check(b)?;
        Ok(Poly(
            a.0.iter()
                .zip(&b.0)
                .map(|(x, y)| self.zq.add(*x, *y))
                .collect(),
        ))
    }

    /// $a - b$ in $\mathcal R_q$ (draft `4_preliminaries.tex`:67).
    ///
    /// # Errors
    /// [`Error::Length`] unless both operands have $d$ coefficients.
    pub fn sub(&self, a: &Poly, b: &Poly) -> Result<Poly> {
        self.check(a)?;
        self.check(b)?;
        Ok(Poly(
            a.0.iter()
                .zip(&b.0)
                .map(|(x, y)| self.zq.sub(*x, *y))
                .collect(),
        ))
    }

    /// $-a$ in $\mathcal R_q$ (draft `4_preliminaries.tex`:67).
    ///
    /// # Errors
    /// [`Error::Length`] unless `a` has $d$ coefficients.
    pub fn neg(&self, a: &Poly) -> Result<Poly> {
        self.check(a)?;
        Ok(Poly(a.0.iter().map(|x| self.zq.neg(*x)).collect()))
    }

    /// The exact product $ab$ in $\mathcal R_q$ (draft `4_preliminaries.tex`:67), by the RNS plan
    /// ([`crate::rns::Plan::mul`]).
    ///
    /// # Errors
    /// [`Error::Length`] unless both operands have $d$ coefficients.
    pub fn mul(&self, a: &Poly, b: &Poly) -> Result<Poly> {
        Ok(Poly(self.plan.mul(&a.0, &b.0)?))
    }

    /// The product $ab$ by the schoolbook rule $X^i X^j = X^{i+j}$, $X^d = -1$ (draft
    /// `4_preliminaries.tex`:67), with one `u128` remainder per term: the quadratic reference for
    /// [`Ring::mul`].
    ///
    /// # Errors
    /// [`Error::Length`] unless both operands have $d$ coefficients.
    pub fn mul_schoolbook(&self, a: &Poly, b: &Poly) -> Result<Poly> {
        self.check(a)?;
        self.check(b)?;
        let d = self.d;
        let mut out = vec![0u64; d];
        for (i, x) in a.0.iter().enumerate() {
            for (j, y) in b.0.iter().enumerate() {
                let term = self.zq.mul(*x, *y);
                if i + j < d {
                    out[i + j] = self.zq.add(out[i + j], term);
                } else {
                    out[i + j - d] = self.zq.sub(out[i + j - d], term);
                }
            }
        }
        Ok(Poly(out))
    }

    /// $ca$ for a scalar $c \in \mathbb Z_q$ (read modulo $q$; draft `4_preliminaries.tex`:67), by
    /// Shoup products with the constant
    /// $\lfloor c 2^{64}/q \rfloor$.
    ///
    /// # Errors
    /// [`Error::Length`] unless `a` has $d$ coefficients.
    pub fn scalar_mul(&self, c: u64, a: &Poly) -> Result<Poly> {
        self.check(a)?;
        let q = self.modulus();
        let w = reduce(c, q);
        let w_shoup = shoup(w, q);
        Ok(Poly(
            a.0.iter().map(|x| shoup_mul(*x, w, w_shoup, q)).collect(),
        ))
    }

    /// [`Ring::scalar_mul`] written into `out`: the same residues, without a new polynomial.
    ///
    /// # Errors
    /// [`Error::Length`] unless `a` and `out` have $d$ coefficients.
    pub fn scalar_mul_into(&self, c: u64, a: &Poly, out: &mut Poly) -> Result<()> {
        self.check(a)?;
        self.check(out)?;
        let q = self.modulus();
        let w = reduce(c, q);
        let w_shoup = shoup(w, q);
        for (o, x) in out.0.iter_mut().zip(&a.0) {
            *o = shoup_mul(*x, w, w_shoup, q);
        }
        Ok(())
    }

    /// $-ca$, [`Ring::neg`] of [`Ring::scalar_mul`], written into `out`: the same residues,
    /// without the two new polynomials.
    ///
    /// # Errors
    /// [`Error::Length`] unless `a` and `out` have $d$ coefficients.
    pub fn neg_scalar_mul_into(&self, c: u64, a: &Poly, out: &mut Poly) -> Result<()> {
        self.check(a)?;
        self.check(out)?;
        let q = self.modulus();
        let w = reduce(c, q);
        let w_shoup = shoup(w, q);
        for (o, x) in out.0.iter_mut().zip(&a.0) {
            *o = self.zq.neg(shoup_mul(*x, w, w_shoup, q));
        }
        Ok(())
    }

    /// $X^e \cdot a$ for any integer $e$ (taken modulo $2d$; $X^d = -1$, draft
    /// `4_preliminaries.tex`:67).
    ///
    /// # Errors
    /// [`Error::Length`] unless `a` has $d$ coefficients.
    pub fn mul_monomial(&self, a: &Poly, e: i64) -> Result<Poly> {
        self.check(a)?;
        let d = self.d;
        let e = e.rem_euclid(2 * d as i64) as usize;
        let mut out = vec![0u64; d];
        for (j, x) in a.0.iter().enumerate() {
            let pos = (j + e) % (2 * d);
            if pos < d {
                out[pos] = self.zq.reduce(*x);
            } else {
                out[pos - d] = self.zq.neg(*x);
            }
        }
        Ok(Poly(out))
    }

    /// The Galois automorphism $\sigma_i(a) = a(X^i)$ for an odd integer $i$ (taken modulo
    /// $2d$), so that $\sigma_{-1}$ is `automorphism(a, -1)` (draft `4_preliminaries.tex`:69).
    ///
    /// # Errors
    /// [`Error::Parameter`] for an even $i$, [`Error::Length`] unless `a` has $d$ coefficients.
    pub fn automorphism(&self, a: &Poly, i: i64) -> Result<Poly> {
        self.check(a)?;
        let d = self.d;
        let i = i.rem_euclid(2 * d as i64) as usize;
        if i.is_multiple_of(2) {
            return Err(Error::Parameter("automorphism index must be odd"));
        }
        // j -> i j mod 2d permutes the monomials up to sign, as i is a unit modulo 2d.
        let mut out = vec![0u64; d];
        for (j, x) in a.0.iter().enumerate() {
            let pos = (i * j) % (2 * d);
            if pos < d {
                out[pos] = self.zq.reduce(*x);
            } else {
                out[pos - d] = self.zq.neg(*x);
            }
        }
        Ok(Poly(out))
    }

    /// The exact inner product $\sum_t a_t b_t$ over $\mathcal R_q$ (draft
    /// `4_preliminaries.tex`:67; [`crate::rns::Plan::inner`]).
    ///
    /// # Errors
    /// [`Error::Length`] for sides of different lengths or polynomials without $d$
    /// coefficients.
    pub fn inner(&self, a: &[Poly], b: &[Poly]) -> Result<Poly> {
        Ok(Poly(self.plan.inner(a, b)?))
    }

    /// The exact matrix-vector product $(\sum_j m_{ij} v_j)\_i$ over $\mathcal R_q$, as for
    /// $\mathbf t = \mathbf A \mathbf s$ (draft `6_Collaborative_Hachi.tex`:375-381;
    /// [`crate::rns::Plan::mat_vec`]).
    ///
    /// # Errors
    /// [`Error::Length`] for rows of the wrong length or polynomials without $d$ coefficients.
    pub fn mat_vec(&self, m: &[Vec<Poly>], v: &[Poly]) -> Result<Vec<Poly>> {
        Ok(self.plan.mat_vec(m, v)?.into_iter().map(Poly).collect())
    }

    /// The matrix `m` over $\mathcal R_q$ in the NTT form, for [`Ring::mat_vec_prepared`]: it
    /// takes one residue per selected NTT prime for each coefficient of `m`.
    ///
    /// # Errors
    /// [`Error::Length`] for polynomials without $d$ coefficients.
    pub fn prepare(&self, m: &[Vec<Poly>]) -> Result<Prepared> {
        self.plan.prepare(m)
    }

    /// [`Ring::prepare`] of the columns `columns` of `m`, every row cut to them, without copying
    /// them.
    ///
    /// # Errors
    /// [`Error::Length`] for polynomials without $d$ coefficients.
    ///
    /// # Panics
    /// If `columns` is not within every row.
    pub fn prepare_columns(
        &self,
        m: &[Vec<Poly>],
        columns: core::ops::Range<usize>,
    ) -> Result<Prepared> {
        let rows: Vec<&[Poly]> = m.iter().map(|row| &row[columns.clone()]).collect();
        self.plan.prepare(&rows)
    }

    /// [`Ring::prepare`] for vectors of centered coefficients of absolute value at most `norm`,
    /// with fewer primes when they suffice ([`crate::rns`]).
    ///
    /// # Errors
    /// [`Error::Length`] for polynomials without $d$ coefficients.
    pub fn prepare_short(&self, m: &[Vec<Poly>], norm: u64) -> Result<Prepared> {
        self.plan.prepare_short(m, norm)
    }

    /// [`Ring::mat_vec`] of a vector of centered coefficients of absolute value at most `norm`,
    /// with fewer primes when they suffice ([`crate::rns`]).
    ///
    /// # Errors
    /// As [`Ring::mat_vec`], and [`Error::Overflow`] for a vector above the bound.
    pub fn mat_vec_short(&self, m: &[Vec<Poly>], v: &[Poly], norm: u64) -> Result<Vec<Poly>> {
        let rows = self.plan.mat_vec_short(m, v, norm)?;
        Ok(rows.into_iter().map(Poly).collect())
    }

    /// [`Ring::mat_vec_short`] for a matrix given by its rows as any slices of polynomials (for
    /// example some columns of a matrix): the same exact products.
    ///
    /// # Errors
    /// As [`Ring::mat_vec_short`].
    pub fn mat_vec_short_rows<R: AsRef<[Poly]> + Sync>(
        &self,
        m: &[R],
        v: &[Poly],
        norm: u64,
    ) -> Result<Vec<Poly>> {
        let rows = self.plan.mat_vec_short(m, v, norm)?;
        Ok(rows.into_iter().map(Poly).collect())
    }

    /// [`Ring::mat_vec`] of a matrix from [`Ring::prepare`], which saves its transforms when
    /// it multiplies many vectors.
    ///
    /// # Errors
    /// [`Error::Length`] for rows of the wrong length or polynomials without $d$ coefficients;
    /// [`Error::Overflow`] for a vector above the bound of [`Ring::prepare_short`].
    pub fn mat_vec_prepared(&self, m: &Prepared, v: &[Poly]) -> Result<Vec<Poly>> {
        Ok(self
            .plan
            .mat_vec_prepared(m, v)?
            .into_iter()
            .map(Poly)
            .collect())
    }

    /// [`Ring::mat_vec_prepared`] of a vector given in pieces by its centered coefficients
    /// ([`crate::rns::Plan::mat_vec_prepared_pieces`]): the same product, without a transform or a
    /// polynomial held per entry. Sequential.
    ///
    /// # Errors
    /// As [`crate::rns::Plan::mat_vec_prepared_pieces`].
    pub fn mat_vec_prepared_pieces(
        &self,
        m: &Prepared,
        pieces: impl IntoIterator<Item = core::ops::Range<usize>>,
        fill: impl FnMut(core::ops::Range<usize>, &mut [i64]) -> Result<()>,
    ) -> Result<Vec<Poly>> {
        Ok(self
            .plan
            .mat_vec_prepared_pieces(m, pieces, fill)?
            .into_iter()
            .map(Poly)
            .collect())
    }

    /// [`Ring::mat_vec_prepared_pieces`] for `vectors` vectors at once
    /// ([`crate::rns::Plan::mat_vec_prepared_pieces_many`]): the products of vector `v` at index
    /// `v`. Sequential.
    ///
    /// # Errors
    /// As [`crate::rns::Plan::mat_vec_prepared_pieces_many`].
    pub fn mat_vec_prepared_pieces_many(
        &self,
        m: &Prepared,
        vectors: usize,
        pieces: impl IntoIterator<Item = core::ops::Range<usize>>,
        fill: impl FnMut(usize, core::ops::Range<usize>, &mut [i64]) -> Result<()>,
    ) -> Result<Vec<Vec<Poly>>> {
        Ok(self
            .plan
            .mat_vec_prepared_pieces_many(m, vectors, pieces, fill)?
            .into_iter()
            .map(|products| products.into_iter().map(Poly).collect())
            .collect())
    }

    /// [`Ring::inner`] of polynomials with at most $d$ coefficients, the others zero
    /// ([`crate::rns::Plan::inner_padded`]).
    ///
    /// # Errors
    /// [`Error::Length`] for sides of different lengths or polynomials of more than $d$
    /// coefficients.
    pub fn inner_padded(&self, a: &[Poly], b: &[Poly]) -> Result<Poly> {
        Ok(Poly(self.plan.inner_padded(a, b)?))
    }

    /// The sparse form of the ring element with these signed coefficients, for
    /// [`Ring::add_sparse_product`].
    ///
    /// # Errors
    /// [`Error::Length`] unless there are $d$ coefficients.
    pub fn sparse(&self, coeffs: &[i64]) -> Result<Sparse> {
        if coeffs.len() != self.d {
            return Err(Error::Length {
                expected: self.d,
                actual: coeffs.len(),
            });
        }
        let q = self.modulus();
        let terms = coeffs
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != 0)
            .map(|(j, c)| {
                let w = reduce(c.unsigned_abs(), q);
                (j, w, shoup(w, q), *c < 0)
            })
            .collect();
        Ok(Sparse { terms })
    }

    /// `acc` $\gets$ `acc` $+ ca$ in $\mathcal R_q$, in $O(d)$ operations per coefficient of $c$:
    /// $X^j a$ is $a$ shifted by $j$, with the top $j$ coefficients negated at the bottom (draft
    /// `4_preliminaries.tex`:67). `acc` must be reduced.
    ///
    /// # Errors
    /// [`Error::Length`] unless both polynomials have $d$ coefficients.
    pub fn add_sparse_product(&self, acc: &mut Poly, c: &Sparse, a: &Poly) -> Result<()> {
        self.check(acc)?;
        self.check(a)?;
        let (q, d) = (self.modulus(), self.d);
        // The loops below stay plain, so that they vectorize, on reduced coefficients.
        let reduced = if a.0.iter().copied().fold(0, u64::max) < q {
            Cow::Borrowed(&a.0)
        } else {
            Cow::Owned(a.0.iter().map(|x| reduce(*x, q)).collect())
        };
        for (j, w, w_shoup, negative) in &c.terms {
            let (bottom, top) = acc.0.split_at_mut(*j);
            let (stays, wraps) = reduced.split_at(d - *j);
            let ((added, to), (subtracted, from)) = if *negative {
                ((wraps, bottom), (stays, top))
            } else {
                ((stays, top), (wraps, bottom))
            };
            if *w == 1 {
                for (x, out) in added.iter().zip(to.iter_mut()) {
                    *out = add_mod(*out, *x, q);
                }
                for (x, out) in subtracted.iter().zip(from.iter_mut()) {
                    *out = sub_mod(*out, *x, q);
                }
            } else {
                for (x, out) in added.iter().zip(to.iter_mut()) {
                    *out = add_mod(*out, shoup_mul(*x, *w, *w_shoup, q), q);
                }
                for (x, out) in subtracted.iter().zip(from.iter_mut()) {
                    *out = sub_mod(*out, shoup_mul(*x, *w, *w_shoup, q), q);
                }
            }
        }
        Ok(())
    }

    /// `acc` $\gets$ `acc` $+ ca$ over the integers, in $\mathbb Z\[X\]/(X^d + 1)$, for $a$ given
    /// by signed integer coefficients: the product of [`Ring::add_sparse_product`] without any
    /// reduction, whose residues modulo $q$ it gives once `acc` is reduced ([`Ring::from_i64`]).
    /// The caller keeps the sums within `i64`: a call changes each entry by at most
    /// $\Vert c \Vert_1 \max_j |a_j|$ ([`Sparse::l1_norm`]).
    ///
    /// # Errors
    /// [`Error::Length`] unless both slices have $d$ entries.
    pub fn add_sparse_product_signed(&self, acc: &mut [i64], c: &Sparse, a: &[i64]) -> Result<()> {
        self.sparse_product_into(acc, c, a)
    }

    /// [`Ring::add_sparse_product_signed`] in `i32`, with twice the lanes of a vector register:
    /// the same sums while they stay within `i32`, which the caller keeps (a call changes each
    /// entry by at most $\Vert c \Vert_1 \max_j |a_j|$).
    ///
    /// # Errors
    /// As [`Ring::add_sparse_product_signed`], and [`Error::Overflow`] for a weight of $c$ beyond
    /// `i32`.
    pub fn add_sparse_product_signed_i32(
        &self,
        acc: &mut [i32],
        c: &Sparse,
        a: &[i32],
    ) -> Result<()> {
        self.sparse_product_into(acc, c, a)
    }

    /// [`Ring::add_sparse_product_signed`] in another order, for many calls: the same sums, each
    /// entry of `acc` read and written once instead of once per term of $c$. The row is doubled
    /// negacyclically in `doubled`, $(-a\_0, \dots, -a\_{d-1}, a\_0, \dots, a\_{d-1})$, so that the
    /// term $c\_j X^j a$ is $c\_j$ times the $d$ entries from $d - j$ (entry $k$ is $a\_{k-j}$ for
    /// $k \ge j$ and $-a\_{k-j+d}$ below); each block of `SPARSE_BLOCK` entries of `acc` takes
    /// every term in registers, then is stored. An integer sum in another order is the same
    /// integer, and each partial sum is a sum of some of the same terms, so within the caller's
    /// bound as before. `doubled` is a scratch buffer, reused across calls. Degrees below
    /// `SPARSE_BLOCK` take the loops of [`Ring::add_sparse_product_signed`].
    ///
    /// # Errors
    /// As [`Ring::add_sparse_product_signed`].
    pub fn add_sparse_product_signed_with(
        &self,
        acc: &mut [i64],
        c: &Sparse,
        a: &[i64],
        doubled: &mut Vec<i64>,
    ) -> Result<()> {
        self.sparse_product_blocked(acc, c, a, doubled)
    }

    /// [`Ring::add_sparse_product_signed_with`] in `i32`, as [`Ring::add_sparse_product_signed_i32`]
    /// is [`Ring::add_sparse_product_signed`] in `i32`.
    ///
    /// # Errors
    /// As [`Ring::add_sparse_product_signed_i32`].
    pub fn add_sparse_product_signed_i32_with(
        &self,
        acc: &mut [i32],
        c: &Sparse,
        a: &[i32],
        doubled: &mut Vec<i32>,
    ) -> Result<()> {
        self.sparse_product_blocked(acc, c, a, doubled)
    }

    /// The loops of [`Ring::add_sparse_product_signed_with`] for an integer type `T`.
    fn sparse_product_blocked<T>(
        &self,
        acc: &mut [T],
        c: &Sparse,
        a: &[T],
        doubled: &mut Vec<T>,
    ) -> Result<()>
    where
        T: Copy
            + core::ops::AddAssign
            + core::ops::SubAssign
            + core::ops::Mul<Output = T>
            + core::ops::Neg<Output = T>
            + TryFrom<i64>,
    {
        let d = self.d;
        if !d.is_multiple_of(SPARSE_BLOCK) {
            return self.sparse_product_into(acc, c, a);
        }
        for len in [acc.len(), a.len()] {
            if len != d {
                return Err(Error::Length {
                    expected: d,
                    actual: len,
                });
            }
        }
        // Every weight of c fits T before any sum moves, as in the loops above.
        for (_, w, _, negative) in &c.terms {
            let s = if *negative { -(*w as i64) } else { *w as i64 };
            T::try_from(s).map_err(|_| Error::Overflow)?;
        }
        doubled.clear();
        doubled.extend(a.iter().map(|x| -*x));
        doubled.extend_from_slice(a);
        let (blocks, _) = acc.as_chunks_mut::<SPARSE_BLOCK>();
        for (block, out) in blocks.iter_mut().enumerate() {
            let at = block * SPARSE_BLOCK;
            let mut sums = *out;
            for (j, w, _, negative) in &c.terms {
                let window = &doubled[d - j + at..][..SPARSE_BLOCK];
                if *w == 1 {
                    if *negative {
                        for (sum, x) in sums.iter_mut().zip(window) {
                            *sum -= *x;
                        }
                    } else {
                        for (sum, x) in sums.iter_mut().zip(window) {
                            *sum += *x;
                        }
                    }
                } else {
                    let s = if *negative { -(*w as i64) } else { *w as i64 };
                    let s = T::try_from(s).map_err(|_| Error::Overflow)?;
                    for (sum, x) in sums.iter_mut().zip(window) {
                        *sum += s * *x;
                    }
                }
            }
            *out = sums;
        }
        Ok(())
    }

    /// The loops of [`Ring::add_sparse_product_signed`] for an integer type `T`.
    fn sparse_product_into<T>(&self, acc: &mut [T], c: &Sparse, a: &[T]) -> Result<()>
    where
        T: Copy
            + core::ops::AddAssign
            + core::ops::SubAssign
            + core::ops::Mul<Output = T>
            + TryFrom<i64>,
    {
        let d = self.d;
        for len in [acc.len(), a.len()] {
            if len != d {
                return Err(Error::Length {
                    expected: d,
                    actual: len,
                });
            }
        }
        for (j, w, _, negative) in &c.terms {
            // X^j a: a_t moves to t + j, and for t >= d - j it wraps to t + j - d, negated.
            let (bottom, top) = acc.split_at_mut(*j);
            let (stays, wraps) = a.split_at(d - *j);
            if *w == 1 {
                if *negative {
                    for (x, out) in stays.iter().zip(top.iter_mut()) {
                        *out -= *x;
                    }
                    for (x, out) in wraps.iter().zip(bottom.iter_mut()) {
                        *out += *x;
                    }
                } else {
                    for (x, out) in stays.iter().zip(top.iter_mut()) {
                        *out += *x;
                    }
                    for (x, out) in wraps.iter().zip(bottom.iter_mut()) {
                        *out -= *x;
                    }
                }
            } else {
                let s = if *negative { -(*w as i64) } else { *w as i64 };
                let s = T::try_from(s).map_err(|_| Error::Overflow)?;
                for (x, out) in stays.iter().zip(top.iter_mut()) {
                    *out += s * *x;
                }
                for (x, out) in wraps.iter().zip(bottom.iter_mut()) {
                    *out -= s * *x;
                }
            }
        }
        Ok(())
    }

    /// The infinity norm $\Vert a \Vert_\infty = \max_j |a_j \bmod^{\pm} q|$ of the centered
    /// coefficients (draft `4_preliminaries.tex`:86).
    ///
    /// # Errors
    /// [`Error::Length`] unless `a` has $d$ coefficients.
    pub fn inf_norm(&self, a: &Poly) -> Result<u64> {
        self.check(a)?;
        Ok(a.0
            .iter()
            .map(|x| self.zq.to_centered(*x).unsigned_abs())
            .max()
            .unwrap_or(0))
    }
}
