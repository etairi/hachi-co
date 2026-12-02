//! $\mathbb F_{q^k} \cong \mathcal R_q^H$ in Hachi's basis, for $k \in \lbrace 1, 2, 4, 8 \rbrace$
//! and a prime $q \equiv 5 \pmod 8$ (Hachi, Lemma 5 and Eq. (7); draft
//! `4_preliminaries.tex`:77-79).
//!
//! **Basis.** Let $t = X^{d/(2k)}$, a primitive $4k$-th root of unity in $\mathcal R_q$
//! ($t^{2k} = X^d = -1$), and $e_m = t^m + t^{-m} = t^m - t^{2k-m}$. An element is
//! $a_0 + \sum_{m=1}^{k-1} a_m e_m$, with coordinates $(a_0, \dots, a_{k-1}) \in \mathbb Z_q^k$
//! (Eq. (7) with $a_m$ the coefficient of $X^{m d/(2k)}$; `docs/m0-spec.md`, "Field"). The
//! structure is that of $\mathcal R_q$ and does not depend on $d$.
//!
//! **Multiplication** (the Chebyshev rule): $e_a e_b = e_{a+b} + e_{|a-b|}$, with $e_0 = 2$,
//! $e_k = 0$ and $e_{2k-m} = -e_m$. Hence, for $x \cdot y = z$,
//! $$z_0 = x_0 y_0 + 2 \sum_{a=1}^{k-1} x_a y_a, \qquad z_m = x_0 y_m + x_m y_0 +
//! \sum_{a + b = m} x_a y_b + \sum_{|a - b| = m} x_a y_b -
//! \sum_{a + b = 2k - m} x_a y_b \quad (0 < m < k),$$
//! with every sum over $a, b \ge 1$. The tests compare it with the product of the embeddings in
//! $\mathcal R_q$ and with the Sage reference `ref/hachico_ref/subfield.py` (`fmul`).
//!
//! **Frobenius.** On $\mathcal R_q$, $x \mapsto x^q$ is the automorphism $\sigma_q$ (as
//! $(\sum_j a_j X^j)^q = \sum_j a_j X^{qj}$ in characteristic $q$), so on the basis it is the
//! signed permutation $e_m \mapsto e_{qm \bmod 4k}$, rewritten with $e_{4k-j} = e_j$ and
//! $e_{2k-j} = -e_j$.
//!
//! **Inverse.** $x^{-1} = N(x)^{-1} \prod_{j=1}^{k-1} \varphi^j(x)$, with $\varphi$ the Frobenius
//! and $N(x) = \prod_{j=0}^{k-1} \varphi^j(x) \in \mathbb F_q^\times$ the norm.
//!
//! Every operation reads the coordinates of its arguments modulo $q$ and returns reduced
//! coordinates, so it never fails.

use crate::{
    arith::{reduce, sub_mod},
    error::{Error, Result},
    zq::Zq,
};

/// An element of $\mathbb F_{q^k}$ by its coordinates $(a_0, \dots, a_{K-1})$ in Hachi's basis
/// (Eq. (7)): $a_0 + \sum_{m=1}^{K-1} a_m (t^m - t^{2K-m})$. Canonical coordinates are in
/// $[0, q)$; every [`Fqk`] operation returns canonical coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ext<const K: usize>(pub [u64; K]);

/// The field $\mathbb F_{q^K} \cong \mathcal R_q^H$ for $K \in \lbrace 1, 2, 4, 8 \rbrace$ and a
/// prime $q \equiv 5 \pmod 8$, $q < 2^{63}$ (Hachi, Lemma 5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fqk<const K: usize> {
    zq: Zq,
    /// The Frobenius as a signed permutation: coordinate $m$ of $x$ goes to coordinate
    /// `frobenius[m].0` of $x^q$, negated if `frobenius[m].1`.
    frobenius: [(usize, bool); K],
    /// $(K - 2) q^2$, when $\max(3K - 3, 1)\, q \lt 2^{64}$ (every $q \lt 2^{59}$): then a product
    /// needs one reduction per coordinate ([`Fqk::mul`]). `None` for larger $q$.
    offset: Option<u128>,
}

/// A `u128` accumulator of products below $2^{126}$, reduced lazily so that it never overflows.
#[derive(Clone, Copy)]
struct Acc(u128);
impl Acc {
    #[inline(always)]
    fn add(&mut self, product: u128, zq: &Zq) {
        if self.0 >= 1 << 127 {
            self.0 = u128::from(zq.reduce_u128(self.0));
        }
        self.0 += product;
    }
}

/// The products $x_a y_b$ of a product in $\mathbb F_{q^K}$ with the coordinates they enter, by the
/// Chebyshev rule of the module documentation: `add(true, m, p)` adds $p$ to coordinate $m$, and
/// `add(false, m, p)` subtracts it.
#[inline(always)]
fn products<const K: usize>(x: &[u64; K], y: &[u64; K], mut add: impl FnMut(bool, usize, u128)) {
    for (a, xa) in x.iter().enumerate() {
        for (b, yb) in y.iter().enumerate() {
            let p = u128::from(*xa) * u128::from(*yb);
            if a == 0 || b == 0 {
                // 1 * e_b = e_b, e_a * 1 = e_a (and 1 * 1 = 1).
                add(true, a + b, p);
                continue;
            }
            // e_a e_b = e_{a+b} + e_{|a-b|}.
            let s = a + b;
            if s < K {
                add(true, s, p);
            } else if s > K {
                add(false, 2 * K - s, p);
            }
            if a == b {
                add(true, 0, p);
                add(true, 0, p);
            } else {
                add(true, a.abs_diff(b), p);
            }
        }
    }
}

impl<const K: usize> Fqk<K> {
    /// The field for a prime $q \equiv 5 \pmod 8$, $q < 2^{63}$ (Hachi, Lemma 5; draft
    /// `4_preliminaries.tex`:61).
    ///
    /// # Errors
    /// [`Error::Parameter`] unless $K \in \lbrace 1, 2, 4, 8 \rbrace$, [`Error::Modulus`] for
    /// an invalid $q$, [`Error::ModulusClass`] unless $q \equiv 5 \pmod 8$.
    pub fn new(q: u64) -> Result<Self> {
        if !matches!(K, 1 | 2 | 4 | 8) {
            return Err(Error::Parameter("extension degree must be 1, 2, 4 or 8"));
        }
        let zq = Zq::new(q)?;
        if q % 8 != 5 {
            return Err(Error::ModulusClass(q));
        }
        let four_k = 4 * K as u64;
        let mut frobenius = [(0usize, false); K];
        for (m, slot) in frobenius.iter_mut().enumerate().skip(1) {
            // e_m -> e_j with j = q m mod 4K; e_{4K-j} = e_j and e_{2K-j} = -e_j.
            let j = ((q % four_k) * m as u64 % four_k) as usize;
            let j = if j > 2 * K { 4 * K - j } else { j };
            debug_assert!(j != 0 && j != K && j != 2 * K, "q m is not a multiple of K");
            *slot = if j < K { (j, false) } else { (2 * K - j, true) };
        }
        let units = (3 * K as u128 - 3).max(1);
        let offset = (units * u128::from(q) < 1 << 64)
            .then(|| K.saturating_sub(2) as u128 * u128::from(q) * u128::from(q));
        Ok(Self {
            zq,
            frobenius,
            offset,
        })
    }

    /// The base field $\mathbb Z_q = \mathbb F_q$, the coordinates of Eq. (7).
    pub fn zq(&self) -> &Zq {
        &self.zq
    }

    /// The modulus $q$ (draft `4_preliminaries.tex`:61).
    pub fn modulus(&self) -> u64 {
        self.zq.modulus()
    }

    /// The element with the coordinates of `x` (Eq. (7)) reduced modulo $q$.
    pub fn reduce(&self, x: &Ext<K>) -> Ext<K> {
        Ext(x.0.map(|c| self.zq.reduce(c)))
    }

    /// $0$, all coordinates zero (Eq. (7)).
    pub fn zero(&self) -> Ext<K> {
        Ext([0; K])
    }

    /// $1$, the coordinates $(1, 0, \dots, 0)$ (Eq. (7): $a_0$ is the constant coefficient).
    pub fn one(&self) -> Ext<K> {
        self.from_base(1)
    }

    /// The base-field element $c \bmod q$ (coordinate $a_0$ of Eq. (7)).
    pub fn from_base(&self, c: u64) -> Ext<K> {
        let mut out = [0; K];
        out[0] = self.zq.reduce(c);
        Ext(out)
    }

    /// $x + y$, coordinatewise (the addition of $\mathcal R_q$, Hachi Lemma 5).
    pub fn add(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        Ext(core::array::from_fn(|m| self.zq.add(x.0[m], y.0[m])))
    }

    /// $x - y$, coordinatewise (Hachi, Lemma 5).
    pub fn sub(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        Ext(core::array::from_fn(|m| self.zq.sub(x.0[m], y.0[m])))
    }

    /// $-x$, coordinatewise (Hachi, Lemma 5).
    pub fn neg(&self, x: &Ext<K>) -> Ext<K> {
        Ext(x.0.map(|c| self.zq.neg(c)))
    }

    /// $c x$ for a base-field scalar $c$, coordinatewise (Eq. (7)).
    pub fn scale(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        Ext(x.0.map(|a| self.zq.mul(a, c)))
    }

    /// $xy$, the product of $\mathcal R_q$ restricted to $\mathcal R_q^H$ (Hachi, Lemma 5), by the
    /// Chebyshev rule of the module documentation.
    ///
    /// Coordinate $m$ is a sum of at most $2K - 1$ products of residues minus at most $K - 2$
    /// others. With `offset`, the negative part becomes $(K - 2) q^2$ minus it, and the
    /// coordinate is below $(3K - 3) q^2 \lt q 2^{64}$, which one reduction takes; otherwise the
    /// two parts are accumulated and reduced apart.
    #[inline]
    pub fn mul(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        let (zq, q) = (&self.zq, self.modulus());
        let x = x.0.map(|c| reduce(c, q));
        let y = y.0.map(|c| reduce(c, q));
        if let Some(offset) = self.offset {
            let mut pos = [0u128; K];
            let mut neg = [0u128; K];
            products(&x, &y, |sign, m, p| {
                if sign {
                    pos[m] += p;
                } else {
                    neg[m] += p;
                }
            });
            return Ext(core::array::from_fn(|m| {
                zq.reduce_below(pos[m] + (offset - neg[m]))
            }));
        }
        let mut pos = [Acc(0); K];
        let mut neg = [Acc(0); K];
        products(&x, &y, |sign, m, p| {
            if sign {
                pos[m].add(p, zq);
            } else {
                neg[m].add(p, zq);
            }
        });
        Ext(core::array::from_fn(|m| {
            sub_mod(zq.reduce_u128(pos[m].0), zq.reduce_u128(neg[m].0), q)
        }))
    }

    /// $x^2$ (Hachi, Lemma 5).
    pub fn square(&self, x: &Ext<K>) -> Ext<K> {
        self.mul(x, x)
    }

    /// $x^e$ in $\mathbb F_{q^K}$ (Hachi, Lemma 5) for an exponent given as little-endian `u64`
    /// limbs (empty means $e = 0$), by square and multiply; $x^0 = 1$, also for $x = 0$.
    pub fn pow(&self, x: &Ext<K>, e: &[u64]) -> Ext<K> {
        let mut result = self.one();
        let mut started = false;
        for limb in e.iter().rev() {
            for bit in (0..64).rev() {
                if started {
                    result = self.square(&result);
                }
                if (limb >> bit) & 1 == 1 {
                    result = self.mul(&result, x);
                    started = true;
                }
            }
        }
        result
    }

    /// Whether $x = 0$, i.e. every coordinate of Eq. (7) is $0 \bmod q$.
    pub fn is_zero(&self, x: &Ext<K>) -> bool {
        x.0.iter().all(|c| self.zq.reduce(*c) == 0)
    }

    /// The Frobenius $x \mapsto x^q$, a signed permutation of the coordinates (module
    /// documentation). It generates $\mathrm{Gal}(\mathbb F_{q^K}/\mathbb F_q)$, of order $K$, as
    /// $\mathcal R_q^H \cong \mathbb F_{q^K}$ (Hachi, Lemma 5).
    pub fn frobenius(&self, x: &Ext<K>) -> Ext<K> {
        let mut out = [0; K];
        for (m, (target, negate)) in self.frobenius.iter().enumerate() {
            let c = self.zq.reduce(x.0[m]);
            out[*target] = if *negate { self.zq.neg(c) } else { c };
        }
        Ext(out)
    }

    /// $x^{-1}$, or `None` for $x = 0$, from the norm (module documentation); every nonzero
    /// element is invertible because $\mathcal R_q^H$ is a field (Hachi, Lemma 5).
    pub fn inv(&self, x: &Ext<K>) -> Option<Ext<K>> {
        if self.is_zero(x) {
            return None;
        }
        // r = phi(x) phi^2(x) ... phi^{K-1}(x).
        let mut conjugate = *x;
        let mut r = self.one();
        for _ in 1..K {
            conjugate = self.frobenius(&conjugate);
            r = self.mul(&r, &conjugate);
        }
        let norm = self.mul(x, &r);
        debug_assert!(norm.0[1..].iter().all(|c| *c == 0), "the norm is in F_q");
        let norm_inv = self.zq.inv(norm.0[0])?;
        Some(self.scale(&r, norm_inv))
    }
}

/// A sum $\sum_j c_j w_j$ of elements $w_j$ of $\mathbb F_{q^k}$ (canonical, as the field returns
/// them) weighted by integers $c_j$ read modulo $q$, accumulated per coordinate in `u128` without
/// reduction and reduced once by [`LazySum::finish`]. Every `chunk` terms the coordinates are
/// folded back below $q$, so that no sum overflows: a term is below $(q - 1)^2$, and `chunk` is
/// the largest count of such terms that fits in a `u128` next to a folded value below $q$ (more
/// than $2^{14}$ for $q \lt 2^{57}$, so the folds never happen at the presets' $q$).
pub struct LazySum<'a, const K: usize> {
    field: &'a Fqk<K>,
    q: u64,
    acc: [u128; K],
    since: usize,
    chunk: usize,
}

impl<'a, const K: usize> LazySum<'a, K> {
    /// An empty sum over `field`.
    pub fn new(field: &'a Fqk<K>) -> Self {
        let q = field.zq().modulus();
        let top = u128::from(q - 1) * u128::from(q - 1);
        let chunk = (u128::MAX - u128::from(q))
            .checked_div(top)
            .map_or(usize::MAX, |c| usize::try_from(c).unwrap_or(usize::MAX));
        Self {
            field,
            q,
            acc: [0; K],
            since: 0,
            chunk: chunk.max(1),
        }
    }

    /// Adds $c w$, with $c$ read modulo $q$ and $w$ canonical.
    #[inline(always)]
    pub fn add(&mut self, c: u64, w: &Ext<K>) {
        let c = if c >= self.q {
            self.field.zq().reduce(c)
        } else {
            c
        };
        let c = u128::from(c);
        for (a, x) in self.acc.iter_mut().zip(&w.0) {
            debug_assert!(*x < self.q, "the weights are canonical");
            *a += c * u128::from(*x);
        }
        self.since += 1;
        if self.since == self.chunk {
            let zq = self.field.zq();
            for a in &mut self.acc {
                *a = u128::from(zq.reduce_u128(*a));
            }
            self.since = 0;
        }
    }

    /// The terms between two folds of the coordinates below $q$.
    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// The sum, reduced.
    #[inline(always)]
    pub fn finish(self) -> Ext<K> {
        let zq = self.field.zq();
        Ext(core::array::from_fn(|i| zq.reduce_u128(self.acc[i])))
    }
}
