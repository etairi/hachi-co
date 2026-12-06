//! The arithmetic of the provers' inner loops: [`Arith`] abstracts $\mathbb F\_{q^k}$ in a working
//! representation, with the canonical implementation of [`Fqk`], a Montgomery form
//! ([`Montgomery`]) with lazy reduction, and the latter with a lazy representation for chains of
//! products ([`LazyMontgomery`]). The Montgomery form avoids the 128-bit divisions of the canonical
//! product (Hachi-Co's sumcheck rounds are 4 to 5 times faster with it at the moduli of the
//! development presets, `crates/sumcheck/tests/scaling.rs`; Hachi's node products use it too).
//! All give exactly the same field elements; the provers' tables stay canonical and only the
//! sums of a round are formed in the working representation.

use crate::fqk::{Ext, Fqk};

/// $\mathbb F\_{q^K}$ in a working representation $\phi$, an additive bijection of
/// $\mathbb F\_{q^K}$ (the identity, or $x \mapsto xR$ for Montgomery).
///
/// `mul` multiplies two elements in the working representation into the working
/// representation, and an element in the working representation by a canonical one into a
/// canonical one: $\phi(x) \cdot \phi(y) \mapsto \phi(xy)$ and $\phi(x) \cdot y \mapsto xy$ (for
/// the identity both are the plain product). Additions work in either representation.
pub trait Arith<const K: usize> {
    /// $\phi(x)$ for a canonical $x$.
    fn enter(&self, x: &Ext<K>) -> Ext<K>;
    /// $\phi(c)$ for a base-field constant $c$, as a residue.
    fn enter_base(&self, c: u64) -> u64;
    /// $x$ from $\phi(x)$.
    fn leave(&self, x: &Ext<K>) -> Ext<K>;
    /// The product (see the trait documentation).
    fn mul(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K>;
    /// $\phi(x) \cdot c \mapsto x c$ for a canonical base-field $c$.
    fn scale_out(&self, x: &Ext<K>, c: u64) -> Ext<K>;
    /// $x + y$.
    fn add(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K>;
    /// $x - y$.
    fn sub(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K>;
    /// $x - c$ for a base-field $c$ in the same representation as $x$.
    fn sub_base(&self, x: &Ext<K>, c: u64) -> Ext<K>;

    /// Adds the product of `x` and `y` (as for [`Arith::mul`]) to the sums `wide` before its
    /// reduction, so that a sum of products is reduced once ([`Arith::reduce_wide`]); at most
    /// [`Arith::wide_capacity`] products between two reductions.
    fn mul_wide(&self, wide: &mut [u128; K], x: &Ext<K>, y: &Ext<K>);

    /// The sum of the products added to `wide`, as [`Arith::mul`] would give it summed with
    /// [`Arith::add`]: the same field element in the same representation.
    fn reduce_wide(&self, wide: &[u128; K]) -> Ext<K>;

    /// The products that a `wide` may hold between two reductions.
    fn wide_capacity(&self) -> usize;

    /// Adds the product of `x` by the base-field `c` (as for [`Arith::scale_out`]) to the sums
    /// `wide` before its reduction ([`Arith::reduce_wide`]), as one of the at most
    /// [`Arith::wide_capacity`] products between two reductions. The default is
    /// [`Arith::mul_wide`] by $c$ as an element of $\mathbb F\_{q^K}$.
    #[inline(always)]
    fn scale_wide(&self, wide: &mut [u128; K], x: &Ext<K>, c: u64) {
        let y = Ext(core::array::from_fn(|i| if i == 0 { c } else { 0 }));
        self.mul_wide(wide, x, &y);
    }

    // The lazy representation, for chains of products: an element of the working representation
    // with coordinates in [0, 2q), congruent to its canonical ones modulo q. The operations below
    // take and give it, and [`Arith::settle`] makes it canonical; canonical elements are lazy
    // ones. Only [`LazyMontgomery`] has the representation: the defaults, for the others, are
    // the canonical operations, so that a chain written with them is exact in every arithmetic.

    /// [`Arith::mul`] on the lazy representation.
    #[inline(always)]
    fn mul_lazy(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        self.mul(x, y)
    }

    /// [`Arith::scale_out`] of a lazy `x` by a canonical `c`, lazy.
    #[inline(always)]
    fn scale_out_lazy(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        self.scale_out(x, c)
    }

    /// [`Arith::sub`] on the lazy representation.
    #[inline(always)]
    fn sub_lazy(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        self.sub(x, y)
    }

    /// [`Arith::sub_base`] of a canonical `c` from a lazy `x`, lazy.
    #[inline(always)]
    fn sub_base_lazy(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        self.sub_base(x, c)
    }

    /// The canonical element of a lazy one.
    #[inline(always)]
    fn settle(&self, x: &Ext<K>) -> Ext<K> {
        *x
    }
}

impl<const K: usize> Arith<K> for Fqk<K> {
    fn enter(&self, x: &Ext<K>) -> Ext<K> {
        self.reduce(x)
    }

    fn enter_base(&self, c: u64) -> u64 {
        self.zq().reduce(c)
    }

    fn leave(&self, x: &Ext<K>) -> Ext<K> {
        self.reduce(x)
    }

    fn mul(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        Fqk::mul(self, x, y)
    }

    fn scale_out(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        self.scale(x, c)
    }

    fn add(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        Fqk::add(self, x, y)
    }

    fn sub(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        Fqk::sub(self, x, y)
    }

    fn sub_base(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        // Only coordinate a_0 changes (Hachi Eq. (7)).
        let mut out = self.reduce(x);
        out.0[0] = self.zq().sub(out.0[0], c);
        out
    }

    fn mul_wide(&self, wide: &mut [u128; K], x: &Ext<K>, y: &Ext<K>) {
        // The canonical product, its coordinates summed below q 2^64 each.
        for (w, c) in wide.iter_mut().zip(Fqk::mul(self, x, y).0) {
            *w += u128::from(c);
        }
    }

    fn reduce_wide(&self, wide: &[u128; K]) -> Ext<K> {
        Ext(core::array::from_fn(|m| self.zq().reduce_u128(wide[m])))
    }

    fn wide_capacity(&self) -> usize {
        1 << 32
    }
}

/// $\mathbb F\_{q^K}$ in Montgomery form, $\phi(x) = xR \bmod q$ coordinatewise with $R = 2^{64}$,
/// for $K \in \lbrace 1, 2, 4, 8 \rbrace$ and an odd $q$ with $\max(3K - 3, 1) \cdot q \lt 2^{64}$
/// (all $q \lt 2^{59}$).
///
/// **Product.** In Hachi's basis (`hachi_co_math::fqk`: $e\_a e\_b = e\_{a+b} + e\_{\lvert a-b
/// \rvert}$, $e\_0 = 2$, $e\_K = 0$, $e\_{2K-m} = -e\_m$) coordinate $m$ of $xy$ is a sum of at most
/// $2K - 1$ products $x\_a y\_b$ (counting the doubled ones) minus at most $K - 2$ others. The
/// products are accumulated in `u128` without reduction, the negative part is replaced by
/// $(K - 2) q^2$ minus it, and each coordinate is reduced once by Montgomery's REDC, which maps
/// $T \lt q 2^{64}$ to $T R^{-1} \bmod q$: the bound above keeps $T \lt (3K - 3) q^2 \lt q 2^{64}$.
/// With $\phi(x) = xR$ and $\phi(y) = yR$ the result is $xyR = \phi(xy)$; with a canonical $y$ it
/// is $xy$. The products $x\_a y\_b$ and $x\_b y\_a$ go to the same coordinates with the same sign,
/// so their sum is formed by Karatsuba's identity, from $K(K + 1)/2$ products in all.
///
/// **Lazy form** ([`Arith::mul_lazy`]), when $4 \max(3K - 3, 1) \cdot q \lt 2^{64}$ (all
/// $q \lt 2^{57.6}$, and $q \lt 2^{58.8}$ at $K = 4$): with operands below $2q$ the products are
/// below $4q^2$, the offset becomes $4(K - 2) q^2$ and $T \lt 4(3K - 3) q^2 \lt q 2^{64}$, and
/// REDC without its final subtraction gives $(T + mq)/2^{64} \lt 2q$, congruent to the reduced
/// value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Montgomery<const K: usize> {
    q: u64,
    /// $-q^{-1} \bmod 2^{64}$.
    q_neg_inv: u64,
    /// $R^2 \bmod q$.
    r2: u64,
    /// $(K - 2) q^2$ (zero for $K \le 2$), the offset of the negative terms.
    offset: u128,
    /// Whether the lazy form is admissible, and its offset $4(K - 2) q^2$.
    lazy: bool,
    lazy_offset: u128,
}

impl<const K: usize> Montgomery<K> {
    /// The Montgomery form for the modulus $q$, or `None` if $q$ is even, $q \lt 3$,
    /// $q \ge 2^{63}$, $K$ is not a power of two up to 8, or $\max(3K - 3, 1) \cdot q \ge 2^{64}$.
    pub fn new(q: u64) -> Option<Self> {
        // q < 2^63 keeps t + m q below 2^128 in REDC.
        if !matches!(K, 1 | 2 | 4 | 8) || q < 3 || q.is_multiple_of(2) || q >= 1 << 63 {
            return None;
        }
        let units = (3 * K as u128 - 3).max(1);
        if units * u128::from(q) >= 1u128 << 64 {
            return None;
        }
        // q^{-1} mod 2^64 by Newton's iteration (q odd): each step doubles the correct bits.
        let mut inv = 1u64;
        for _ in 0..7 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(q.wrapping_mul(inv)));
        }
        let r = ((1u128 << 64) % u128::from(q)) as u64;
        let r2 = (u128::from(r) * u128::from(r) % u128::from(q)) as u64;
        let negatives = K.saturating_sub(2) as u128;
        let offset = negatives * u128::from(q) * u128::from(q);
        Some(Self {
            q,
            q_neg_inv: inv.wrapping_neg(),
            r2,
            offset,
            lazy: 4 * units * u128::from(q) < 1u128 << 64,
            lazy_offset: 4 * offset,
        })
    }

    /// REDC: $T R^{-1} \bmod q$ for $T \lt q 2^{64}$.
    #[inline(always)]
    fn redc(&self, t: u128) -> u64 {
        let r = self.redc_lazy(t);
        if r >= self.q { r - self.q } else { r }
    }

    /// REDC without its final subtraction: $(T + mq)/2^{64} \lt 2q$, congruent to
    /// $T R^{-1}$ modulo $q$, for $T \lt q 2^{64}$.
    #[inline(always)]
    fn redc_lazy(&self, t: u128) -> u64 {
        let m = (t as u64).wrapping_mul(self.q_neg_inv);
        // t + m q < q 2^64 + 2^64 q <= 2^128 as q < 2^63, and it is divisible by 2^64.
        let s = t + u128::from(m) * u128::from(self.q);
        (s >> 64) as u64
    }

    #[inline(always)]
    fn reduce(&self, x: u64) -> u64 {
        if x < self.q { x } else { x % self.q }
    }

    /// The unreduced coordinates of the product of `x` and `y`: below $(3K - 3) q^2$ each (see the
    /// type's documentation), so that REDC of each gives [`Arith::mul`].
    #[inline(always)]
    fn sums(&self, x: &Ext<K>, y: &Ext<K>) -> [u128; K] {
        Self::sums_from(self.offset, x, y)
    }

    /// The coordinates of the product of `x` and `y` plus `offset`, which must cover their
    /// negative parts. Each coordinate is one sum that starts at the offset and takes the
    /// negative terms off as they come, so that no partial sum goes below zero. The diagonal
    /// products are $d\_a = x\_a y\_a$, and the cross terms of $a \lt b$, which go where $x\_a y\_b$
    /// goes, are $x\_a y\_b + x\_b y\_a = (x\_a + x\_b)(y\_a + y\_b) - d\_a - d\_b$ (no `u64` sum
    /// overflows as $q \lt 2^{63}$): the same integers as the products one by one.
    #[inline(always)]
    fn sums_from(offset: u128, x: &Ext<K>, y: &Ext<K>) -> [u128; K] {
        let (x, y) = (&x.0, &y.0);
        let mut acc = [offset; K];
        let d: [u128; K] = core::array::from_fn(|a| u128::from(x[a]) * u128::from(y[a]));
        // e_a e_a = e_{2a} + e_0 with e_0 = 2.
        acc[0] += d[0];
        for (a, &da) in d.iter().enumerate().skip(1) {
            acc[0] += 2 * da;
            Self::place(&mut acc, 2 * a, da);
        }
        // e_a e_b = e_{a+b} + e_{b-a}, and e_0 e_b = e_b.
        for a in 0..K {
            for b in a + 1..K {
                let cross = u128::from(x[a] + x[b]) * u128::from(y[a] + y[b]) - d[a] - d[b];
                if a == 0 {
                    acc[b] += cross;
                } else {
                    Self::place(&mut acc, a + b, cross);
                    acc[b - a] += cross;
                }
            }
        }
        acc
    }

    /// This form with the lazy representation, if the modulus admits it
    /// ($4 \max(3K - 3, 1) \cdot q \lt 2^{64}$).
    pub fn lazy(&self) -> Option<LazyMontgomery<K>> {
        self.lazy.then_some(LazyMontgomery(*self))
    }

    /// Adds `p` times $e\_s$ for $1 \le s \lt 2K$: to coordinate $s$ below $K$, nothing at $K$
    /// ($e\_K = 0$), and minus `p` to coordinate $2K - s$ above ($e\_s = -e\_{2K-s}$).
    #[inline(always)]
    fn place(acc: &mut [u128; K], s: usize, p: u128) {
        if s < K {
            acc[s] += p;
        } else if s > K {
            acc[2 * K - s] -= p;
        }
    }
}

impl<const K: usize> Arith<K> for Montgomery<K> {
    fn enter(&self, x: &Ext<K>) -> Ext<K> {
        Ext(x.0.map(|c| self.enter_base(c)))
    }

    fn enter_base(&self, c: u64) -> u64 {
        self.redc(u128::from(self.reduce(c)) * u128::from(self.r2))
    }

    fn leave(&self, x: &Ext<K>) -> Ext<K> {
        Ext(x.0.map(|c| self.redc(u128::from(self.reduce(c)))))
    }

    #[inline(always)]
    fn mul(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        let sums = self.sums(x, y);
        Ext(core::array::from_fn(|m| self.redc(sums[m])))
    }

    fn scale_out(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        let c = u128::from(self.reduce(c));
        Ext(x.0.map(|v| self.redc(u128::from(v) * c)))
    }

    #[inline(always)]
    fn add(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        Ext(core::array::from_fn(|m| {
            let s = x.0[m] + y.0[m];
            if s >= self.q { s - self.q } else { s }
        }))
    }

    #[inline(always)]
    fn sub(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        Ext(core::array::from_fn(|m| {
            let (a, b) = (x.0[m], y.0[m]);
            if a >= b { a - b } else { a + (self.q - b) }
        }))
    }

    #[inline(always)]
    fn sub_base(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        let mut out = *x;
        let a = out.0[0];
        out.0[0] = if a >= c { a - c } else { a + (self.q - c) };
        out
    }

    #[inline(always)]
    fn mul_wide(&self, wide: &mut [u128; K], x: &Ext<K>, y: &Ext<K>) {
        for (w, s) in wide.iter_mut().zip(self.sums(x, y)) {
            *w += s;
        }
    }

    /// $x\_m c \lt q^2$ per coordinate, within the bound of a product: REDC of the sum is the
    /// sum of [`Arith::scale_out`]'s results.
    #[inline(always)]
    fn scale_wide(&self, wide: &mut [u128; K], x: &Ext<K>, c: u64) {
        let c = u128::from(self.reduce(c));
        for (w, v) in wide.iter_mut().zip(x.0) {
            *w += u128::from(v) * c;
        }
    }

    /// REDC of each sum: below $q 2^{64}$ for at most [`Arith::wide_capacity`] products, and
    /// $\sum\_i T\_i R^{-1} \equiv \sum\_i \mathrm{REDC}(T\_i) \pmod q$, so the canonical
    /// sum of the reduced products.
    #[inline(always)]
    fn reduce_wide(&self, wide: &[u128; K]) -> Ext<K> {
        Ext(core::array::from_fn(|m| self.redc(wide[m])))
    }

    /// $\lfloor (q 2^{64} - 1) / ((3K - 3) q^2) \rfloor$ (with $\max(3K - 3, 1)$): the products
    /// whose sums stay below REDC's bound.
    fn wide_capacity(&self) -> usize {
        let units = (3 * K as u128 - 3).max(1);
        let q = u128::from(self.q);
        let bound = (q << 64) - 1;
        usize::try_from(bound / (units * q * q))
            .unwrap_or(usize::MAX)
            .max(1)
    }
}

/// [`Montgomery`] with the lazy representation ([`Arith::mul_lazy`]), for the moduli that admit it
/// ($4 \max(3K - 3, 1) \cdot q \lt 2^{64}$, [`Montgomery::lazy`]): the same working
/// representation and operations, and the lazy ones of [`Montgomery`]'s documentation. A type
/// apart, so that a loop of lazy operations has no test of the modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LazyMontgomery<const K: usize>(Montgomery<K>);

impl<const K: usize> Arith<K> for LazyMontgomery<K> {
    #[inline(always)]
    fn enter(&self, x: &Ext<K>) -> Ext<K> {
        self.0.enter(x)
    }

    #[inline(always)]
    fn enter_base(&self, c: u64) -> u64 {
        self.0.enter_base(c)
    }

    #[inline(always)]
    fn leave(&self, x: &Ext<K>) -> Ext<K> {
        self.0.leave(x)
    }

    #[inline(always)]
    fn mul(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        self.0.mul(x, y)
    }

    #[inline(always)]
    fn scale_out(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        self.0.scale_out(x, c)
    }

    #[inline(always)]
    fn add(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        self.0.add(x, y)
    }

    #[inline(always)]
    fn sub(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        self.0.sub(x, y)
    }

    #[inline(always)]
    fn sub_base(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        self.0.sub_base(x, c)
    }

    #[inline(always)]
    fn mul_wide(&self, wide: &mut [u128; K], x: &Ext<K>, y: &Ext<K>) {
        self.0.mul_wide(wide, x, y);
    }

    #[inline(always)]
    fn scale_wide(&self, wide: &mut [u128; K], x: &Ext<K>, c: u64) {
        self.0.scale_wide(wide, x, c);
    }

    #[inline(always)]
    fn reduce_wide(&self, wide: &[u128; K]) -> Ext<K> {
        self.0.reduce_wide(wide)
    }

    fn wide_capacity(&self) -> usize {
        self.0.wide_capacity()
    }

    /// The lazy form of [`Montgomery`]'s documentation.
    #[inline(always)]
    fn mul_lazy(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        let sums = Montgomery::<K>::sums_from(self.0.lazy_offset, x, y);
        Ext(core::array::from_fn(|m| self.0.redc_lazy(sums[m])))
    }

    /// $v c \lt 2q^2 \lt q 2^{64}$, so REDC without its final subtraction is below $2q$.
    #[inline(always)]
    fn scale_out_lazy(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        let c = u128::from(self.0.reduce(c));
        Ext(x.0.map(|v| self.0.redc_lazy(u128::from(v) * c)))
    }

    #[inline(always)]
    fn sub_lazy(&self, x: &Ext<K>, y: &Ext<K>) -> Ext<K> {
        let two_q = 2 * self.0.q;
        Ext(core::array::from_fn(|m| {
            let (a, b) = (x.0[m], y.0[m]);
            if a >= b { a - b } else { a + (two_q - b) }
        }))
    }

    #[inline(always)]
    fn sub_base_lazy(&self, x: &Ext<K>, c: u64) -> Ext<K> {
        let mut out = *x;
        let a = out.0[0];
        out.0[0] = if a >= c {
            a - c
        } else {
            a + (2 * self.0.q - c)
        };
        out
    }

    #[inline(always)]
    fn settle(&self, x: &Ext<K>) -> Ext<K> {
        Ext(x.0.map(|v| if v >= self.0.q { v - self.0.q } else { v }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::zq::is_prime;

    /// The largest prime p = 5 mod 8 below `x`.
    fn prime_below(x: u64) -> u64 {
        let mut p = x - (x % 8) + 5;
        while p >= x || !is_prime(p) {
            p -= 8;
        }
        p
    }

    struct SplitMix(u64);
    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    /// Every operation against `Fqk` on random and boundary operands (0, 1, q - 1, (q - 1)/2),
    /// for every K at the toy moduli, at 2^37 and at the largest admissible prime for K.
    fn against_fqk<const K: usize>() {
        let bound = (1u128 << 64) / (3 * K as u128 - 3).max(1);
        let largest = prime_below(u64::try_from(bound.min(1 << 63)).unwrap());
        assert!(Montgomery::<K>::new(largest).is_some());
        let mut rng = SplitMix(K as u64);
        for q in [8388637u64, 33554501, 134217757, 137438953501, largest] {
            let f = Fqk::<K>::new(q).unwrap();
            let mt = Montgomery::<K>::new(q).unwrap();
            let special = [0, 1, q - 1, (q - 1) / 2, q / 3];
            let sample = |rng: &mut SplitMix, i: usize| -> Ext<K> {
                Ext(core::array::from_fn(|c| {
                    if i.is_multiple_of(3) {
                        special[(i / 3 + c) % special.len()]
                    } else {
                        rng.next() % q
                    }
                }))
            };
            for i in 0..600 {
                let (x, y) = (sample(&mut rng, i), sample(&mut rng, i + 1));
                let (mx, my) = (mt.enter(&x), mt.enter(&y));
                assert_eq!(mt.leave(&mx), x, "round trip, q = {q}");
                assert_eq!(
                    mt.leave(&mt.mul(&mx, &my)),
                    f.mul(&x, &y),
                    "mont x mont, q = {q}"
                );
                assert_eq!(mt.mul(&mx, &y), f.mul(&x, &y), "mont x canonical, q = {q}");
                assert_eq!(mt.leave(&mt.add(&mx, &my)), f.add(&x, &y));
                assert_eq!(mt.leave(&mt.sub(&mx, &my)), f.sub(&x, &y));
                let c = special[i % special.len()];
                assert_eq!(mt.scale_out(&mx, c), f.scale(&x, c));
                assert_eq!(
                    mt.leave(&mt.sub_base(&mx, mt.enter_base(c))),
                    f.sub(&x, &f.from_base(c))
                );
                assert_eq!(Arith::sub_base(&f, &x, c), f.sub(&x, &f.from_base(c)));
                // The identity representation is the plain field.
                assert_eq!(Arith::mul(&f, &x, &y), f.mul(&x, &y));
            }
        }
        // Moduli beyond the lazy-reduction bound, and even moduli, are refused.
        if K > 1 {
            assert!(Montgomery::<K>::new(prime_below(1 << 63)).is_none());
        }
        assert!(Montgomery::<K>::new(1 << 20).is_none());
    }

    /// Sums of products reduced once (`mul_wide`, `reduce_wide`) against the reduced products added
    /// one by one, for both arithmetics, every K, up to the capacity, with operands at q - 1 to
    /// reach Montgomery's bound.
    fn wide_sums<const K: usize>() {
        let mut rng = SplitMix(153 + K as u64);
        let bound = (1u128 << 64) / (3 * K as u128 - 3).max(1);
        for q in [
            8388637u64,
            15395032342003157,
            prime_below(u64::try_from(bound.min(1 << 63)).unwrap()),
        ] {
            let f = Fqk::<K>::new(q).unwrap();
            let mt = Montgomery::<K>::new(q).unwrap();
            let cap = mt.wide_capacity();
            for count in [1usize, 2, 3, 300, 5000].map(|c| c.min(cap)) {
                let top = |i: usize| i.is_multiple_of(2);
                let xs: Vec<Ext<K>> = (0..count)
                    .map(|i| {
                        Ext(core::array::from_fn(|_| {
                            if top(i) { q - 1 } else { rng.next() % q }
                        }))
                    })
                    .collect();
                let ys: Vec<Ext<K>> = (0..count)
                    .map(|i| {
                        Ext(core::array::from_fn(|_| {
                            if top(i) { q - 1 } else { rng.next() % q }
                        }))
                    })
                    .collect();
                // Montgomery: phi(x) phi(y), and phi(x) y.
                let (mx, my): (Vec<_>, Vec<_>) = (
                    xs.iter().map(|x| mt.enter(x)).collect(),
                    ys.iter().map(|y| mt.enter(y)).collect(),
                );
                for (a, b) in [(&mx, &my), (&mx, &ys)] {
                    let mut wide = [0u128; K];
                    let mut sum = Ext([0u64; K]);
                    for (x, y) in a.iter().zip(b.iter()) {
                        mt.mul_wide(&mut wide, x, y);
                        sum = mt.add(&sum, &mt.mul(x, y));
                    }
                    assert_eq!(
                        mt.reduce_wide(&wide),
                        sum,
                        "q = {q}, K = {K}, {count} products"
                    );
                }
                // Canonical.
                let mut wide = [0u128; K];
                let mut sum = f.zero();
                for (x, y) in xs.iter().zip(&ys) {
                    Arith::mul_wide(&f, &mut wide, x, y);
                    sum = f.add(&sum, &f.mul(x, y));
                }
                assert_eq!(Arith::reduce_wide(&f, &wide), sum, "canonical, q = {q}");
                // Products by base-field constants (q - 1 at the top), in both arithmetics.
                let cs: Vec<u64> = ys.iter().map(|y| y.0[0]).collect();
                for (wide_sum, sum) in [
                    {
                        let mut wide = [0u128; K];
                        let mut sum = Ext([0u64; K]);
                        for (x, c) in mx.iter().zip(&cs) {
                            mt.scale_wide(&mut wide, x, *c);
                            sum = mt.add(&sum, &mt.scale_out(x, *c));
                        }
                        (mt.reduce_wide(&wide), sum)
                    },
                    {
                        let mut wide = [0u128; K];
                        let mut sum = f.zero();
                        for (x, c) in xs.iter().zip(&cs) {
                            Arith::scale_wide(&f, &mut wide, x, *c);
                            sum = f.add(&sum, &f.scale(x, *c));
                        }
                        (Arith::reduce_wide(&f, &wide), sum)
                    },
                ] {
                    assert_eq!(wide_sum, sum, "scaled, q = {q}, K = {K}, {count} products");
                }
            }
        }
    }

    #[test]
    fn sums_reduced_once_are_the_sums_of_the_products() {
        wide_sums::<1>();
        wide_sums::<2>();
        wide_sums::<4>();
        wide_sums::<8>();
    }

    #[test]
    fn montgomery_matches_the_canonical_field() {
        against_fqk::<1>();
        against_fqk::<2>();
        against_fqk::<4>();
        against_fqk::<8>();
    }

    /// The lazy operations on operands below 2q (each coordinate its canonical value or that plus
    /// q, all of them lifted every fourth time, with the boundary values 0, 1, q - 1, (q - 1)/2,
    /// so 2q - 1 too) against the canonical ones: lazy results, below 2q, that settle to them,
    /// also along a chain of products. At the toy and secure moduli and at the largest prime of
    /// the lazy form; the largest of Montgomery's has none. The defaults of [`Montgomery`] and
    /// [`Fqk`] are their canonical operations.
    fn lazy_against_canonical<const K: usize>() {
        let units = (3 * K as u128 - 3).max(1);
        let below = |bound: u128| prime_below(u64::try_from(bound.min(1 << 63)).unwrap());
        let (lazy_largest, largest) = (below((1 << 64) / (4 * units)), below((1 << 64) / units));
        let mut rng = SplitMix(400 + K as u64);
        for q in [
            8388637u64,
            15395032342003157,
            18211211930825437,
            lazy_largest,
            largest,
        ] {
            let f = Fqk::<K>::new(q).unwrap();
            let mt = Montgomery::<K>::new(q).unwrap();
            let lm = mt.lazy();
            assert_eq!(lm.is_some(), 4 * units * u128::from(q) < 1 << 64, "q = {q}");
            let special = [0, 1, q - 1, (q - 1) / 2];
            let sample = |rng: &mut SplitMix, i: usize| -> Ext<K> {
                Ext(core::array::from_fn(|c| {
                    if i.is_multiple_of(3) {
                        special[(i / 3 + c) % special.len()]
                    } else {
                        rng.next() % q
                    }
                }))
            };
            let lift = |rng: &mut SplitMix, x: &Ext<K>, i: usize| -> Ext<K> {
                Ext(x.0.map(|v| {
                    if i.is_multiple_of(4) || rng.next() & 1 == 1 {
                        v + q
                    } else {
                        v
                    }
                }))
            };
            let below_top = |z: &Ext<K>| z.0.iter().all(|&v| v < 2 * q);
            let mut chain = (mt.enter(&f.one()), mt.enter(&f.one()));
            for i in 0..600 {
                let (x, y) = (sample(&mut rng, i), sample(&mut rng, i + 1));
                let c = special[i % special.len()];
                // Without the lazy representation, the lazy operations are the canonical ones.
                assert_eq!(Arith::mul_lazy(&f, &x, &y), f.mul(&x, &y));
                assert_eq!(Arith::scale_out_lazy(&f, &x, c), f.scale(&x, c));
                assert_eq!(Arith::sub_lazy(&f, &x, &y), f.sub(&x, &y));
                assert_eq!(Arith::settle(&f, &x), x);
                assert_eq!(Arith::mul_lazy(&mt, &x, &y), mt.mul(&x, &y));
                assert_eq!(Arith::sub_base_lazy(&mt, &x, c), mt.sub_base(&x, c));
                assert_eq!(Arith::settle(&mt, &x), x);
                let Some(lm) = lm else { continue };
                assert_eq!(lm.mul(&x, &y), mt.mul(&x, &y), "q = {q}");
                let (xl, yl) = (lift(&mut rng, &x, i), lift(&mut rng, &y, i));
                assert_eq!(lm.settle(&xl), x, "q = {q}");
                for (lazy_value, canonical, what) in [
                    (lm.mul_lazy(&xl, &yl), mt.mul(&x, &y), "product"),
                    (lm.scale_out_lazy(&xl, c), mt.scale_out(&x, c), "scale"),
                    (lm.sub_lazy(&xl, &yl), mt.sub(&x, &y), "difference"),
                    (
                        lm.sub_base_lazy(&xl, c),
                        mt.sub_base(&x, c),
                        "base difference",
                    ),
                ] {
                    assert!(below_top(&lazy_value), "{what}, q = {q}");
                    assert_eq!(lm.settle(&lazy_value), canonical, "{what}, q = {q}");
                }
                chain = (lm.mul_lazy(&chain.0, &xl), mt.mul(&chain.1, &x));
                assert!(below_top(&chain.0), "chain, q = {q}");
                assert_eq!(lm.settle(&chain.0), chain.1, "chain, q = {q}");
            }
        }
    }

    #[test]
    fn lazy_operations_settle_to_the_canonical_ones() {
        lazy_against_canonical::<1>();
        lazy_against_canonical::<2>();
        lazy_against_canonical::<4>();
        lazy_against_canonical::<8>();
    }
}
