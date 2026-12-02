//! Keccak-f\[1600\] kernels for x86-64. Each returns, for each of its states, what the portable
//! permutation (the `keccak` crate's) returns; the tests compare them.
//!
//! Ported from ntru-trapdoor (MIT): `src/simd/keccak_x86.rs`, its multi-state kernels unchanged
//! but for the paths. (Its single-state AVX-512 kernel took 382 ns per permutation on an EPYC
//! Genoa, against about 254 ns for one state in the four-state kernel, so it is not ported.)
//!
//! - `keccak_f1600_x4_avx2`, `keccak_f1600_x4_avx512` (AVX-512VL on 256-bit registers) and
//!   `keccak_f1600_x8_avx512` (512-bit registers): one state per 64-bit element
//!   (`keccak_lanes`), the states transposed in and out with 128-bit loads, stores and
//!   interleaves.
use core::arch::x86_64::*;

/// Lanes `j` and `j + 1` of a state.
#[inline]
fn load2(s: &[u64; 25], j: usize) -> __m128i {
    let c = &s[j..j + 2];
    // SAFETY: `c` is two lanes, 16 bytes. The load is unaligned, and SSE2 is part of the x86-64
    // baseline.
    unsafe { _mm_loadu_si128(c.as_ptr().cast()) }
}

/// Writes lanes `j` and `j + 1` of a state.
#[inline]
fn store2(s: &mut [u64; 25], j: usize, x: __m128i) {
    let c = &mut s[j..j + 2];
    // SAFETY: as in `load2`.
    unsafe { _mm_storeu_si128(c.as_mut_ptr().cast(), x) }
}

/// Four states transposed: element k of `a[i]` is lane i of state k.
#[target_feature(enable = "avx2")]
#[inline]
fn load_x4(s: &[[u64; 25]; 4]) -> [__m256i; 25] {
    let mut a = [_mm256_setzero_si256(); 25];
    for i in 0..12 {
        let j = 2 * i;
        // Lanes j and j + 1 of states 0 and 2, then of states 1 and 3.
        let e = _mm256_castsi128_si256(load2(&s[0], j));
        let e = _mm256_inserti128_si256::<1>(e, load2(&s[2], j));
        let o = _mm256_castsi128_si256(load2(&s[1], j));
        let o = _mm256_inserti128_si256::<1>(o, load2(&s[3], j));
        a[j] = _mm256_unpacklo_epi64(e, o);
        a[j + 1] = _mm256_unpackhi_epi64(e, o);
    }
    a[24] = _mm256_set_epi64x(
        s[3][24] as i64,
        s[2][24] as i64,
        s[1][24] as i64,
        s[0][24] as i64,
    );
    a
}

/// The inverse of [`load_x4`].
#[target_feature(enable = "avx2")]
#[inline]
fn store_x4(s: &mut [[u64; 25]; 4], a: &[__m256i; 25]) {
    for i in 0..12 {
        let j = 2 * i;
        // Lanes j and j + 1 of states 0 and 2, then of states 1 and 3.
        let e = _mm256_unpacklo_epi64(a[j], a[j + 1]);
        let o = _mm256_unpackhi_epi64(a[j], a[j + 1]);
        store2(&mut s[0], j, _mm256_castsi256_si128(e));
        store2(&mut s[2], j, _mm256_extracti128_si256::<1>(e));
        store2(&mut s[1], j, _mm256_castsi256_si128(o));
        store2(&mut s[3], j, _mm256_extracti128_si256::<1>(o));
    }
    let mut t = [0u64; 4];
    // SAFETY: `t` is 32 bytes, and the store is unaligned.
    unsafe { _mm256_storeu_si256(t.as_mut_ptr().cast(), a[24]) };
    for (sk, tk) in s.iter_mut().zip(t) {
        sk[24] = tk;
    }
}

/// Four states with AVX2, which has no 64-bit rotation: two shifts and an OR, or a byte
/// shuffle for the offsets 8 and 56.
mod avx2 {
    use core::arch::x86_64::*;

    type V = __m256i;

    #[target_feature(enable = "avx2")]
    #[inline]
    fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
        let ab = _mm256_xor_si256(a, b);
        let cd = _mm256_xor_si256(c, d);
        _mm256_xor_si256(_mm256_xor_si256(ab, cd), e)
    }

    /// Rotation left by `R`, with `L = 64 - R`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn rol<const R: i32, const L: i32>(x: V) -> V {
        if R == 8 {
            let m = _mm256_setr_epi8(
                7, 0, 1, 2, 3, 4, 5, 6, 15, 8, 9, 10, 11, 12, 13, 14, 7, 0, 1, 2, 3, 4, 5, 6, 15,
                8, 9, 10, 11, 12, 13, 14,
            );
            _mm256_shuffle_epi8(x, m)
        } else if R == 56 {
            let m = _mm256_setr_epi8(
                1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8, 1, 2, 3, 4, 5, 6, 7, 0, 9,
                10, 11, 12, 13, 14, 15, 8,
            );
            _mm256_shuffle_epi8(x, m)
        } else {
            _mm256_or_si256(_mm256_slli_epi64::<R>(x), _mm256_srli_epi64::<L>(x))
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn theta_d(c: V, e: V) -> V {
        _mm256_xor_si256(c, rol::<1, 63>(e))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn theta_xor(a: V, d: V) -> V {
        _mm256_xor_si256(a, d)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn rho<const R: i32, const L: i32>(a: V, d: V) -> V {
        rol::<R, L>(_mm256_xor_si256(a, d))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn chi(a: V, b: V, c: V) -> V {
        _mm256_xor_si256(a, _mm256_andnot_si256(b, c))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn iota(a: V, rc: u64) -> V {
        _mm256_xor_si256(a, _mm256_set1_epi64x(rc as i64))
    }

    /// Keccak-f\[1600\] on four states.
    #[target_feature(enable = "avx2")]
    pub(crate) fn keccak_f1600_x4(states: &mut [[u64; 25]; 4]) {
        let mut a = super::load_x4(states);
        keccak_f1600_lanes!(a);
        super::store_x4(states, &a);
    }
}

pub(super) use avx2::keccak_f1600_x4 as keccak_f1600_x4_avx2;

/// Four states with AVX-512VL: 32 registers of 256 bits, `vprolq` for the rotations and
/// `vpternlogq` for θ's five-way XOR and for χ.
mod avx512vl {
    use core::arch::x86_64::*;

    type V = __m256i;

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
        let abc = _mm256_ternarylogic_epi64::<0x96>(a, b, c);
        _mm256_ternarylogic_epi64::<0x96>(abc, d, e)
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    fn theta_d(c: V, e: V) -> V {
        _mm256_xor_si256(c, _mm256_rol_epi64::<1>(e))
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    fn theta_xor(a: V, d: V) -> V {
        _mm256_xor_si256(a, d)
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    fn rho<const R: i32, const L: i32>(a: V, d: V) -> V {
        _mm256_rol_epi64::<R>(_mm256_xor_si256(a, d))
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    fn chi(a: V, b: V, c: V) -> V {
        _mm256_ternarylogic_epi64::<0xD2>(a, b, c)
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    fn iota(a: V, rc: u64) -> V {
        _mm256_xor_si256(a, _mm256_set1_epi64x(rc as i64))
    }

    /// Keccak-f\[1600\] on four states.
    #[target_feature(enable = "avx512f,avx512vl")]
    pub(crate) fn keccak_f1600_x4(states: &mut [[u64; 25]; 4]) {
        let mut a = super::load_x4(states);
        keccak_f1600_lanes!(a);
        super::store_x4(states, &a);
    }
}

pub(super) use avx512vl::keccak_f1600_x4 as keccak_f1600_x4_avx512;

/// Four 128-bit values as one 512-bit register, `x0` in the low bits.
#[target_feature(enable = "avx512f")]
#[inline]
fn join4(x0: __m128i, x1: __m128i, x2: __m128i, x3: __m128i) -> __m512i {
    let v = _mm512_castsi128_si512(x0);
    let v = _mm512_inserti32x4::<1>(v, x1);
    let v = _mm512_inserti32x4::<2>(v, x2);
    _mm512_inserti32x4::<3>(v, x3)
}

/// Eight states transposed: element k of `a[i]` is lane i of state k.
#[target_feature(enable = "avx512f")]
#[inline]
fn load_x8(s: &[[u64; 25]; 8]) -> [__m512i; 25] {
    let mut a = [_mm512_setzero_si512(); 25];
    for i in 0..12 {
        let j = 2 * i;
        // Lanes j and j + 1 of the even states, then of the odd states.
        let e = join4(
            load2(&s[0], j),
            load2(&s[2], j),
            load2(&s[4], j),
            load2(&s[6], j),
        );
        let o = join4(
            load2(&s[1], j),
            load2(&s[3], j),
            load2(&s[5], j),
            load2(&s[7], j),
        );
        a[j] = _mm512_unpacklo_epi64(e, o);
        a[j + 1] = _mm512_unpackhi_epi64(e, o);
    }
    a[24] = _mm512_setr_epi64(
        s[0][24] as i64,
        s[1][24] as i64,
        s[2][24] as i64,
        s[3][24] as i64,
        s[4][24] as i64,
        s[5][24] as i64,
        s[6][24] as i64,
        s[7][24] as i64,
    );
    a
}

/// The inverse of [`load_x8`].
#[target_feature(enable = "avx512f")]
#[inline]
fn store_x8(s: &mut [[u64; 25]; 8], a: &[__m512i; 25]) {
    for i in 0..12 {
        let j = 2 * i;
        // Lanes j and j + 1 of the even states, then of the odd states.
        let e = _mm512_unpacklo_epi64(a[j], a[j + 1]);
        let o = _mm512_unpackhi_epi64(a[j], a[j + 1]);
        store2(&mut s[0], j, _mm512_castsi512_si128(e));
        store2(&mut s[2], j, _mm512_extracti32x4_epi32::<1>(e));
        store2(&mut s[4], j, _mm512_extracti32x4_epi32::<2>(e));
        store2(&mut s[6], j, _mm512_extracti32x4_epi32::<3>(e));
        store2(&mut s[1], j, _mm512_castsi512_si128(o));
        store2(&mut s[3], j, _mm512_extracti32x4_epi32::<1>(o));
        store2(&mut s[5], j, _mm512_extracti32x4_epi32::<2>(o));
        store2(&mut s[7], j, _mm512_extracti32x4_epi32::<3>(o));
    }
    let mut t = [0u64; 8];
    // SAFETY: `t` is 64 bytes, and the store is unaligned.
    unsafe { _mm512_storeu_si512(t.as_mut_ptr().cast(), a[24]) };
    for (sk, tk) in s.iter_mut().zip(t) {
        sk[24] = tk;
    }
}

/// Eight states with AVX-512F: the primitives of `avx512vl` on 512-bit registers.
mod avx512 {
    use core::arch::x86_64::*;

    type V = __m512i;

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
        let abc = _mm512_ternarylogic_epi64::<0x96>(a, b, c);
        _mm512_ternarylogic_epi64::<0x96>(abc, d, e)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn theta_d(c: V, e: V) -> V {
        _mm512_xor_si512(c, _mm512_rol_epi64::<1>(e))
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn theta_xor(a: V, d: V) -> V {
        _mm512_xor_si512(a, d)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn rho<const R: i32, const L: i32>(a: V, d: V) -> V {
        _mm512_rol_epi64::<R>(_mm512_xor_si512(a, d))
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn chi(a: V, b: V, c: V) -> V {
        _mm512_ternarylogic_epi64::<0xD2>(a, b, c)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn iota(a: V, rc: u64) -> V {
        _mm512_xor_si512(a, _mm512_set1_epi64(rc as i64))
    }

    /// Keccak-f\[1600\] on eight states.
    #[target_feature(enable = "avx512f")]
    pub(crate) fn keccak_f1600_x8(states: &mut [[u64; 25]; 8]) {
        let mut a = super::load_x8(states);
        keccak_f1600_lanes!(a);
        super::store_x8(states, &a);
    }
}

pub(super) use avx512::keccak_f1600_x8 as keccak_f1600_x8_avx512;
