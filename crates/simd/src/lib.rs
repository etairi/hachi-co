//! The only `unsafe` code of Hachi-Co: vector kernels for instruction sets beyond the x86-64
//! baseline, which the other crates call through the safe functions here. A kernel runs on
//! processors that have its instructions, chosen once per process at run time, and returns exactly
//! what the portable code returns (the tests compare them), so proofs do not depend on the
//! processor. Setting the environment variable `HACHI_CO_SCALAR`, to any value, keeps the portable
//! code everywhere. The approach is jali's (`src/simd`), and the kernels are ntru-trapdoor's.
//!
//! - [`keccak_f1600_one`]: Keccak-f\[1600\] on one state, as one of four in the AVX-512VL
//!   four-state kernel (the other three idle), which is faster than the scalar code there.
//! - [`keccak_f1600_many`]: Keccak-f\[1600\] on several states, eight at a time with AVX-512F,
//!   four with AVX-512VL or AVX2, one at a time otherwise.
//! - [`Shake128`] and [`Shake128Reader`]: SHAKE128 of one message on [`keccak_f1600_one`], for the
//!   transcript and the streams of the PRG.
//! - [`Shake128Lanes`]: SHAKE128 of several messages of the same length in lockstep, for the
//!   public matrices, whose entries each read their own stream.
//! - [`keep_below`]: the words of a SHAKE128 block that a rejection sampler keeps, in order, with
//!   AVX-512F eight at a time and compressed, one by one otherwise.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

#[cfg(target_arch = "x86_64")]
#[macro_use]
mod keccak_lanes;
#[cfg(target_arch = "x86_64")]
mod keccak_x86;
#[cfg(target_arch = "x86_64")]
mod select_x86;
mod shake;

pub use shake::{Shake128, Shake128Lanes, Shake128Reader};

use std::sync::OnceLock;

/// The round constants of Keccak-f\[1600\] (FIPS 202), round 0 first.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// The kernels a process uses, decided once ([`kernels`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernels {
    /// Eight states at once with AVX-512F.
    pub x8_avx512: bool,
    /// Four states at once with AVX-512VL on 256-bit registers.
    pub x4_avx512: bool,
    /// Four states at once with AVX2.
    pub x4_avx2: bool,
    /// The kept words of a block ([`keep_below`]) with AVX-512F.
    pub keep_avx512: bool,
}

impl Kernels {
    /// No kernel: the portable code everywhere.
    pub const PORTABLE: Self = Self {
        x8_avx512: false,
        x4_avx512: false,
        x4_avx2: false,
        keep_avx512: false,
    };
}

/// Whether `HACHI_CO_SCALAR` is set, read once per process.
fn scalar_forced() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("HACHI_CO_SCALAR").is_some())
}

/// The kernels of this process: those whose instructions the processor has, none if
/// `HACHI_CO_SCALAR` is set. Decided once per process.
pub fn kernels() -> Kernels {
    static ON: OnceLock<Kernels> = OnceLock::new();
    *ON.get_or_init(|| {
        if scalar_forced() {
            return Kernels::PORTABLE;
        }
        detected()
    })
}

#[cfg(target_arch = "x86_64")]
fn detected() -> Kernels {
    let avx512f = std::is_x86_feature_detected!("avx512f");
    Kernels {
        x8_avx512: avx512f,
        x4_avx512: avx512f && std::is_x86_feature_detected!("avx512vl"),
        x4_avx2: std::is_x86_feature_detected!("avx2"),
        keep_avx512: avx512f,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detected() -> Kernels {
    Kernels::PORTABLE
}

/// Keccak-f\[1600\] on one state, the portable permutation of the `keccak` crate.
#[inline]
fn f1600_portable(state: &mut [u64; 25]) {
    keccak::Keccak::new().with_f1600(|f| f(state));
}

/// Keccak-f\[1600\] (FIPS 202) on one state: with the AVX-512VL four-state kernel of [`kernels`],
/// the state as the first of four (the others zero, their results dropped), else the portable
/// permutation. The same state either way. On an EPYC Genoa one state takes 281 ns this way against
/// 540 ns for the portable code; on an EPYC Milan, which has only the AVX2 kernel, 872 ns against
/// 327 ns, so AVX2 keeps the portable code for one state (measured 2026-12-02, `timings`).
#[inline]
pub fn keccak_f1600_one(state: &mut [u64; 25]) {
    keccak_f1600_one_with(kernels(), state);
}

/// [`keccak_f1600_one`] with the given kernels, those the processor has among them (for the
/// tests).
#[inline]
pub fn keccak_f1600_one_with(use_kernels: Kernels, state: &mut [u64; 25]) {
    let have = kernels_present(use_kernels);
    #[cfg(target_arch = "x86_64")]
    if have.x4_avx512 {
        let mut four = [*state, [0; 25], [0; 25], [0; 25]];
        // SAFETY: the processor has AVX-512F and AVX-512VL (`kernels_present`), and the kernel
        // reads and writes only the four states of `four`.
        unsafe { keccak_x86::keccak_f1600_x4_avx512(&mut four) };
        *state = four[0];
        return;
    }
    let _ = have;
    f1600_portable(state);
}

/// Keccak-f\[1600\] (FIPS 202) on each of `states`, with the kernels of [`kernels`]: the same
/// states as the portable permutation applied to each.
pub fn keccak_f1600_many(states: &mut [[u64; 25]]) {
    keccak_f1600_with(kernels(), states);
}

/// [`keccak_f1600_many`] with the given kernels, those the processor has among them (for the
/// tests, which compare every choice).
pub fn keccak_f1600_with(use_kernels: Kernels, states: &mut [[u64; 25]]) {
    let have = kernels_present(use_kernels);
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut rest = states;
    #[cfg(target_arch = "x86_64")]
    {
        if have.x8_avx512 {
            let (groups, tail) = core::mem::take(&mut rest).as_chunks_mut::<8>();
            for group in groups {
                // SAFETY: the processor has AVX-512F (`kernels_present`), and the kernel reads and
                // writes only the eight states of `group`.
                unsafe { keccak_x86::keccak_f1600_x8_avx512(group) };
            }
            rest = tail;
        }
        if have.x4_avx512 || have.x4_avx2 {
            let (groups, tail) = core::mem::take(&mut rest).as_chunks_mut::<4>();
            for group in groups {
                if have.x4_avx512 {
                    // SAFETY: the processor has AVX-512F and AVX-512VL (`kernels_present`), and
                    // the kernel reads and writes only the four states of `group`.
                    unsafe { keccak_x86::keccak_f1600_x4_avx512(group) };
                } else {
                    // SAFETY: the processor has AVX2 (`kernels_present`), and the kernel reads and
                    // writes only the four states of `group`.
                    unsafe { keccak_x86::keccak_f1600_x4_avx2(group) };
                }
            }
            rest = tail;
        }
    }
    let _ = have;
    for state in rest {
        f1600_portable(state);
    }
}

/// The kernels of `wanted` that the processor has (and `HACHI_CO_SCALAR` allows).
fn kernels_present(wanted: Kernels) -> Kernels {
    let have = kernels();
    Kernels {
        x8_avx512: wanted.x8_avx512 && have.x8_avx512,
        x4_avx512: wanted.x4_avx512 && have.x4_avx512,
        x4_avx2: wanted.x4_avx2 && have.x4_avx2,
        keep_avx512: wanted.keep_avx512 && have.keep_avx512,
    }
}

/// The words of a SHAKE128 block (168 bytes, 21 little-endian 64-bit words) that a rejection
/// sampler keeps, in order: each word ANDed with `mask` and kept if below `q`. The kept words are
/// written to the start of `out` (the words after them are unspecified), and their number and
/// their bits (bit $j$ for word $j$) are returned. With the AVX-512F kernel of [`kernels`] the
/// words are compared eight at a time and compressed, otherwise one by one: the same output.
#[inline]
pub fn keep_below(block: &[u8; 168], mask: u64, q: u64, out: &mut [u64; 24]) -> (usize, u32) {
    keep_below_with(kernels(), block, mask, q, out)
}

/// [`keep_below`] with the given kernels, those the processor has among them (for the tests).
#[inline]
pub fn keep_below_with(
    use_kernels: Kernels,
    block: &[u8; 168],
    mask: u64,
    q: u64,
    out: &mut [u64; 24],
) -> (usize, u32) {
    #[cfg(target_arch = "x86_64")]
    if use_kernels.keep_avx512 && kernels().keep_avx512 {
        // SAFETY: the processor has AVX-512F (`kernels`), and the kernel reads only the block and
        // writes only `out`.
        return unsafe { select_x86::keep_below_avx512(block, mask, q, out) };
    }
    let _ = use_kernels;
    let mut count = 0;
    let mut bits = 0u32;
    for (j, word) in block.as_chunks::<8>().0.iter().enumerate() {
        let w = u64::from_le_bytes(*word) & mask;
        if w < q {
            out[count] = w;
            count += 1;
            bits |= 1 << j;
        }
    }
    (count, bits)
}

#[cfg(test)]
mod tests;
