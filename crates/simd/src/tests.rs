//! Every kernel against the portable code (the `keccak` crate's permutation): one state, and 0 to 21
//! random states, under each choice of kernels (so the groups of eight, of four and the rest all
//! occur); SHAKE128 in lockstep and in pieces against the `shake` crate's readers, for messages of
//! every length class around the rate and up to 40 blocks of output.

use super::*;
use ::shake::{ExtendableOutput, Update, XofReader};

/// SplitMix64, for reproducible random words.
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

/// Every subset of the kernels.
fn choices() -> Vec<Kernels> {
    (0..16u8)
        .map(|m| Kernels {
            x8_avx512: m & 1 != 0,
            x4_avx512: m & 2 != 0,
            x4_avx2: m & 4 != 0,
            keep_avx512: m & 8 != 0,
        })
        .collect()
}

#[test]
fn every_kernel_permutes_as_the_portable_code() {
    let mut rng = SplitMix(1);
    for count in 0..=21usize {
        let states: Vec<[u64; 25]> = (0..count)
            .map(|_| core::array::from_fn(|_| rng.next()))
            .collect();
        let mut want = states.clone();
        for s in &mut want {
            f1600_portable(s);
        }
        for (k, state) in states.iter().enumerate() {
            for choice in choices() {
                let mut one = *state;
                keccak_f1600_one_with(choice, &mut one);
                assert_eq!(one, want[k], "one state, state {k}, {choice:?}");
            }
            let mut one = *state;
            keccak_f1600_one(&mut one);
            assert_eq!(one, want[k], "one state, state {k}, {:?}", kernels());
        }
        for choice in choices() {
            let mut got = states.clone();
            keccak_f1600_with(choice, &mut got);
            assert_eq!(got, want, "{count} states, {choice:?}");
        }
        let mut got = states.clone();
        keccak_f1600_many(&mut got);
        assert_eq!(got, want, "{count} states, {:?}", kernels());
    }
}

#[test]
fn the_portable_permutation_is_keccak() {
    // The zero state after one permutation (the first lanes of the known-answer value of
    // Keccak-f[1600] on the zero state, as XKCP lists it).
    let mut state = [0u64; 25];
    f1600_portable(&mut state);
    assert_eq!(state[0], 0xf125_8f79_40e1_dde7);
    assert_eq!(state[1], 0x84d5_ccf9_33c0_478a);
}

#[test]
fn shake_in_lockstep_reads_the_streams_of_the_messages() {
    let mut rng = SplitMix(2);
    for len in [
        0usize, 1, 7, 8, 100, 135, 166, 167, 168, 169, 200, 335, 336, 337, 600,
    ] {
        for lanes in [0usize, 1, 2, 3, 4, 5, 8, 9, 13] {
            let messages: Vec<Vec<u8>> = (0..lanes)
                .map(|_| (0..len).map(|_| rng.next() as u8).collect())
                .collect();
            let refs: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
            let blocks = if len == 100 { 40 } else { 3 };
            let mut readers: Vec<_> = messages
                .iter()
                .map(|m| {
                    let mut h = ::shake::Shake128::default();
                    h.update(m);
                    h.finalize_xof()
                })
                .collect();
            let mut want = vec![vec![[0u8; RATE_BYTES]; blocks]; lanes];
            for (reader, out) in readers.iter_mut().zip(&mut want) {
                for block in out.iter_mut() {
                    reader.read(block);
                }
            }
            for choice in choices().into_iter().chain([kernels()]) {
                let mut lockstep = Shake128Lanes::with_kernels(choice, &refs);
                assert_eq!(lockstep.lanes(), lanes);
                let mut out = vec![[0u8; RATE_BYTES]; lanes];
                let mut got = vec![Vec::with_capacity(blocks); lanes];
                for _ in 0..blocks {
                    lockstep.squeeze(&mut out);
                    for (lane, block) in got.iter_mut().zip(&out) {
                        lane.push(*block);
                    }
                }
                assert_eq!(got, want, "length {len}, {lanes} lanes, {choice:?}");
            }
        }
    }
}

const RATE_BYTES: usize = Shake128Lanes::RATE;

#[test]
fn shake_in_pieces_is_shake() {
    // Messages of up to three blocks absorbed in pieces of pseudo-random sizes (empty pieces
    // included), and the output read in pieces of up to two blocks, against the `shake` crate.
    let mut rng = SplitMix(4);
    for len in [0usize, 1, 100, 167, 168, 169, 335, 336, 504, 600] {
        for _ in 0..6 {
            let message: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            let mut want = vec![0u8; 700];
            let mut h = Shake128::default();
            let mut reference = ::shake::Shake128::default();
            reference.update(&message);
            reference.finalize_xof().read(&mut want);
            let mut at = 0;
            while at < len {
                let piece = (rng.next() as usize % 200).min(len - at);
                h.update(&message[at..at + piece]);
                at += piece;
            }
            h.update(&[]);
            let mut reader = h.finalize_xof();
            let mut got = vec![0u8; 700];
            let mut at = 0;
            while at < got.len() {
                let piece = (rng.next() as usize % 340).min(got.len() - at);
                reader.read(&mut got[at..at + piece]);
                at += piece;
            }
            assert_eq!(got, want, "length {len}");
        }
    }
}

#[test]
fn the_kept_words_are_the_portable_ones() {
    // Random blocks, and blocks of all ones and all zeros, at moduli that keep from about half
    // to all of the words (q = 2 to 2^64 - 1, with q's mask): every kernel choice against the
    // portable selection, the kept words in order, their number and their bits.
    let mut rng = SplitMix(6);
    let moduli = [
        2u64,
        3,
        (1 << 40) + 1,
        10_916_536_653_611_741,
        93_266_870_910_952_069,
        18_211_211_930_825_437,
        (1 << 63) + 25,
        u64::MAX,
    ];
    for q in moduli {
        let mask = u64::MAX >> (q - 1).leading_zeros();
        for trial in 0..200 {
            let block: [u8; 168] = match trial {
                0 => [0xFF; 168],
                1 => [0; 168],
                _ => core::array::from_fn(|_| rng.next() as u8),
            };
            let mut want = [0u64; 24];
            let (count, bits) = keep_below_with(Kernels::PORTABLE, &block, mask, q, &mut want);
            for choice in choices().into_iter().chain([kernels()]) {
                let mut got = [0u64; 24];
                let (c, b) = keep_below_with(choice, &block, mask, q, &mut got);
                assert_eq!((c, b), (count, bits), "q = {q}, trial {trial}, {choice:?}");
                assert_eq!(
                    got[..c],
                    want[..count],
                    "q = {q}, trial {trial}, {choice:?}"
                );
            }
        }
    }
}

#[test]
#[should_panic(expected = "differ in length")]
fn messages_of_different_lengths_are_refused() {
    let _ = Shake128Lanes::new(&[b"ab".as_slice(), b"abc".as_slice()]);
}

/// The time per state of each kernel choice that the processor has, one thread, best of 7 over
/// 2^14 states. Run with
/// `cargo test --release -p hachi-co-simd --lib timings -- --ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn timings() {
    let mut rng = SplitMix(3);
    let mut states: Vec<[u64; 25]> = (0..1 << 14)
        .map(|_| core::array::from_fn(|_| rng.next()))
        .collect();
    let only = |x8_avx512, x4_avx512, x4_avx2| Kernels {
        x8_avx512,
        x4_avx512,
        x4_avx2,
        keep_avx512: false,
    };
    let best_of = |f: &mut dyn FnMut(&mut [u64; 25])| {
        let mut state = states[0];
        let mut best = f64::MAX;
        for _ in 0..7 {
            let start = std::time::Instant::now();
            for _ in 0..1 << 14 {
                f(&mut state);
            }
            best = best.min(start.elapsed().as_secs_f64());
        }
        best * 1e9 / f64::from(1 << 14)
    };
    println!(
        "one state, portable: {:.1} ns",
        best_of(&mut f1600_portable)
    );
    println!(
        "one state, {:?}: {:.1} ns",
        kernels(),
        best_of(&mut |s: &mut [u64; 25]| keccak_f1600_one(s))
    );
    for (name, choice) in [
        ("portable", Kernels::PORTABLE),
        ("x4 AVX2", only(false, false, true)),
        ("x4 AVX-512VL", only(false, true, false)),
        ("x8 AVX-512F", only(true, false, false)),
    ] {
        if kernels_present(choice) != choice {
            println!("{name}: not on this processor");
            continue;
        }
        let mut best = f64::MAX;
        for _ in 0..7 {
            let start = std::time::Instant::now();
            keccak_f1600_with(choice, &mut states);
            best = best.min(start.elapsed().as_secs_f64());
        }
        println!(
            "{name}: {:.1} ns per state",
            best * 1e9 / states.len() as f64
        );
    }
}
