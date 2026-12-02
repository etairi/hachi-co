//! Seeded matrices: each entry comes from its own stream (row-major index), the values are
//! residues, and the seed and domain separate matrices. Byte-exact values are in `tests/kat.rs`.

use hachi_co_sampling::matrix::{expand, expand_columns, expand_entries, expand_entry};
use hachi_co_sampling::uniform::uniform_mod_q;
use hachi_co_sampling::{Error, ShakePrg};

const SEED: [u8; 32] = [0x42; 32];
const Q: u64 = 8388637; // toy-n1 modulus

#[test]
fn entries_are_independent_streams_in_row_major_order() {
    let (rows, cols, d) = (3, 4, 16);
    let m = expand(&SEED, b"A", rows, cols, d, Q).unwrap();
    assert_eq!(m.len(), rows);
    for (i, row) in m.iter().enumerate() {
        assert_eq!(row.len(), cols);
        for (j, entry) in row.iter().enumerate() {
            let index = (i * cols + j) as u64;
            assert_eq!(entry, &expand_entry(&SEED, b"A", index, d, Q).unwrap());
            let direct = uniform_mod_q(&mut ShakePrg::new(&SEED, b"A", index), Q, d).unwrap();
            assert_eq!(entry, &direct, "entry ({i}, {j})");
            assert_eq!(entry.len(), d);
            assert!(entry.iter().all(|x| *x < Q));
        }
    }
    // A sub-matrix with the same number of columns is a prefix of the rows.
    let top = expand(&SEED, b"A", 2, cols, d, Q).unwrap();
    assert_eq!(&m[..2], &top[..]);
}

#[test]
fn seed_and_domain_separate_matrices() {
    let a = expand(&SEED, b"A", 2, 2, 8, Q).unwrap();
    let b = expand(&SEED, b"B", 2, 2, 8, Q).unwrap();
    let a2 = expand(&[0x43; 32], b"A", 2, 2, 8, Q).unwrap();
    for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        assert_ne!(a[i][j], b[i][j], "domains A and B agree at ({i}, {j})");
        assert_ne!(a[i][j], a2[i][j], "seeds agree at ({i}, {j})");
    }
    // Distinct entries of one matrix differ (distinct indices).
    assert_ne!(a[0][1], a[1][0]);
}

#[test]
fn degenerate_shapes_and_errors() {
    assert_eq!(expand(&SEED, b"A", 0, 5, 16, Q), Ok(vec![]));
    assert_eq!(expand(&SEED, b"A", 2, 0, 16, Q), Ok(vec![vec![], vec![]]));
    assert_eq!(expand(&SEED, b"A", 1, 1, 0, Q), Ok(vec![vec![vec![]]]));
    assert_eq!(
        expand(&SEED, b"A", 1, 2, 3, 1),
        Ok(vec![vec![vec![0; 3]; 2]])
    );
    assert_eq!(expand(&SEED, b"A", 1, 1, 4, 0), Err(Error::EmptyRange));
    assert_eq!(expand(&SEED, b"A", 0, 0, 4, 0), Err(Error::EmptyRange));
    assert_eq!(expand_entry(&SEED, b"A", 0, 4, 0), Err(Error::EmptyRange));
    // The largest index is a valid stream.
    assert_eq!(expand_entry(&SEED, b"A", u64::MAX, 4, Q).unwrap().len(), 4);
}

#[test]
fn large_moduli_stay_in_range() {
    for q in [(1u64 << 61) - 1, (1 << 63) - 25, u64::MAX] {
        let m = expand(&SEED, b"wide", 2, 2, 64, q).unwrap();
        assert!(m.iter().flatten().flatten().all(|x| *x < q), "q = {q}");
    }
}

#[test]
fn entries_in_lockstep_are_the_entries() {
    // `expand_entries` (eight streams squeezed at once, each sampled on its own) against
    // `expand_entry` one by one: groups of eight and partial groups, residues across the blocks
    // (21 words per block), moduli that reject about half the words (2^40 + 1) or almost none
    // (2^61 - 1, 2^64 - 1), q = 2 (one bit), q = 1 (nothing read), indices near 2^64.
    let moduli = [2u64, 3, Q, (1 << 40) + 1, (1 << 61) - 1, u64::MAX, 1];
    for q in moduli {
        for d in [0usize, 1, 5, 21, 22, 64] {
            for (first, count) in [
                (0u64, 0usize),
                (0, 1),
                (7, 8),
                (100, 9),
                (3, 19),
                (u64::MAX - 10, 11),
            ] {
                let got = expand_entries(&SEED, b"lanes", first, count, d, q).unwrap();
                assert_eq!(got.len(), count);
                for (k, entry) in got.iter().enumerate() {
                    let index = first + k as u64;
                    assert_eq!(
                        entry,
                        &expand_entry(&SEED, b"lanes", index, d, q).unwrap(),
                        "q = {q}, d = {d}, entry {index}"
                    );
                }
            }
        }
    }
    assert_eq!(
        expand_entries(&SEED, b"lanes", 0, 3, 4, 0),
        Err(Error::EmptyRange)
    );
    // Columns of a matrix read through the same streams.
    let whole = expand(&SEED, b"A", 3, 13, 16, Q).unwrap();
    let part = expand_columns(&SEED, b"A", 3, 13, 4..11, 16, Q).unwrap();
    for (row, cols) in whole.iter().zip(&part) {
        assert_eq!(&row[4..11], &cols[..]);
    }
}

/// The time of a 4 x 1024 matrix at d = 256 and a 54-bit modulus, one thread, best of 5, with the
/// kernels of this process (`HACHI_CO_SCALAR` set: the portable code). Run with
/// `cargo test --release -p hachi-co-sampling --test matrix timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn timing() {
    let q = 15_000_000_000_000_007u64 >> 4; // about 2^53.7
    let mut best = f64::MAX;
    for _ in 0..5 {
        let start = std::time::Instant::now();
        let m = expand(&SEED, b"timing", 4, 1024, 256, q).unwrap();
        best = best.min(start.elapsed().as_secs_f64());
        assert_eq!(m.len(), 4);
    }
    println!(
        "4 x 1024 entries, d = 256: {:.1} ms ({:.2} us per entry), HACHI_CO_SCALAR {}",
        best * 1e3,
        best * 1e6 / 4096.0,
        if std::env::var_os("HACHI_CO_SCALAR").is_some() {
            "set"
        } else {
            "unset"
        }
    );
}
