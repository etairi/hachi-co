//! Public matrices from a seed: $A \leftarrow R_q^{n_A \times \delta 2^m}$,
//! $B \leftarrow R_q^{n_B \times n_A \delta 2^r}$ and $D \leftarrow R_q^{n_D \times (\delta(2^r + n + n n_A) + n m_\rho)}$
//! of Setup (6_Collaborative_Hachi.tex:287-291), each entry uniform in $R_q$.
//!
//! Entry $(i, j)$ of a `rows` $\times$ `cols` matrix is read from its own stream,
//! [`ShakePrg::new`]`(seed, domain, i * cols + j)` (row-major index), as $d$ residues of
//! [`uniform_mod_q`], coefficient $k$ for $X^k$. Entries can thus be generated independently and
//! in any order (as jali expands its public matrices, `src/abdlop.rs`).

use crate::prg::{ShakePrg, stream_message};
use crate::uniform::{MAX_TRIES, uniform_mod_q};
use crate::{Error, Result};
use hachi_co_simd::Shake128Lanes;

/// The entries whose streams [`expand_entries`] squeezes in lockstep.
const LANES: usize = 8;

/// The $d$ coefficients of the entry with row-major index `index`: [`uniform_mod_q`] on the
/// stream [`ShakePrg::new`]`(seed, domain, index)`.
///
/// # Errors
/// [`Error::EmptyRange`] if $q = 0$; [`Error::RejectionLimit`] as in
/// [`crate::uniform::uniform_below`] (probability below $2^{-256}$ per coefficient).
pub fn expand_entry(
    seed: &[u8; 32],
    domain: &[u8],
    index: u64,
    d: usize,
    q: u64,
) -> Result<Vec<u64>> {
    uniform_mod_q(&mut ShakePrg::new(seed, domain, index), q, d)
}

/// The entries [`expand_entry`]`(seed, domain, index, d, q)` for the indices `first .. first +
/// count`, in order. Their streams are squeezed eight at a time in lockstep
/// ([`Shake128Lanes`], with the vector kernels where the processor has them), and each entry's
/// residues are drawn from its own stream as [`uniform_mod_q`] draws them: one 64-bit word
/// (little-endian) per try, masked to the bit length of $q - 1$, kept if below $q$, at most
/// [`MAX_TRIES`] tries per residue. Each stream is the one [`ShakePrg::new`] opens, and a lane
/// whose entry is complete ignores its later blocks, so the entries are those of
/// [`expand_entry`].
///
/// # Errors
/// As [`expand_entry`].
pub fn expand_entries(
    seed: &[u8; 32],
    domain: &[u8],
    first: u64,
    count: usize,
    d: usize,
    q: u64,
) -> Result<Vec<Vec<u64>>> {
    let select = hachi_co_simd::kernels().keep_avx512;
    expand_entries_with(seed, domain, first, count, d, q, select)
}

/// [`expand_entries`], reading each block word by word, or, with `select`, through
/// [`hachi_co_simd::keep_below`] (`take_kept`): the same entries either way, so the tests check
/// both on any processor.
fn expand_entries_with(
    seed: &[u8; 32],
    domain: &[u8],
    first: u64,
    count: usize,
    d: usize,
    q: u64,
    select: bool,
) -> Result<Vec<Vec<u64>>> {
    match q {
        0 => return Err(Error::EmptyRange),
        // `uniform_below(1)` is 0 and reads nothing.
        1 => return Ok(vec![vec![0; d]; count]),
        _ => {}
    }
    let mask = u64::MAX >> (q - 1).leading_zeros();
    let mut out = Vec::with_capacity(count);
    let mut start = 0;
    while start < count {
        let lanes = (count - start).min(LANES);
        let messages: Vec<Vec<u8>> = (0..lanes)
            .map(|k| stream_message(seed, domain, first + (start + k) as u64))
            .collect();
        let refs: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
        let mut streams = Shake128Lanes::new(&refs);
        let mut entries: Vec<Vec<u64>> = (0..lanes).map(|_| Vec::with_capacity(d)).collect();
        let mut tries = vec![0u32; lanes];
        let mut blocks = vec![[0u8; Shake128Lanes::RATE]; lanes];
        while entries.iter().any(|e| e.len() < d) {
            streams.squeeze(&mut blocks);
            for ((entry, failed), block) in entries.iter_mut().zip(&mut tries).zip(&blocks) {
                if select {
                    take_kept(entry, failed, block, mask, q, d)?;
                    continue;
                }
                for word in block.as_chunks::<8>().0 {
                    if entry.len() == d {
                        break;
                    }
                    let w = u64::from_le_bytes(*word) & mask;
                    if w < q {
                        entry.push(w);
                        *failed = 0;
                    } else {
                        *failed += 1;
                        if *failed == MAX_TRIES {
                            return Err(Error::RejectionLimit(MAX_TRIES));
                        }
                    }
                }
            }
        }
        out.extend(entries);
        start += lanes;
    }
    Ok(out)
}

/// One block of an entry's stream, as the word-by-word loop of [`expand_entries`] reads it, from
/// the kept words of [`hachi_co_simd::keep_below`] (the AVX-512F kernel): the first kept words up to
/// the entry's $d$ residues, the words passed over before the first kept one added to the run of
/// failed tries (the error if it reaches [`MAX_TRIES`], the only place a run can, as a block has
/// 21 words), and the run after the last kept word carried to the next block.
fn take_kept(
    entry: &mut Vec<u64>,
    failed: &mut u32,
    block: &[u8; Shake128Lanes::RATE],
    mask: u64,
    q: u64,
    d: usize,
) -> Result<()> {
    const WORDS: u32 = (Shake128Lanes::RATE / 8) as u32;
    let want = d - entry.len();
    if want == 0 {
        return Ok(());
    }
    let mut kept = [0u64; 24];
    let (count, bits) = hachi_co_simd::keep_below(block, mask, q, &mut kept);
    if bits == 0 {
        *failed += WORDS;
        if *failed >= MAX_TRIES {
            return Err(Error::RejectionLimit(MAX_TRIES));
        }
        return Ok(());
    }
    if *failed + bits.trailing_zeros() >= MAX_TRIES {
        return Err(Error::RejectionLimit(MAX_TRIES));
    }
    if count <= want {
        entry.extend_from_slice(&kept[..count]);
        // The words after the last kept one (bit 31 - lz): WORDS - 1 - (31 - lz) of them.
        *failed = bits.leading_zeros() - (32 - WORDS);
    } else {
        entry.extend_from_slice(&kept[..want]);
    }
    Ok(())
}

/// The columns `columns` of the matrix of [`expand`]: entry $(i, j)$ for $j$ in the range, at
/// `m[i][j - columns.start]`, is [`expand_entry`]`(seed, domain, i * cols + j, d, q)`, the same
/// entry as in the whole matrix, so that a product by the matrix can be formed block by block.
///
/// # Errors
/// [`Error::InvalidParameter`] unless the range lies within `cols`; the errors of [`expand`].
pub fn expand_columns(
    seed: &[u8; 32],
    domain: &[u8],
    rows: usize,
    cols: usize,
    columns: core::ops::Range<usize>,
    d: usize,
    q: u64,
) -> Result<Vec<Vec<Vec<u64>>>> {
    if q == 0 {
        return Err(Error::EmptyRange);
    }
    if columns.start > columns.end || columns.end > cols {
        return Err(Error::InvalidParameter(
            "the columns are not within the matrix",
        ));
    }
    let entries = u128::from(rows as u64) * u128::from(cols as u64);
    if entries > 1u128 << 64 {
        return Err(Error::InvalidParameter("matrix has more than 2^64 entries"));
    }
    let cols64 = cols as u64;
    (0..rows as u64)
        .map(|i| {
            expand_entries(
                seed,
                domain,
                i * cols64 + columns.start as u64,
                columns.len(),
                d,
                q,
            )
        })
        .collect()
}

/// The `rows` $\times$ `cols` matrix over $R_q = \mathbb Z_q\[X\]/(X^d + 1)$ whose entry $(i, j)$ is
/// [`expand_entry`]`(seed, domain, i * cols + j, d, q)`; indexed as `m[i][j][k]`, the coefficient
/// of $X^k$ in entry $(i, j)$.
///
/// # Errors
/// [`Error::EmptyRange`] if $q = 0$; [`Error::InvalidParameter`] if `rows * cols` exceeds
/// $2^{64}$; [`Error::RejectionLimit`] as in [`expand_entry`].
pub fn expand(
    seed: &[u8; 32],
    domain: &[u8],
    rows: usize,
    cols: usize,
    d: usize,
    q: u64,
) -> Result<Vec<Vec<Vec<u64>>>> {
    if q == 0 {
        return Err(Error::EmptyRange);
    }
    let entries = u128::from(rows as u64) * u128::from(cols as u64);
    if entries > 1u128 << 64 {
        return Err(Error::InvalidParameter("matrix has more than 2^64 entries"));
    }
    let cols64 = cols as u64;
    (0..rows as u64)
        .map(|i| expand_entries(seed, domain, i * cols64, cols, d, q))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_selected_words_are_the_words_read_one_by_one() {
        // Both readings of the blocks on the same streams: groups of eight and partial groups,
        // residues across blocks, moduli that keep about half (2^40 + 1, 2^63 + 25) to nearly all
        // of the words, q = 2, and entries that complete inside a block.
        let moduli = [
            2u64,
            3,
            (1 << 40) + 1,
            93_266_870_910_952_069,
            (1 << 63) + 25,
            u64::MAX,
        ];
        for q in moduli {
            for d in [0usize, 1, 7, 21, 22, 256] {
                for (first, count) in [(0u64, 1usize), (5, 8), (100, 19)] {
                    let by_word =
                        expand_entries_with(&[3; 32], b"select", first, count, d, q, false);
                    let selected =
                        expand_entries_with(&[3; 32], b"select", first, count, d, q, true);
                    assert_eq!(
                        selected, by_word,
                        "q = {q}, d = {d}, {count} entries from {first}"
                    );
                }
            }
        }
    }
}
