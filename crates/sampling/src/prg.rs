//! A SHAKE128 PRG with length-framed domain separation.
//!
//! Each stream is SHAKE128 over the framed fields
//! $$f(\mathtt{tag}) \Vert f(\mathit{seed}) \Vert f(\mathit{domain}) \Vert f(\mathrm{LE64}(\mathit{index})), \qquad f(x) = \mathrm{LE64}(|x|) \Vert x,$$
//! with `tag` = [`PRG_TAG`]. Every field carries its length, so distinct
//! `(seed, domain, index)` triples give distinct SHAKE128 inputs.

// Ported from jali (MIT): src/rand/prg.rs (`ShakePrg`) with the framing of
// src/rand/key.rs (`derive_key`).

use core::convert::Infallible;
use hachi_co_simd::{Shake128, Shake128Reader};
use rand::{TryCryptoRng, TryRng};

/// Version tag, the first framed field of every PRG input.
pub const PRG_TAG: &[u8] = b"HACHI-CO-v1/prg";

/// A deterministic SHAKE128 byte stream, keyed by a 32-byte seed and separated by a domain
/// string and a 64-bit index.
///
/// The stream is SHAKE128 over
/// $f(\mathtt{tag}) \Vert f(\mathit{seed}) \Vert f(\mathit{domain}) \Vert f(\mathrm{LE64}(\mathit{index}))$
/// with $f(x) = \mathrm{LE64}(|x|) \Vert x$ and $\mathtt{tag}$ = [`PRG_TAG`] (the draft does not
/// fix a PRG; this is jali's `ShakePrg` with jali's length framing).
///
/// As a [`rand::Rng`] (through [`TryRng`] with error type [`Infallible`]) it reads the stream in
/// order: `next_u64` takes the next 8 bytes little-endian, `next_u32` the next 4 bytes
/// little-endian, and `fill_bytes` the next `dst.len()` bytes. It is marked [`TryCryptoRng`]:
/// with a uniform secret seed the stream is pseudorandom under the standard assumption that
/// SHAKE128 keyed this way behaves as a pseudorandom function (a heuristic, with at most 128-bit
/// security). It implements neither `Clone` nor `Copy`, so that a keystream is not duplicated by
/// accident, and its `Debug` output hides the state.
///
/// The stream is read from SHAKE128 one rate block (168 bytes) at a time into a buffer and served
/// from there. The blocks line up with those the reader squeezes, so this computes no
/// permutation that reading byte by byte would not, and the bytes are the same.
pub struct ShakePrg {
    reader: Shake128Reader,
    block: [u8; SHAKE128_RATE],
    used: usize,
}

/// The rate of SHAKE128 in bytes, the size of the blocks it squeezes.
const SHAKE128_RATE: usize = 168;

/// The message that [`ShakePrg::new`] absorbs for `(seed, domain, index)`: [`PRG_TAG`], the seed,
/// the domain and the index (eight bytes, little-endian), each after its length as eight bytes,
/// little-endian. The stream is SHAKE128 of this message.
pub(crate) fn stream_message(seed: &[u8; 32], domain: &[u8], index: u64) -> Vec<u8> {
    let index = index.to_le_bytes();
    let mut message = Vec::with_capacity(4 * 8 + PRG_TAG.len() + 32 + domain.len() + 8);
    for field in [PRG_TAG, seed.as_slice(), domain, index.as_slice()] {
        message.extend_from_slice(&(field.len() as u64).to_le_bytes());
        message.extend_from_slice(field);
    }
    message
}

impl ShakePrg {
    /// Open the stream of `(seed, domain, index)`.
    ///
    /// For matrices, `index` is the entry's position (see [`crate::matrix::expand`]); for
    /// per-party or per-attempt randomness, it separates the streams under one seed.
    pub fn new(seed: &[u8; 32], domain: &[u8], index: u64) -> Self {
        let mut h = Shake128::default();
        let index = index.to_le_bytes();
        for field in [PRG_TAG, seed.as_slice(), domain, index.as_slice()] {
            h.update(&(field.len() as u64).to_le_bytes());
            h.update(field);
        }
        Self {
            reader: h.finalize_xof(),
            block: [0; SHAKE128_RATE],
            used: SHAKE128_RATE,
        }
    }

    /// The next `dst.len()` bytes of the stream, from the buffered block, squeezing the next
    /// block when it is used up.
    #[inline]
    fn take(&mut self, dst: &mut [u8]) {
        let mut filled = 0;
        while filled < dst.len() {
            if self.used == SHAKE128_RATE {
                self.reader.read(&mut self.block);
                self.used = 0;
            }
            let n = (SHAKE128_RATE - self.used).min(dst.len() - filled);
            dst[filled..filled + n].copy_from_slice(&self.block[self.used..self.used + n]);
            self.used += n;
            filled += n;
        }
    }
}

impl core::fmt::Debug for ShakePrg {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ShakePrg").finish_non_exhaustive()
    }
}

impl TryRng for ShakePrg {
    type Error = Infallible;

    /// The next 4 bytes of the stream, little-endian.
    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        let mut bytes = [0u8; 4];
        self.take(&mut bytes);
        Ok(u32::from_le_bytes(bytes))
    }

    /// The next 8 bytes of the stream, little-endian.
    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        if self.used + 8 <= SHAKE128_RATE {
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&self.block[self.used..self.used + 8]);
            self.used += 8;
            return Ok(u64::from_le_bytes(bytes));
        }
        let mut bytes = [0u8; 8];
        self.take(&mut bytes);
        Ok(u64::from_le_bytes(bytes))
    }

    /// The next `dst.len()` bytes of the stream.
    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        self.take(dst);
        Ok(())
    }
}

impl TryCryptoRng for ShakePrg {}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    use ::shake::{ExtendableOutput, Update, XofReader};

    /// The stream of `(seed, domain, index)` read straight from the `shake` crate's SHAKE128, as
    /// before the buffer and before this crate's sponge.
    fn plain(seed: &[u8; 32], domain: &[u8], index: u64) -> ::shake::Shake128Reader {
        let mut h = ::shake::Shake128::default();
        let index = index.to_le_bytes();
        for field in [PRG_TAG, seed.as_slice(), domain, index.as_slice()] {
            h.update(&(field.len() as u64).to_le_bytes());
            h.update(field);
        }
        h.finalize_xof()
    }

    #[test]
    fn the_buffered_stream_is_the_stream() {
        // Words, half-words and byte runs of every length up to past three blocks, in an order
        // that crosses the block boundaries at every offset.
        for (seed_byte, index) in [(1u8, 0u64), (7, 1 << 40)] {
            let seed = [seed_byte; 32];
            let mut prg = ShakePrg::new(&seed, b"test/prg", index);
            let mut reference = plain(&seed, b"test/prg", index);
            for step in 0..2000usize {
                match step % 5 {
                    0 | 1 => {
                        let mut want = [0u8; 8];
                        reference.read(&mut want);
                        assert_eq!(
                            prg.next_u64(),
                            u64::from_le_bytes(want),
                            "word at step {step}"
                        );
                    }
                    2 => {
                        let mut want = [0u8; 4];
                        reference.read(&mut want);
                        assert_eq!(
                            prg.next_u32(),
                            u32::from_le_bytes(want),
                            "half-word at step {step}"
                        );
                    }
                    _ => {
                        let len = (step * 37) % 520;
                        let mut want = vec![0u8; len];
                        reference.read(&mut want);
                        let mut got = vec![0u8; len];
                        prg.fill_bytes(&mut got);
                        assert_eq!(got, want, "{len} bytes at step {step}");
                    }
                }
            }
        }
    }
}
