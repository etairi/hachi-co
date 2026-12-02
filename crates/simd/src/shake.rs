//! SHAKE128 of several messages in lockstep ([`Shake128Lanes`]).

use crate::{Kernels, keccak_f1600_with, kernels};

/// The rate of SHAKE128 in bytes.
const RATE: usize = 168;

/// SHAKE128 (FIPS 202) of several messages of the same length at once: the states absorb, pad
/// and squeeze in lockstep, each permutation of all of them one call of
/// [`keccak_f1600_many`](crate::keccak_f1600_many), so that lane $k$ reads the SHAKE128 stream of
/// message $k$, block by block, as one reader of that message would.
#[derive(Clone, Debug)]
pub struct Shake128Lanes {
    states: Vec<[u64; 25]>,
    kernels: Kernels,
    /// Whether the states hold a block that has not been read (the first, after the padding).
    unread: bool,
}

impl Shake128Lanes {
    /// The rate of SHAKE128 in bytes: the size of a block of [`Shake128Lanes::squeeze`].
    pub const RATE: usize = RATE;

    /// The states after absorbing `messages`, all of the same length, with SHAKE's padding: the
    /// first block of every stream is ready.
    ///
    /// # Panics
    /// If the messages differ in length.
    pub fn new(messages: &[&[u8]]) -> Self {
        Self::with_kernels(kernels(), messages)
    }

    /// [`Shake128Lanes::new`] with the given kernels ([`keccak_f1600_with`]), for the tests.
    ///
    /// # Panics
    /// As [`Shake128Lanes::new`].
    pub fn with_kernels(kernels: Kernels, messages: &[&[u8]]) -> Self {
        let len = messages.first().map_or(0, |m| m.len());
        assert!(
            messages.iter().all(|m| m.len() == len),
            "the messages of the lanes differ in length"
        );
        let mut states = vec![[0u64; 25]; messages.len()];
        let full = len / RATE;
        for b in 0..full {
            for (state, m) in states.iter_mut().zip(messages) {
                xor_block(state, &m[b * RATE..(b + 1) * RATE]);
            }
            keccak_f1600_with(kernels, &mut states);
        }
        // The last block, partial or empty: the message's bytes, SHAKE's suffix 1111 with the
        // first bit of pad10*1 (0x1F), and the last bit of the padding (0x80) in the last byte.
        let tail = len - full * RATE;
        for (state, m) in states.iter_mut().zip(messages) {
            let mut block = [0u8; RATE];
            block[..tail].copy_from_slice(&m[full * RATE..]);
            block[tail] ^= 0x1F;
            block[RATE - 1] ^= 0x80;
            xor_block(state, &block);
        }
        keccak_f1600_with(kernels, &mut states);
        Self {
            states,
            kernels,
            unread: true,
        }
    }

    /// The number of lanes.
    pub fn lanes(&self) -> usize {
        self.states.len()
    }

    /// The next block of [`Shake128Lanes::RATE`] bytes of each lane's stream, into `out[k]` for
    /// lane `k`.
    ///
    /// # Panics
    /// Unless `out` has one block per lane.
    pub fn squeeze(&mut self, out: &mut [[u8; RATE]]) {
        assert_eq!(out.len(), self.states.len(), "one block per lane");
        if !self.unread {
            keccak_f1600_with(self.kernels, &mut self.states);
        }
        self.unread = false;
        for (state, block) in self.states.iter().zip(out) {
            for (lane, bytes) in state.iter().zip(block.as_chunks_mut::<8>().0) {
                *bytes = lane.to_le_bytes();
            }
        }
    }
}

/// XORs the `RATE` bytes of `block` into the first 21 lanes of `state`, little-endian.
fn xor_block(state: &mut [u64; 25], block: &[u8]) {
    for (lane, bytes) in state.iter_mut().zip(block.as_chunks::<8>().0) {
        *lane ^= u64::from_le_bytes(*bytes);
    }
}

/// SHAKE128 (FIPS 202) of one message, absorbed in pieces ([`Shake128::update`]) on
/// [`keccak_f1600_one`](crate::keccak_f1600_one): the same output as the `shake` crate's
/// `Shake128` for the same bytes, as the tests check, with the processor's fastest permutation.
#[derive(Clone, Debug)]
pub struct Shake128 {
    state: [u64; 25],
    /// The bytes of the current block not yet absorbed into `state`.
    block: [u8; RATE],
    filled: usize,
}

impl Default for Shake128 {
    fn default() -> Self {
        Self {
            state: [0; 25],
            block: [0; RATE],
            filled: 0,
        }
    }
}

impl Shake128 {
    /// Appends `data` to the message.
    pub fn update(&mut self, mut data: &[u8]) {
        if self.filled > 0 {
            let n = (RATE - self.filled).min(data.len());
            self.block[self.filled..self.filled + n].copy_from_slice(&data[..n]);
            self.filled += n;
            data = &data[n..];
            if self.filled < RATE {
                return;
            }
            xor_block(&mut self.state, &self.block);
            crate::keccak_f1600_one(&mut self.state);
            self.filled = 0;
        }
        let (blocks, rest) = data.as_chunks::<RATE>();
        for block in blocks {
            xor_block(&mut self.state, block);
            crate::keccak_f1600_one(&mut self.state);
        }
        self.block[..rest.len()].copy_from_slice(rest);
        self.filled = rest.len();
    }

    /// The output stream: the message padded (SHAKE's suffix 1111, pad10*1) and permuted.
    pub fn finalize_xof(mut self) -> Shake128Reader {
        self.block[self.filled..].fill(0);
        self.block[self.filled] ^= 0x1F;
        self.block[RATE - 1] ^= 0x80;
        xor_block(&mut self.state, &self.block);
        crate::keccak_f1600_one(&mut self.state);
        let mut reader = Shake128Reader {
            state: self.state,
            block: [0; RATE],
            used: 0,
        };
        reader.load();
        reader
    }
}

/// The output stream of a [`Shake128`], read in pieces of any length.
#[derive(Clone, Debug)]
pub struct Shake128Reader {
    state: [u64; 25],
    /// The current block of output, little-endian lanes.
    block: [u8; RATE],
    used: usize,
}

impl Shake128Reader {
    /// The current block from the state.
    fn load(&mut self) {
        for (lane, bytes) in self.state.iter().zip(self.block.as_chunks_mut::<8>().0) {
            *bytes = lane.to_le_bytes();
        }
    }

    /// The next `out.len()` bytes of the stream.
    pub fn read(&mut self, out: &mut [u8]) {
        let mut filled = 0;
        while filled < out.len() {
            if self.used == RATE {
                crate::keccak_f1600_one(&mut self.state);
                self.load();
                self.used = 0;
            }
            let n = (RATE - self.used).min(out.len() - filled);
            out[filled..filled + n].copy_from_slice(&self.block[self.used..self.used + n]);
            self.used += n;
            filled += n;
        }
    }
}
