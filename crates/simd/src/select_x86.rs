//! The selection of the kept words of a SHAKE128 block with AVX-512F ([`crate::keep_below`]):
//! the 21 words masked and compared with $q$ eight at a time into mask registers, the kept ones
//! compressed in order with the register form of `vpcompressq` (its memory form is slow on Zen 4)
//! and stored, so that no word takes a branch. It returns what the portable selection returns;
//! the tests compare them.

use core::arch::x86_64::*;

/// [`crate::keep_below`] with AVX-512F: the kept words at the start of `out` (the words after
/// them in `out` are unspecified), their number, and the bits of the kept words.
#[target_feature(enable = "avx512f")]
pub(crate) fn keep_below_avx512(
    block: &[u8; 168],
    mask: u64,
    q: u64,
    out: &mut [u64; 24],
) -> (usize, u32) {
    let p = block.as_ptr();
    let m = _mm512_set1_epi64(mask as i64);
    let below = _mm512_set1_epi64(q as i64);
    // SAFETY: the two full loads read bytes 0 to 63 and 64 to 127 of the 168-byte block, and the
    // masked load only its lanes 0 to 4 from byte 128 (bytes 128 to 167); unaligned loads.
    let (a, b, c) = unsafe {
        (
            _mm512_loadu_si512(p.cast()),
            _mm512_loadu_si512(p.add(64).cast()),
            _mm512_maskz_loadu_epi64(0x1F, p.add(128).cast()),
        )
    };
    let (a, b, c) = (
        _mm512_and_si512(a, m),
        _mm512_and_si512(b, m),
        _mm512_and_si512(c, m),
    );
    let ka = _mm512_cmplt_epu64_mask(a, below);
    let kb = _mm512_cmplt_epu64_mask(b, below);
    let kc = _mm512_cmplt_epu64_mask(c, below) & 0x1F;
    let (na, nb, nc) = (
        ka.count_ones() as usize,
        kb.count_ones() as usize,
        kc.count_ones() as usize,
    );
    let o = out.as_mut_ptr();
    // SAFETY: each store writes eight words of `out`, from word 0, na <= 8 and na + nb <= 16, so
    // within its 24 words; unaligned stores.
    unsafe {
        _mm512_storeu_si512(o.cast(), _mm512_maskz_compress_epi64(ka, a));
        _mm512_storeu_si512(o.add(na).cast(), _mm512_maskz_compress_epi64(kb, b));
        _mm512_storeu_si512(o.add(na + nb).cast(), _mm512_maskz_compress_epi64(kc, c));
    }
    (
        na + nb + nc,
        u32::from(ka) | (u32::from(kb) << 8) | (u32::from(kc) << 16),
    )
}
