//! The driver of one party: the whole sumcheck of `5_Building_Blocks.tex`:209-358 against a
//! [`Comm`], a [`PartyRandomness`], a [`Challenger`] (`docs/m1-spec.md`, "Randomness and
//! coins") and a base PCS ([`BasePcs`]), with the absorb labels and the collective calls of the
//! crate.

use crate::blinder::{blinder_coefficients, blinder_weights};
use crate::error::{Error, Result, check_len};
use crate::prover::{Base, PartyProver};
use crate::quotient::{check_matrix, quotient_rows};
use crate::tables::{
    BaseTable, CompactCoeffs, CompactTable, EqSplit, MStarParts, put_pad_residues, table_size,
    w_table_rows,
};
use crate::transcript::{
    ClaimedPoly, FinalValues, PcsWords, RoundMessage, SumcheckPrivate, SumcheckTranscript,
};
use core::sync::atomic::{AtomicUsize, Ordering};
use hachi_co_core::base_pcs::{LiftedCoeffs, PartedCoeffs, mobius, mobius_ext};
use hachi_co_core::wire::{flatten_exts, join_words, split_words, unflatten_exts};
use hachi_co_core::{
    BasePcs, BlinderKind, Challenger, Context, LinearShare, PartyRandomness, Poly, RowTerms,
    SparseShare,
};
use hachi_co_math::Ext;
use hachi_co_mpc::{Comm, PartyId};
use hachi_co_params::PadRule;
use std::borrow::Cow;

/// The absorb label of the hypercube sums $G\_{0,1}, \dots, G\_{0,n}$ (absorbed before
/// [`Challenger::sumcheck_coins`]).
pub const LABEL_G0: &str = "hachi-co/sumcheck/G0";
/// The absorb label of $G\_{1,1}, \dots, G\_{1,n}$.
pub const LABEL_G1: &str = "hachi-co/sumcheck/G1";
/// The absorb label of the base-PCS commitments to $\langle \widetilde w \rangle\_p$,
/// $p = 1, \dots, n$ (absorbed after $G\_{0,\cdot}$ and $G\_{1,\cdot}$, before
/// [`Challenger::sumcheck_coins`]).
pub const LABEL_COMMIT_W: &str = "hachi-co/sumcheck/commit/w";
/// The absorb label of the base-PCS commitments to $g\_{0,p}$.
pub const LABEL_COMMIT_G0: &str = "hachi-co/sumcheck/commit/g0";
/// The absorb label of the base-PCS commitments to $g\_{1,p}$.
pub const LABEL_COMMIT_G1: &str = "hachi-co/sumcheck/commit/g1";
/// The absorb label of a round message $H\_{0,r}(1), \dots, H\_{0,r}(d\_0 + 1)$ (absorbed before
/// [`Challenger::round_coin`]`(r)`).
pub const LABEL_H0: &str = "hachi-co/sumcheck/H0";
/// The absorb label of $H\_{1,r}(1), \dots, H\_{1,r}(d\_1 + 1)$.
pub const LABEL_H1: &str = "hachi-co/sumcheck/H1";
/// The absorb label of the final values $\langle \widetilde w \rangle\_p(\mathbf a)$, $p = 1, \dots,
/// n$ (absorbed after the last round coin, before the contexts of the openings).
pub const LABEL_FINAL_W: &str = "hachi-co/sumcheck/final/w";
/// The absorb label of the final values $g\_{0,p}(\mathbf a)$.
pub const LABEL_FINAL_G0: &str = "hachi-co/sumcheck/final/g0";
/// The absorb label of the final values $g\_{1,p}(\mathbf a)$.
pub const LABEL_FINAL_G1: &str = "hachi-co/sumcheck/final/g1";
/// The label of the [`Comm::all_gather`] call that makes every $(G\_{0,p}, G\_{1,p})$ public.
pub const ALL_GATHER_SUMS: &str = "hachi-co/sumcheck/all-gather/G";
/// The label of the [`Comm::all_gather`] call that makes every party's three base-PCS
/// commitments public.
pub const ALL_GATHER_COMMITMENTS: &str = "hachi-co/sumcheck/all-gather/commitments";
/// The label of the $\mathcal F\_{\mathsf{AH}}(\mathbb I)$ call of each round
/// (`5_Building_Blocks.tex`:325-332).
pub const FAH_ROUND: &str = "hachi-co/sumcheck/fah/I";
/// The label of the [`Comm::all_gather`] call that makes every party's final values public.
pub const ALL_GATHER_FINAL: &str = "hachi-co/sumcheck/all-gather/final";
/// The label of the [`Comm::all_gather`] call that makes every party's three base-PCS opening
/// proofs public.
pub const ALL_GATHER_OPENINGS: &str = "hachi-co/sumcheck/all-gather/openings";

/// The label of the context ([`Challenger::context`]) of the base-PCS opening of `poly` of
/// party `party`: `hachi-co/sumcheck/open/<w|g0|g1>/p<party>`, for example
/// `hachi-co/sumcheck/open/g0/p2`. The provers and the verifier derive it after absorbing the
/// final values.
pub fn opening_label(party: PartyId, poly: ClaimedPoly) -> String {
    format!("hachi-co/sumcheck/open/{}/p{party}", poly.name())
}

/// Every party's values through one [`Comm::all_gather`] call: `count` values per party, party
/// by party.
fn all_gather<const K: usize, C: Comm>(
    comm: &mut C,
    label: &'static str,
    n: usize,
    values: &[Ext<K>],
) -> Result<Vec<Vec<Ext<K>>>> {
    let all = comm.all_gather(label, &flatten_exts(values))?;
    check_len("all-gathered vectors (one per party)", n, all.len())?;
    all.iter()
        .map(|v| Ok(unflatten_exts::<K>(v, values.len())?))
        .collect()
}

/// Every party's three word vectors $(\langle \widetilde w \rangle\_p, g\_{0,p}, g\_{1,p})$
/// through one [`Comm::all_gather`] call, each vector preceded by its length
/// ([`join_words`]); the parties' joined vectors must have the same length (the base PCS's
/// sizes depend only on the sizes of the polynomials, [`BasePcs`], "Words").
fn all_gather_words<C: Comm>(
    comm: &mut C,
    label: &'static str,
    n: usize,
    local: &[Vec<u64>; 3],
) -> Result<PcsWords> {
    let all = comm.all_gather(label, &join_words(local))?;
    check_len("all-gathered word vectors (one per party)", n, all.len())?;
    let mut out = PcsWords::default();
    for joined in &all {
        let mut parts = split_words(joined, 3)?.into_iter();
        for poly in [ClaimedPoly::W, ClaimedPoly::G0, ClaimedPoly::G1] {
            let part = parts.next().ok_or(Error::Shape {
                what: "all-gathered word vectors (three per party)",
                expected: 3,
                actual: 0,
            })?;
            out.of_mut(poly).push(part);
        }
    }
    Ok(out)
}

/// The index of `poly` in the arrays of this module: $\widetilde w$, $g\_0$, $g\_1$ (the order of
/// [`PcsWords`] and [`FinalValues`], and of the party-level steps of [`BasePcs`]).
pub(crate) fn slot(poly: ClaimedPoly) -> usize {
    match poly {
        ClaimedPoly::W => 0,
        ClaimedPoly::G0 => 1,
        ClaimedPoly::G1 => 2,
    }
}

/// A prover's base-PCS states: one per committed polynomial, or one for all three when the base
/// PCS merges them ([`BasePcs::merges`]).
enum States<S> {
    Separate { w: S, g0: S, g1: S },
    Merged(S),
}

/// Column `index` of per-party rows.
fn column<const K: usize>(rows: &[Vec<Ext<K>>], index: usize) -> Vec<Ext<K>> {
    rows.iter().map(|row| row[index]).collect()
}

/// Party $p$ = `comm.id()` runs the collaborative sumcheck (`5_Building_Blocks.tex`:209-358) on
/// its shares $\langle \mathbf z' \rangle\_p, \lbrace \mathbf y \rbrace\_p$ of the relation
/// $\mathbf M \mathbf z' = \mathbf y$, with the public $\mathbf M$ ([`hachi_co_core::build_m`]),
/// the $d \times d$ matrix of $E$ ([`hachi_co_math::Subfield::e_matrix`] at the point $v$ of
/// $\Pi\_{\mathsf{conv}}$) and the base PCS `pcs`. Every party obtains the same public
/// transcript.
///
/// **Steps** (each party; the coins come from `ch`; the blinders and the base PCS's six seeds,
/// [`PartyRandomness::base_pcs`] at [`ClaimedPoly::seed_index`], from `rng`):
/// 1. $\langle \mathbf r \rangle\_p$ ([`quotient_share_rows`](crate::quotient_share_rows), one
///    row of $\mathbf M$ at a time) and the table of $\langle \widetilde w \rangle\_p$
///    ([`w_table`](crate::w_table)), with the pad $\rho^w\_p$ ([`PartyRandomness::rho_w`]),
///    lines 227-259;
/// 2. $g\_{0,p}, g\_{1,p}$ from [`PartyRandomness::blinder`] ($\ell'' \times d\_0$ and
///    $\ell'' \times d\_1$) and their hypercube sums, lines 238-248;
/// 3. the commitments (lines 249-250, 260): $\langle \widetilde w \rangle\_p$ by its monomial
///    coefficients ([`mobius_ext`] of the table) with [`BasePcs::commit_multilinear_ext`], and
///    $g\_{0,p}$, $g\_{1,p}$ by their coefficient vectors ([`blinder_coefficients`]) with
///    [`BasePcs::commit_vector`];
/// 4. [`Comm::all_gather`] (label [`ALL_GATHER_SUMS`]) of $(G\_{0,p}, G\_{1,p})$ and
///    (label [`ALL_GATHER_COMMITMENTS`]) of the three commitments in words
///    ([`BasePcs::commitment_to_words`]), so that every party learns them all: they are the
///    public messages of line 273, and the transcript holds them per party; absorb
///    $G\_{0,1..n}$ ([`LABEL_G0`]), $G\_{1,1..n}$ ([`LABEL_G1`]) and the commitments
///    ([`Challenger::absorb_words`]: [`LABEL_COMMIT_W`], [`LABEL_COMMIT_G0`],
///    [`LABEL_COMMIT_G1`], one word vector per party each); draw $\alpha, \rho, \tau\_0,
///    \tau\_1$ ([`Challenger::sumcheck_coins`]), lines 275-282;
/// 5. $\widetilde{eq}(\tau\_1, \cdot)$ as two halves ([`EqSplit`]) and $M^\ast$ by its parts
///    ([`MStarParts`], the entries of [`mstar_table_rows`](crate::mstar_table_rows) formed when
///    they are read), the second read of $\mathbf M$ after the quotient of step 1, one row at
///    a time ([`prove_rebuilding`] builds each row again here rather than keeping $\mathbf M$);
/// 6. for $r = 1, \dots, \ell''$: the round values ([`PartyProver::round_values`]),
///    $\mathcal F\_{\mathsf{AH}}(\mathbb I)$ on $H\_{0,p,r}(1..d\_0+1) \Vert H\_{1,p,r}(1..d\_1+1)$
///    (label [`FAH_ROUND`], lines 325-332), absorb $H\_{0,r}$ ([`LABEL_H0`]) and $H\_{1,r}$
///    ([`LABEL_H1`]), draw $a\_r$ ([`Challenger::round_coin`]), bind;
/// 7. the final values $\langle \widetilde w \rangle\_p(\mathbf a), g\_{0,p}(\mathbf a),
///    g\_{1,p}(\mathbf a)$ through [`Comm::all_gather`] (label [`ALL_GATHER_FINAL`]), absorbed
///    with [`LABEL_FINAL_W`], [`LABEL_FINAL_G0`], [`LABEL_FINAL_G1`] (lines 346-352);
/// 8. the openings (lines 346-350), in the order [`ClaimedPoly::ORDER`] ($g\_0$, $g\_1$,
///    $\widetilde w$): for each, the context [`Challenger::context`]`(`[`opening_label`]`(p,
///    poly))`, then $g\_{b,p}(\mathbf a)$ by [`BasePcs::prove_inner_product`] with the weights
///    $(1, (a\_j^k)\_{j,k})$ ([`blinder_weights`]) and $\langle \widetilde w \rangle\_p(\mathbf a)$
///    by [`BasePcs::prove_multilinear_ext`] at $\mathbf a$; each opened value must equal the final
///    value of step 7 ([`Error::OpeningMismatch`] otherwise). The proofs become words by the
///    party-level step [`BasePcs::finish_openings`] after the three openings (by default
///    [`BasePcs::proof_to_words`] of each) and go through [`Comm::all_gather`] (label
///    [`ALL_GATHER_OPENINGS`]). Nothing follows them in the transcript, so they are not
///    absorbed.
///
/// With the replay providers `ReplayRandomness` and `ReplayChallenger` of `hachi-co-core`
/// (feature `fixtures`) the driver reproduces the oracle's run, which has no commitments or
/// openings (`ref/README.md`, choice 13): every other value of the transcript is the oracle's.
///
/// # Errors
/// [`Error::Parameter`] unless `comm` has the layout's $n$ parties and modulus $q$;
/// [`Error::InvalidParty`] for an index outside $1, \dots, n$; the shape errors of the steps;
/// [`Error::OpeningMismatch`]; the errors of `rng`, `ch`, `comm` and `pcs` (the last as
/// [`Error::Core`]).
#[allow(clippy::too_many_arguments)] // the inputs of the driver and the base PCS
pub fn prove<const K: usize, P: BasePcs<K>, C: Comm, R: PartyRandomness<K>, H: Challenger<K>>(
    ctx: &Context<K>,
    pcs: &P,
    comm: &mut C,
    rng: &mut R,
    ch: &mut H,
    m: &[Vec<Poly>],
    e_matrix: &[Vec<u64>],
    share: &LinearShare,
) -> Result<(SumcheckTranscript<K>, SumcheckPrivate<K>)> {
    let l = &ctx.layout;
    check_matrix(m, l.n_prime, l.len_z, l.d)?;
    prove_with(
        ctx,
        pcs,
        comm,
        rng,
        ch,
        |i| Ok(RowTerms::whole(Cow::Borrowed(&m[i][..]))),
        e_matrix,
        Share::Borrowed(share),
        false,
    )
}

/// [`prove`] with the rows of $\mathbf M$ built by `row` at each of its two reads, the quotient of
/// step 1 and the column weights of $M^\ast$ in step 5, instead of given: the driver then holds one
/// row at a time, by its nonzero parts ([`hachi_co_core::MRows::row_terms`]), and no copy of
/// $\mathbf M$. `row(i)` must return row $i$ of the same matrix both times, as $\mathbf M$ is a
/// function of public data; the messages are those of [`prove`].
///
/// # Errors
/// As [`prove`], and those of `row`.
#[allow(clippy::too_many_arguments)] // the inputs of the driver and the base PCS
pub fn prove_rebuilding<
    'm,
    const K: usize,
    P: BasePcs<K>,
    C: Comm,
    R: PartyRandomness<K>,
    H: Challenger<K>,
    B: FnMut(usize) -> Result<RowTerms<'m>>,
>(
    ctx: &Context<K>,
    pcs: &P,
    comm: &mut C,
    rng: &mut R,
    ch: &mut H,
    row: B,
    e_matrix: &[Vec<u64>],
    share: &LinearShare,
) -> Result<(SumcheckTranscript<K>, SumcheckPrivate<K>)> {
    prove_with(
        ctx,
        pcs,
        comm,
        rng,
        ch,
        row,
        e_matrix,
        Share::Borrowed(share),
        false,
    )
}

/// [`prove_rebuilding`] for a caller that only needs the transcript (Eval's proof,
/// `hachi_co::eval_lean`): the share, held sparsely ([`SparseShare`], as
/// `hachi_co_r2l::run_sparse` forms it), is taken over and dropped once the table of step 2 is
/// formed (its last reader), the context's public matrices are released once the column weights
/// of $M^\ast$ are formed in step 5 ([`Context::release_public_params`]; they are formed again if
/// read later), and the private output's table is not formed again at the end:
/// [`SumcheckPrivate::w_table`] is empty. The same transcript.
///
/// # Errors
/// As [`prove_rebuilding`].
#[allow(clippy::too_many_arguments)] // the inputs of the driver and the base PCS
pub fn prove_rebuilding_lean<
    'm,
    const K: usize,
    P: BasePcs<K>,
    C: Comm,
    R: PartyRandomness<K>,
    H: Challenger<K>,
    B: FnMut(usize) -> Result<RowTerms<'m>>,
>(
    ctx: &Context<K>,
    pcs: &P,
    comm: &mut C,
    rng: &mut R,
    ch: &mut H,
    row: B,
    e_matrix: &[Vec<u64>],
    share: SparseShare,
) -> Result<(SumcheckTranscript<K>, SumcheckPrivate<K>)> {
    prove_with(
        ctx,
        pcs,
        comm,
        rng,
        ch,
        row,
        e_matrix,
        Share::Sparse(share),
        true,
    )
}

/// The tables of at least this many entries ([`set_compact_from`]) are formed compactly
/// (`CompactTable`) and committed and opened a part at a time (`CompactCoeffs`), so that neither
/// the table nor its coefficients are held whole; smaller ones as [`w_table`](crate::w_table)
/// forms them, whose coefficients are formed in place once for the commitment and once for the
/// opening. Both give the same transcript. The default, $2^{28}$, keeps the faster dense path where
/// its memory is small: at secure-l24-n2-a8 ($2^{27}$ entries) the path in parts took 6.9% more
/// time in Eval on the shared instance (2026-11-17), at secure-l24-n8-a8 ($2^{29}$) the same time
/// and a quarter of the memory.
static COMPACT_FROM: AtomicUsize = AtomicUsize::new(1 << 28);

/// Sets the number of entries from which the sumcheck's table is formed compactly and committed in
/// parts (default $2^{28}$; 0 for every table, `usize::MAX` for none), for every prover in this
/// process from its next call: for tests and measurements, as both paths give the same
/// transcript.
pub fn set_compact_from(entries: usize) {
    COMPACT_FROM.store(entries, Ordering::Relaxed);
}

/// The share of [`prove_with`]: borrowed, or held sparsely and taken over by
/// [`prove_rebuilding_lean`].
enum Share<'a> {
    Borrowed(&'a LinearShare),
    Sparse(SparseShare),
}

impl Share<'_> {
    /// The shape of [`LinearShare::validate`].
    fn validate(&self, l: &hachi_co_core::Layout) -> Result<()> {
        match self {
            Self::Borrowed(share) => share.validate(l)?,
            Self::Sparse(share) => share.validate(l)?,
        }
        Ok(())
    }
}

/// `$body` with `$z` the polynomials of a [`Share`]'s $\langle \mathbf z' \rangle\_p$ (as
/// `ZRows`, dense or sparse) and `$y` those of its $\lbrace \mathbf y \rbrace\_p$.
macro_rules! with_rows {
    ($share:expr, |$z:ident, $y:ident| $body:expr) => {
        match $share {
            Share::Borrowed(share) => {
                let ($z, $y) = (&share.z_prime[..], &share.y[..]);
                $body
            }
            Share::Sparse(share) => {
                let ($z, $y) = (&share.z_prime, &share.y[..]);
                $body
            }
        }
    };
}

/// [`prove`], reading the rows of $\mathbf M$ from `rows` at steps 1 and 5; `lean` as in
/// [`prove_rebuilding_lean`].
#[allow(clippy::too_many_arguments)] // the inputs of the driver and the base PCS
fn prove_with<
    'm,
    const K: usize,
    P: BasePcs<K>,
    C: Comm,
    R: PartyRandomness<K>,
    H: Challenger<K>,
    G: FnMut(usize) -> Result<RowTerms<'m>>,
>(
    ctx: &Context<K>,
    pcs: &P,
    comm: &mut C,
    rng: &mut R,
    ch: &mut H,
    mut rows: G,
    e_matrix: &[Vec<u64>],
    share: Share<'_>,
    lean: bool,
) -> Result<(SumcheckTranscript<K>, SumcheckPrivate<K>)> {
    let l = &ctx.layout;
    let field = ctx.field();
    let (n, party) = (comm.n(), comm.id());
    if n != l.n || comm.modulus() != ctx.q() {
        return Err(Error::Parameter(format!(
            "the network has n = {n} and q = {}, the context n = {} and q = {}",
            comm.modulus(),
            l.n,
            ctx.q()
        )));
    }
    if party == 0 || party > n {
        return Err(Error::InvalidParty { party, n });
    }
    // Steps 1-2. With the pad in the field, separate commitments and a table of at least
    // `COMPACT_FROM` entries, the table is formed compactly from the share
    // (`CompactTable::from_share`), and the commitment reads its coefficients a part at a time
    // (step 3), so that neither is held whole; otherwise as `w_table` forms it.
    share.validate(l)?;
    let quotient = with_rows!(&share, |z, y| quotient_rows(ctx, &mut rows, z, y))?;
    let compact = if l.pad_rule == PadRule::Field
        && !pcs.merges()
        && table_size(l)? >= COMPACT_FROM.load(Ordering::Relaxed)
    {
        with_rows!(&share, |z, _y| CompactTable::from_rows(ctx, z, &quotient))?
    } else {
        None
    };
    let mut table = match compact {
        Some(_) => Vec::new(),
        None => with_rows!(&share, |z, _y| w_table_rows(ctx, z, &quotient))?,
    };
    // A lean run drops the share here, after its last reader.
    let share = if lean {
        drop(share);
        None
    } else {
        Some(share)
    };
    let g0 = rng.blinder(field, BlinderKind::G0, l.ell_pp, l.d0)?;
    let g1 = rng.blinder(field, BlinderKind::G1, l.ell_pp, l.d1)?;
    let mut pad_residues = None;
    let pad = match l.pad_rule {
        PadRule::Field => Some(rng.rho_w(field)?),
        PadRule::Residues => {
            let residues = rng.rho_w_residues(ctx.q(), 2 * l.k)?;
            put_pad_residues(l, &mut table, &residues)?;
            pad_residues = Some(residues);
            None
        }
    };
    let mut prover = match compact {
        Some(compact) => PartyProver::from_compact(ctx, party, compact, pad, g0, g1)?,
        None => PartyProver::new(ctx, party, table, pad, g0, g1)?,
    };
    // The fingerprint of the coefficients and the digest of the table when the commitment read
    // them in parts: the opening reads them in parts again, from the same table.
    let mut parts_commit: Option<(u64, u64)> = None;
    // Step 3: the three commitments of the draft, or one if the base PCS merges them, with the
    // blinders' items left empty.
    let (states, local) = if pcs.merges() {
        if l.pad_rule != PadRule::Field {
            return Err(Error::Parameter(
                "merged commitments need the share polynomial over the field".into(),
            ));
        }
        let seed = rng.base_pcs(ClaimedPoly::W.seed_index(false))?;
        let mut coeffs = prover.w_field_table();
        mobius_ext(field, &mut coeffs)?;
        let (g0, g1) = prover.blinders();
        let (com, st) = pcs.commit_merged(
            &coeffs,
            &blinder_coefficients(g0),
            &blinder_coefficients(g1),
            &seed,
        )?;
        (
            States::Merged(st),
            [pcs.commitment_to_words(&com), Vec::new(), Vec::new()],
        )
    } else {
        let (st_w, com_w) = {
            let seed = rng.base_pcs(ClaimedPoly::W.seed_index(false))?;
            let (com, st) = match l.pad_rule {
                PadRule::Field if prover.compact_table().is_some() => {
                    // The coefficients a part of at most 2^26 at a time (`CompactCoeffs`): those
                    // of `LiftedCoeffs` on the same table and pad, with its fingerprint.
                    let compact = prover.compact_table().expect("a compact table");
                    let parts = (compact.entries() >> 26).max(1);
                    let coeffs = CompactCoeffs::new(field, compact, prover.pad_entry(), parts)?;
                    let prepare = |p: usize| coeffs.prepare(p);
                    let read = |start: usize, out: &mut [Ext<K>]| coeffs.read(start, out);
                    let fingerprint = || coeffs.fingerprint();
                    let parted = PartedCoeffs {
                        vars: l.ell_pp,
                        parts,
                        prepare: &prepare,
                        read: &read,
                        fingerprint: &fingerprint,
                    };
                    let (com, mut st) = pcs.commit_multilinear_ext_parts(&parted, &seed)?;
                    parts_commit = Some((coeffs.fingerprint(), compact.digest()));
                    pcs.shed(&mut st);
                    (com, st)
                }
                PadRule::Field => {
                    // The coefficients as the Möbius transform of the base table and the pad
                    // (`LiftedCoeffs`), which the base PCS may read one at a time instead of
                    // holding them, or their packed message, over the field; the state then holds
                    // no message until the opening, which reads the same coefficients again
                    // (`BasePcs::shed` for a base PCS that formed them). The prover lends its
                    // table, which becomes the coefficients in place and comes back by the
                    // inverse transform (`LiftedCoeffs::into_table`): the same table, as its
                    // entries are reduced (`w_table`), without a copy next to it.
                    let coeffs =
                        LiftedCoeffs::from_table(field, prover.take_w_table(), prover.pad_entry())?;
                    let (com, mut st) = pcs.commit_multilinear_ext_lifted(&coeffs, &seed)?;
                    prover.restore_w_table(coeffs.into_table()?)?;
                    pcs.shed(&mut st);
                    (com, st)
                }
                PadRule::Residues => {
                    let mut coeffs = prover.w_table().to_vec();
                    mobius(field.zq(), &mut coeffs)?;
                    pcs.commit_multilinear(&coeffs, &seed)?
                }
            };
            (st, pcs.commitment_to_words(&com))
        };
        let (g0, g1) = prover.blinders();
        let seed = rng.base_pcs(ClaimedPoly::G0.seed_index(false))?;
        let (com_g0, st_g0) = pcs.commit_vector(&blinder_coefficients(g0), &seed)?;
        let seed = rng.base_pcs(ClaimedPoly::G1.seed_index(false))?;
        let (com_g1, st_g1) = pcs.commit_vector(&blinder_coefficients(g1), &seed)?;
        (
            States::Separate {
                w: st_w,
                g0: st_g0,
                g1: st_g1,
            },
            [
                com_w,
                pcs.commitment_to_words(&com_g0),
                pcs.commitment_to_words(&com_g1),
            ],
        )
    };
    // The commitment was the last reader of the table itself: the rounds read it compactly
    // (`PartyProver::compact`), the same entries in a byte each outside the rows of `ind_rows`,
    // and the opening forms it again (`PartyProver::into_parts`).
    prover.compact();
    // Step 4.
    let (s0, s1) = prover.hypercube_sums();
    let sums = all_gather(comm, ALL_GATHER_SUMS, n, &[s0, s1])?;
    let (g0_sums, g1_sums) = (column(&sums, 0), column(&sums, 1));
    let commitments = all_gather_words(comm, ALL_GATHER_COMMITMENTS, n, &local)?;
    ch.absorb_exts(LABEL_G0, &g0_sums);
    ch.absorb_exts(LABEL_G1, &g1_sums);
    ch.absorb_words(LABEL_COMMIT_W, &commitments.w);
    ch.absorb_words(LABEL_COMMIT_G0, &commitments.g0);
    ch.absorb_words(LABEL_COMMIT_G1, &commitments.g1);
    let coins = ch.sumcheck_coins(field, l.ell_pp, l.log_n, l.log_nu)?;
    coins.validate(l, ctx.q())?;
    // Step 5.
    // M* by its parts: round 1 forms its entries where it reads them, and the first bind forms
    // the table bound to a_1, so that the table of 2^l'' entries is never held.
    let eq1 = EqSplit::new(field, &coins.tau1)?;
    let mstar = MStarParts::from_row_terms(ctx, &mut rows, e_matrix, eq1, &coins.alpha)?;
    drop(rows);
    if lean {
        // The last row of M is read: a lean run releases the public matrices.
        ctx.release_public_params();
    }
    prover.start_parts(&coins, mstar)?;
    // Step 6.
    let mut rounds = Vec::with_capacity(l.ell_pp);
    let mut values = Vec::with_capacity(l.ell_pp);
    for r in 1..=l.ell_pp {
        let v = prover.round_values()?;
        let mut local = flatten_exts(&v.h0);
        local.extend(flatten_exts(&v.h1));
        let sum = unflatten_exts::<K>(&comm.fah(FAH_ROUND, &local)?, l.d0 + 1 + l.d1 + 1)?;
        let (h0, h1) = sum.split_at(l.d0 + 1);
        ch.absorb_exts(LABEL_H0, h0);
        ch.absorb_exts(LABEL_H1, h1);
        let a = ch.round_coin(field, r)?;
        prover.bind(&a)?;
        rounds.push(RoundMessage {
            h0: h0.to_vec(),
            h1: h1.to_vec(),
        });
        values.push(v);
    }
    // Step 7.
    let mine = prover.final_values()?;
    let finals = all_gather(comm, ALL_GATHER_FINAL, n, &[mine.0, mine.1, mine.2])?;
    let finals = FinalValues {
        w: column(&finals, 0),
        g0: column(&finals, 1),
        g1: column(&finals, 2),
    };
    check_len("final values (one per party)", n, finals.w.len())?;
    ch.absorb_exts(LABEL_FINAL_W, &finals.w);
    ch.absorb_exts(LABEL_FINAL_G0, &finals.g0);
    ch.absorb_exts(LABEL_FINAL_G1, &finals.g1);
    // Step 8. The prover's parts: its table goes to the share's opening, which forms the
    // coefficients of step 3 again from it and frees it, so that it is not held through the
    // opening (the private output forms it again at the end).
    let (w_base, pad, g0, g1, point) = prover.into_parts_held();
    let mut base = Some(w_base);
    let expected = [mine.0, mine.1, mine.2];
    let mut proofs: [Vec<u64>; 3] = Default::default();
    // The contexts in the order of the verifier, whatever the base PCS does with them.
    let contexts: [[u8; 32]; 3] =
        ClaimedPoly::ORDER.map(|poly| ch.context(&opening_label(party, poly)));
    let context_of = |poly: ClaimedPoly| {
        let i = ClaimedPoly::ORDER
            .iter()
            .position(|p| *p == poly)
            .unwrap_or(0);
        contexts[i]
    };
    match states {
        States::Merged(st) => {
            // One proof of the three values, under the share polynomial's context.
            drop(base.take());
            let seed = rng.base_pcs(ClaimedPoly::W.seed_index(true))?;
            let weights0 = blinder_weights(field, &point, l.d0);
            let weights1 = blinder_weights(field, &point, l.d1);
            let (values, proof) = pcs.prove_merged(
                &st,
                &point,
                &weights0,
                &weights1,
                &context_of(ClaimedPoly::W),
                &seed,
            )?;
            for (poly, value) in [ClaimedPoly::W, ClaimedPoly::G0, ClaimedPoly::G1]
                .into_iter()
                .zip(values)
            {
                if field.reduce(&value) != expected[slot(poly)] {
                    return Err(Error::OpeningMismatch { party, poly });
                }
            }
            proofs[slot(ClaimedPoly::W)] = pcs.proof_to_words(&proof);
        }
        States::Separate {
            w: st_w,
            g0: st_g0,
            g1: st_g1,
        } => {
            // The share's state goes to its opening, the last of the three (`ClaimedPoly::ORDER`),
            // which may free what it no longer reads (`BasePcs::prove_multilinear_ext_owned`) and
            // forms again what the state shed after its commitment. The three proofs then go to
            // the party-level step (`BasePcs::finish_openings`), which encodes them.
            let mut st_w = Some(st_w);
            if l.pad_rule != PadRule::Field {
                drop(base.take());
            }
            let mut opened: [Option<P::Proof>; 3] = [None, None, None];
            for poly in ClaimedPoly::ORDER {
                let context = context_of(poly);
                let seed = rng.base_pcs(poly.seed_index(true))?;
                let (value, proof) = match poly {
                    ClaimedPoly::W => {
                        let st = st_w.take().ok_or_else(|| {
                            Error::State("the share polynomial is opened once".into())
                        })?;
                        let (value, proof) = match l.pad_rule {
                            PadRule::Field => {
                                // The coefficients of step 3 again, from the same table: in parts
                                // if the commitment read them in parts, otherwise the Möbius
                                // transform of the table in place.
                                let base = base.take().ok_or_else(|| {
                                    Error::State("the share's table is read once".into())
                                })?;
                                match (base, parts_commit) {
                                    (Base::Compact(table), Some((fingerprint, digest))) => {
                                        if table.digest() != digest {
                                            return Err(Error::State(
                                                "the share's table changed after its commitment"
                                                    .into(),
                                            ));
                                        }
                                        let parts = (table.entries() >> 26).max(1);
                                        let coeffs = CompactCoeffs::new(field, &table, pad, parts)?;
                                        let prepare = |p: usize| coeffs.prepare(p);
                                        let read = |start: usize, out: &mut [Ext<K>]| {
                                            coeffs.read(start, out)
                                        };
                                        let fingerprint = || fingerprint;
                                        let parted = PartedCoeffs {
                                            vars: l.ell_pp,
                                            parts,
                                            prepare: &prepare,
                                            read: &read,
                                            fingerprint: &fingerprint,
                                        };
                                        pcs.prove_multilinear_ext_parts(
                                            st, &parted, &point, &context, &seed,
                                        )?
                                    }
                                    (base, _) => {
                                        let coeffs = LiftedCoeffs::from_table(
                                            field,
                                            base.into_dense(),
                                            pad,
                                        )?;
                                        pcs.prove_multilinear_ext_lifted(
                                            st, coeffs, &point, &context, &seed,
                                        )?
                                    }
                                }
                            }
                            PadRule::Residues => {
                                pcs.prove_multilinear(&st, &point, &context, &seed)?
                            }
                        };
                        (value, proof)
                    }
                    ClaimedPoly::G0 | ClaimedPoly::G1 => {
                        let (st, degree) = if poly == ClaimedPoly::G0 {
                            (&st_g0, l.d0)
                        } else {
                            (&st_g1, l.d1)
                        };
                        let weights = blinder_weights(field, &point, degree);
                        pcs.prove_inner_product(st, &weights, &context, &seed)?
                    }
                };
                if field.reduce(&value) != expected[slot(poly)] {
                    return Err(Error::OpeningMismatch { party, poly });
                }
                opened[slot(poly)] = Some(proof);
            }
            let [Some(w), Some(g0), Some(g1)] = opened else {
                return Err(Error::State("each polynomial is opened once".into()));
            };
            proofs = pcs.finish_openings([w, g0, g1])?;
        }
    }
    let openings = all_gather_words(comm, ALL_GATHER_OPENINGS, n, &proofs)?;
    drop(base);
    // The private output's table, formed again as in steps 1 and 2 (the prover never changes
    // its table, so this is the same table); a lean run leaves it empty.
    let w_table = match &share {
        Some(share) => {
            let mut table = with_rows!(share, |z, _y| w_table_rows(ctx, z, &quotient))?;
            if let Some(residues) = &pad_residues {
                put_pad_residues(l, &mut table, residues)?;
            }
            table
        }
        None => Vec::new(),
    };
    Ok((
        SumcheckTranscript {
            g0_sums,
            g1_sums,
            commitments,
            rounds,
            finals,
            openings,
        },
        SumcheckPrivate {
            party,
            quotient,
            w_table,
            pad,
            g0,
            g1,
            coins,
            point,
            rounds: values,
        },
    ))
}
