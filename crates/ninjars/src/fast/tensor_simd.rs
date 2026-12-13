//! Multi-row evaluation of the fast tensor numerator (`tensor.rs`).
//!
//! Two ways to evaluate many rows of one numerator call:
//!
//! - **Lane-vector Horner sweeps.** Rows are packed `W` at a time (eight with
//!   AVX-512F, four with AVX2) into structure-of-arrays lane vectors
//!   ([`super::simd::CV`]) and swept together by the same generic
//!   `horner_jet_g` / `horner_scalar_g` as one row. The vector arithmetic is
//!   the scalar arithmetic lane by lane, so every row is bitwise its scalar
//!   value; rows of any kinematics mix freely. Coefficients are read from a
//!   lane-chunked copy ([`TensorAccel::ensure_soa`]) made once per coefficient
//!   set, so packing a row costs no coefficient transposition per cut.
//!
//! - **Shared-kinematics contraction** (opt-in: the `shared` argument of
//!   [`jet_rows`] and [`scalar_rows`]). Consecutive rows with bitwise identical cut
//!   vectors (`K` helicity or colour lanes of one phase-space point) share
//!   the monomial jets `J[k] = u^(R-deg k) monomial_k(x(u))` of the cut
//!   vectors: they are formed once (the `ten_build` recursion of
//!   `tensor_layout.rs`, one truncated jet product per monomial) and every
//!   row is the contraction `sum_k c_k J[k]`, four real matrix products with
//!   fused multiply-adds over packed rows. This reorders the sums of the
//!   Horner sweep, so its values agree with it to rounding (not bitwise):
//!   a cancellation the sweep resolves exactly may be lost (or the converse),
//!   so the engine never contracts in checked mode. Only monomials whose
//!   degree reaches the jet's truncation enter, and a run whose cut-vector
//!   components would take a monomial out of the normal binary64 range
//!   ([`shareable`]) is swept instead.

// Batches are `W + 1` entries: `as_chunks::<{ W + 1 }>` would need generic
// const expressions.
#![allow(clippy::chunks_exact_to_as_chunks)]

use std::marker::PhantomData;

use super::complex::{C64, CMom};
use super::simd::{CV, LaneKernel, LaneScratch, SimdLevel, dispatch, simd_level};
use super::tensor::{horner_jet_g, horner_scalar_g, splits};
use super::tensor_jets::Jet;
use super::tensor_layout::{block_offset, ncoeff, ncoeff_homogeneous};

/// The shortest run of rows with identical cut vectors that the
/// shared-kinematics contraction takes (shorter runs are swept).
pub(super) const SHARED_MIN_ROWS: usize = 4;

/// A slot of a lane batch that holds no row (row positions and chunk
/// indices are `usize`: no narrowing, and no position can reach it, since a
/// row list never holds `usize::MAX` entries).
const EMPTY: usize = usize::MAX;

/// Lane-vector state of a tensor numerator: the lane-chunked coefficients
/// and the kernels' workspaces.
#[derive(Clone, Debug, Default)]
pub(super) struct TensorAccel {
    /// Coefficients by chunks of `soa_width` lanes: per chunk and
    /// coefficient `k`, `soa_width` real parts then `soa_width` imaginary
    /// parts.
    soa: Vec<f64>,
    soa_width: usize,
    soa_shape: (usize, usize),
    soa_valid: bool,
    scratch: LaneScratch,
    batches: Vec<usize>,
    sweep: Vec<(usize, usize)>,
    run: Vec<(usize, usize)>,
    pub(super) xv: Vec<[CMom; 4]>,
    pub(super) jets: Vec<C64>,
    pub(super) work: Vec<C64>,
    mon: Vec<C64>,
    shared_jets: Vec<C64>,
}

/// The coefficients a numerator call reads.
#[derive(Clone, Copy)]
pub(super) struct Coefficients<'a> {
    /// Lane-major, `ncoeff` per lane.
    pub(super) c: &'a [C64],
    pub(super) rank: usize,
    pub(super) ncoeff: usize,
    pub(super) lanes: usize,
}

impl Coefficients<'_> {
    #[inline(always)]
    pub(super) fn lane(&self, lane: usize) -> &[C64] {
        &self.c[lane * self.ncoeff..(lane + 1) * self.ncoeff]
    }
}

impl TensorAccel {
    /// Forget the lane-chunked coefficients (they changed).
    #[inline]
    pub(super) fn invalidate(&mut self) {
        self.soa_valid = false;
    }

    /// The lane-chunked copy of `co` for vectors of `width` lanes.
    fn ensure_soa(&mut self, co: Coefficients, width: usize) {
        let shape = (co.lanes, co.ncoeff);
        if self.soa_valid && self.soa_width == width && self.soa_shape == shape {
            return;
        }
        let nc = co.ncoeff;
        let chunks = co.lanes.div_ceil(width);
        self.soa.clear();
        self.soa.resize(chunks * nc * 2 * width, 0.);
        for lane in 0..co.lanes {
            let (chunk, slot) = (lane / width, lane % width);
            let base = chunk * nc * 2 * width + slot;
            for (k, z) in co.lane(lane).iter().enumerate() {
                let at = base + k * 2 * width;
                self.soa[at] = z.re;
                self.soa[at + width] = z.im;
            }
        }
        self.soa_width = width;
        self.soa_shape = shape;
        self.soa_valid = true;
    }

    /// Grow the scalar sweep's workspace for jets of `l` components.
    fn scalar_work(&mut self, rank: usize, l: usize) {
        let level = if rank == 0 {
            1
        } else {
            ncoeff_homogeneous(rank - 1)
        };
        if self.work.len() < 2 * l * level {
            self.work.resize(2 * l * level, C64::ZERO);
        }
    }
}

/// Bitwise equality of cut vectors.
#[inline(always)]
fn same_vectors(a: &[CMom; 4], b: &[CMom; 4]) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}

/// Pack `rows` (`(row, lane)`) into batches of one lane chunk each: `[chunk,
/// entry of slot 0, ..., entry of slot W-1]` per batch, an entry being the
/// row's position in `rows` ([`EMPTY`]: none). A row goes to the first batch
/// of its lane's chunk whose slot is free, so repeated lanes (both solutions
/// of a box, both orientations) fill further batches.
fn assemble<const W: usize>(rows: &[(usize, usize)], out: &mut Vec<usize>) {
    out.clear();
    let stride = W + 1;
    let mut open = 0;
    let mut current = usize::MAX;
    for (row, &(_, lane)) in rows.iter().enumerate() {
        let (chunk, slot) = (lane / W, lane % W);
        if chunk != current {
            open = out.len();
            current = chunk;
        }
        let mut b = open;
        loop {
            if b == out.len() {
                out.push(chunk);
                out.extend([EMPTY; W]);
            }
            if out[b + 1 + slot] == EMPTY {
                out[b + 1 + slot] = row;
                break;
            }
            b += stride;
        }
    }
}

/// Packed rows below this count are evaluated one by one.
const MIN_OCCUPANCY: usize = 2;

/// The lane-vector Horner sweep of jets of `L` components.
struct SweepJets<'a, P, const L: usize> {
    co: Coefficients<'a>,
    soa: &'a [f64],
    rows: &'a [(usize, usize)],
    xv: &'a [[CMom; 4]],
    batches: &'a mut Vec<usize>,
    work: &'a mut [C64],
    out: &'a mut [[C64; L]],
    jet: PhantomData<P>,
}

impl<P: Jet<L>, const L: usize> LaneKernel for SweepJets<'_, P, L> {
    type Output = ();

    #[inline(always)]
    fn run<const W: usize, const FMA: bool>(self, scratch: &mut Vec<CV<W>>) {
        let Self {
            co,
            soa,
            rows,
            xv,
            batches,
            work,
            out,
            ..
        } = self;
        assemble::<W>(rows, batches);
        let level = if co.rank == 0 {
            1
        } else {
            ncoeff_homogeneous(co.rank - 1)
        };
        if scratch.len() < 2 * level * L {
            scratch.resize(2 * level * L, CV::ZERO);
        }
        let (a, b) = scratch[..2 * level * L].split_at_mut(level * L);
        let (cur, _) = a.as_chunks_mut::<L>();
        let (nxt, _) = b.as_chunks_mut::<L>();
        let chunk_len = co.ncoeff * 2 * W;
        for batch in batches.chunks_exact(W + 1) {
            let slots = &batch[1..];
            let occupancy = slots.iter().filter(|&&s| s != EMPTY).count();
            if occupancy < MIN_OCCUPANCY {
                for &p in slots.iter().filter(|&&s| s != EMPTY) {
                    let (row, lane) = rows[p];
                    out[row] = scalar_jet::<P, L>(co.lane(lane), co.rank, &xv[row], work);
                }
                continue;
            }
            let mut xs = [[CV::<W>::ZERO; 4]; 4];
            for (w, &p) in slots.iter().enumerate() {
                if p == EMPTY {
                    continue;
                }
                let v = &xv[rows[p].0];
                for mu in 0..4 {
                    for s in 0..4 {
                        xs[mu][s].re[w] = v[s][mu].re;
                        xs[mu][s].im[w] = v[s][mu].im;
                    }
                }
            }
            let base = batch[0] * chunk_len;
            let block = &soa[base..base + chunk_len];
            let jet = horner_jet_g::<P, CV<W>, L>(
                |k| CV::load(&block[k * 2 * W..]),
                co.rank,
                &xs,
                cur,
                nxt,
            );
            for (w, &p) in slots.iter().enumerate() {
                if p != EMPTY {
                    out[rows[p].0] = std::array::from_fn(|l| jet[l].lane(w));
                }
            }
        }
    }
}

#[inline(always)]
pub(super) fn scalar_jet<P: Jet<L>, const L: usize>(
    c: &[C64],
    rank: usize,
    xv: &[CMom; 4],
    work: &mut [C64],
) -> [C64; L] {
    super::tensor::horner_jet::<P, L>(c, rank, xv, work)
}

/// The lane-vector Horner sweep of `N(q)` (`all_blocks`) or of its top
/// block.
struct SweepScalar<'a> {
    co: Coefficients<'a>,
    soa: &'a [f64],
    rows: &'a [(usize, usize)],
    q: &'a [[CMom; 4]],
    all_blocks: bool,
    batches: &'a mut Vec<usize>,
    work: &'a mut [C64],
    out: &'a mut [C64],
}

impl LaneKernel for SweepScalar<'_> {
    type Output = ();

    #[inline(always)]
    fn run<const W: usize, const FMA: bool>(self, scratch: &mut Vec<CV<W>>) {
        let Self {
            co,
            soa,
            rows,
            q,
            all_blocks,
            batches,
            work,
            out,
        } = self;
        assemble::<W>(rows, batches);
        let level = if co.rank == 0 {
            1
        } else {
            ncoeff_homogeneous(co.rank - 1)
        };
        if scratch.len() < 2 * level {
            scratch.resize(2 * level, CV::ZERO);
        }
        let (cur, nxt) = scratch[..2 * level].split_at_mut(level);
        let chunk_len = co.ncoeff * 2 * W;
        for batch in batches.chunks_exact(W + 1) {
            let slots = &batch[1..];
            let occupancy = slots.iter().filter(|&&s| s != EMPTY).count();
            if occupancy < MIN_OCCUPANCY {
                for &p in slots.iter().filter(|&&s| s != EMPTY) {
                    let (row, lane) = rows[p];
                    out[row] = super::tensor::horner_scalar(
                        co.lane(lane),
                        co.rank,
                        &q[row][0],
                        all_blocks,
                        work,
                    );
                }
                continue;
            }
            let mut xs = [CV::<W>::ZERO; 4];
            for (w, &p) in slots.iter().enumerate() {
                if p == EMPTY {
                    continue;
                }
                let v = &q[rows[p].0][0];
                for mu in 0..4 {
                    xs[mu].re[w] = v[mu].re;
                    xs[mu].im[w] = v[mu].im;
                }
            }
            let base = batch[0] * chunk_len;
            let block = &soa[base..base + chunk_len];
            let value = horner_scalar_g::<CV<W>>(
                |k| CV::load(&block[k * 2 * W..]),
                co.rank,
                &xs,
                all_blocks,
                cur,
                nxt,
            );
            for (w, &p) in slots.iter().enumerate() {
                if p != EMPTY {
                    out[rows[p].0] = value.lane(w);
                }
            }
        }
    }
}

/// `acc += c x` lane by lane, with `x` the same for every lane (fused
/// multiply-adds when `FMA`).
#[inline(always)]
fn complex_axpy<const W: usize, const FMA: bool>(acc: &mut CV<W>, c: &CV<W>, x: C64) {
    for w in 0..W {
        if FMA {
            acc.re[w] = c.re[w].mul_add(x.re, acc.re[w]);
            acc.re[w] = (-c.im[w]).mul_add(x.im, acc.re[w]);
            acc.im[w] = c.re[w].mul_add(x.im, acc.im[w]);
            acc.im[w] = c.im[w].mul_add(x.re, acc.im[w]);
        } else {
            acc.re[w] += c.re[w] * x.re - c.im[w] * x.im;
            acc.im[w] += c.re[w] * x.im + c.im[w] * x.re;
        }
    }
}

/// The shared-kinematics contraction `out[row] = sum_k c_k J[k - kstart]`
/// of rows that share the monomial jets `j`.
///
/// Extension point for lanes whose coefficients are complex conjugates of
/// each other (e.g. helicity-flipped lanes of real couplings): with
/// `c = a + i b`, the sums `S_a = sum a_k J_k` and `S_b = sum b_k J_k` give
/// both `S_a + i S_b` and the conjugate lane's `S_a - i S_b` for one
/// contraction. Not wired up: no caller declares such pairs yet.
struct Contract<'a, const L: usize> {
    co: Coefficients<'a>,
    soa: &'a [f64],
    rows: &'a [(usize, usize)],
    kstart: usize,
    j: &'a [[C64; L]],
    batches: &'a mut Vec<usize>,
    out: &'a mut [[C64; L]],
}

impl<const L: usize> LaneKernel for Contract<'_, L> {
    type Output = ();

    #[inline(always)]
    fn run<const W: usize, const FMA: bool>(self, _scratch: &mut Vec<CV<W>>) {
        let Self {
            co,
            soa,
            rows,
            kstart,
            j,
            batches,
            out,
        } = self;
        assemble::<W>(rows, batches);
        let chunk_len = co.ncoeff * 2 * W;
        for batch in batches.chunks_exact(W + 1) {
            let slots = &batch[1..];
            let occupancy = slots.iter().filter(|&&s| s != EMPTY).count();
            if occupancy < MIN_OCCUPANCY {
                for &p in slots.iter().filter(|&&s| s != EMPTY) {
                    let (row, lane) = rows[p];
                    let c = &co.lane(lane)[kstart..];
                    let mut acc = [C64::ZERO; L];
                    for (ck, jk) in c.iter().zip(j) {
                        for l in 0..L {
                            acc[l] += *ck * jk[l];
                        }
                    }
                    out[row] = acc;
                }
                continue;
            }
            let base = batch[0] * chunk_len;
            let block = &soa[base + kstart * 2 * W..base + chunk_len];
            let mut acc = [CV::<W>::ZERO; L];
            for (k, jk) in j.iter().enumerate() {
                let c = CV::<W>::load(&block[k * 2 * W..]);
                for l in 0..L {
                    complex_axpy::<W, FMA>(&mut acc[l], &c, jk[l]);
                }
            }
            for (w, &p) in slots.iter().enumerate() {
                if p != EMPTY {
                    out[rows[p].0] = std::array::from_fn(|l| acc[l].lane(w));
                }
            }
        }
    }
}

/// The map of one multiplication by `u` on the components of jet `P`
/// (`None`: dropped by the truncation), found from the jet product itself:
/// the reference of the generated [`Jet::U_SHIFT`].
#[cfg(test)]
pub(super) fn u_shift<P: Jet<L>, const L: usize>() -> [Option<usize>; L] {
    let x = [C64::ZERO, C64::ONE, C64::ZERO, C64::ZERO];
    std::array::from_fn(|c| {
        let mut g = [C64::ZERO; L];
        g[c] = C64::ONE;
        let mut o = [C64::ZERO; L];
        P::mul_set(&mut o, &g, &x);
        o.iter().position(|z| *z != C64::ZERO)
    })
}

/// The monomial jets `J[k] = u^(R - deg k) monomial_k(x(u))` of the cut
/// vectors `xv` for the monomials whose degree reaches the jet's
/// truncation, `k >= kstart`; returns `kstart`. Then `horner_jet::<P>(c)
/// = sum_k c_k J[k]` up to rounding.
pub(super) fn monomial_jets<P: Jet<L>, const L: usize>(
    rank: usize,
    xv: &[CMom; 4],
    mon: &mut Vec<C64>,
    j: &mut Vec<C64>,
) -> usize {
    let top = (0..5).rev().find(|&p| P::PURE[p].is_some()).unwrap_or(0);
    let low = rank.saturating_sub(top);
    let kstart = block_offset(low);
    let total = ncoeff(rank);
    mon.clear();
    mon.resize(total * L, C64::ZERO);
    j.clear();
    j.resize((total - kstart) * L, C64::ZERO);
    let (mon, _) = mon.as_chunks_mut::<L>();
    let (jets, _) = j.as_chunks_mut::<L>();
    mon[0][0] = C64::ONE;
    let xs: [[C64; 4]; 4] = std::array::from_fn(|mu| std::array::from_fn(|s| xv[s][mu]));
    for d in 1..=rank {
        let (r1, r2, r3) = splits(d);
        let (lower, upper) = mon.split_at_mut(block_offset(d));
        let prev = &lower[block_offset(d - 1)..];
        let block = &mut upper[..ncoeff_homogeneous(d)];
        P::mul_set(&mut block[0], &prev[0], &xs[0]);
        for i in 0..r1 {
            P::mul_set(&mut block[1 + i], &prev[i], &xs[1]);
        }
        for i in 0..r2 {
            P::mul_set(&mut block[1 + r1 + i], &prev[i], &xs[2]);
        }
        for i in 0..r3 {
            P::mul_set(&mut block[1 + r1 + r2 + i], &prev[i], &xs[3]);
        }
    }
    // `shift[p][c]`: where `u^p` moves component `c` (`p <= rank - low`,
    // at most the jet's truncation order).
    let mut shift = [[None::<usize>; L]; 5];
    shift[0] = std::array::from_fn(Some);
    for p in 1..=rank - low {
        shift[p] = shift[p - 1].map(|t| t.and_then(|t| P::U_SHIFT[t]));
    }
    for d in low..=rank {
        let to = &shift[rank - d];
        for k in block_offset(d)..ncoeff(d) {
            let target = &mut jets[k - kstart];
            for (c, &z) in mon[k].iter().enumerate() {
                if let Some(t) = to[c] {
                    target[t] = z;
                }
            }
        }
    }
    kstart
}

/// The plain monomials `monomial_k(q)`, `k < ncoeff(rank)`.
pub(super) fn monomial_values(rank: usize, q: &CMom, mon: &mut Vec<C64>) {
    mon.clear();
    mon.resize(ncoeff(rank), C64::ZERO);
    mon[0] = C64::ONE;
    for d in 1..=rank {
        let (r1, r2, r3) = splits(d);
        let (lower, upper) = mon.split_at_mut(block_offset(d));
        let prev = &lower[block_offset(d - 1)..];
        let block = &mut upper[..ncoeff_homogeneous(d)];
        block[0] = prev[0] * q[0];
        for i in 0..r1 {
            block[1 + i] = prev[i] * q[1];
        }
        for i in 0..r2 {
            block[1 + r1 + i] = prev[i] * q[2];
        }
        for i in 0..r3 {
            block[1 + r1 + r2 + i] = prev[i] * q[3];
        }
    }
}

/// Products of `rank` nonzero cut-vector components stay within
/// `[SHARED_TINY, SHARED_HUGE]` (normal binary64, with room for the jet
/// sums and for full relative precision) for a run to be contracted.
const SHARED_TINY: f64 = f64::from_bits(((1023 - 960) as u64) << 52); // 2^-960
const SHARED_HUGE: f64 = f64::from_bits(((1023 + 960) as u64) << 52); // 2^960

/// Whether the monomials of degree `<= rank` in the components of `xv`
/// (real and imaginary parts, every slot) are formed in the normal binary64
/// range: every component finite and, from rank 2 on, every product of
/// `rank` nonzero parts between [`SHARED_TINY`] and [`SHARED_HUGE`]. Else a
/// monomial could underflow or overflow where the Horner sweep, which
/// multiplies the coefficients in first, stays representable (`1e300 q0²` at
/// `q0 = 1e-170`), and the run is swept instead.
pub(super) fn shareable(rank: usize, xv: &[CMom; 4]) -> bool {
    let (mut big, mut small) = (0_f64, f64::INFINITY);
    for z in xv.iter().flatten() {
        for x in [z.re.abs(), z.im.abs()] {
            if !x.is_finite() {
                return false;
            }
            big = big.max(x);
            if x != 0. {
                small = small.min(x);
            }
        }
    }
    if rank < 2 || big == 0. {
        return true;
    }
    let Ok(r) = i32::try_from(rank) else {
        return false;
    };
    big.powi(r) <= SHARED_HUGE && small.powi(r) >= SHARED_TINY
}

/// Rows `r..e` start a run of identical cut vectors worth contracting
/// (with `shared`; else every run is one row long).
#[inline(always)]
fn shared_run(shared: bool, xv: &[[CMom; 4]], r: usize) -> usize {
    let mut e = r + 1;
    if shared {
        while e < xv.len() && same_vectors(&xv[e], &xv[r]) {
            e += 1;
        }
    }
    e
}

/// The jets `horner_jet::<P>` of every row (`accel.xv` its cut vectors,
/// `row_lanes` its lane), into `accel.jets` (`L` per row). With `shared`,
/// runs of at least [`SHARED_MIN_ROWS`] rows with identical, [`shareable`]
/// cut vectors are contracted with their shared monomial jets (agreeing with
/// the sweep to rounding); without, every row is bitwise its scalar sweep.
pub(super) fn jet_rows<P: Jet<L>, const L: usize>(
    co: Coefficients,
    accel: &mut TensorAccel,
    row_lanes: &[usize],
    shared: bool,
) {
    let level = simd_level();
    let rows = row_lanes.len();
    accel.jets.clear();
    accel.jets.resize(rows * L, C64::ZERO);
    if level == SimdLevel::Scalar && !shared {
        accel.scalar_work(co.rank, L);
        let (out, _) = accel.jets.as_chunks_mut::<L>();
        for row in 0..rows {
            out[row] = scalar_jet::<P, L>(
                co.lane(row_lanes[row]),
                co.rank,
                &accel.xv[row],
                &mut accel.work,
            );
        }
        return;
    }
    let width = level.width();
    accel.ensure_soa(co, width);
    accel.scalar_work(co.rank, L);
    accel.sweep.clear();
    let mut r = 0;
    while r < rows {
        let e = shared_run(shared, &accel.xv, r);
        if e - r >= SHARED_MIN_ROWS && shareable(co.rank, &accel.xv[r]) {
            let kstart = monomial_jets::<P, L>(
                co.rank,
                &accel.xv[r],
                &mut accel.mon,
                &mut accel.shared_jets,
            );
            if !accel.shared_jets.iter().all(|z| z.is_finite()) {
                accel.sweep.extend((r..e).map(|row| (row, row_lanes[row])));
                r = e;
                continue;
            }
            accel.run.clear();
            accel.run.extend((r..e).map(|row| (row, row_lanes[row])));
            let (out, _) = accel.jets.as_chunks_mut::<L>();
            let (j, _) = accel.shared_jets.as_chunks::<L>();
            dispatch(
                level,
                Contract::<L> {
                    co,
                    soa: &accel.soa,
                    rows: &accel.run,
                    kstart,
                    j,
                    batches: &mut accel.batches,
                    out,
                },
                &mut accel.scratch,
            );
            let (out, _) = accel.jets.as_chunks::<L>();
            for row in r..e {
                if !out[row].iter().all(|z| z.is_finite()) {
                    accel.sweep.push((row, row_lanes[row]));
                }
            }
        } else {
            accel.sweep.extend((r..e).map(|row| (row, row_lanes[row])));
        }
        r = e;
    }
    if accel.sweep.is_empty() {
        return;
    }
    let (out, _) = accel.jets.as_chunks_mut::<L>();
    if level == SimdLevel::Scalar {
        for &(row, lane) in &accel.sweep {
            out[row] = scalar_jet::<P, L>(co.lane(lane), co.rank, &accel.xv[row], &mut accel.work);
        }
        return;
    }
    dispatch(
        level,
        SweepJets::<P, L> {
            co,
            soa: &accel.soa,
            rows: &accel.sweep,
            xv: &accel.xv,
            batches: &mut accel.batches,
            work: &mut accel.work,
            out,
            jet: PhantomData,
        },
        &mut accel.scratch,
    );
}

/// `horner_scalar` of every row (`accel.xv[row][0]` its momentum), into
/// `accel.jets` (one per row); `shared` as in [`jet_rows`].
pub(super) fn scalar_rows(
    co: Coefficients,
    accel: &mut TensorAccel,
    row_lanes: &[usize],
    all_blocks: bool,
    shared: bool,
) {
    let level = simd_level();
    let rows = row_lanes.len();
    accel.jets.clear();
    accel.jets.resize(rows, C64::ZERO);
    if level == SimdLevel::Scalar && !shared {
        accel.scalar_work(co.rank, 1);
        for (row, &lane) in row_lanes.iter().enumerate() {
            accel.jets[row] = super::tensor::horner_scalar(
                co.lane(lane),
                co.rank,
                &accel.xv[row][0],
                all_blocks,
                &mut accel.work,
            );
        }
        return;
    }
    let width = level.width();
    accel.ensure_soa(co, width);
    accel.scalar_work(co.rank, 1);
    accel.sweep.clear();
    let mut r = 0;
    while r < rows {
        let e = shared_run(shared, &accel.xv, r);
        if e - r >= SHARED_MIN_ROWS && shareable(co.rank, &accel.xv[r]) {
            monomial_values(co.rank, &accel.xv[r][0], &mut accel.mon);
            let kstart = if all_blocks { 0 } else { block_offset(co.rank) };
            accel.shared_jets.clear();
            accel.shared_jets.extend_from_slice(&accel.mon[kstart..]);
            if !accel.shared_jets.iter().all(|z| z.is_finite()) {
                accel.sweep.extend((r..e).map(|row| (row, row_lanes[row])));
                r = e;
                continue;
            }
            accel.run.clear();
            accel.run.extend((r..e).map(|row| (row, row_lanes[row])));
            let (out, _) = accel.jets.as_chunks_mut::<1>();
            let (j, _) = accel.shared_jets.as_chunks::<1>();
            dispatch(
                level,
                Contract::<1> {
                    co,
                    soa: &accel.soa,
                    rows: &accel.run,
                    kstart,
                    j,
                    batches: &mut accel.batches,
                    out,
                },
                &mut accel.scratch,
            );
            for row in r..e {
                if !accel.jets[row].is_finite() {
                    accel.sweep.push((row, row_lanes[row]));
                }
            }
        } else {
            accel.sweep.extend((r..e).map(|row| (row, row_lanes[row])));
        }
        r = e;
    }
    if accel.sweep.is_empty() {
        return;
    }
    if level == SimdLevel::Scalar {
        for &(row, lane) in &accel.sweep {
            accel.jets[row] = super::tensor::horner_scalar(
                co.lane(lane),
                co.rank,
                &accel.xv[row][0],
                all_blocks,
                &mut accel.work,
            );
        }
        return;
    }
    dispatch(
        level,
        SweepScalar {
            co,
            soa: &accel.soa,
            rows: &accel.sweep,
            q: &accel.xv,
            all_blocks,
            batches: &mut accel.batches,
            work: &mut accel.work,
            out: &mut accel.jets,
        },
        &mut accel.scratch,
    );
}
