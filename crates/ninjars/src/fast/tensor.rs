//! Ninja's tensor numerator (`tensor_ninja.cc`) for the fast engine.
//!
//! A rank-`R` numerator is `N(q) = sum_k c_k monomial_k(q)` in the
//! [`super::tensor_layout`] ordering (identical to Ninja's `TensorNumerator`
//! and MadLoop). Like the original it ignores `mu²`: only the four-dimensional
//! loop momentum enters.
//!
//! Instead of materializing symmetric tensor powers of the cut vectors (as the
//! original does), every expansion is a single transposed Horner sweep over
//! the coefficient blocks with truncated jets. For `q = t (e3 + u a + u² s e4)`
//! with `u = 1/t` the homogenized numerator
//! `t^-R N(q) = sum_d u^(R-d) N_d(e3 + u a + u² s e4)` is evaluated as a
//! polynomial in `u` truncated at `u^mindeg`, with exact polynomial dependence
//! on `s = param + mu²` (and on `x` for double cuts). Each coefficient of the
//! tensor is touched once per expansion; only orders requested by `mindeg`
//! are formed.
//!
//! Rank n+2 (triangle `mindeg` 5, bubble `mindeg` 4 and the three-term box
//! expansion) uses the separate, never-inlined `t3_expansion_x2`,
//! `t2_expansion_x2` and `mu_expansion_x2` with the `JetX2` jets, so the
//! rank <= n+1 expansions are compiled exactly as before (`t3_expansion` and
//! `t2_expansion` keep Ninja's depth limits).

use super::complex::{C64, CMom};
use super::numerator::{FastNumerator, t2_len, t2_len_le3, t3_len};
use super::simd::JetScalar;
use super::tensor_jets::{self as jets, Jet, JetX2};
use super::tensor_layout::{
    block_offset, checked_ncoeff, mu_block_offset, ncoeff, ncoeff_homogeneous, ncoeff_mu,
};
use super::tensor_simd::{Coefficients, TensorAccel, jet_rows, scalar_rows};
use crate::{Error, Result};

/// Batched Ninja/MadLoop tensor numerator with per-lane coefficients.
#[derive(Clone, Debug)]
pub struct TensorNumerator {
    rank: usize,
    ncoeff: usize,
    lanes: usize,
    coefficients: Vec<C64>,
    work: Vec<C64>,
    /// The coefficients at the declared rank while the numerator is presented
    /// at a lower one ([`FastNumerator::lower_rank`]); otherwise spare
    /// capacity for the next lowering.
    spare: Vec<C64>,
    /// The declared shape while lowered.
    declared: Option<Declared>,
    /// Lane-vector evaluation of many rows (`tensor_simd.rs`).
    accel: TensorAccel,
    /// [`Self::set_shared_kinematics`].
    shared: bool,
}

/// Shape of a [`TensorNumerator`] or [`super::MuTensorNumerator`] saved by
/// [`FastNumerator::lower_rank`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Declared {
    pub(super) rank: usize,
    pub(super) mu_powers: usize,
    pub(super) ncoeff: usize,
    pub(super) lanes: usize,
}

/// The rank of one lane of the [`ncoeff_mu`] layout (`mu_powers = 0`: a
/// plain tensor): the highest `d + 2k` over the non-zero coefficients of
/// degree `d` in the `mu^(2k)` block `T_k` (rank `rank - 2k`), or 0. A lane of
/// full rank usually has a non-zero coefficient at the start of the top
/// homogeneous block of `T_0`, which is tested first.
///
/// Always inlined, with the numerators' `lane_rank`, into the lane loops of
/// `declared_rank.rs`, which then compute the block bounds once per batch.
/// Called out of line (as LLVM chose after the replacement engines were
/// merged) it cost about 35 more instructions per lane on the live rank n+2
/// path (`ab_icount.rs`, width 32).
#[inline(always)]
pub(super) fn lane_rank_of(c: &[C64], rank: usize, mu_powers: usize) -> usize {
    if c[block_offset(rank)..ncoeff(rank)]
        .iter()
        .any(|z| *z != C64::ZERO)
    {
        return rank;
    }
    lane_rank_below_top(c, rank, mu_powers)
}

/// [`lane_rank_of`] once the top block of `T_0` is zero: each block is
/// scanned from its top degree down to the first non-zero coefficient.
#[cold]
fn lane_rank_below_top(c: &[C64], rank: usize, mu_powers: usize) -> usize {
    let mut found = 0;
    for k in 0..=mu_powers {
        let start = mu_block_offset(rank, k);
        for degree in (0..=rank - 2 * k).rev() {
            if degree + 2 * k <= found {
                break;
            }
            let block = start + block_offset(degree)..start + ncoeff(degree);
            if c[block].iter().any(|z| *z != C64::ZERO) {
                found = degree + 2 * k;
                break;
            }
        }
        if found == rank {
            break;
        }
    }
    found
}

/// The [`FastNumerator::lower_rank`] layout change, a plain copy: lanes
/// `lanes` of the lane-major `coefficients` (`ncoeff_mu(rank, mu_powers)` per
/// lane), each truncated to rank `lower`, written lane after lane to `out`.
/// Returns the lower shape `(mu_powers, ncoeff)`: the `mu²` blocks that keep
/// a rank `>= 0` and their coefficient count. The caller has checked that
/// the dropped coefficients (of degree above `lower`) are zero.
#[cold]
pub(super) fn lower_lanes(
    coefficients: &[C64],
    rank: usize,
    mu_powers: usize,
    lanes: &[usize],
    lower: usize,
    out: &mut Vec<C64>,
) -> (usize, usize) {
    let stride = ncoeff_mu(rank, mu_powers);
    let lower_mu = mu_powers.min(lower / 2);
    let lower_stride = ncoeff_mu(lower, lower_mu);
    out.clear();
    out.resize(lanes.len() * lower_stride, C64::ZERO);
    for (row, &lane) in lanes.iter().enumerate() {
        let source = &coefficients[lane * stride..(lane + 1) * stride];
        let target = &mut out[row * lower_stride..(row + 1) * lower_stride];
        for k in 0..=lower_mu {
            let (from, to, len) = (
                mu_block_offset(rank, k),
                mu_block_offset(lower, k),
                ncoeff(lower - 2 * k),
            );
            target[to..to + len].copy_from_slice(&source[from..from + len]);
        }
    }
    (lower_mu, lower_stride)
}

impl TensorNumerator {
    /// A rank-`rank` tensor numerator for `lanes` phase-space lanes with zero
    /// coefficients.
    pub fn new(rank: usize, lanes: usize) -> Self {
        let ncoeff = ncoeff(rank);
        let len = lanes
            .checked_mul(ncoeff)
            .expect("TensorNumerator::new: the coefficient count exceeds usize");
        // Two jet levels of at most thirteen components each.
        let level = if rank == 0 {
            1
        } else {
            ncoeff_homogeneous(rank - 1)
        };
        Self {
            rank,
            ncoeff,
            lanes,
            coefficients: vec![C64::ZERO; len],
            work: vec![C64::ZERO; 2 * 13 * level],
            spare: Vec::new(),
            declared: None,
            accel: TensorAccel::default(),
            shared: false,
        }
    }

    /// Contract runs of at least four consecutive rows with bitwise identical
    /// cut vectors (the lanes of one phase-space point, e.g. helicity or
    /// colour lanes evaluated together) with their shared monomial jets
    /// instead of one Horner sweep per row: the monomial jets of the cut are
    /// formed once and each row is a matrix product with its coefficients.
    ///
    /// Accuracy: the contraction sums the same terms as the Horner sweep in
    /// another order, so values agree with it to rounding, not bitwise, and
    /// a cancellation between terms is resolved differently (a lane whose
    /// terms cancel can lose digits the sweep keeps, or the converse). Runs
    /// whose cut-vector components would take a monomial out of the normal
    /// binary64 range (non-finite components, or products of `rank`
    /// components beyond `2^±960`) are swept instead; products of a
    /// coefficient and a monomial can still underflow where the sweep's
    /// partial products do not, and any row whose contracted output is
    /// non-finite is recomputed with the Horner sweep. Use it for unchecked
    /// evaluations only: checked evaluations
    /// ([`super::FastOptions::cancellation_rescue`]) reject a shared numerator
    /// with [`Error::Unsupported`], while
    /// [`super::FastAmplitude::evaluate_grouped_tensor`] turns it on only
    /// without `cancellation_rescue`. Default `false`: every value bitwise the
    /// scalar sweep's.
    pub fn set_shared_kinematics(&mut self, shared: bool) {
        self.shared = shared;
    }

    /// Whether [`Self::set_shared_kinematics`] is on.
    pub fn shared_kinematics(&self) -> bool {
        self.shared
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of coefficients per lane, `binomial(rank + 4, 4)`.
    pub fn ncoeff(&self) -> usize {
        self.ncoeff
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Change the number of lanes; coefficients of retained lanes are kept.
    /// Panics where `lanes * ncoeff` exceeds `usize`.
    pub fn set_lanes(&mut self, lanes: usize) {
        let len = lanes
            .checked_mul(self.ncoeff)
            .expect("TensorNumerator::set_lanes: the coefficient count exceeds usize");
        self.accel.invalidate();
        self.lanes = lanes;
        self.coefficients.resize(len, C64::ZERO);
    }

    /// Lane-major coefficients (`lanes * ncoeff`).
    pub fn coefficients(&self) -> &[C64] {
        &self.coefficients
    }

    pub fn coefficients_mut(&mut self) -> &mut [C64] {
        self.accel.invalidate();
        &mut self.coefficients
    }

    pub fn lane_coefficients(&self, lane: usize) -> &[C64] {
        &self.coefficients[lane * self.ncoeff..(lane + 1) * self.ncoeff]
    }

    pub fn lane_coefficients_mut(&mut self, lane: usize) -> &mut [C64] {
        self.accel.invalidate();
        &mut self.coefficients[lane * self.ncoeff..(lane + 1) * self.ncoeff]
    }

    /// Replace all coefficients with a lane-major `lanes * ncoeff` buffer.
    pub fn set_coefficients(&mut self, lanes: usize, coefficients: &[C64]) -> Result<()> {
        let expected = coefficient_count(self.ncoeff, lanes)?;
        if coefficients.len() != expected {
            return Err(Error::Shape {
                name: "tensor coefficients",
                expected,
                actual: coefficients.len(),
            });
        }
        self.accel.invalidate();
        self.lanes = lanes;
        self.coefficients.clear();
        self.coefficients.extend_from_slice(coefficients);
        Ok(())
    }

    fn lane(&self, lane: usize) -> Result<&[C64]> {
        if lane >= self.lanes {
            return Err(Error::Lane {
                lane,
                lanes: self.lanes,
            });
        }
        Ok(&self.coefficients[lane * self.ncoeff..(lane + 1) * self.ncoeff])
    }

    fn check_rows(rows: usize, out: usize, width: usize) -> Result<()> {
        if rows.checked_mul(width) != Some(out) {
            return Err(Error::Shape {
                name: "tensor numerator output",
                expected: rows.saturating_mul(width),
                actual: out,
            });
        }
        Ok(())
    }

    /// Plain evaluation `N(q)` (scalar Horner over all blocks).
    pub fn evaluate_lane(&mut self, lane: usize, q: &CMom) -> Result<C64> {
        self.lane(lane)?;
        let c = &self.coefficients[lane * self.ncoeff..(lane + 1) * self.ncoeff];
        Ok(horner_scalar(c, self.rank, q, true, &mut self.work))
    }
}

/// `lanes * ncoeff` coefficients, or `Err` where the count exceeds `usize`.
pub(super) fn coefficient_count(ncoeff: usize, lanes: usize) -> Result<usize> {
    let count = lanes.checked_mul(ncoeff).ok_or_else(|| {
        Error::Unsupported(format!(
            "tensor numerator of {lanes} lanes with {ncoeff} coefficients each: the coefficient count exceeds usize"
        ))
    })?;
    if count
        .checked_mul(std::mem::size_of::<C64>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(Error::Unsupported(format!(
            "tensor numerator of {lanes} lanes with {ncoeff} coefficients each: allocation size exceeds isize::MAX"
        )));
    }
    Ok(count)
}

/// Ten-build split sizes of the homogeneous rank-`d` block.
#[inline(always)]
pub(super) fn splits(d: usize) -> (usize, usize, usize) {
    (d, d * (d + 1) / 2, ncoeff_homogeneous(d - 1))
}

/// Scalar Horner evaluation of `N(q)` (all blocks) or of `N_R(q)` (top block).
#[inline]
pub(super) fn horner_scalar(
    c: &[C64],
    rank: usize,
    q: &CMom,
    all_blocks: bool,
    work: &mut [C64],
) -> C64 {
    if rank == 0 {
        return c[0];
    }
    let level = ncoeff_homogeneous(rank - 1);
    let (buf_a, buf_b) = work.split_at_mut(level);
    horner_scalar_g::<C64>(|k| c[k], rank, q, all_blocks, buf_a, &mut buf_b[..level])
}

/// [`horner_scalar`] for any [`JetScalar`] (one row, or one row per lane of
/// a lane vector): the same products and sums in the same order. `c(k)` is
/// coefficient `k`; `buf_a`, `buf_b` hold `ncoeff_homogeneous(rank - 1)`
/// entries each.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // index loops: the scalar sweep's order
pub(super) fn horner_scalar_g<T: JetScalar>(
    c: impl Fn(usize) -> T,
    rank: usize,
    q: &[T; 4],
    all_blocks: bool,
    buf_a: &mut [T],
    buf_b: &mut [T],
) -> T {
    if rank == 0 {
        return c(0);
    }
    let level = ncoeff_homogeneous(rank - 1);
    let (mut cur, mut nxt) = (&mut buf_a[..level], &mut buf_b[..level]);
    let mut d = rank;
    loop {
        let (r1, r2, r3) = splits(d);
        let next = &mut nxt[..r3];
        if d == rank {
            let off = block_offset(d);
            for i in 0..r3 {
                next[i] = c(off + 1 + r1 + r2 + i) * q[3];
            }
            for i in 0..r2 {
                next[i] += c(off + 1 + r1 + i) * q[2];
            }
            for i in 0..r1 {
                next[i] += c(off + 1 + i) * q[1];
            }
            next[0] += c(off) * q[0];
        } else {
            let g = &cur[..ncoeff_homogeneous(d)];
            for i in 0..r3 {
                next[i] = g[1 + r1 + r2 + i] * q[3];
            }
            for i in 0..r2 {
                next[i] += g[1 + r1 + i] * q[2];
            }
            for i in 0..r1 {
                next[i] += g[1 + i] * q[1];
            }
            next[0] += g[0] * q[0];
        }
        if all_blocks {
            let low = block_offset(d - 1);
            for i in 0..r3 {
                next[i] += c(low + i);
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
        if d == 1 {
            return cur[0];
        }
        d -= 1;
    }
}

/// Component index of `u^i s^j` in a T3 jet (Ninja's t3 layout).
pub(super) const fn t3_len_const(i: usize) -> usize {
    // t3_len(i - 1) with t3_len(-1) = 0
    let mut total = 0;
    let mut k = 0;
    while k < i {
        total += 1 + k / 2;
        k += 1;
    }
    total
}

/// Offset of order `u^i` in a T2 jet.
pub(super) const fn t2_offset(i: usize) -> usize {
    let mut total = 0;
    let mut k = 0;
    while k < i {
        total += 1 + k + k / 2 + k / 3;
        k += 1;
    }
    total
}

/// Truncated-jet transposed Horner sweep; returns the jet of
/// `sum_d u^(R-d) N_d(x(u))` with `x_mu(u) = sum_s slot_s(u) xv[s][mu]`.
///
/// Level `d` maps the homogeneous block of degree `d` (ten_build order:
/// `[x0 M0] ++ [x1 M(<d)] ++ [x2 M(<d(d+1)/2)] ++ [x3 M(all)]`) onto the
/// block of degree `d-1`: output entry `i` collects at most four products,
/// so every output jet is written once per level. The lower block `d-1`
/// enters at the pure power `u^(R-d+1)` (dropped beyond truncation).
#[inline(always)]
pub(super) fn horner_jet<P: Jet<L>, const L: usize>(
    c: &[C64],
    rank: usize,
    xv: &[CMom; 4],
    work: &mut [C64],
) -> [C64; L] {
    if rank == 0 {
        let mut result = [C64::ZERO; L];
        result[0] = c[0];
        return result;
    }
    let slot = |mu: usize| -> [C64; 4] { [xv[0][mu], xv[1][mu], xv[2][mu], xv[3][mu]] };
    let xs = [slot(0), slot(1), slot(2), slot(3)];
    let level = ncoeff_homogeneous(rank - 1);
    let (buf_a, buf_b) = work.split_at_mut(level * L);
    let (cur, _) = buf_a.as_chunks_mut::<L>();
    let (nxt, _) = buf_b[..level * L].as_chunks_mut::<L>();
    horner_jet_g::<P, C64, L>(|k| c[k], rank, &xs, cur, nxt)
}

/// [`horner_jet`] for any [`JetScalar`] (one row, or one row per lane of a
/// lane vector): the same jet products in the same order. `c(k)` is
/// coefficient `k`, `xs[mu][s]` the component `mu` of cut-vector slot `s`;
/// `cur` and `nxt` hold `ncoeff_homogeneous(rank - 1)` jets each.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // index loops: the scalar sweep's order
pub(super) fn horner_jet_g<P: Jet<L>, T: JetScalar, const L: usize>(
    c: impl Fn(usize) -> T,
    rank: usize,
    xs: &[[T; 4]; 4],
    cur: &mut [[T; L]],
    nxt: &mut [[T; L]],
) -> [T; L] {
    let mut result = [T::ZERO; L];
    if rank == 0 {
        result[0] = c(0);
        return result;
    }
    let level = ncoeff_homogeneous(rank - 1);
    let (mut cur, mut nxt) = (&mut cur[..level], &mut nxt[..level]);
    // Level R: scalar coefficients times the cut-vector slots.
    {
        let d = rank;
        let off = block_offset(d);
        let (r1, r2, r3) = splits(d);
        let (o1, o2, o3) = (off + 1, off + 1 + r1, off + 1 + r1 + r2);
        let out = &mut cur[..r3];
        for i in 0..r3 {
            P::first_set(&mut out[i], c(o3 + i), &xs[3]);
            if i < r2 {
                P::first_acc(&mut out[i], c(o2 + i), &xs[2]);
                if i < r1 {
                    P::first_acc(&mut out[i], c(o1 + i), &xs[1]);
                }
            }
        }
        P::first_acc(&mut out[0], c(off), &xs[0]);
        if let Some(pure) = P::PURE[1] {
            let low = block_offset(d - 1);
            for i in 0..r3 {
                out[i][pure] += c(low + i);
            }
        }
    }
    let mut cur_len = level;
    let mut d = rank - 1;
    while d >= 1 {
        let (r1, r2, r3) = splits(d);
        let g = &cur[..cur_len];
        let (g1, g2, g3) = (&g[1..1 + r1], &g[1 + r1..1 + r1 + r2], &g[1 + r1 + r2..]);
        let out = &mut nxt[..r3];
        for i in 0..r3 {
            P::mul_set(&mut out[i], &g3[i], &xs[3]);
            if i < r2 {
                P::mul_acc(&mut out[i], &g2[i], &xs[2]);
                if i < r1 {
                    P::mul_acc(&mut out[i], &g1[i], &xs[1]);
                }
            }
        }
        P::mul_acc(&mut out[0], &g[0], &xs[0]);
        let power = rank - d + 1;
        if let Some(pure) = P::PURE.get(power).copied().flatten() {
            let low = block_offset(d - 1);
            for i in 0..r3 {
                out[i][pure] += c(low + i);
            }
        }
        cur_len = r3;
        std::mem::swap(&mut cur, &mut nxt);
        d -= 1;
    }
    result.copy_from_slice(&cur[0]);
    result
}

/// [`horner_jet`] for the rank n+2 jets: identical sweep, with the six-entry
/// pure-power table of [`JetX2`] (a triangle at `mindeg` 5 keeps `u^5`).
/// `work` must hold `2 L ncoeff_homogeneous(rank - 1)` entries.
#[inline(always)]
pub(super) fn horner_jet_x2<P: JetX2<L>, const L: usize>(
    c: &[C64],
    rank: usize,
    xv: &[CMom; 4],
    work: &mut [C64],
) -> [C64; L] {
    let mut result = [C64::ZERO; L];
    if rank == 0 {
        result[0] = c[0];
        return result;
    }
    let slot = |mu: usize| -> [C64; 4] { [xv[0][mu], xv[1][mu], xv[2][mu], xv[3][mu]] };
    let xs = [slot(0), slot(1), slot(2), slot(3)];
    let level = ncoeff_homogeneous(rank - 1);
    let (buf_a, buf_b) = work.split_at_mut(level * L);
    let (mut cur, _) = buf_a.as_chunks_mut::<L>();
    let (mut nxt, _) = buf_b[..level * L].as_chunks_mut::<L>();
    {
        let d = rank;
        let off = block_offset(d);
        let (r1, r2, r3) = splits(d);
        let g = &c[off..off + ncoeff_homogeneous(d)];
        let (g1, g2, g3) = (&g[1..1 + r1], &g[1 + r1..1 + r1 + r2], &g[1 + r1 + r2..]);
        let out = &mut cur[..r3];
        for i in 0..r3 {
            P::first_set(&mut out[i], g3[i], &xs[3]);
            if i < r2 {
                P::first_acc(&mut out[i], g2[i], &xs[2]);
                if i < r1 {
                    P::first_acc(&mut out[i], g1[i], &xs[1]);
                }
            }
        }
        P::first_acc(&mut out[0], g[0], &xs[0]);
        if let Some(pure) = P::PURE_X2[1] {
            let low = &c[block_offset(d - 1)..block_offset(d - 1) + r3];
            for i in 0..r3 {
                out[i][pure] += low[i];
            }
        }
    }
    let mut cur_len = level;
    let mut d = rank - 1;
    while d >= 1 {
        let (r1, r2, r3) = splits(d);
        let g = &cur[..cur_len];
        let (g1, g2, g3) = (&g[1..1 + r1], &g[1 + r1..1 + r1 + r2], &g[1 + r1 + r2..]);
        let out = &mut nxt[..r3];
        for i in 0..r3 {
            P::mul_set(&mut out[i], &g3[i], &xs[3]);
            if i < r2 {
                P::mul_acc(&mut out[i], &g2[i], &xs[2]);
                if i < r1 {
                    P::mul_acc(&mut out[i], &g1[i], &xs[1]);
                }
            }
        }
        P::mul_acc(&mut out[0], &g[0], &xs[0]);
        let power = rank - d + 1;
        if let Some(pure) = P::PURE_X2.get(power).copied().flatten() {
            let low = &c[block_offset(d - 1)..block_offset(d - 1) + r3];
            for i in 0..r3 {
                out[i][pure] += low[i];
            }
        }
        cur_len = r3;
        std::mem::swap(&mut cur, &mut nxt);
        d -= 1;
    }
    result.copy_from_slice(&cur[0]);
    result
}

/// Work entries [`horner_jet_x2`] needs for a rank-`rank` block and jet
/// length `l` (two levels of `l` components).
pub(super) fn work_len_x2(rank: usize, l: usize) -> usize {
    let level = if rank == 0 {
        1
    } else {
        ncoeff_homogeneous(rank - 1)
    };
    2 * l * level
}

/// Convert the internal T3 jet (powers of `s = param + mu²`) to Ninja's
/// layout (powers of `mu²`).
#[inline(always)]
pub(super) fn t3_output<const L: usize>(
    jet: &[C64; L],
    mindeg: usize,
    param: C64,
    out: &mut [C64],
) {
    for i in 0..=mindeg {
        let o = t3_len_const(i);
        match i / 2 {
            0 => out[o] = jet[o],
            1 => {
                out[o] = jet[o] + param * jet[o + 1];
                out[o + 1] = jet[o + 1];
            }
            _ => {
                out[o] = jet[o] + param * jet[o + 1] + param * param * jet[o + 2];
                out[o + 1] = jet[o + 1] + param * jet[o + 2] * 2.;
                out[o + 2] = jet[o + 2];
            }
        }
    }
}

/// Convert the internal T2 jet (`x^k S^j`, `S = p0 + p1 x + p2 x² + mu²`) to
/// Ninja's layout.
#[inline(always)]
pub(super) fn t2_output<const L: usize>(
    jet: &[C64; L],
    mindeg: usize,
    p: &[C64; 3],
    out: &mut [C64],
) {
    for i in 0..=mindeg {
        let o = t2_offset(i);
        match i {
            0 => out[o] = jet[o],
            1 => {
                out[o] = jet[o];
                out[o + 1] = jet[o + 1];
            }
            2 => {
                // internal [1, x, x², S] -> [1, mu², x, x²]
                let (c1, cx, cx2, cs) = (jet[o], jet[o + 1], jet[o + 2], jet[o + 3]);
                out[o] = c1 + p[0] * cs;
                out[o + 1] = cs;
                out[o + 2] = cx + p[1] * cs;
                out[o + 3] = cx2 + p[2] * cs;
            }
            _ => {
                // internal [1, x, x², x³, S, xS] -> [1, mu², x, x mu², x², x³]
                let (c1, cx, cx2, cx3) = (jet[o], jet[o + 1], jet[o + 2], jet[o + 3]);
                let (cs, cxs) = (jet[o + 4], jet[o + 5]);
                out[o] = c1 + p[0] * cs;
                out[o + 1] = cs;
                out[o + 2] = cx + p[1] * cs + p[0] * cxs;
                out[o + 3] = cxs;
                out[o + 4] = cx2 + p[2] * cs + p[1] * cxs;
                out[o + 5] = cx3 + p[2] * cxs;
            }
        }
    }
}

/// [`t2_output`] at `mindeg` 4 (rank n+2 bubbles). Order 4 of the internal
/// jet is `[1, x, x², x³, x⁴, S, xS, x²S, S²]`; with `S = P(x) + mu²`,
/// `P = p0 + p1 x + p2 x²`, the `S²` term spreads over
/// `P² + 2 P mu² + mu⁴` in Ninja's layout `[1, mu², mu⁴, x, x mu², x², x² mu², x³, x⁴]`.
#[inline(always)]
pub(super) fn t2_output_k4(jet: &[C64; 22], p: &[C64; 3], out: &mut [C64]) {
    t2_output(jet, 3, p, out);
    let o = t2_offset(4);
    let (a0, a1, a2, a3, a4) = (jet[o], jet[o + 1], jet[o + 2], jet[o + 3], jet[o + 4]);
    let (b0, b1, b2) = (jet[o + 5], jet[o + 6], jet[o + 7]);
    let c = jet[o + 8];
    let c2 = c * 2.;
    out[o] = a0 + b0 * p[0] + c * (p[0] * p[0]);
    out[o + 1] = b0 + c2 * p[0];
    out[o + 2] = c;
    out[o + 3] = a1 + b0 * p[1] + b1 * p[0] + c2 * (p[0] * p[1]);
    out[o + 4] = b1 + c2 * p[1];
    out[o + 5] = a2 + b0 * p[2] + b1 * p[1] + b2 * p[0] + c * (p[1] * p[1] + p[0] * p[2] * 2.);
    out[o + 6] = b2 + c2 * p[2];
    out[o + 7] = a3 + b1 * p[2] + b2 * p[1] + c2 * (p[1] * p[2]);
    out[o + 8] = a4 + b2 * p[2] + c * (p[2] * p[2]);
}

/// The numerator methods of [`TensorNumerator`] and [`TensorView`] on
/// borrowed coefficients and workspaces.
struct Core<'a> {
    co: Coefficients<'a>,
    accel: &'a mut TensorAccel,
    work: &'a mut Vec<C64>,
    /// [`TensorNumerator::set_shared_kinematics`] of the numerator (never
    /// a property of the reused workspaces).
    shared: bool,
}

impl Core<'_> {
    fn check_rows(rows: usize, out: usize, width: usize) -> Result<()> {
        TensorNumerator::check_rows(rows, out, width)
    }

    /// Every row's lane must exist.
    fn check_lanes(&self, lanes: &[usize]) -> Result<()> {
        match lanes.iter().find(|&&lane| lane >= self.co.lanes) {
            Some(&lane) => Err(Error::Lane {
                lane,
                lanes: self.co.lanes,
            }),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn t3_rows<P: Jet<L>, const K: usize, const L: usize>(
        &mut self,
        lanes: &[usize],
        a: &[CMom],
        e3: &[CMom],
        e4: &[CMom],
        param: &[C64],
        out: &mut [C64],
    ) -> Result<()> {
        self.check_lanes(lanes)?;
        let accel = &mut *self.accel;
        accel.xv.clear();
        accel
            .xv
            .extend((0..lanes.len()).map(|r| [e3[r], a[r], e4[r], [C64::ZERO; 4]]));
        jet_rows::<P, L>(self.co, accel, lanes, self.shared);
        let (jets, _) = accel.jets.as_chunks::<L>();
        for (row, jet) in jets.iter().enumerate() {
            let slot = &mut out[row * L..(row + 1) * L];
            t3_output(jet, K, param[row], slot);
            if self.shared && !slot.iter().all(|z| z.is_finite()) {
                let fallback = super::tensor_simd::scalar_jet::<P, L>(
                    self.co.lane(lanes[row]),
                    self.co.rank,
                    &accel.xv[row],
                    &mut accel.work,
                );
                t3_output(&fallback, K, param[row], slot);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn t2_rows<P: Jet<L>, const K: usize, const L: usize>(
        &mut self,
        lanes: &[usize],
        a0: &[CMom],
        a1: &[CMom],
        e3: &[CMom],
        e4: &[CMom],
        param: &[[C64; 3]],
        out: &mut [C64],
    ) -> Result<()> {
        self.check_lanes(lanes)?;
        let accel = &mut *self.accel;
        accel.xv.clear();
        accel
            .xv
            .extend((0..lanes.len()).map(|r| [e3[r], a0[r], a1[r], e4[r]]));
        jet_rows::<P, L>(self.co, accel, lanes, self.shared);
        let (jets, _) = accel.jets.as_chunks::<L>();
        for (row, jet) in jets.iter().enumerate() {
            let slot = &mut out[row * L..(row + 1) * L];
            t2_output(jet, K, &param[row], slot);
            if self.shared && !slot.iter().all(|z| z.is_finite()) {
                let fallback = super::tensor_simd::scalar_jet::<P, L>(
                    self.co.lane(lanes[row]),
                    self.co.rank,
                    &accel.xv[row],
                    &mut accel.work,
                );
                t2_output(&fallback, K, &param[row], slot);
            }
        }
        Ok(())
    }

    /// `horner_scalar` of every row at `q[row]`.
    fn scalar_rows(
        &mut self,
        lanes: &[usize],
        q: &[CMom],
        all_blocks: bool,
        out: &mut [C64],
    ) -> Result<()> {
        self.check_lanes(lanes)?;
        let accel = &mut *self.accel;
        accel.xv.clear();
        accel.xv.extend(
            q[..lanes.len()]
                .iter()
                .map(|q| [*q, [C64::ZERO; 4], [C64::ZERO; 4], [C64::ZERO; 4]]),
        );
        scalar_rows(self.co, accel, lanes, all_blocks, self.shared);
        out.copy_from_slice(&accel.jets);
        Ok(())
    }

    /// Grow the jet workspace for the rank n+2 jets (once, on first use).
    fn reserve_x2(&mut self, l: usize) {
        let needed = work_len_x2(self.co.rank, l);
        if self.work.len() < needed {
            self.work.resize(needed, C64::ZERO);
        }
    }

    fn evaluate(&mut self, lanes: &[usize], q: &[CMom], out: &mut [C64]) -> Result<()> {
        Self::check_rows(lanes.len(), out.len(), 1)?;
        self.scalar_rows(lanes, q, true, out)
    }

    fn mu_expansion(
        &mut self,
        lanes: &[usize],
        v0: &[CMom],
        v1: Option<&[CMom]>,
        out: &mut [C64],
    ) -> Result<()> {
        match v1 {
            None => {
                Self::check_rows(lanes.len(), out.len(), 1)?;
                self.scalar_rows(lanes, v0, false, out)
            }
            Some(v1) => {
                Self::check_rows(lanes.len(), out.len(), 2)?;
                self.check_lanes(lanes)?;
                let accel = &mut *self.accel;
                accel.xv.clear();
                accel.xv.extend(
                    (0..lanes.len()).map(|r| [v0[r], v1[r], [C64::ZERO; 4], [C64::ZERO; 4]]),
                );
                jet_rows::<jets::Mu, 2>(self.co, accel, lanes, self.shared);
                out.copy_from_slice(&accel.jets);
                Ok(())
            }
        }
    }

    fn mu_expansion_x2(
        &mut self,
        lanes: &[usize],
        v0: &[CMom],
        v1: &[CMom],
        out: &mut [C64],
    ) -> Result<()> {
        Self::check_rows(lanes.len(), out.len(), 3)?;
        self.check_lanes(lanes)?;
        self.reserve_x2(3);
        let rank = self.co.rank;
        for (row, &lane) in lanes.iter().enumerate() {
            let xv = [v0[row], v1[row], [C64::ZERO; 4], [C64::ZERO; 4]];
            let c = &self.co.c[lane * self.co.ncoeff..(lane + 1) * self.co.ncoeff];
            let jet = horner_jet_x2::<jets::Mu3, 3>(c, rank, &xv, self.work);
            out[3 * row..3 * row + 3].copy_from_slice(&jet);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn t3_expansion_x2(
        &mut self,
        lanes: &[usize],
        a: &[CMom],
        e3: &[CMom],
        e4: &[CMom],
        param: &[C64],
        out: &mut [C64],
    ) -> Result<()> {
        Self::check_rows(lanes.len(), out.len(), t3_len(5))?;
        self.check_lanes(lanes)?;
        self.reserve_x2(12);
        let rank = self.co.rank;
        for (row, &lane) in lanes.iter().enumerate() {
            let xv = [e3[row], a[row], e4[row], [C64::ZERO; 4]];
            let c = &self.co.c[lane * self.co.ncoeff..(lane + 1) * self.co.ncoeff];
            let jet = horner_jet_x2::<jets::T3K5, 12>(c, rank, &xv, self.work);
            t3_output(&jet, 5, param[row], &mut out[row * 12..(row + 1) * 12]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn t2_expansion_x2(
        &mut self,
        lanes: &[usize],
        a0: &[CMom],
        a1: &[CMom],
        e3: &[CMom],
        e4: &[CMom],
        param: &[[C64; 3]],
        out: &mut [C64],
    ) -> Result<()> {
        Self::check_rows(lanes.len(), out.len(), t2_len(4))?;
        self.check_lanes(lanes)?;
        self.reserve_x2(22);
        let rank = self.co.rank;
        for (row, &lane) in lanes.iter().enumerate() {
            let xv = [e3[row], a0[row], a1[row], e4[row]];
            let c = &self.co.c[lane * self.co.ncoeff..(lane + 1) * self.co.ncoeff];
            let jet = horner_jet_x2::<jets::T2K4, 22>(c, rank, &xv, self.work);
            t2_output_k4(&jet, &param[row], &mut out[row * 22..(row + 1) * 22]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn t3_expansion(
        &mut self,
        lanes: &[usize],
        a: &[CMom],
        e3: &[CMom],
        e4: &[CMom],
        param: &[C64],
        mindeg: usize,
        out: &mut [C64],
    ) -> Result<()> {
        if mindeg > 4 {
            return Err(Error::Expansion(format!("t3 mindeg {mindeg} > 4")));
        }
        Self::check_rows(lanes.len(), out.len(), t3_len(mindeg))?;
        match mindeg {
            0 => self.t3_rows::<jets::T3K0, 0, 1>(lanes, a, e3, e4, param, out),
            1 => self.t3_rows::<jets::T3K1, 1, 2>(lanes, a, e3, e4, param, out),
            2 => self.t3_rows::<jets::T3K2, 2, 4>(lanes, a, e3, e4, param, out),
            3 => self.t3_rows::<jets::T3K3, 3, 6>(lanes, a, e3, e4, param, out),
            _ => self.t3_rows::<jets::T3K4, 4, 9>(lanes, a, e3, e4, param, out),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn t2_expansion(
        &mut self,
        lanes: &[usize],
        a0: &[CMom],
        a1: &[CMom],
        e3: &[CMom],
        e4: &[CMom],
        param: &[[C64; 3]],
        mindeg: usize,
        out: &mut [C64],
    ) -> Result<()> {
        if mindeg > 3 {
            return Err(Error::Expansion(format!("t2 mindeg {mindeg} > 3")));
        }
        Self::check_rows(lanes.len(), out.len(), t2_len_le3(mindeg))?;
        match mindeg {
            0 => self.t2_rows::<jets::T2K0, 0, 1>(lanes, a0, a1, e3, e4, param, out),
            1 => self.t2_rows::<jets::T2K1, 1, 3>(lanes, a0, a1, e3, e4, param, out),
            2 => self.t2_rows::<jets::T2K2, 2, 7>(lanes, a0, a1, e3, e4, param, out),
            _ => self.t2_rows::<jets::T2K3, 3, 13>(lanes, a0, a1, e3, e4, param, out),
        }
    }
}

impl TensorNumerator {
    /// The numerator methods' view of this numerator.
    #[inline(always)]
    fn core(&mut self) -> Core<'_> {
        Core {
            co: Coefficients {
                c: &self.coefficients,
                rank: self.rank,
                ncoeff: self.ncoeff,
                lanes: self.lanes,
            },
            accel: &mut self.accel,
            work: &mut self.work,
            shared: self.shared,
        }
    }
}

/// The [`FastNumerator`] methods shared by [`TensorNumerator`] and
/// [`TensorView`] (all but the rank and rank-lowering ones).
macro_rules! tensor_numerator_methods {
    () => {
        fn evaluate(
            &mut self,
            _cut: &[usize],
            lanes: &[usize],
            q: &[CMom],
            _mu_squared: &[C64],
            out: &mut [C64],
        ) -> Result<()> {
            self.core().evaluate(lanes, q, out)
        }

        fn mu_expansion(
            &mut self,
            _cut: &[usize],
            lanes: &[usize],
            v0: &[CMom],
            v1: Option<&[CMom]>,
            out: &mut [C64],
        ) -> Result<()> {
            self.core().mu_expansion(lanes, v0, v1, out)
        }

        /// The rank n+2 box expansion `q = t v0 + v1`: the leading three
        /// coefficients of `N(q)` (this numerator ignores `mu²`, so `beta`
        /// does not enter).
        #[inline(never)]
        fn mu_expansion_x2(
            &mut self,
            _cut: &[usize],
            lanes: &[usize],
            v0: &[CMom],
            v1: &[CMom],
            _beta: &[C64],
            out: &mut [C64],
        ) -> Result<()> {
            self.core().mu_expansion_x2(lanes, v0, v1, out)
        }

        /// `mindeg` 5 (rank n+2 triangles) with the `T3K5` jet;
        /// `t3_expansion` keeps Ninja's depth limit of 4.
        #[inline(never)]
        fn t3_expansion_x2(
            &mut self,
            _cut: &[usize],
            lanes: &[usize],
            a: &[CMom],
            e3: &[CMom],
            e4: &[CMom],
            param: &[C64],
            out: &mut [C64],
        ) -> Result<()> {
            self.core().t3_expansion_x2(lanes, a, e3, e4, param, out)
        }

        /// `mindeg` 4 (rank n+2 bubbles) with the `T2K4` jet;
        /// `t2_expansion` keeps Ninja's depth limit of 3.
        #[inline(never)]
        fn t2_expansion_x2(
            &mut self,
            _cut: &[usize],
            lanes: &[usize],
            a0: &[CMom],
            a1: &[CMom],
            e3: &[CMom],
            e4: &[CMom],
            param: &[[C64; 3]],
            out: &mut [C64],
        ) -> Result<()> {
            self.core()
                .t2_expansion_x2(lanes, a0, a1, e3, e4, param, out)
        }

        fn tensor_coefficients(&self, lane: usize) -> Option<&[C64]> {
            self.coefficients
                .get(lane * self.ncoeff..(lane + 1) * self.ncoeff)
        }

        fn shares_kinematics(&self) -> bool {
            self.shared
        }

        fn t3_expansion(
            &mut self,
            _cut: &[usize],
            lanes: &[usize],
            a: &[CMom],
            e3: &[CMom],
            e4: &[CMom],
            param: &[C64],
            mindeg: usize,
            out: &mut [C64],
        ) -> Result<()> {
            self.core()
                .t3_expansion(lanes, a, e3, e4, param, mindeg, out)
        }

        fn t2_expansion(
            &mut self,
            _cut: &[usize],
            lanes: &[usize],
            a0: &[CMom],
            a1: &[CMom],
            e3: &[CMom],
            e4: &[CMom],
            param: &[[C64; 3]],
            mindeg: usize,
            out: &mut [C64],
        ) -> Result<()> {
            self.core()
                .t2_expansion(lanes, a0, a1, e3, e4, param, mindeg, out)
        }
    };
}

/// Reusable workspaces of [`TensorView`]s (one per thread and rank, say):
/// the jet buffers and the lane-chunked coefficient copy of the lane-vector
/// kernels. Only allocations are reused: no numerical setting (such as
/// [`TensorView::set_shared_kinematics`]) passes from one view to the next.
#[derive(Clone, Debug, Default)]
pub struct TensorScratch {
    accel: TensorAccel,
    work: Vec<C64>,
}

/// A [`TensorNumerator`] on borrowed lane-major coefficients: the same
/// numerator methods, without copying the coefficients into an owned
/// numerator.
///
/// It cannot lower its declared rank: [`FastNumerator::lane_rank`] is
/// unknown, so at a declared rank n+2 every lane is reduced at rank n+2 (with
/// the rank n+2 engine and without the double-double cancellation rescue),
/// even a lane whose coefficients above rank n+1 vanish, which an owned
/// [`TensorNumerator`] reduces at its effective rank (bitwise as if declared
/// there, with the rescue). Values and statuses can then differ from the
/// owned numerator's; build the view at the effective rank (the
/// coefficients truncated to `ncoeff(rank)` per lane) to reduce such lanes
/// there.
#[derive(Debug)]
pub struct TensorView<'a> {
    rank: usize,
    ncoeff: usize,
    lanes: usize,
    coefficients: &'a [C64],
    scratch: &'a mut TensorScratch,
    /// [`Self::set_shared_kinematics`] (`false` for a new view).
    shared: bool,
}

impl<'a> TensorView<'a> {
    /// The rank-`rank` tensor numerator of `lanes` lanes whose coefficients
    /// are `coefficients` (lane-major, `ncoeff(rank)` per lane).
    /// `Err` where `ncoeff(rank)` or `lanes * ncoeff(rank)` exceeds `usize`
    /// or `coefficients` has another length. The view starts with
    /// [`Self::set_shared_kinematics`] off, whatever views used `scratch`
    /// before.
    pub fn new(
        rank: usize,
        lanes: usize,
        coefficients: &'a [C64],
        scratch: &'a mut TensorScratch,
    ) -> Result<Self> {
        let ncoeff = checked_ncoeff(rank).ok_or_else(|| {
            Error::Unsupported(format!(
                "tensor numerator of rank {rank}: the coefficient count exceeds usize"
            ))
        })?;
        let expected = coefficient_count(ncoeff, lanes)?;
        if coefficients.len() != expected {
            return Err(Error::Shape {
                name: "tensor coefficients",
                expected,
                actual: coefficients.len(),
            });
        }
        // `ncoeff_homogeneous(rank - 1) <= ncoeff(rank)`, and the
        // coefficients of a lane fit in memory.
        let level = if rank == 0 {
            1
        } else {
            ncoeff_homogeneous(rank - 1)
        };
        let work = level.checked_mul(2 * 13).ok_or_else(|| {
            Error::Unsupported(format!(
                "tensor numerator of rank {rank}: the jet workspace exceeds usize"
            ))
        })?;
        if scratch.work.len() < work {
            scratch.work.resize(work, C64::ZERO);
        }
        scratch.accel.invalidate();
        Ok(Self {
            rank,
            ncoeff,
            lanes,
            coefficients,
            scratch,
            shared: false,
        })
    }

    /// See [`TensorNumerator::set_shared_kinematics`] (its accuracy note
    /// applies). A setting of this view only: the [`TensorScratch`] keeps
    /// none.
    pub fn set_shared_kinematics(&mut self, shared: bool) {
        self.shared = shared;
    }

    /// Whether [`Self::set_shared_kinematics`] is on.
    pub fn shared_kinematics(&self) -> bool {
        self.shared
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline(always)]
    fn core(&mut self) -> Core<'_> {
        Core {
            co: Coefficients {
                c: self.coefficients,
                rank: self.rank,
                ncoeff: self.ncoeff,
                lanes: self.lanes,
            },
            accel: &mut self.scratch.accel,
            work: &mut self.scratch.work,
            shared: self.shared,
        }
    }
}

impl FastNumerator for TensorView<'_> {
    fn rank(&self) -> usize {
        self.rank
    }

    tensor_numerator_methods!();
}

impl FastNumerator for TensorNumerator {
    fn rank(&self) -> usize {
        self.rank
    }

    tensor_numerator_methods!();

    /// The lane's rank from its coefficients (`None` for an unknown lane).
    /// Always inlined (see [`lane_rank_of`]).
    #[inline(always)]
    fn lane_rank(&mut self, lane: usize) -> Option<usize> {
        if lane >= self.lanes {
            return None;
        }
        let c = &self.coefficients[lane * self.ncoeff..(lane + 1) * self.ncoeff];
        Some(lane_rank_of(c, self.rank, 0))
    }

    /// Becomes the rank-`rank` tensor numerator of `lanes`: the first
    /// `ncoeff(rank)` coefficients of each lane, copied lane after lane, so
    /// every method then runs exactly as on a numerator built at that rank.
    /// The declared coefficients wait in `spare`.
    #[cold]
    fn lower_rank(&mut self, lanes: &[usize], rank: usize) -> Result<()> {
        if self.declared.is_some() || rank >= self.rank {
            return Err(Error::Unsupported(format!(
                "cannot lower the rank-{} tensor numerator to rank {rank}",
                self.rank
            )));
        }
        for &lane in lanes {
            if self.lane_rank(lane).is_none_or(|r| r > rank) {
                return Err(Error::Unsupported(format!(
                    "lane {lane} of the rank-{} tensor numerator exceeds rank {rank}",
                    self.rank
                )));
            }
        }
        let (_, ncoeff) = lower_lanes(
            &self.coefficients,
            self.rank,
            0,
            lanes,
            rank,
            &mut self.spare,
        );
        std::mem::swap(&mut self.coefficients, &mut self.spare);
        self.accel.invalidate();
        self.declared = Some(Declared {
            rank: self.rank,
            mu_powers: 0,
            ncoeff: self.ncoeff,
            lanes: self.lanes,
        });
        self.rank = rank;
        self.ncoeff = ncoeff;
        self.lanes = lanes.len();
        Ok(())
    }

    #[cold]
    fn restore_rank(&mut self) {
        if let Some(declared) = self.declared.take() {
            self.accel.invalidate();
            std::mem::swap(&mut self.coefficients, &mut self.spare);
            self.rank = declared.rank;
            self.ncoeff = declared.ncoeff;
            self.lanes = declared.lanes;
        }
    }
}
