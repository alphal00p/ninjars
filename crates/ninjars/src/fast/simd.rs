//! Runtime-dispatched lane vectors of the fast tensor numerator.
//!
//! [`CV`] holds `W` complex numbers in structure-of-arrays form (`W` real
//! parts, then `W` imaginary parts). Its arithmetic is [`C64`]'s, lane by
//! lane and operation by operation (no fused multiply-add), so a jet sweep
//! over `W` rows at once gives every row bitwise the scalar sweep's result
//! for finite inputs (signed zeros and subnormals included; a NaN result
//! stays NaN, but its payload bits may differ between the paths).
//! Only the shared-kinematics contraction (`tensor_simd.rs`), which is not a
//! reordering of the scalar sweep anyway, fuses its multiply-adds.
//!
//! The vector width is chosen at run time ([`simd_level`]): eight lanes with
//! AVX-512F, four with AVX2+FMA, and the portable scalar code otherwise (also
//! on every non-x86 target). Code built for a baseline CPU therefore uses the
//! wide units where they exist, with no `-C target-cpu` needed.
//!
//! This module holds the crate's only `unsafe` code: the calls of the
//! `#[target_feature]` entries, each made after the run-time detection of its
//! features.

#![allow(unsafe_code)]

use super::complex::C64;
use std::cell::Cell;
use std::ops::{Add, AddAssign, Mul};
use std::sync::atomic::{AtomicU8, Ordering};

/// The component type of the truncated jets (`tensor_jets.rs`): a complex
/// number, or a vector of complex numbers lane by lane.
pub(super) trait JetScalar:
    Copy + Mul<Output = Self> + Add<Output = Self> + AddAssign
{
    const ZERO: Self;
}

impl JetScalar for C64 {
    const ZERO: Self = C64::ZERO;
}

impl JetScalar for super::dd::Cd {
    const ZERO: Self = super::dd::Cd::ZERO;
}

/// `W` complex numbers, real parts then imaginary parts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CV<const W: usize> {
    pub(super) re: [f64; W],
    pub(super) im: [f64; W],
}

impl<const W: usize> CV<W> {
    pub(super) const ZERO: Self = Self {
        re: [0.; W],
        im: [0.; W],
    };

    /// Lane `w`.
    #[inline(always)]
    pub(super) fn lane(&self, w: usize) -> C64 {
        C64::new(self.re[w], self.im[w])
    }

    /// The `W` lanes stored at `soa[0..2W]` (real parts, then imaginary).
    #[inline(always)]
    pub(super) fn load(soa: &[f64]) -> Self {
        let mut v = Self::ZERO;
        v.re.copy_from_slice(&soa[..W]);
        v.im.copy_from_slice(&soa[W..2 * W]);
        v
    }
}

impl<const W: usize> Mul for CV<W> {
    type Output = Self;
    /// [`C64`]'s product, lane by lane.
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        let mut r = Self::ZERO;
        for w in 0..W {
            r.re[w] = self.re[w] * o.re[w] - self.im[w] * o.im[w];
            r.im[w] = self.re[w] * o.im[w] + self.im[w] * o.re[w];
        }
        r
    }
}

impl<const W: usize> Add for CV<W> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        let mut r = self;
        for w in 0..W {
            r.re[w] += o.re[w];
            r.im[w] += o.im[w];
        }
        r
    }
}

impl<const W: usize> AddAssign for CV<W> {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        for w in 0..W {
            self.re[w] += o.re[w];
            self.im[w] += o.im[w];
        }
    }
}

impl<const W: usize> JetScalar for CV<W> {
    const ZERO: Self = Self::ZERO;
}

/// The vector units the fast numerator uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdLevel {
    /// Portable scalar code (and four-lane contractions without fused
    /// multiply-adds).
    Scalar = 0,
    /// Four lanes (AVX2 with FMA).
    Avx2 = 1,
    /// Eight lanes (AVX-512F, with AVX2 and FMA).
    Avx512 = 2,
}

impl SimdLevel {
    fn from_u8(x: u8) -> Self {
        match x {
            2 => Self::Avx512,
            1 => Self::Avx2,
            _ => Self::Scalar,
        }
    }

    /// The lanes of one vector: 8, 4, or 4 for the portable contraction.
    pub(super) fn width(self) -> usize {
        match self {
            Self::Avx512 => 8,
            _ => 4,
        }
    }
}

const UNKNOWN: u8 = u8::MAX;
static DETECTED: AtomicU8 = AtomicU8::new(UNKNOWN);

thread_local! {
    /// This thread's cap on [`simd_level`] ([`set_simd_limit`]).
    static LIMIT: Cell<SimdLevel> = const { Cell::new(SimdLevel::Avx512) };
}

/// The widest level this CPU supports (detected once).
pub fn detected_simd_level() -> SimdLevel {
    let known = DETECTED.load(Ordering::Relaxed);
    if known != UNKNOWN {
        return SimdLevel::from_u8(known);
    }
    let level = detect();
    DETECTED.store(level as u8, Ordering::Relaxed);
    level
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn detect() -> SimdLevel {
    let avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    if avx2 && std::arch::is_x86_feature_detected!("avx512f") {
        SimdLevel::Avx512
    } else if avx2 {
        SimdLevel::Avx2
    } else {
        SimdLevel::Scalar
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn detect() -> SimdLevel {
    SimdLevel::Scalar
}

/// The level the fast numerator uses on this thread: the detected one,
/// capped by [`set_simd_limit`].
#[inline]
pub fn simd_level() -> SimdLevel {
    detected_simd_level().min(LIMIT.with(Cell::get))
}

/// Cap this thread's [`simd_level`] (e.g. [`SimdLevel::Scalar`] to time or
/// test the portable code); returns the previous cap. Every level gives the
/// same Horner sweeps bit for bit for finite inputs (signed zeros and
/// subnormals included); where an input or intermediate is NaN, the result
/// is NaN at every level, but its payload and sign bits may differ between
/// the scalar and vector paths. Only the shared-kinematics contraction
/// (`TensorNumerator::set_shared_kinematics`) fuses multiply-adds above
/// [`SimdLevel::Scalar`].
pub fn set_simd_limit(level: SimdLevel) -> SimdLevel {
    LIMIT.with(|l| l.replace(level))
}

/// Per-width scratch vectors of the kernels.
#[derive(Clone, Debug, Default)]
pub(super) struct LaneScratch {
    pub(super) v8: Vec<CV<8>>,
    pub(super) v4: Vec<CV<4>>,
}

/// A computation over lane vectors, compiled once per width: `run::<W, FMA>`
/// must be `#[inline(always)]`, so that its body is generated inside the
/// `#[target_feature]` entry that calls it.
pub(super) trait LaneKernel {
    type Output;
    fn run<const W: usize, const FMA: bool>(self, scratch: &mut Vec<CV<W>>) -> Self::Output;
}

/// Run `kernel` at `level` (at most [`detected_simd_level`]).
#[inline]
pub(super) fn dispatch<K: LaneKernel>(
    level: SimdLevel,
    kernel: K,
    scratch: &mut LaneScratch,
) -> K::Output {
    debug_assert!(level <= detected_simd_level());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match level {
        // SAFETY: `level <= detected_simd_level()` (callers take it from
        // `simd_level`), so the CPU has every feature the entries enable.
        SimdLevel::Avx512 if detected_simd_level() >= SimdLevel::Avx512 => {
            return unsafe { avx512(kernel, &mut scratch.v8) };
        }
        SimdLevel::Avx2 if detected_simd_level() >= SimdLevel::Avx2 => {
            return unsafe { avx2(kernel, &mut scratch.v4) };
        }
        _ => {}
    }
    kernel.run::<4, false>(&mut scratch.v4)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx2,fma")]
fn avx512<K: LaneKernel>(kernel: K, scratch: &mut Vec<CV<8>>) -> K::Output {
    kernel.run::<8, true>(scratch)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
fn avx2<K: LaneKernel>(kernel: K, scratch: &mut Vec<CV<4>>) -> K::Output {
    kernel.run::<4, true>(scratch)
}
