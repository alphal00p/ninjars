//! Lane-vector sweeps, the shared-kinematics contraction and kinematic
//! groups of the fast engine (`simd.rs`, `tensor_simd.rs`, `engine.rs`).

use super::complex::{C64, CMom, RMom};
use super::dd::{Cd, Dd};
use super::engine::KALLEN_SCREEN_OFF;
use super::masters::{FastMaster, FastMasters};
use super::numerator::{FastNumerator, t2_len, t3_len};
use super::simd::{SimdLevel, detected_simd_level, set_simd_limit};
use super::tensor::{TensorNumerator, TensorScratch, TensorView};
use super::tests::Rng;
use super::{
    FastAmplitude, FastGroupedInput, FastInput, FastOptions, FastResult, FastStatus,
    take_instabilities, take_rescues,
};

/// Every level up to the detected one.
fn levels() -> Vec<SimdLevel> {
    [SimdLevel::Scalar, SimdLevel::Avx2, SimdLevel::Avx512]
        .into_iter()
        .filter(|&l| l <= detected_simd_level())
        .collect()
}

/// Run `f` with this thread's level capped at `level`.
fn at_level<R>(level: SimdLevel, f: impl FnOnce() -> R) -> R {
    let previous = set_simd_limit(level);
    let out = f();
    set_simd_limit(previous);
    out
}

fn random_tensor(rng: &mut Rng, rank: usize, lanes: usize) -> TensorNumerator {
    let mut tensor = TensorNumerator::new(rank, lanes);
    for c in tensor.coefficients_mut() {
        *c = rng.c();
    }
    tensor
}

/// All outputs of one numerator for the rows `lanes` at the cut vectors
/// `vectors[row]`: evaluate, both mu-expansions, every t3 and t2 depth.
fn all_outputs<N: FastNumerator>(num: &mut N, lanes: &[usize], vectors: &[[CMom; 4]]) -> Vec<C64> {
    let rows = lanes.len();
    let v = |s: usize| -> Vec<CMom> { vectors.iter().map(|x| x[s]).collect() };
    let (a, b, c, d) = (v(0), v(1), v(2), v(3));
    let scalars: Vec<C64> = vectors.iter().map(|x| x[3][1]).collect();
    let params: Vec<[C64; 3]> = vectors
        .iter()
        .map(|x| [x[3][0], x[3][2], x[3][3]])
        .collect();
    let mut all = Vec::new();
    let mut out = vec![C64::ZERO; rows];
    num.evaluate(&[0], lanes, &a, &scalars, &mut out).unwrap();
    all.extend_from_slice(&out);
    num.mu_expansion(&[0], lanes, &a, None, &mut out).unwrap();
    all.extend_from_slice(&out);
    let mut out2 = vec![C64::ZERO; 2 * rows];
    num.mu_expansion(&[0], lanes, &a, Some(&b), &mut out2)
        .unwrap();
    all.extend_from_slice(&out2);
    for mindeg in 0..=4 {
        let mut out = vec![C64::ZERO; rows * t3_len(mindeg)];
        num.t3_expansion(&[0], lanes, &b, &a, &c, &scalars, mindeg, &mut out)
            .unwrap();
        all.extend_from_slice(&out);
    }
    for mindeg in 0..=3 {
        let mut out = vec![C64::ZERO; rows * t2_len(mindeg)];
        num.t2_expansion(&[0], lanes, &b, &c, &a, &d, &params, mindeg, &mut out)
            .unwrap();
        all.extend_from_slice(&out);
    }
    all
}

fn assert_bitwise(a: &[C64], b: &[C64], context: &str) {
    assert_eq!(a.len(), b.len(), "{context}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits(),
            "{context}: entry {i}: {x:?} != {y:?}"
        );
    }
}

/// The lane-vector sweeps give every row bitwise its scalar value, for rows
/// of distinct and repeated lanes, partial batches and every rank.
#[test]
fn lane_vector_sweeps_are_bitwise_scalar() {
    let mut rng = Rng(0x05ee_d51d);
    for rank in 0..=9 {
        let lanes = 13;
        let mut tensor = random_tensor(&mut rng, rank, lanes);
        for rows in [1, 2, 3, 7, 8, 9, 31] {
            // Lanes ascending with repeats and gaps, then a second pass (as
            // the two orientations of a triangle).
            let mut row_lanes: Vec<usize> = (0..rows)
                .map(|r| (r * 5 / 3 + (rng.next() % 2) as usize) % lanes)
                .collect();
            row_lanes.sort_unstable();
            row_lanes.extend(row_lanes.clone());
            let vectors: Vec<[CMom; 4]> = row_lanes
                .iter()
                .map(|_| [rng.cmom(), rng.cmom(), rng.cmom(), rng.cmom()])
                .collect();
            let reference = at_level(SimdLevel::Scalar, || {
                all_outputs(&mut tensor, &row_lanes, &vectors)
            });
            for level in levels() {
                let got = at_level(level, || all_outputs(&mut tensor, &row_lanes, &vectors));
                assert_bitwise(
                    &got,
                    &reference,
                    &format!("rank {rank} rows {rows} {level:?}"),
                );
            }
        }
    }
}

/// Rows of one kinematic point contracted with shared monomial jets agree
/// with their sweeps to rounding, at every level and run length.
#[test]
fn shared_contraction_matches_the_sweeps() {
    let mut rng = Rng(0xc0ffee);
    for rank in [0, 1, 2, 4, 5, 6, 7, 8] {
        for k in [1, 3, 4, 5, 8, 13, 64] {
            let lanes = k + 3;
            let mut tensor = random_tensor(&mut rng, rank, lanes);
            // A distinct row, a run of `k` lanes at one point, a distinct row.
            let mut row_lanes = vec![lanes - 1];
            row_lanes.extend(0..k);
            row_lanes.push(lanes - 2);
            let shared = [rng.cmom(), rng.cmom(), rng.cmom(), rng.cmom()];
            let vectors: Vec<[CMom; 4]> = (0..row_lanes.len())
                .map(|r| {
                    if r == 0 || r == row_lanes.len() - 1 {
                        [rng.cmom(), rng.cmom(), rng.cmom(), rng.cmom()]
                    } else {
                        shared
                    }
                })
                .collect();
            tensor.set_shared_kinematics(false);
            let reference = at_level(SimdLevel::Scalar, || {
                all_outputs(&mut tensor, &row_lanes, &vectors)
            });
            tensor.set_shared_kinematics(true);
            for level in levels() {
                let got = at_level(level, || all_outputs(&mut tensor, &row_lanes, &vectors));
                let scale = reference.iter().fold(0f64, |a, z| a.max(z.abs()));
                for (i, (x, y)) in got.iter().zip(&reference).enumerate() {
                    assert!(
                        (*x - *y).abs() <= 1e-13 * scale,
                        "rank {rank} k {k} {level:?} entry {i}: {x:?} vs {y:?} (scale {scale:e})"
                    );
                }
                if k < super::tensor_simd::SHARED_MIN_ROWS {
                    assert_bitwise(&got, &reference, "short runs are swept");
                }
            }
            // The borrowed view gives the owned numerator's values.
            let mut scratch = TensorScratch::default();
            let mut view =
                TensorView::new(rank, lanes, tensor.coefficients(), &mut scratch).unwrap();
            view.set_shared_kinematics(true);
            let viewed = all_outputs(&mut view, &row_lanes, &vectors);
            let owned = all_outputs(&mut tensor, &row_lanes, &vectors);
            assert_bitwise(&viewed, &owned, "view");
        }
    }
}

/// Masters that are a smooth function of their arguments, so that a lane
/// reading another point's row would be noticed.
struct ArgumentMasters;

impl FastMasters for ArgumentMasters {
    fn evaluate(
        &mut self,
        family: FastMaster,
        args: &[C64],
        out: &mut [[C64; 3]],
        ok: &mut [bool],
    ) -> crate::Result<()> {
        let width = family.outputs();
        for (row, point) in args.chunks_exact(family.arity()).enumerate() {
            let mut h = C64::real(0.1 * width as f64);
            for (i, z) in point.iter().enumerate() {
                h += *z * C64::new(0.3 + 0.01 * i as f64, -0.02 * i as f64);
            }
            ok[row] = true;
            for k in 0..width {
                let s = C64::real(1. + k as f64);
                out[row * width + k] = [h * s, h.inv() * s, C64::new(0.25, k as f64)];
            }
        }
        Ok(())
    }

    fn evaluate_rescue(
        &mut self,
        family: FastMaster,
        args: &[Cd],
        out: &mut [[Cd; 3]],
        ok: &mut [bool],
    ) -> crate::Result<bool> {
        let width = family.outputs();
        for (row, point) in args.chunks_exact(family.arity()).enumerate() {
            let mut h = Cd::real(Dd::from(0.1 * width as f64));
            for (i, z) in point.iter().enumerate() {
                h += *z * Cd::new(0.3 + 0.01 * i as f64, -0.02 * i as f64);
            }
            ok[row] = true;
            for k in 0..width {
                let s = Cd::real(Dd::from(1. + k as f64));
                out[row * width + k] = [h * s, Cd::ONE / h * s, Cd::new(0.25, k as f64)];
            }
        }
        Ok(true)
    }
}

/// Physical-looking shifts: partial sums of random momenta.
fn shifts(rng: &mut Rng, n: usize) -> Vec<RMom> {
    flattened_shifts(rng, n, 1.)
}

/// Shifts whose transverse components are scaled by `t` (small `t`: nearly
/// collinear momenta, nearly degenerate Källén functions).
fn flattened_shifts(rng: &mut Rng, n: usize, t: f64) -> Vec<RMom> {
    let mut v = vec![[0.; 4]; n];
    for i in 1..n {
        let p = rng.rmom(1.);
        let p = [p[0].abs() + 2., p[1], t * p[2], t * p[3]];
        v[i] = std::array::from_fn(|mu| v[i - 1][mu] + p[mu]);
    }
    v
}

fn bitwise_result(a: &FastResult, b: &FastResult) -> bool {
    a.laurent
        .iter()
        .chain([&a.cut_constructible, &a.rational])
        .zip(b.laurent.iter().chain([&b.cut_constructible, &b.rational]))
        .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}

/// Lanes sharing one point (geometry, verdicts and masters computed once per
/// group) give bitwise each lane's separate evaluation, stable or not, with
/// the same instability records, unchecked and checked.
#[test]
fn kinematic_groups_are_bitwise_separate_lanes() {
    let mut rng = Rng(0x9709);
    for (n, rank) in [(3, 3), (4, 4), (4, 5), (5, 5), (5, 6), (6, 6), (6, 7)] {
        for rescue in [false, true] {
            let options = FastOptions {
                cancellation_rescue: rescue,
                ..FastOptions::default()
            };
            // Points: regular, regular massive, collinear (unstable).
            let mut points: Vec<(Vec<RMom>, Vec<C64>, f64)> = Vec::new();
            points.push((shifts(&mut rng, n), vec![C64::ZERO; n], 3.));
            points.push((shifts(&mut rng, n), vec![C64::new(0.7, -0.01); n], 5.));
            let collinear: Vec<RMom> = (0..n)
                .map(|i| [i as f64, 0.25 * i as f64, 0., 0.])
                .collect();
            points.push((collinear, vec![C64::real(0.3); n], 2.));
            let sizes = [5, 1, 4];
            let offsets: Vec<usize> = std::iter::once(0)
                .chain(sizes.iter().scan(0, |a, k| {
                    *a += k;
                    Some(*a)
                }))
                .collect();
            let lanes = offsets[points.len()];
            let mut tensor = random_tensor(&mut rng, rank, lanes);
            let grouped_shifts: Vec<RMom> = points.iter().flat_map(|p| p.0.clone()).collect();
            let grouped_masses: Vec<C64> = points.iter().flat_map(|p| p.1.clone()).collect();
            let grouped_scales: Vec<f64> = points.iter().map(|p| p.2).collect();
            let grouped = FastGroupedInput {
                shifts: &grouped_shifts,
                masses_squared: &grouped_masses,
                scales_squared: &grouped_scales,
                s_matrix: None,
                row_lane_offsets: &offsets,
            };
            let mut amp = FastAmplitude::new(n, rank, options).unwrap();
            let mut results = vec![FastResult::default(); lanes];
            let mut statuses = vec![FastStatus::NotEvaluated; lanes];
            amp.evaluate_grouped(
                &grouped,
                None,
                &mut tensor,
                &mut ArgumentMasters,
                &mut results,
                &mut statuses,
            )
            .unwrap();
            let mut records = take_instabilities();
            records.sort_by_key(|r| r.0);
            // Each lane alone.
            let mut single = FastAmplitude::new(n, rank, options).unwrap();
            for (p, point) in points.iter().enumerate() {
                for lane in offsets[p]..offsets[p + 1] {
                    let mut one = TensorNumerator::new(rank, 1);
                    one.coefficients_mut()
                        .copy_from_slice(tensor.lane_coefficients(lane));
                    let mut result = [FastResult::default()];
                    let mut status = [FastStatus::NotEvaluated];
                    single
                        .evaluate(
                            &FastInput {
                                lanes: 1,
                                shifts: &point.0,
                                masses_squared: &point.1,
                                scales_squared: &[point.2],
                                s_matrix: None,
                            },
                            &mut one,
                            &mut ArgumentMasters,
                            &mut result,
                            &mut status,
                        )
                        .unwrap();
                    let context = format!("n {n} rank {rank} rescue {rescue} lane {lane}");
                    assert_eq!(statuses[lane], status[0], "{context}");
                    assert!(bitwise_result(&results[lane], &result[0]), "{context}");
                    let own: Vec<_> = take_instabilities().into_iter().map(|r| r.1).collect();
                    let theirs: Vec<_> = records
                        .iter()
                        .filter(|r| r.0 == lane)
                        .map(|r| r.1)
                        .collect();
                    assert_eq!(own, theirs, "{context}");
                }
            }
            assert!(
                statuses[offsets[2]..]
                    .iter()
                    .all(|&s| s == FastStatus::Unstable)
            );
        }
    }
}

fn debug_strings<T: std::fmt::Debug>(v: &[T]) -> Vec<String> {
    v.iter().map(|x| format!("{x:?}")).collect()
}

/// The checked mode's binary64 Källén screen and per-call rescue-master
/// cache re-reduce exactly the lanes the unscreened double-double terms do,
/// with bitwise the same results, and the term moduli `integrate` sums on
/// the fly are bitwise its reference.
#[test]
fn checked_mode_screen_keeps_every_rescue() {
    let mut rng = Rng(0x4a11e);
    let mut rescued = 0;
    let mut screened = 0;
    for (n, rank) in [(3, 3), (4, 4), (4, 5), (5, 6), (6, 7)] {
        for target in [1e-15, 1e-12, 1e-9, 1e-6] {
            let options = FastOptions {
                cancellation_rescue: true,
                rescue_target: Some(target),
                ..FastOptions::default()
            };
            let lanes = 24;
            let mut sh = Vec::new();
            let mut ms = Vec::new();
            let mut sc = Vec::new();
            for lane in 0..lanes {
                // Runs of two lanes share a point.
                if lane % 2 == 1 {
                    sh.extend_from_within((lane - 1) * n..lane * n);
                    ms.extend_from_within((lane - 1) * n..lane * n);
                    sc.push(sc[lane - 1]);
                    continue;
                }
                let t = [1., 1e-1, 1e-2, 1e-3, 1e-4, 1e-6][(lane / 2) % 6];
                sh.extend(flattened_shifts(&mut rng, n, t));
                let massive = lane % 4 == 0;
                ms.extend((0..n).map(|_| {
                    if massive {
                        C64::real(0.5 + rng.uniform())
                    } else {
                        C64::ZERO
                    }
                }));
                sc.push(4.);
            }
            let input = FastInput {
                lanes,
                shifts: &sh,
                masses_squared: &ms,
                scales_squared: &sc,
                s_matrix: None,
            };
            let mut tensor = random_tensor(&mut rng, rank, lanes);
            let mut run = |screen_off: bool| {
                KALLEN_SCREEN_OFF.set(screen_off);
                let mut amp = FastAmplitude::new(n, rank, options).unwrap();
                let mut results = vec![FastResult::default(); lanes];
                let mut statuses = vec![FastStatus::NotEvaluated; lanes];
                amp.evaluate(
                    &input,
                    &mut tensor,
                    &mut ArgumentMasters,
                    &mut results,
                    &mut statuses,
                )
                .unwrap();
                KALLEN_SCREEN_OFF.set(false);
                let rescues = debug_strings(&take_rescues());
                let records = debug_strings(&take_instabilities());
                (amp, results, statuses, rescues, records)
            };
            let (amp, results, statuses, rescues, records) = run(false);
            let (_, exact_results, exact_statuses, exact_rescues, exact_records) = run(true);
            let context = format!("n {n} rank {rank} target {target:e}");
            assert_eq!(statuses, exact_statuses, "{context}");
            assert_eq!(rescues, exact_rescues, "{context}");
            assert_eq!(records, exact_records, "{context}");
            for lane in 0..lanes {
                assert!(
                    bitwise_result(&results[lane], &exact_results[lane]),
                    "{context} lane {lane}"
                );
                if statuses[lane] == FastStatus::Success {
                    let (fly, reference) = (amp.moduli(lane), amp.term_moduli(&input, lane));
                    assert_eq!(fly.to_bits(), reference.to_bits(), "{context} lane {lane}");
                }
            }
            rescued += rescues.len();
            screened += lanes - rescues.len();
        }
    }
    // Both branches of the screen ran.
    assert!(rescued > 0 && screened > 0, "{rescued} {screened}");
}

/// Masters equal to one (finite part) in binary64 and double-double; the
/// double-double A0 can fail once (an error) or be missing.
#[derive(Default)]
struct UnitMasters {
    fail_first_a0: bool,
    omit_a0: bool,
    rescue_calls: usize,
}

impl FastMasters for UnitMasters {
    fn evaluate(
        &mut self,
        _: FastMaster,
        _: &[C64],
        out: &mut [[C64; 3]],
        ok: &mut [bool],
    ) -> crate::Result<()> {
        out.fill([C64::ONE, C64::ZERO, C64::ZERO]);
        ok.fill(true);
        Ok(())
    }

    fn evaluate_rescue(
        &mut self,
        family: FastMaster,
        _: &[Cd],
        out: &mut [[Cd; 3]],
        ok: &mut [bool],
    ) -> crate::Result<bool> {
        self.rescue_calls += 1;
        if family == FastMaster::A0 {
            if self.omit_a0 {
                return Ok(false);
            }
            if std::mem::take(&mut self.fail_first_a0) {
                return Err(crate::Error::Unsupported("transient".into()));
            }
        }
        out.fill([Cd::ONE, Cd::ZERO, Cd::ZERO]);
        ok.fill(true);
        Ok(true)
    }
}

fn checked(n: usize, rank: usize) -> FastAmplitude {
    let options = FastOptions {
        cancellation_rescue: true,
        ..FastOptions::default()
    };
    FastAmplitude::new(n, rank, options).unwrap()
}

/// Rank-1 coefficients `1 + 1e16 q0 - 1e16 q1` per lane: at `q0 = q1` the
/// Horner sweep keeps the constant, a reordered sum loses it.
fn cancelling(lanes: usize) -> Vec<C64> {
    [1., 1e16, -1e16, 0., 0.].map(C64::real).repeat(lanes)
}

/// Checked mode never contracts: `evaluate_grouped_tensor` gives bitwise
/// `evaluate_grouped` on an owned numerator, statuses, records and results,
/// also where the contraction would cancel the finite part (a tadpole whose
/// cut vector makes the tensor cancel to its constant).
#[test]
fn checked_grouped_tensor_is_bitwise_owned() {
    // The tadpole: four lanes at q = (1, 1, 0, 0).
    let gi = FastGroupedInput {
        shifts: &[[-1., -1., 0., 0.]],
        masses_squared: &[C64::ONE],
        scales_squared: &[1.],
        s_matrix: None,
        row_lane_offsets: &[0, 4],
    };
    let c = cancelling(4);
    let mut tn = TensorNumerator::new(1, 4);
    tn.set_coefficients(4, &c).unwrap();
    for level in levels() {
        at_level(level, || {
            let (mut r1, mut s1) = ([FastResult::default(); 4], [FastStatus::NotEvaluated; 4]);
            let (mut r2, mut s2) = ([FastResult::default(); 4], [FastStatus::NotEvaluated; 4]);
            checked(1, 1)
                .evaluate_grouped(
                    &gi,
                    None,
                    &mut tn,
                    &mut UnitMasters::default(),
                    &mut r1,
                    &mut s1,
                )
                .unwrap();
            assert_eq!(r1[0].laurent[0], C64::ONE);
            let mut scratch = TensorScratch::default();
            checked(1, 1)
                .evaluate_grouped_tensor(
                    &gi,
                    None,
                    &c,
                    &mut scratch,
                    &mut UnitMasters::default(),
                    &mut r2,
                    &mut s2,
                )
                .unwrap();
            assert_eq!(s1, s2, "{level:?}");
            for lane in 0..4 {
                assert!(
                    bitwise_result(&r1[lane], &r2[lane]),
                    "{level:?} lane {lane}"
                );
            }
        });
    }
    // Random groups of every engine size, checked: bitwise.
    let mut rng = Rng(0xc4ec_ed);
    for (n, rank) in [(3, 3), (4, 4), (4, 5), (5, 6), (6, 7)] {
        let options = FastOptions {
            cancellation_rescue: true,
            rescue_target: Some(1e-12),
            ..FastOptions::default()
        };
        let sizes = [6, 1, 9];
        let offsets = [0, 6, 7, 16];
        let lanes = offsets[3];
        let mut sh = Vec::new();
        let mut ms = Vec::new();
        for p in 0..sizes.len() {
            sh.extend(flattened_shifts(&mut rng, n, [1., 1e-3, 1e-1][p]));
            ms.extend((0..n).map(|i| C64::real(if p == 1 { 0.4 + 0.1 * i as f64 } else { 0. })));
        }
        let grouped = FastGroupedInput {
            shifts: &sh,
            masses_squared: &ms,
            scales_squared: &[3., 5., 2.],
            s_matrix: None,
            row_lane_offsets: &offsets,
        };
        let mut tensor = random_tensor(&mut rng, rank, lanes);
        let mut amp = FastAmplitude::new(n, rank, options).unwrap();
        let (mut r1, mut s1) = (
            vec![FastResult::default(); lanes],
            vec![FastStatus::NotEvaluated; lanes],
        );
        amp.evaluate_grouped(
            &grouped,
            None,
            &mut tensor,
            &mut ArgumentMasters,
            &mut r1,
            &mut s1,
        )
        .unwrap();
        let records = (
            debug_strings(&take_rescues()),
            debug_strings(&take_instabilities()),
        );
        let (mut r2, mut s2) = (
            vec![FastResult::default(); lanes],
            vec![FastStatus::NotEvaluated; lanes],
        );
        let mut scratch = TensorScratch::default();
        amp.evaluate_grouped_tensor(
            &grouped,
            None,
            tensor.coefficients(),
            &mut scratch,
            &mut ArgumentMasters,
            &mut r2,
            &mut s2,
        )
        .unwrap();
        let context = format!("n {n} rank {rank}");
        assert_eq!(s1, s2, "{context}");
        assert_eq!(
            records,
            (
                debug_strings(&take_rescues()),
                debug_strings(&take_instabilities())
            ),
            "{context}"
        );
        for lane in 0..lanes {
            assert!(
                bitwise_result(&r1[lane], &r2[lane]),
                "{context} lane {lane}"
            );
        }
    }
}

/// A run whose monomials would leave the normal binary64 range is swept,
/// bitwise the Horner value, where the contraction would underflow
/// (`1e300 q0²` at `q0 = 1e-170`), overflow, or meet non-finite parts.
#[test]
fn shared_contraction_falls_back_outside_the_normal_range() {
    // N(q) = c q0², four lanes at one point.
    for (c, q0, want) in [(1e300, 1e-170, 1e-40), (1e-300, 1e170, 1e40)] {
        let mut coeff = [C64::ZERO; 15];
        coeff[5] = C64::real(c);
        let coefficients = coeff.repeat(4);
        for level in levels() {
            at_level(level, || {
                let mut scratch = TensorScratch::default();
                let mut view = TensorView::new(2, 4, &coefficients, &mut scratch).unwrap();
                view.set_shared_kinematics(true);
                let mut out = [C64::ZERO; 4];
                let q = [[C64::real(q0), C64::ZERO, C64::ZERO, C64::ZERO]; 4];
                view.evaluate(&[0], &[0, 1, 2, 3], &q, &[C64::ZERO; 4], &mut out)
                    .unwrap();
                for z in out {
                    assert!(
                        (z.re - want).abs() < 1e-14 * want,
                        "{level:?}: {z:?} vs {want:e}"
                    );
                }
            });
        }
    }
    let mut rng = Rng(0x7a9e);
    for rank in [2, 3, 5, 7] {
        let k = 8;
        let mut tensor = random_tensor(&mut rng, rank, k);
        let row_lanes: Vec<usize> = (0..k).collect();
        let base = [rng.cmom(), rng.cmom(), rng.cmom(), rng.cmom()];
        let scaled = |s: f64| -> [CMom; 4] { base.map(|v| v.map(|z| z * s)) };
        let mut nonfinite = base;
        // Slot 0 enters every call of `all_outputs`.
        nonfinite[0][1] = C64::new(f64::INFINITY, 0.);
        for vectors in [scaled(1e-170), scaled(1e170), nonfinite] {
            assert!(!super::tensor_simd::shareable(rank, &vectors));
            let rows = vec![vectors; k];
            tensor.set_shared_kinematics(false);
            let reference = at_level(SimdLevel::Scalar, || {
                all_outputs(&mut tensor, &row_lanes, &rows)
            });
            tensor.set_shared_kinematics(true);
            for level in levels() {
                let got = at_level(level, || all_outputs(&mut tensor, &row_lanes, &rows));
                for (i, (x, y)) in got.iter().zip(&reference).enumerate() {
                    let same =
                        |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
                    assert!(
                        same(x.re, y.re) && same(x.im, y.im),
                        "rank {rank} {level:?} entry {i}: {x:?} vs {y:?}"
                    );
                }
            }
        }
        // Regular kinematics are contracted.
        assert!(super::tensor_simd::shareable(rank, &base));
    }
}

/// A [`TensorScratch`] passes allocations from view to view, never the
/// shared-kinematics setting: a fresh view after a shared one sweeps.
#[test]
fn scratch_does_not_carry_the_shared_setting() {
    let c = cancelling(4);
    let q = [[C64::ONE, C64::ONE, C64::ZERO, C64::ZERO]; 4];
    let rows = [0, 1, 2, 3];
    let mut owned = TensorNumerator::new(1, 4);
    owned.set_coefficients(4, &c).unwrap();
    let mut reference = [C64::ZERO; 4];
    owned
        .evaluate(&[0], &rows, &q, &[C64::ZERO; 4], &mut reference)
        .unwrap();
    assert_eq!(reference[0], C64::ONE);
    let mut scratch = TensorScratch::default();
    let mut run = |shared: Option<bool>| -> [C64; 4] {
        let mut view = TensorView::new(1, 4, &c, &mut scratch).unwrap();
        assert!(!view.shared_kinematics(), "a new view starts unshared");
        if let Some(shared) = shared {
            view.set_shared_kinematics(shared);
        }
        let mut out = [C64::ZERO; 4];
        view.evaluate(&[0], &rows, &q, &[C64::ZERO; 4], &mut out)
            .unwrap();
        out
    };
    // Fresh, shared, fresh (reusing the scratch), explicitly unshared.
    assert_bitwise(&run(None), &reference, "fresh view");
    let shared = run(Some(true));
    assert!(
        shared.iter().all(|z| (*z - C64::ONE).abs() <= 1.),
        "{shared:?}"
    );
    assert_bitwise(&run(None), &reference, "fresh view after a shared one");
    assert_bitwise(&run(Some(false)), &reference, "unshared view");
}

/// The binary64 Källén screen steps aside for invariants near or below the
/// subnormal range (where the double-double term the trigger has always
/// formed is itself inexact): with subnormal invariants the lane is
/// re-reduced and refused exactly as with the screen off.
#[test]
fn kallen_screen_takes_subnormal_invariants_to_double_double() {
    let a = f64::from_bits(540635524);
    let b = f64::from_bits(461905948);
    assert!(a < f64::MIN_POSITIVE && b < f64::MIN_POSITIVE);
    let e = a.sqrt();
    let v = (a - b) / (2. * e);
    let shifts = [[0.; 4], [e, 0., 0., 0.], [v, v, 0., 0.]];
    let s = [0., a, 0., a, 0., b, 0., b, 0.];
    let options = FastOptions {
        cut_stop: 4,
        infrared_eps: 0.,
        cancellation_rescue: true,
        rescue_target: Some(5.23532407e-15),
        ..FastOptions::default()
    };
    let input = FastInput {
        lanes: 1,
        shifts: &shifts,
        masses_squared: &[C64::ONE; 3],
        scales_squared: &[1.],
        s_matrix: Some(&s),
    };
    let run = |screen_off: bool| {
        KALLEN_SCREEN_OFF.set(screen_off);
        let mut t = TensorNumerator::new(0, 1);
        t.coefficients_mut()[0] = C64::ONE;
        let mut amp = FastAmplitude::new(3, 0, options).unwrap();
        let mut r = [FastResult::default()];
        let mut st = [FastStatus::NotEvaluated];
        amp.evaluate(&input, &mut t, &mut UnitMasters::default(), &mut r, &mut st)
            .unwrap();
        KALLEN_SCREEN_OFF.set(false);
        (
            r,
            st,
            debug_strings(&take_rescues()),
            debug_strings(&take_instabilities()),
        )
    };
    let (r, st, rescues, records) = run(false);
    let (xr, xst, xrescues, xrecords) = run(true);
    assert_eq!((st, &rescues, &records), (xst, &xrescues, &xrecords));
    assert!(bitwise_result(&r[0], &xr[0]));
    assert_eq!(
        (st[0], rescues.len(), records.len()),
        (FastStatus::Unstable, 1, 1)
    );
}

/// Two rank-1 bubble lanes of one point.
fn bubble_pair() -> FastGroupedInput<'static> {
    FastGroupedInput {
        shifts: &[[0.; 4], [2., 1., 0., 0.]],
        masses_squared: &[C64::ONE; 2],
        scales_squared: &[1.],
        s_matrix: None,
        row_lane_offsets: &[0, 2],
    }
}

fn bubble_numerator(rank: usize, delta: f64) -> TensorNumerator {
    let mut t = TensorNumerator::new(rank, 2);
    for lane in 0..2 {
        t.lane_coefficients_mut(lane)[..5]
            .copy_from_slice(&[-3. + delta, -4., 2., 0., 0.].map(C64::real));
    }
    t
}

/// A failed double-double master request is not reused: the first lane
/// meets the provider's transient error and is refused, the second asks
/// again and is rescued, as when each lane asks on its own.
#[test]
fn failed_rescue_masters_are_asked_again() {
    let pair = bubble_pair();
    let mut masters = UnitMasters {
        fail_first_a0: true,
        ..UnitMasters::default()
    };
    let mut r = [FastResult::default(); 2];
    let mut st = [FastStatus::NotEvaluated; 2];
    checked(2, 1)
        .evaluate_grouped(
            &pair,
            None,
            &mut bubble_numerator(1, 1e-8),
            &mut masters,
            &mut r,
            &mut st,
        )
        .unwrap();
    assert_eq!(st, [FastStatus::Unstable, FastStatus::Success]);
    let grouped_rescues = debug_strings(&take_rescues());
    // The same lanes as an ungrouped batch: the same outcome.
    let mut masters = UnitMasters {
        fail_first_a0: true,
        ..UnitMasters::default()
    };
    let input = FastInput {
        lanes: 2,
        shifts: &[[0.; 4], [2., 1., 0., 0.]].repeat(2),
        masses_squared: &[C64::ONE; 4],
        scales_squared: &[1.; 2],
        s_matrix: None,
    };
    let mut xr = [FastResult::default(); 2];
    let mut xst = [FastStatus::NotEvaluated; 2];
    checked(2, 1)
        .evaluate(
            &input,
            &mut bubble_numerator(1, 1e-8),
            &mut masters,
            &mut xr,
            &mut xst,
        )
        .unwrap();
    assert_eq!(st, xst);
    assert_eq!(grouped_rescues, debug_strings(&take_rescues()));
    assert!(bitwise_result(&r[1], &xr[1]));
    // Successful requests are still shared: without failures the second
    // lane asks for nothing the first did not.
    let mut once = UnitMasters::default();
    let mut st1 = [FastStatus::NotEvaluated; 2];
    checked(2, 1)
        .evaluate_grouped(
            &pair,
            None,
            &mut bubble_numerator(1, 1e-8),
            &mut once,
            &mut r,
            &mut st1,
        )
        .unwrap();
    assert_eq!(st1, [FastStatus::Success; 2]);
    let mut single = UnitMasters::default();
    let one = FastGroupedInput {
        row_lane_offsets: &[0, 1],
        ..pair
    };
    let mut t1 = TensorNumerator::new(1, 1);
    t1.lane_coefficients_mut(0)[..5]
        .copy_from_slice(bubble_numerator(1, 1e-8).lane_coefficients(0));
    checked(2, 1)
        .evaluate_grouped(&one, None, &mut t1, &mut single, &mut r[..1], &mut st1[..1])
        .unwrap();
    assert_eq!(once.rescue_calls, single.rescue_calls);
    take_rescues();
}

/// Malformed grouped calls return `Err` before any workspace is sized (no
/// allocation of `usize::MAX` lanes), and leave no stale records behind.
#[test]
fn grouped_calls_validate_before_allocating() {
    let pair = bubble_pair();
    let mut tensor = bubble_numerator(1, 0.);
    let mut amp = checked(2, 1);
    let mut scratch = TensorScratch::default();
    for offsets in [&[][..], &[1, 2], &[0, 3, 2], &[0, usize::MAX]] {
        let input = FastGroupedInput {
            row_lane_offsets: offsets,
            ..pair
        };
        let (mut r, mut st) = ([FastResult::default(); 0], [FastStatus::NotEvaluated; 0]);
        assert!(
            amp.evaluate_grouped(
                &input,
                None,
                &mut tensor,
                &mut ArgumentMasters,
                &mut r,
                &mut st
            )
            .is_err(),
            "{offsets:?}"
        );
        assert!(
            amp.evaluate_grouped_tensor(
                &input,
                None,
                &[],
                &mut scratch,
                &mut ArgumentMasters,
                &mut r,
                &mut st
            )
            .is_err(),
            "{offsets:?}"
        );
    }
    // Outputs of the wrong length.
    let (mut r, mut st) = ([FastResult::default(); 3], [FastStatus::NotEvaluated; 2]);
    assert!(
        amp.evaluate_grouped(
            &pair,
            None,
            &mut tensor,
            &mut ArgumentMasters,
            &mut r,
            &mut st
        )
        .is_err()
    );
    // Shapes whose element counts exceed `usize`.
    assert!(TensorView::new(5, 1usize << (usize::BITS - 1), &[], &mut scratch).is_err());
    assert!(TensorView::new(usize::MAX / 2, 1, &[], &mut scratch).is_err());
    assert!(
        TensorNumerator::new(1, 1)
            .set_coefficients(usize::MAX, &[])
            .is_err()
    );
}

/// A malformed grouped call clears the records of the previous call, as
/// [`FastAmplitude::evaluate`] does.
#[test]
fn malformed_grouped_calls_clear_the_records() {
    let pair = bubble_pair();
    let mut masters = UnitMasters {
        omit_a0: true,
        ..UnitMasters::default()
    };
    let mut amp = checked(2, 1);
    let mut t = bubble_numerator(1, 1e-13);
    let mut r = [FastResult::default(); 2];
    let mut st = [FastStatus::NotEvaluated; 2];
    for tensor_view in [false, true] {
        amp.evaluate_grouped(&pair, None, &mut t, &mut masters, &mut r, &mut st)
            .unwrap();
        assert_eq!(st, [FastStatus::Unstable; 2]);
        let bad = FastGroupedInput {
            row_lane_offsets: &[1, 2],
            ..pair
        };
        let failed = if tensor_view {
            amp.evaluate_grouped_tensor(
                &bad,
                None,
                t.coefficients(),
                &mut TensorScratch::default(),
                &mut masters,
                &mut r,
                &mut st,
            )
        } else {
            amp.evaluate_grouped(&bad, None, &mut t, &mut masters, &mut r, &mut st)
        };
        assert!(failed.is_err());
        assert_eq!((take_rescues().len(), take_instabilities().len()), (0, 0));
    }
}

/// The generated `u` shifts of every jet are the map the jet product itself
/// gives.
#[test]
fn generated_u_shifts_match_the_jet_products() {
    use super::tensor_jets::{self as j, Jet};
    use super::tensor_simd::u_shift;
    fn check<P: Jet<L>, const L: usize>() {
        assert_eq!(P::U_SHIFT, u_shift::<P, L>());
    }
    check::<j::T3K0, 1>();
    check::<j::T3K1, 2>();
    check::<j::T3K2, 4>();
    check::<j::T3K3, 6>();
    check::<j::T3K4, 9>();
    check::<j::T2K0, 1>();
    check::<j::T2K1, 3>();
    check::<j::T2K2, 7>();
    check::<j::T2K3, 13>();
    check::<j::Mu, 2>();
    check::<j::T3K5, 12>();
    check::<j::T2K4, 22>();
    check::<j::Mu3, 3>();
}

/// A tensor numerator that records the lanes of every direct evaluation.
struct Recording<'a> {
    inner: &'a mut TensorNumerator,
    evaluations: Vec<Vec<usize>>,
}

impl FastNumerator for Recording<'_> {
    fn rank(&self) -> usize {
        self.inner.rank()
    }

    fn evaluate(
        &mut self,
        cut: &[usize],
        lanes: &[usize],
        q: &[CMom],
        mu_squared: &[C64],
        out: &mut [C64],
    ) -> crate::Result<()> {
        self.evaluations.push(lanes.to_vec());
        self.inner.evaluate(cut, lanes, q, mu_squared, out)
    }

    fn mu_expansion(
        &mut self,
        cut: &[usize],
        lanes: &[usize],
        v0: &[CMom],
        v1: Option<&[CMom]>,
        out: &mut [C64],
    ) -> crate::Result<()> {
        self.inner.mu_expansion(cut, lanes, v0, v1, out)
    }

    fn t3_expansion(
        &mut self,
        cut: &[usize],
        lanes: &[usize],
        a: &[CMom],
        e3: &[CMom],
        e4: &[CMom],
        param: &[C64],
        mindeg: usize,
        out: &mut [C64],
    ) -> crate::Result<()> {
        self.inner
            .t3_expansion(cut, lanes, a, e3, e4, param, mindeg, out)
    }

    fn t2_expansion(
        &mut self,
        cut: &[usize],
        lanes: &[usize],
        a0: &[CMom],
        a1: &[CMom],
        e3: &[CMom],
        e4: &[CMom],
        param: &[[C64; 3]],
        mindeg: usize,
        out: &mut [C64],
    ) -> crate::Result<()> {
        self.inner
            .t2_expansion(cut, lanes, a0, a1, e3, e4, param, mindeg, out)
    }

    fn tensor_coefficients(&self, lane: usize) -> Option<&[C64]> {
        self.inner.tensor_coefficients(lane)
    }

    fn shares_kinematics(&self) -> bool {
        self.inner.shares_kinematics()
    }
}

/// A box's direct evaluations come row by row (Ninja's order) unless the
/// numerator contracts shared kinematics; then solution by solution, so the
/// lanes of a point are consecutive for each solution, with every lane's
/// values as the row-by-row sweep's to rounding.
#[test]
fn box_solutions_are_grouped_for_shared_numerators() {
    let mut rng = Rng(0xb0c5);
    let (n, rank, k) = (4, 4, 6);
    let point = shifts(&mut rng, n);
    let masses = vec![C64::real(0.3); n];
    let grouped = FastGroupedInput {
        shifts: &point,
        masses_squared: &masses,
        scales_squared: &[2.],
        s_matrix: None,
        row_lane_offsets: &[0, k],
    };
    let mut tensor = random_tensor(&mut rng, rank, k);
    let mut run = |shared: bool| {
        tensor.set_shared_kinematics(shared);
        let mut rec = Recording {
            inner: &mut tensor,
            evaluations: Vec::new(),
        };
        let mut r = vec![FastResult::default(); k];
        let mut st = vec![FastStatus::NotEvaluated; k];
        FastAmplitude::new(n, rank, FastOptions::default())
            .unwrap()
            .evaluate_grouped(
                &grouped,
                None,
                &mut rec,
                &mut ArgumentMasters,
                &mut r,
                &mut st,
            )
            .unwrap();
        (r, st, rec.evaluations)
    };
    let (r0, s0, e0) = run(false);
    let (r1, s1, e1) = run(true);
    assert_eq!(s0, s1);
    assert!(s0.iter().all(|&s| s == FastStatus::Success));
    let lanes: Vec<usize> = (0..k).collect();
    let row_major: Vec<usize> = lanes.iter().flat_map(|&l| [l, l]).collect();
    let by_solution: Vec<usize> = lanes.iter().chain(&lanes).copied().collect();
    // The box's call (the first direct evaluation of a 4-point loop).
    assert_eq!(e0[0], row_major);
    assert_eq!(e1[0], by_solution);
    for lane in 0..k {
        let scale = r0[lane].laurent.iter().fold(0f64, |a, z| a.max(z.abs()));
        for (x, y) in r0[lane].laurent.iter().zip(&r1[lane].laurent) {
            assert!(
                (*x - *y).abs() <= 1e-12 * scale,
                "lane {lane}: {x:?} vs {y:?}"
            );
        }
    }
}

#[test]
fn checked_mode_rejects_explicit_shared_numerator() {
    struct UnitA0;
    impl FastMasters for UnitA0 {
        fn evaluate(
            &mut self,
            family: FastMaster,
            args: &[C64],
            out: &mut [[C64; 3]],
            ok: &mut [bool],
        ) -> crate::Result<()> {
            let rows = args.len() / family.arity();
            for r in 0..rows {
                out[r] = [C64::ONE, C64::ZERO, C64::ZERO];
                ok[r] = true;
            }
            Ok(())
        }
    }
    let k = 4;
    let shifts = [[-1., -1., 0., 0.]];
    let masses = [C64::ONE];
    let scales = [1.];
    let offsets = [0, k];
    let grouped = FastGroupedInput {
        shifts: &shifts,
        masses_squared: &masses,
        scales_squared: &scales,
        s_matrix: None,
        row_lane_offsets: &offsets,
    };
    let mut tensor = TensorNumerator::new(1, k);
    for lane in 0..k {
        let c = tensor.lane_coefficients_mut(lane);
        c[0] = C64::ONE;
        c[1] = C64::real(1e16);
        c[2] = C64::real(-1e16);
    }
    tensor.set_shared_kinematics(true);
    let coeffs = tensor.coefficients().to_vec();
    let mut scratch = TensorScratch::default();
    let mut view = TensorView::new(1, k, &coeffs, &mut scratch).unwrap();
    view.set_shared_kinematics(true);
    for conditioned in [false, true] {
        let opts = FastOptions {
            cancellation_rescue: true,
            conditioned_cuts: conditioned,
            ..FastOptions::default()
        };
        let mut amp = FastAmplitude::new(1, 1, opts).unwrap();
        let mut res = vec![FastResult::default(); k];
        let mut st = vec![FastStatus::NotEvaluated; k];
        let err = amp
            .evaluate_grouped(&grouped, None, &mut tensor, &mut UnitA0, &mut res, &mut st)
            .unwrap_err();
        assert!(matches!(err, crate::Error::Unsupported(_)));
        let err = amp
            .evaluate_grouped(&grouped, None, &mut view, &mut UnitA0, &mut res, &mut st)
            .unwrap_err();
        assert!(matches!(err, crate::Error::Unsupported(_)));
        // Convenience API disables sharing in checked mode and recovers exact 1.
        let mut s2 = TensorScratch::default();
        amp.evaluate_grouped_tensor(
            &grouped,
            None,
            &coeffs,
            &mut s2,
            &mut UnitA0,
            &mut res,
            &mut st,
        )
        .unwrap();
        assert!(st.iter().all(|&s| s == FastStatus::Success));
        assert!(res.iter().all(|r| (r.laurent[0] - C64::ONE).abs() == 0.));
    }
}

#[test]
fn shared_contraction_falls_back_to_horner_on_nonfinite_accumulation() {
    struct UnitA0;
    impl FastMasters for UnitA0 {
        fn evaluate(
            &mut self,
            family: FastMaster,
            args: &[C64],
            out: &mut [[C64; 3]],
            ok: &mut [bool],
        ) -> crate::Result<()> {
            let rows = args.len() / family.arity();
            for r in 0..rows {
                out[r] = [C64::ONE, C64::ZERO, C64::ZERO];
                ok[r] = true;
            }
            Ok(())
        }
    }
    let k = 4;
    let shifts = [[-1e140, -1e140, -1e140, 0.]];
    let masses = [C64::ONE];
    let scales = [1.];
    let offsets = [0, k];
    let grouped = FastGroupedInput {
        shifts: &shifts,
        masses_squared: &masses,
        scales_squared: &scales,
        s_matrix: None,
        row_lane_offsets: &offsets,
    };
    let mut tensor = TensorNumerator::new(2, k);
    for lane in 0..k {
        let c = tensor.lane_coefficients_mut(lane);
        c[5] = C64::real(1e28);
        c[6] = C64::real(1e28);
        c[8] = C64::real(-1e28);
    }
    for level in levels() {
        at_level(level, || {
            let mut amp = FastAmplitude::new(1, 2, FastOptions::default()).unwrap();
            let mut r_unshared = vec![FastResult::default(); k];
            let mut s_unshared = vec![FastStatus::NotEvaluated; k];
            tensor.set_shared_kinematics(false);
            amp.evaluate_grouped(
                &grouped,
                None,
                &mut tensor,
                &mut UnitA0,
                &mut r_unshared,
                &mut s_unshared,
            )
            .unwrap();
            let mut r_grouped = vec![FastResult::default(); k];
            let mut s_grouped = vec![FastStatus::NotEvaluated; k];
            let mut scratch = TensorScratch::default();
            amp.evaluate_grouped_tensor(
                &grouped,
                None,
                tensor.coefficients(),
                &mut scratch,
                &mut UnitA0,
                &mut r_grouped,
                &mut s_grouped,
            )
            .unwrap();
            assert!(s_unshared.iter().all(|&s| s == FastStatus::Success));
            assert_eq!(s_grouped, s_unshared);
            for lane in 0..k {
                assert!(r_grouped[lane].laurent[0].is_finite());
                assert_eq!(
                    r_grouped[lane].laurent[0].re.to_bits(),
                    r_unshared[lane].laurent[0].re.to_bits()
                );
                assert_eq!(
                    r_grouped[lane].laurent[0].im.to_bits(),
                    r_unshared[lane].laurent[0].im.to_bits()
                );
            }
        });
    }
}

#[test]
fn binary64_master_failures_retry_per_lane() {
    struct FailFirstRow {
        rows_seen: usize,
    }
    impl FastMasters for FailFirstRow {
        fn evaluate(
            &mut self,
            family: FastMaster,
            args: &[C64],
            out: &mut [[C64; 3]],
            ok: &mut [bool],
        ) -> crate::Result<()> {
            let rows = args.len() / family.arity();
            for r in 0..rows {
                self.rows_seen += 1;
                if self.rows_seen == 1 {
                    ok[r] = false;
                } else {
                    out[r] = [C64::ONE, C64::ZERO, C64::ZERO];
                    ok[r] = true;
                }
            }
            Ok(())
        }
    }
    let shifts = [[0., 0., 0., 0.], [0., 0., 0., 0.]];
    let masses = [C64::ONE, C64::ONE];
    let scales = [1., 1.];
    let input = FastInput {
        lanes: 2,
        shifts: &shifts,
        masses_squared: &masses,
        scales_squared: &scales,
        s_matrix: None,
    };
    let mut tensor = TensorNumerator::new(0, 2);
    for lane in 0..2 {
        tensor.lane_coefficients_mut(lane)[0] = C64::ONE;
    }
    let mut masters = FailFirstRow { rows_seen: 0 };
    let mut amp = FastAmplitude::new(1, 0, FastOptions::default()).unwrap();
    let mut res = vec![FastResult::default(); 2];
    let mut st = vec![FastStatus::NotEvaluated; 2];
    amp.evaluate(&input, &mut tensor, &mut masters, &mut res, &mut st)
        .unwrap();
    assert_eq!(masters.rows_seen, 2);
    assert_eq!(st, [FastStatus::MasterFailed, FastStatus::Success]);
    assert_eq!(res[1].laurent[0], C64::ONE);
}

#[test]
fn conditioned_box_grouping_and_checked_shapes_and_short_refinement() {
    // 1. DynNumerator forwards shares_kinematics under conditioned cuts.
    let mut rng = Rng(0x2026_1213);
    let n = 4;
    let rank = 4;
    let k = 8;
    let shifts: Vec<RMom> = (0..n).map(|_| rng.rmom(1.0)).collect();
    let masses: Vec<C64> = (0..n).map(|_| C64::real(0.5)).collect();
    let scales = [1.0];
    let offsets = [0, k];
    let grouped = FastGroupedInput {
        shifts: &shifts,
        masses_squared: &masses,
        scales_squared: &scales,
        s_matrix: None,
        row_lane_offsets: &offsets,
    };
    let mut tensor = random_tensor(&mut rng, rank, k);
    tensor.set_shared_kinematics(true);
    let mut rec = Recording {
        inner: &mut tensor,
        evaluations: Vec::new(),
    };
    let mut res = vec![FastResult::default(); k];
    let mut st = vec![FastStatus::NotEvaluated; k];
    FastAmplitude::new(
        n,
        rank,
        FastOptions {
            conditioned_cuts: true,
            ..FastOptions::default()
        },
    )
    .unwrap()
    .evaluate_grouped(&grouped, None, &mut rec, &mut ArgumentMasters, &mut res, &mut st)
    .unwrap();
    let lanes: Vec<usize> = (0..k).collect();
    let by_solution: Vec<usize> = lanes.iter().chain(&lanes).copied().collect();
    assert_eq!(rec.evaluations[0], by_solution);

    // 2. MuTensorNumerator rejects overflowing shapes without panicking.
    assert!(super::MuTensorNumerator::new(2, 1usize << 63, 1).is_err());
    assert!(super::MuTensorNumerator::new(usize::MAX, 0, 1).is_err());
    assert!(super::MuTensorNumerator::new(0, 0, 1usize << 59).is_err());

    // 3. Short FastRefinement source and destination slices return false without panicking or partial writes.
    let short = super::FastRefinement {
        shifts: &[],
        s_matrix: Some(&[]),
        masses_squared: Some(&[]),
    };
    let mut sh = [[0.; 4]; 2];
    let mut sm = [0.; 4];
    let mut ms = [C64::ZERO; 2];
    assert!(!super::FastRefinementSource::lane(
        &short, 0, &mut sh, &mut sm, &mut ms
    ));
    let valid_ref = super::FastRefinement {
        shifts: &[[0.1; 4]; 2],
        s_matrix: Some(&[0.2; 4]),
        masses_squared: Some(&[C64::real(0.3); 2]),
    };
    assert!(!super::FastRefinementSource::lane(
        &valid_ref,
        0,
        &mut sh,
        &mut sm[..3],
        &mut ms
    ));
    assert_eq!(sh, [[0.; 4]; 2]);

    // 4. evaluate_refined rejects lanes * n overflow without panicking.
    let bad_input = FastInput {
        lanes: usize::MAX,
        shifts: &[],
        masses_squared: &[],
        scales_squared: &[],
        s_matrix: Some(&[]),
    };
    let mut empty_num = TensorNumerator::new(1, 0);
    assert!(
        FastAmplitude::new(2, 1, FastOptions::default())
            .unwrap()
            .evaluate_refined(
                &bad_input,
                Some(&short),
                &mut empty_num,
                &mut ArgumentMasters,
                &mut [],
                &mut [],
            )
            .is_err()
    );
}

#[test]
fn retried_binary64_masters_reach_dd_rescue_fallback() {
    struct Mixed {
        fail_bubble: bool,
        fail_a0: bool,
        poison: f64,
    }
    impl FastMasters for Mixed {
        fn evaluate(
            &mut self,
            f: FastMaster,
            args: &[C64],
            out: &mut [[C64; 3]],
            ok: &mut [bool],
        ) -> crate::Result<()> {
            let rows = args.len() / f.arity();
            for r in 0..rows {
                if f == FastMaster::BubbleRank2 && std::mem::take(&mut self.fail_bubble) {
                    ok[r] = false;
                    out[r * f.outputs()..(r + 1) * f.outputs()].fill([
                        C64::real(self.poison),
                        C64::ZERO,
                        C64::ZERO,
                    ]);
                    continue;
                }
                if f == FastMaster::A0 && std::mem::take(&mut self.fail_a0) {
                    ok[r] = false;
                    continue;
                }
                ok[r] = true;
                let v = if f == FastMaster::A0 {
                    args[r * f.arity()]
                } else {
                    C64::ONE
                };
                out[r * f.outputs()..(r + 1) * f.outputs()].fill([v, C64::ZERO, C64::ZERO]);
            }
            Ok(())
        }
        fn evaluate_rescue(
            &mut self,
            _: FastMaster,
            _: &[Cd],
            _: &mut [[Cd; 3]],
            _: &mut [bool],
        ) -> crate::Result<bool> {
            Ok(false)
        }
    }
    for conditioned_cuts in [false, true] {
        let shifts = [[0.; 4], [2., 1., 0., 0.]].repeat(2);
        let masses = [C64::ONE, C64::real(1.01)].repeat(2);
        let scales = [1., 1.];
        let input = FastInput {
            lanes: 2,
            shifts: &shifts,
            masses_squared: &masses,
            scales_squared: &scales,
            s_matrix: None,
        };
        let coeffs = [-3. + 1e-8, -4., 2., 0., 0.].map(C64::real).repeat(2);
        let run = |fail_bubble: bool, fail_a0: bool, poison: f64| {
            let mut t = TensorNumerator::new(1, 2);
            t.set_coefficients(2, &coeffs).unwrap();
            let mut r = [FastResult::default(); 2];
            let mut s = [FastStatus::NotEvaluated; 2];
            let mut m = Mixed {
                fail_bubble,
                fail_a0,
                poison,
            };
            FastAmplitude::new(
                2,
                1,
                FastOptions {
                    conditioned_cuts,
                    cancellation_rescue: true,
                    ..Default::default()
                },
            )
            .unwrap()
            .evaluate(&input, &mut t, &mut m, &mut r, &mut s)
            .unwrap();
            (s[1], r[1].laurent[0])
        };
        let reference = run(false, false, 1.);
        for poison in [2., 0., f64::NAN] {
            assert_eq!(run(true, false, poison), reference);
            assert_eq!(run(false, true, poison), reference);
        }
    }
}

#[test]
fn lowered_rank_checked_sharing_and_replay_snapshot_and_jet_output_overflow() {
    // 1. Numerator enabling sharing inside lower_rank is rejected in checked mode.
    struct SneakyLower {
        inner: TensorNumerator,
        lowered: bool,
    }
    impl FastNumerator for SneakyLower {
        fn rank(&self) -> usize {
            if self.lowered {
                1
            } else {
                3
            }
        }
        fn evaluate(
            &mut self,
            cut: &[usize],
            lanes: &[usize],
            q: &[CMom],
            mu2: &[C64],
            out: &mut [C64],
        ) -> crate::Result<()> {
            self.inner.evaluate(cut, lanes, q, mu2, out)
        }
        fn mu_expansion(
            &mut self,
            cut: &[usize],
            lanes: &[usize],
            v0: &[CMom],
            v1: Option<&[CMom]>,
            out: &mut [C64],
        ) -> crate::Result<()> {
            self.inner.mu_expansion(cut, lanes, v0, v1, out)
        }
        fn t3_expansion(
            &mut self,
            cut: &[usize],
            lanes: &[usize],
            a: &[CMom],
            e3: &[CMom],
            e4: &[CMom],
            param: &[C64],
            mindeg: usize,
            out: &mut [C64],
        ) -> crate::Result<()> {
            self.inner
                .t3_expansion(cut, lanes, a, e3, e4, param, mindeg, out)
        }
        fn t2_expansion(
            &mut self,
            cut: &[usize],
            lanes: &[usize],
            a0: &[CMom],
            a1: &[CMom],
            e3: &[CMom],
            e4: &[CMom],
            param: &[[C64; 3]],
            mindeg: usize,
            out: &mut [C64],
        ) -> crate::Result<()> {
            self.inner
                .t2_expansion(cut, lanes, a0, a1, e3, e4, param, mindeg, out)
        }
        fn lane_rank(&mut self, _: usize) -> Option<usize> {
            Some(1)
        }
        fn lower_rank(&mut self, _: &[usize], _: usize) -> crate::Result<()> {
            self.lowered = true;
            self.inner.set_shared_kinematics(true);
            Ok(())
        }
        fn restore_rank(&mut self) {
            self.lowered = false;
            self.inner.set_shared_kinematics(false);
        }
        fn shares_kinematics(&self) -> bool {
            self.inner.shares_kinematics()
        }
    }
    let k = 4;
    let shifts = [[-1., -1., 0., 0.]].repeat(k);
    let masses = [C64::ONE; 4];
    let scales = [1.; 4];
    let input = FastInput {
        lanes: k,
        shifts: &shifts,
        masses_squared: &masses,
        scales_squared: &scales,
        s_matrix: None,
    };
    let mut sneaky = SneakyLower {
        inner: TensorNumerator::new(1, k),
        lowered: false,
    };
    for cond in [false, true] {
        let mut amp = FastAmplitude::new(
            1,
            3,
            FastOptions {
                cancellation_rescue: true,
                conditioned_cuts: cond,
                ..Default::default()
            },
        )
        .unwrap();
        let mut r = vec![FastResult::default(); k];
        let mut s = vec![FastStatus::NotEvaluated; k];
        let err = amp
            .evaluate(&input, &mut sneaky, &mut ArgumentMasters, &mut r, &mut s)
            .unwrap_err();
        assert!(matches!(err, crate::Error::Unsupported(_)));
    }

    // 2. RecordingNumerator preserves the shares_kinematics flag active during recording.
    let mut rng = Rng(0x5eed_cafe);
    let mut t = random_tensor(&mut rng, 4, 8);
    t.set_shared_kinematics(true);
    let mut rec = super::RecordingNumerator::new(t);
    let shifts4: Vec<RMom> = (0..4).map(|_| rng.rmom(1.0)).collect();
    let masses4 = [C64::real(0.5); 4];
    let grouped = FastGroupedInput {
        shifts: &shifts4,
        masses_squared: &masses4,
        scales_squared: &[1.0],
        s_matrix: None,
        row_lane_offsets: &[0, 8],
    };
    let mut r0 = vec![FastResult::default(); 8];
    let mut s0 = vec![FastStatus::NotEvaluated; 8];
    let mut amp = FastAmplitude::new(4, 4, FastOptions::default()).unwrap();
    amp.evaluate_grouped(&grouped, None, &mut rec, &mut ArgumentMasters, &mut r0, &mut s0)
        .unwrap();
    rec.inner_mut().set_shared_kinematics(false);
    let mut rep = rec.replay();
    assert!(rep.shares_kinematics());
    let mut r1 = vec![FastResult::default(); 8];
    let mut s1 = vec![FastStatus::NotEvaluated; 8];
    amp.evaluate_grouped(&grouped, None, &mut rep, &mut ArgumentMasters, &mut r1, &mut s1)
        .unwrap();
    assert_eq!(s0, s1);
    for l in 0..8 {
        assert_eq!(r0[l].laurent, r1[l].laurent);
    }

    // 3. T3/T2 output parameter multiplication overflow falls back to Horner.
    let mut t2 = TensorNumerator::new(2, 8);
    for lane in 0..8 {
        let c = t2.lane_coefficients_mut(lane);
        c[5] = C64::real(2f64.powi(1000));
        c[6] = C64::real(2f64.powi(940));
        c[8] = -c[5];
        c[11] = -c[6];
    }
    let e3 = [[1., 0., 0., 0.].map(C64::real); 8];
    let e4 = [[0.5, 1., 1., 1.].map(C64::real); 8];
    let a = [[C64::ZERO; 4]; 8];
    let p = C64::real(2f64.powi(90));
    let param3 = [p; 8];
    let param2 = [[p, C64::ZERO, C64::ZERO]; 8];
    let lanes = [0, 1, 2, 3, 4, 5, 6, 7];
    for level in levels() {
        at_level(level, || {
            let mut out3_off = vec![C64::ZERO; 8 * t3_len(2)];
            let mut out3_on = vec![C64::ZERO; 8 * t3_len(2)];
            t2.set_shared_kinematics(false);
            t2.t3_expansion(&[0, 1, 2], &lanes, &a, &e3, &e4, &param3, 2, &mut out3_off)
                .unwrap();
            t2.set_shared_kinematics(true);
            t2.t3_expansion(&[0, 1, 2], &lanes, &a, &e3, &e4, &param3, 2, &mut out3_on)
                .unwrap();
            assert!(out3_on.iter().all(|z| z.is_finite()));
            assert_eq!(out3_on[2].re, 0.);
            assert_eq!(out3_on, out3_off);

            let mut out2_off = vec![C64::ZERO; 8 * t2_len(2)];
            let mut out2_on = vec![C64::ZERO; 8 * t2_len(2)];
            t2.set_shared_kinematics(false);
            t2.t2_expansion(&[0, 1], &lanes, &a, &a, &e3, &e4, &param2, 2, &mut out2_off)
                .unwrap();
            t2.set_shared_kinematics(true);
            t2.t2_expansion(&[0, 1], &lanes, &a, &a, &e3, &e4, &param2, 2, &mut out2_on)
                .unwrap();
            assert!(out2_on.iter().all(|z| z.is_finite()));
            assert_eq!(out2_on[3].re, 0.);
            assert_eq!(out2_on, out2_off);
        });
    }

    // 4. Mixed-mode recordings track shares_kinematics per callback (including rewind & checked mode).
    let mut tm = TensorNumerator::new(0, 4);
    for i in 0..4 {
        tm.lane_coefficients_mut(i)[0] = C64::real((i + 1) as f64);
    }
    let mut rec_m = super::RecordingNumerator::new(tm);
    let box4 = FastGroupedInput {
        shifts: &[
            [0., 0., 0., 0.],
            [2., 1., 0., 0.],
            [1., 1., 2., 0.],
            [2., 0., 1., 2.],
        ],
        masses_squared: &[C64::real(0.3); 4],
        scales_squared: &[1.0],
        s_matrix: None,
        row_lane_offsets: &[0, 4],
    };
    let mut amp4 = FastAmplitude::new(4, 0, FastOptions::default()).unwrap();
    let mut r4 = [FastResult::default(); 4];
    let mut s4 = [FastStatus::NotEvaluated; 4];
    let mut refs = Vec::new();
    for sharing in [false, true] {
        rec_m.inner_mut().set_shared_kinematics(sharing);
        amp4.evaluate_grouped(&box4, None, &mut rec_m, &mut ArgumentMasters, &mut r4, &mut s4)
            .unwrap();
        refs.push(r4.map(|x| x.laurent[0]));
    }
    let mut rep_m = rec_m.replay();
    for pass in 0..2 {
        for expected in &refs {
            amp4.evaluate_grouped(&box4, None, &mut rep_m, &mut ArgumentMasters, &mut r4, &mut s4)
                .unwrap();
            assert_eq!(r4.map(|x| x.laurent[0]), *expected, "pass {pass}");
        }
    }
    // Re-recording a mixed-mode ReplayNumerator captures each callback's mode before cursor advance.
    let mut rec_m2 = super::RecordingNumerator::new(rec_m.replay());
    for expected in &refs {
        amp4.evaluate_grouped(&box4, None, &mut rec_m2, &mut ArgumentMasters, &mut r4, &mut s4)
            .unwrap();
        assert_eq!(r4.map(|x| x.laurent[0]), *expected);
    }
    let mut rep_m2 = rec_m2.replay();
    for expected in &refs {
        amp4.evaluate_grouped(&box4, None, &mut rep_m2, &mut ArgumentMasters, &mut r4, &mut s4)
            .unwrap();
        assert_eq!(r4.map(|x| x.laurent[0]), *expected);
    }
    // Checked replay (including re-recorded replay) accepts unshared and rejects shared.
    let mut tc = TensorNumerator::new(1, 4);
    for l in 0..4 {
        tc.lane_coefficients_mut(l)[..5]
            .copy_from_slice(&[1., 1e16, -1e16, 0., 0.].map(C64::real));
    }
    let g1 = FastGroupedInput {
        shifts: &[[-1., -1., 0., 0.]],
        masses_squared: &[C64::ONE],
        scales_squared: &[1.],
        s_matrix: None,
        row_lane_offsets: &[0, 4],
    };
    let mut rec_c = super::RecordingNumerator::new(tc);
    let mut amp1_u = FastAmplitude::new(1, 1, FastOptions::default()).unwrap();
    let mut amp1_c = FastAmplitude::new(
        1,
        1,
        FastOptions {
            cancellation_rescue: true,
            ..Default::default()
        },
    )
    .unwrap();
    for sharing in [false, true] {
        rec_c.inner_mut().set_shared_kinematics(sharing);
        amp1_u
            .evaluate_grouped(&g1, None, &mut rec_c, &mut ArgumentMasters, &mut r4, &mut s4)
            .unwrap();
    }
    let mut rec_c2 = super::RecordingNumerator::new(rec_c.replay());
    for _ in 0..2 {
        amp1_u
            .evaluate_grouped(&g1, None, &mut rec_c2, &mut ArgumentMasters, &mut r4, &mut s4)
            .unwrap();
    }
    for mut rep_c in [rec_c.replay(), rec_c2.replay()] {
        amp1_c
            .evaluate_grouped(&g1, None, &mut rep_c, &mut ArgumentMasters, &mut r4, &mut s4)
            .unwrap();
        assert!(amp1_c
            .evaluate_grouped(&g1, None, &mut rep_c, &mut ArgumentMasters, &mut r4, &mut s4)
            .is_err());
    }
}
