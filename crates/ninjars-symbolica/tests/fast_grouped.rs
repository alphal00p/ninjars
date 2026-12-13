//! Kinematic groups of the fast engine with live native masters
//! (`FastAmplitude::evaluate_grouped_tensor`): lanes sharing a phase-space
//! point (helicity or colour lanes) against each lane reduced on its own, for
//! massless and massive 4- to 7-point loops up to rank `n + 1`, with and
//! without the double-double rescue, and on duplicated rescue fixtures.

#[path = "common/conditioning.rs"]
mod conditioning;

use ninjars::fast::{
    C64, FastAmplitude, FastGroupedInput, FastInput, FastOptions, FastResult, FastStatus, RMom,
    SimdLevel, TensorNumerator, TensorScratch, set_simd_limit, take_rescues, tensor_layout::ncoeff,
};
use ninjars_symbolica::OneLoopNativeMasters;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn c(&mut self) -> C64 {
        C64::new(2. * self.uniform() - 1., 2. * self.uniform() - 1.)
    }
}

/// A massless phase-space point `p1 p2 -> k3 .. kn` (all momenta outgoing:
/// `-p1, -p2, k3, .., kn`), centre-of-mass energy about 1.
fn momenta(rng: &mut Rng, n: usize) -> Vec<RMom> {
    let mut out: Vec<RMom> = (2..n)
        .map(|_| {
            let e = 0.1 + 0.4 * rng.uniform();
            let cos = 2. * rng.uniform() - 1.;
            let sin = (1. - cos * cos).sqrt();
            let phi = std::f64::consts::TAU * rng.uniform();
            [e, e * sin * phi.cos(), e * sin * phi.sin(), e * cos]
        })
        .collect();
    let total: RMom = std::array::from_fn(|mu| out.iter().map(|k| k[mu]).sum());
    let m = (total[0].powi(2) - total[1].powi(2) - total[2].powi(2) - total[3].powi(2)).sqrt();
    let beta = [
        total[1] / total[0],
        total[2] / total[0],
        total[3] / total[0],
    ];
    let b2 = beta.iter().map(|b| b * b).sum::<f64>();
    let gamma = total[0] / m;
    let boost = |q: RMom| -> RMom {
        let bq = beta[0] * q[1] + beta[1] * q[2] + beta[2] * q[3];
        let f = if b2 > 0. { (gamma - 1.) * bq / b2 } else { 0. } + gamma * q[0];
        [
            gamma * (q[0] + bq),
            q[1] + f * beta[0],
            q[2] + f * beta[1],
            q[3] + f * beta[2],
        ]
    };
    let p1 = boost([m / 2., 0., 0., m / 2.]);
    let p2 = boost([m / 2., 0., 0., -m / 2.]);
    let mut all = vec![p1.map(|x| -x), p2.map(|x| -x)];
    all.append(&mut out);
    all
}

/// The loop shifts `V_i = p_1 + .. + p_i` (`V_0 = 0`).
fn shifts(momenta: &[RMom]) -> Vec<RMom> {
    let mut v = vec![[0.; 4]; momenta.len()];
    for i in 1..momenta.len() {
        v[i] = std::array::from_fn(|mu| v[i - 1][mu] + momenta[i - 1][mu]);
    }
    v
}

/// The masses of a top loop (`m_t ≈ 173/500` in units of about 500 GeV).
const TOP2: f64 = (173. / 500.) * (173. / 500.);

struct Rows {
    shifts: Vec<RMom>,
    masses: Vec<C64>,
    scales: Vec<f64>,
    smat: Option<Vec<f64>>,
    offsets: Vec<usize>,
}

impl Rows {
    fn input(&self) -> FastGroupedInput<'_> {
        FastGroupedInput {
            shifts: &self.shifts,
            masses_squared: &self.masses,
            scales_squared: &self.scales,
            s_matrix: self.smat.as_deref(),
            row_lane_offsets: &self.offsets,
        }
    }
}

fn random_rows(rng: &mut Rng, n: usize, rows: usize, k: usize, massive: bool) -> Rows {
    let mut out = Rows {
        shifts: Vec::new(),
        masses: Vec::new(),
        scales: Vec::new(),
        smat: None,
        offsets: (0..=rows).map(|r| r * k).collect(),
    };
    for _ in 0..rows {
        out.shifts.extend(shifts(&momenta(rng, n)));
        let m2 = if massive { TOP2 } else { 0. };
        out.masses.extend((0..n).map(|_| C64::real(m2)));
        out.scales.push(0.3);
    }
    out
}

/// Every lane of `rows` reduced on its own (`FastAmplitude::evaluate`, one
/// lane per call): results, statuses and whether it was re-reduced.
fn separate(
    rows: &Rows,
    n: usize,
    rank: usize,
    options: FastOptions,
    coefficients: &[C64],
) -> (Vec<FastResult>, Vec<FastStatus>, Vec<bool>) {
    let nc = ncoeff(rank);
    let lanes = *rows.offsets.last().unwrap();
    let mut amp = FastAmplitude::new(n, rank, options).unwrap();
    let mut masters = OneLoopNativeMasters::new().unwrap();
    let mut numerator = TensorNumerator::new(rank, 1);
    let mut results = vec![FastResult::default(); lanes];
    let mut statuses = vec![FastStatus::NotEvaluated; lanes];
    let mut rescued = vec![false; lanes];
    for row in 0..rows.offsets.len() - 1 {
        for lane in rows.offsets[row]..rows.offsets[row + 1] {
            numerator
                .set_coefficients(1, &coefficients[lane * nc..(lane + 1) * nc])
                .unwrap();
            let smat = rows
                .smat
                .as_ref()
                .map(|s| &s[row * n * n..(row + 1) * n * n]);
            amp.evaluate(
                &FastInput {
                    lanes: 1,
                    shifts: &rows.shifts[row * n..(row + 1) * n],
                    masses_squared: &rows.masses[row * n..(row + 1) * n],
                    scales_squared: &rows.scales[row..row + 1],
                    s_matrix: smat,
                },
                &mut numerator,
                &mut masters,
                std::slice::from_mut(&mut results[lane]),
                std::slice::from_mut(&mut statuses[lane]),
            )
            .unwrap();
            rescued[lane] = !take_rescues().is_empty();
        }
    }
    (results, statuses, rescued)
}

/// All lanes in one `FastAmplitude::evaluate` call, each with its own copy
/// of its point's kinematics.
fn batch(
    rows: &Rows,
    n: usize,
    rank: usize,
    options: FastOptions,
    coefficients: &[C64],
) -> (Vec<FastResult>, Vec<FastStatus>) {
    let lanes = *rows.offsets.last().unwrap();
    let (mut shifts, mut masses, mut scales) = (Vec::new(), Vec::new(), Vec::new());
    for row in 0..rows.offsets.len() - 1 {
        for _ in rows.offsets[row]..rows.offsets[row + 1] {
            shifts.extend_from_slice(&rows.shifts[row * n..(row + 1) * n]);
            masses.extend_from_slice(&rows.masses[row * n..(row + 1) * n]);
            scales.push(rows.scales[row]);
        }
    }
    let mut amp = FastAmplitude::new(n, rank, options).unwrap();
    let mut masters = OneLoopNativeMasters::new().unwrap();
    let mut numerator = TensorNumerator::new(rank, lanes);
    numerator.set_coefficients(lanes, coefficients).unwrap();
    let mut results = vec![FastResult::default(); lanes];
    let mut statuses = vec![FastStatus::NotEvaluated; lanes];
    amp.evaluate(
        &FastInput {
            lanes,
            shifts: &shifts,
            masses_squared: &masses,
            scales_squared: &scales,
            s_matrix: None,
        },
        &mut numerator,
        &mut masters,
        &mut results,
        &mut statuses,
    )
    .unwrap();
    take_rescues();
    (results, statuses)
}

fn grouped(
    rows: &Rows,
    n: usize,
    rank: usize,
    options: FastOptions,
    coefficients: &[C64],
) -> (Vec<FastResult>, Vec<FastStatus>, Vec<bool>) {
    let lanes = *rows.offsets.last().unwrap();
    let mut amp = FastAmplitude::new(n, rank, options).unwrap();
    let mut masters = OneLoopNativeMasters::new().unwrap();
    let mut scratch = TensorScratch::default();
    let mut results = vec![FastResult::default(); lanes];
    let mut statuses = vec![FastStatus::NotEvaluated; lanes];
    amp.evaluate_grouped_tensor(
        &rows.input(),
        None,
        coefficients,
        &mut scratch,
        &mut masters,
        &mut results,
        &mut statuses,
    )
    .unwrap();
    let mut rescued = vec![false; lanes];
    for (lane, _) in take_rescues() {
        rescued[lane] = true;
    }
    (results, statuses, rescued)
}

fn parts(r: &FastResult) -> [C64; 5] {
    [
        r.laurent[0],
        r.laurent[1],
        r.laurent[2],
        r.cut_constructible,
        r.rational,
    ]
}

/// The largest difference of two lanes' results over the modulus of the
/// reference's largest part.
fn difference(a: &FastResult, b: &FastResult) -> f64 {
    let scale = parts(b).iter().fold(0f64, |m, z| m.max(z.abs()));
    let diff = parts(a)
        .iter()
        .zip(parts(b))
        .fold(0f64, |m, (x, y)| m.max((*x - y).abs()));
    if scale == 0. { diff } else { diff / scale }
}

fn bitwise(a: &FastResult, b: &FastResult) -> bool {
    parts(a)
        .iter()
        .zip(parts(b))
        .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}

/// Lanes of one point reduced together agree with each lane reduced on its
/// own. `evaluate` (kinematic groups detected, no shared contraction): the
/// same results bit for bit. `evaluate_grouped_tensor` checked (with the
/// rescue: no shared contraction): the same statuses, re-reductions and
/// results bit for bit. Unchecked (shared monomial contraction): the same
/// statuses, and each lane's results within 1e-13 of its largest part, or,
/// where the reduction cancels more than that, as accurate as the separate
/// lane against a double-double reference (every lane re-reduced to 1e-15,
/// grouped as separately).
#[test]
fn grouped_lanes_match_separate_lanes() {
    let mut rng = Rng(0x6709_ed);
    let (mut worst, mut beyond, mut total) = (0f64, 0, 0);
    let mut reference_rescues = 0;
    let mut worst_ratio = 0f64;
    let mut unreferenced = 0;
    let (mut log_ratio, mut judged) = (0f64, 0);
    for n in 4..=7 {
        for rank in [2, n - 1, n, n + 1] {
            for massive in [false, true] {
                for k in [1, 64] {
                    let rows = if k == 1 { 6 } else { 2 };
                    let r = random_rows(&mut rng, n, rows, k, massive);
                    let lanes = rows * k;
                    let coefficients: Vec<C64> =
                        (0..lanes * ncoeff(rank)).map(|_| rng.c()).collect();
                    let exact = FastOptions {
                        cancellation_rescue: true,
                        rescue_target: Some(1e-15),
                        ..FastOptions::default()
                    };
                    let (xr, xs, xx) = separate(&r, n, rank, exact, &coefficients);
                    reference_rescues += xx.iter().filter(|&&x| x).count();
                    for level in [SimdLevel::Avx512, SimdLevel::Scalar] {
                        set_simd_limit(level);
                        // The reference itself, grouped: bitwise, with the
                        // same re-reductions.
                        let (yr, ys, yx) = grouped(&r, n, rank, exact, &coefficients);
                        assert_eq!((&ys, &yx), (&xs, &xx), "{level:?} n {n} rank {rank}");
                        assert!(
                            (0..lanes).all(|lane| bitwise(&yr[lane], &xr[lane])),
                            "{level:?} n {n} rank {rank}: grouped reference"
                        );
                        for checked in [false, true] {
                            let options = FastOptions {
                                cancellation_rescue: checked,
                                ..FastOptions::default()
                            };
                            let (gr, gs, gx) = grouped(&r, n, rank, options, &coefficients);
                            let (sr, ss, sx) = separate(&r, n, rank, options, &coefficients);
                            let (br, bs) = batch(&r, n, rank, options, &coefficients);
                            let batch_bitwise =
                                bs == ss && (0..lanes).all(|lane| bitwise(&br[lane], &sr[lane]));
                            let context = format!(
                                "{level:?} n {n} rank {rank} massive {massive} \
                                 checked {checked} k {k}"
                            );
                            assert_eq!(gs, ss, "{context}");
                            assert_eq!(gx, sx, "{context}");
                            assert!(batch_bitwise, "{context}: batch");
                            // The largest reference errors of the lanes
                            // beyond 1e-13, grouped and separate.
                            let (mut eg_max, mut es_max) = (0f64, 0f64);
                            for lane in 0..lanes {
                                if checked {
                                    assert!(
                                        bitwise(&gr[lane], &sr[lane]),
                                        "{context} lane {lane}: checked is bitwise"
                                    );
                                }
                                if gs[lane] != FastStatus::Success {
                                    continue;
                                }
                                let d = difference(&gr[lane], &sr[lane]);
                                worst = worst.max(d);
                                total += 1;
                                beyond += usize::from(d >= 1e-13);
                                if d < 1e-13 {
                                    continue;
                                }
                                // Beyond 1e-13 the lane cancels. Against its
                                // double-double reference (where that meets
                                // its target; else there is none to judge
                                // by), the grouped error is within 16 times
                                // the separate one or below 1e-11: the two
                                // sums round differently, so one lane's two
                                // errors are independent draws of the same
                                // size (their ratio has median 1 and reaches
                                // about 40 over these lanes); on average,
                                // asserted below, they are the same.
                                if xs[lane] != FastStatus::Success {
                                    unreferenced += 1;
                                    continue;
                                }
                                let (eg, es) = (
                                    difference(&gr[lane], &xr[lane]),
                                    difference(&sr[lane], &xr[lane]),
                                );
                                worst_ratio = worst_ratio.max(eg / es.max(1e-16));
                                eg_max = eg_max.max(eg);
                                es_max = es_max.max(es);
                                log_ratio += (eg.max(1e-16) / es.max(1e-16)).log10();
                                judged += 1;
                                assert!(
                                    eg <= 16. * es + 1e-13 || eg <= 1e-11,
                                    "{context} lane {lane}: difference {d:e}, error {eg:e} \
                                     (separate {es:e})"
                                );
                            }
                            // Over the batch, the grouped lanes are as
                            // accurate as the separate ones.
                            assert!(
                                eg_max <= 4. * es_max + 1e-13,
                                "{context}: error {eg_max:e} (separate {es_max:e})"
                            );
                        }
                    }
                }
            }
        }
    }
    set_simd_limit(SimdLevel::Avx512);
    eprintln!(
        "largest difference {worst:e}; {beyond} of {total} lanes at or beyond 1e-13 \
         (largest error ratio grouped / separate {worst_ratio:.2}; {unreferenced} without a \
         double-double reference); \
         {reference_rescues} reference lanes re-reduced"
    );
    // The double-double reference re-reduces lanes (target 1e-15).
    assert!(reference_rescues > 0);
    // Grouped lanes are on average as accurate as separate ones: the mean
    // of log10(error grouped / error separate) over the judged lanes.
    let mean = log_ratio / judged.max(1) as f64;
    eprintln!("mean log10 error ratio {mean:.3} over {judged} lanes");
    assert!(judged > 0 && mean <= 0.1, "{mean} over {judged}");
}

const DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/conditioning/triangle-gram"
);

/// Degenerate-triangle lanes whose binary64 reduction loses every digit,
/// 64 lanes (scaled tensors) at the point: every lane is re-reduced, as on
/// its own, and agrees with it.
#[test]
fn grouped_rescues_match_separate_rescues() {
    let parse = |s: &str| s.parse::<f64>().unwrap();
    for name in ["ggg-308-n3-r3", "ggg-308-n4-r4", "ggg-9117-n3-r3"] {
        let text = std::fs::read_to_string(format!("{DIR}/{name}.json")).unwrap();
        let f = conditioning::parse_fixture(&text).unwrap();
        let (n, rank, k) = (f.n, f.rank, 64);
        // The point twice: a group of 64 lanes and a single lane.
        let mut r = Rows {
            shifts: Vec::new(),
            masses: Vec::new(),
            scales: Vec::new(),
            smat: Some(Vec::new()),
            offsets: vec![0, k, k + 1],
        };
        for _ in 0..2 {
            r.shifts.extend(
                f.shifts
                    .iter()
                    .map(|v| [parse(&v[0]), parse(&v[1]), parse(&v[2]), parse(&v[3])]),
            );
            r.masses.extend(
                f.masses_squared
                    .iter()
                    .map(|m| C64::new(parse(&m[0]), parse(&m[1]))),
            );
            r.scales.push(parse(&f.mu_squared));
            r.smat
                .as_mut()
                .unwrap()
                .extend(f.s_matrix.iter().map(|x| parse(x)));
        }
        let tensor: Vec<C64> = f.tensors[0]
            .iter()
            .map(|z| C64::new(parse(&z[0]), parse(&z[1])))
            .collect();
        let coefficients: Vec<C64> = (0..=k)
            .flat_map(|lane| {
                let s = C64::new(1. + lane as f64 / 64., 0.25 * (lane % 3) as f64);
                tensor.iter().map(move |&z| z * s)
            })
            .collect();
        let options = FastOptions {
            cancellation_rescue: true,
            rescue_target: Some(1e-8),
            ..FastOptions::default()
        };
        let (gr, gs, gx) = grouped(&r, n, rank, options, &coefficients);
        let (sr, ss, sx) = separate(&r, n, rank, options, &coefficients);
        assert_eq!(gs, ss, "{name}");
        assert_eq!(gx, sx, "{name}");
        assert!(gx.iter().all(|&x| x), "{name}: every lane is re-reduced");
        for lane in 0..=k {
            let d = difference(&gr[lane], &sr[lane]);
            assert!(d < 1e-13, "{name} lane {lane}: {d:e}");
        }
        assert!(bitwise(&gr[k], &sr[k]), "{name}: the single lane");
    }
}
