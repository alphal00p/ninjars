//! Throughput of the fast engine with live native masters on random 6- and
//! 7-point loops, one lane per phase-space point (`K = 1`) or `K = 64` lanes
//! (helicity or colour lanes) per point, without and with the
//! double-double rescue (`FastOptions::cancellation_rescue`) at the default
//! lane target and at a target of 1 (the trigger runs, no lane is
//! re-reduced: the cost of checking alone). The coefficients are random,
//! so far more lanes cancel than in physical amplitudes; the fraction of
//! re-reduced lanes is printed.
//!
//! Paths, in nanoseconds per lane (median and range over `--blocks` blocks of
//! at least `--min-block-ms` milliseconds):
//!
//! - `evaluate`: `FastAmplitude::evaluate` on the lanes, each with its own
//!   copy of its point's kinematics, and a `TensorNumerator`;
//! - `grouped`: `FastAmplitude::evaluate_grouped_tensor` on the points with
//!   their lane ranges (not built with `--cfg ninjars_baseline`, which keeps
//!   the file building against releases without it).
//!
//! ```text
//! taskset -c 2 cargo run --release -p ninjars-symbolica \
//!     --features native-masters --example fast_grouped_bench -- \
//!     [--blocks 7] [--min-block-ms 200]
//! ```

#![allow(unexpected_cfgs)]

use std::time::Instant;

use ninjars::fast::{
    C64, FastAmplitude, FastInput, FastOptions, FastResult, FastStatus, RMom, TensorNumerator,
    take_rescued_lanes, tensor_layout::ncoeff,
};
#[cfg(not(ninjars_baseline))]
use ninjars::fast::{FastGroupedInput, TensorScratch};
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
}

/// A massless point `p1 p2 -> k3 .. kn`, all momenta outgoing, centre-of-mass
/// energy about 1.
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

struct Case {
    name: String,
    n: usize,
    rank: usize,
    /// `None`: no rescue; else the rescue's lane target.
    checked: Option<f64>,
    rows: usize,
    k: usize,
    shifts: Vec<RMom>,
    masses: Vec<C64>,
    scales: Vec<f64>,
    coefficients: Vec<C64>,
}

impl Case {
    fn new(n: usize, massive: bool, checked: Option<f64>, rows: usize, k: usize) -> Self {
        let rank = n;
        let mut rng = Rng(0xbe4c + (n * 1000 + rows * 10 + k) as u64);
        let mut shifts = Vec::new();
        for _ in 0..rows {
            let p = momenta(&mut rng, n);
            let mut v = [0.; 4];
            for pi in &p {
                shifts.push(v);
                v = std::array::from_fn(|mu| v[mu] + pi[mu]);
            }
        }
        let m2 = if massive {
            (173. / 500.) * (173. / 500.)
        } else {
            0.
        };
        let lanes = rows * k;
        let coefficients = (0..lanes * ncoeff(rank))
            .map(|_| C64::new(2. * rng.uniform() - 1., 2. * rng.uniform() - 1.))
            .collect();
        Self {
            name: format!(
                "n{n} {} {} K={k} points={rows}",
                if massive { "massive" } else { "massless" },
                match checked {
                    None => String::from("unchecked"),
                    Some(t) if t >= 1. => String::from("checked(target 1)"),
                    Some(_) => String::from("checked"),
                },
            ),
            n,
            rank,
            checked,
            rows,
            k,
            shifts,
            masses: vec![C64::real(m2); rows * n],
            scales: vec![0.3; rows],
            coefficients,
        }
    }

    fn options(&self) -> FastOptions {
        FastOptions {
            cancellation_rescue: self.checked.is_some(),
            rescue_target: self.checked,
            ..FastOptions::default()
        }
    }

    fn lanes(&self) -> usize {
        self.rows * self.k
    }
}

/// Median and range of `run`'s nanoseconds per lane, and the fraction of
/// lanes one run re-reduces.
fn time(lanes: usize, blocks: usize, min_ms: f64, mut run: impl FnMut()) -> [f64; 4] {
    take_rescued_lanes();
    run();
    let rescued = take_rescued_lanes() as f64 / lanes as f64;
    let start = Instant::now();
    run();
    let once = start.elapsed().as_secs_f64();
    let reps = ((min_ms * 1e-3 / once.max(1e-9)).ceil() as usize).max(1);
    let mut per_lane: Vec<f64> = (0..blocks)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..reps {
                run();
            }
            start.elapsed().as_secs_f64() * 1e9 / (reps * lanes) as f64
        })
        .collect();
    per_lane.sort_by(f64::total_cmp);
    [
        per_lane[0],
        per_lane[blocks / 2],
        per_lane[blocks - 1],
        rescued,
    ]
}

fn evaluate(case: &Case, blocks: usize, min_ms: f64) -> [f64; 4] {
    let (n, lanes) = (case.n, case.lanes());
    let mut shifts = Vec::with_capacity(lanes * n);
    let mut masses = Vec::with_capacity(lanes * n);
    let mut scales = Vec::with_capacity(lanes);
    for row in 0..case.rows {
        for _ in 0..case.k {
            shifts.extend_from_slice(&case.shifts[row * n..(row + 1) * n]);
            masses.extend_from_slice(&case.masses[row * n..(row + 1) * n]);
            scales.push(case.scales[row]);
        }
    }
    let input = FastInput {
        lanes,
        shifts: &shifts,
        masses_squared: &masses,
        scales_squared: &scales,
        s_matrix: None,
    };
    let mut amp = FastAmplitude::new(n, case.rank, case.options()).unwrap();
    let mut numerator = TensorNumerator::new(case.rank, lanes);
    numerator
        .set_coefficients(lanes, &case.coefficients)
        .unwrap();
    let mut masters = OneLoopNativeMasters::new().unwrap();
    let mut results = vec![FastResult::default(); lanes];
    let mut statuses = vec![FastStatus::NotEvaluated; lanes];
    time(lanes, blocks, min_ms, || {
        amp.evaluate(
            &input,
            &mut numerator,
            &mut masters,
            &mut results,
            &mut statuses,
        )
        .unwrap();
    })
}

#[cfg(not(ninjars_baseline))]
fn grouped(case: &Case, blocks: usize, min_ms: f64) -> [f64; 4] {
    let lanes = case.lanes();
    let offsets: Vec<usize> = (0..=case.rows).map(|r| r * case.k).collect();
    let input = FastGroupedInput {
        shifts: &case.shifts,
        masses_squared: &case.masses,
        scales_squared: &case.scales,
        s_matrix: None,
        row_lane_offsets: &offsets,
    };
    let mut amp = FastAmplitude::new(case.n, case.rank, case.options()).unwrap();
    let mut scratch = TensorScratch::default();
    let mut masters = OneLoopNativeMasters::new().unwrap();
    let mut results = vec![FastResult::default(); lanes];
    let mut statuses = vec![FastStatus::NotEvaluated; lanes];
    time(lanes, blocks, min_ms, || {
        amp.evaluate_grouped_tensor(
            &input,
            None,
            &case.coefficients,
            &mut scratch,
            &mut masters,
            &mut results,
            &mut statuses,
        )
        .unwrap();
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |flag: &str, default: f64| -> f64 {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .map_or(default, |v| v.parse().expect("number"))
    };
    let blocks = value("--blocks", 7.) as usize;
    let min_ms = value("--min-block-ms", 200.);
    let mut cases = Vec::new();
    for checked in [None, Some(ninjars::fast::DEFAULT_RESCUE_TARGET), Some(1.)] {
        cases.push(Case::new(6, true, checked, 16, 1));
        cases.push(Case::new(6, false, checked, 16, 1));
        cases.push(Case::new(6, true, checked, 4, 64));
        cases.push(Case::new(7, false, checked, 16, 1));
        cases.push(Case::new(7, false, checked, 4, 64));
    }
    println!(
        "{:<46} {:>9} {:>28} {:>28}",
        "case", "rescued", "evaluate ns/lane", "grouped ns/lane"
    );
    for case in &cases {
        let [lo, med, hi, rescued] = evaluate(case, blocks, min_ms);
        let e = format!("{med:.0} [{lo:.0}, {hi:.0}]");
        #[cfg(not(ninjars_baseline))]
        let g = {
            let [lo, med, hi, _] = grouped(case, blocks, min_ms);
            format!("{med:.0} [{lo:.0}, {hi:.0}]")
        };
        #[cfg(ninjars_baseline)]
        let g = String::from("-");
        println!("{:<46} {rescued:>9.2} {e:>28} {g:>28}", case.name);
    }
}
