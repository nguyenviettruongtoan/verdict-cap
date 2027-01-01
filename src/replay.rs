use crate::optimizer::{
    average, capped_average, centered, fit, loss, mean, risk, scaled_average, Fit,
};
use crate::panel::Panel;
use crate::sample::{draw, factor, Interval};

struct Policy {
    name: &'static str,
    x: Vec<f64>,
    worst: f64,
    historical: f64,
}

impl Policy {
    fn new(name: &'static str, x: Vec<f64>, train: &[Vec<f64>]) -> Self {
        let historical = train.iter().map(|row| loss(row, &x)).fold(0.0, f64::max);
        Self {
            name,
            worst: risk(&x),
            historical,
            x,
        }
    }
}

#[derive(Default)]
struct Stats {
    sum_sq: f64,
    absolute: f64,
    misses: usize,
}

pub fn run(
    train: &[Vec<f64>],
    test: &Panel,
    n: usize,
    seed: u64,
    cap: f64,
    model: &Fit,
    repeats: usize,
) {
    let size = test.tasks.len();
    let policies = [
        Policy::new("plain", vec![0.0; size], train),
        Policy::new("last", train.last().unwrap().clone(), train),
        Policy::new("pool", average(train), train),
        Policy::new("scaled", scaled_average(train, cap), train),
        Policy::new("project", capped_average(train, cap), train),
        Policy::new("uncapped", fit(train, 2.0, 2000).correction, train),
        Policy::new("verdict", model.correction.clone(), train),
    ];
    let ci = Interval::new(size, n);
    let intervals: Vec<_> = (0..=n).map(|h| ci.bounds(h)).collect();
    let f = factor(size, n);
    println!("agent,items,budget,seed,repeats,limit,method,truth,worst_excess,train_max,variance,mc_rmse,mc_mae,mc_over_5pp,mc_ci_coverage");
    for (agent, y) in test.agents.iter().zip(&test.values) {
        let truth = mean(y);
        let total = y.iter().sum::<f64>() as usize;
        let cy = centered(y);
        let mut stats: Vec<Stats> = policies.iter().map(|_| Stats::default()).collect();
        let mut covered = 0;
        for rep in 0..repeats {
            let sample = draw(size, n, seed.wrapping_add(rep as u64));
            let hits = sample.iter().map(|&i| y[i]).sum::<f64>() as usize;
            let (lo, hi) = intervals[hits];
            covered += usize::from((lo..=hi).contains(&total));
            for (p, s) in policies.iter().zip(&mut stats) {
                let correction = sample.iter().map(|&i| p.x[i]).sum::<f64>();
                let err = (hits as f64 - correction) / n as f64 - truth;
                s.sum_sq += err * err;
                s.absolute += err.abs();
                s.misses += usize::from(err.abs() > 0.05 + 1e-12);
            }
        }
        let reps = repeats as f64;
        for (p, s) in policies.iter().zip(stats) {
            println!(
                "{agent},{size},{n},{seed},{repeats},{cap},{},{truth},{},{},{},{},{},{},{}",
                p.name,
                p.worst,
                p.historical,
                f * loss(&cy, &p.x),
                (s.sum_sq / reps).sqrt(),
                s.absolute / reps,
                s.misses as f64 / reps,
                covered as f64 / reps
            );
        }
    }
}
