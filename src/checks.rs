use crate::{
    guard::{solve, Law, Rule},
    optimizer::*,
    sample::*,
};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}

fn bits(mask: usize, size: usize) -> Vec<f64> {
    (0..size).map(|i| ((mask >> i) & 1) as f64).collect()
}

#[test]
fn check_every_binary_population_and_uniform_sample() {
    for n in 1..=8 {
        let samples: Vec<_> = (0usize..256)
            .filter(|mask| mask.count_ones() as usize == n)
            .collect();
        let law = Law::new(8, n);
        for t in [0.0, 0.17, 0.75, 1.0] {
            let rule = Rule::Frontier(t);
            let risk = law.evaluate(rule);
            for pattern in 0..256 {
                let y = bits(pattern, 8);
                let truth = mean(&y);
                let mut outcomes = Vec::new();
                for &mask in &samples {
                    let mut k = [0; 4];
                    let mut hits = [0.0; 4];
                    for (i, &value) in y.iter().enumerate() {
                        if mask >> i & 1 != 0 {
                            k[i / 2] += 1;
                            hits[i / 2] += value;
                        }
                    }
                    let w = rule.weights(k);
                    let score = (0..4)
                        .map(|g| w[g] * hits[g] / k[g].max(1) as f64)
                        .sum::<f64>();
                    outcomes.push(score);
                }
                let within = y
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| mean(b) * (1.0 - mean(b)))
                    .sum::<f64>()
                    / 4.0;
                let between = truth * (1.0 - truth) - within;
                close(mean(&outcomes), truth);
                close(
                    loss(&outcomes, &vec![truth; outcomes.len()]),
                    risk.within * within + risk.between * between,
                );
            }
        }
    }
}

#[test]
fn sharp_frontier_beats_linear_blends_under_identical_cap() {
    for size in [8, 12, 20, 100, 300, 500] {
        for base in [1, 3, 7, 10, 31, 63].into_iter().filter(|&b| b < size) {
            let plan = solve(size, base).unwrap();
            let limit = factor(size, base);
            assert!(plan.risk.within <= limit + 1e-12 && plan.risk.between <= 0.25 * limit + 1e-12);
            assert!(plan.previous > 0.25);
            let law = Law::new(size, plan.n);
            let (_, blend) = law.tune(limit, Rule::Blend);
            assert!(plan.risk.between <= blend.between + 1e-11);
            for n in base + 1..plan.n {
                let (_, r) = Law::new(size, n).tune(limit, Rule::Frontier);
                assert!(r.between > limit * 0.25);
            }
        }
    }
    assert!(solve(11, 4).is_err());
    assert!(solve(300, 128).is_err());
    assert!(solve(8, 8).is_err());
}

#[test]
fn guard_uniform_weights_match_srs() {
    for size in [12, 40, 300, 500] {
        for n in [1, 2, 8, 12, 32, 100].into_iter().filter(|&n| n <= size) {
            let srs = Law::new(size, n).evaluate(Rule::Frontier(0.0));
            close(srs.within, factor(size, n));
            close(srs.between, factor(size, n));
        }
    }
}

#[test]
fn additive_bound_is_attained_and_dual_brackets_optimum() {
    for i in 0..36 {
        let history: Vec<_> = (0..5)
            .map(|j| centered(&bits((i + 5) * (j + 31), 9)))
            .collect();
        for cap in [0.0, 0.01, 0.14, 0.45, 2.0] {
            let model = fit(&history, cap, 2000);
            let x = &model.correction;
            close(mean(x), 0.0);
            let mut worst = f64::NEG_INFINITY;
            for mask in 0..512 {
                let y = centered(&bits(mask, 9));
                worst = worst.max(loss(&y, x) - loss(&y, &[0.0; 9]));
            }
            close(worst, risk(x));
            assert!(worst <= cap + 1e-10);
            assert!(model.lower <= model.upper + 1e-11);
            assert!(model.upper - model.lower < 1e-6);
        }
    }
}

#[test]
fn analytic_minimax_special_cases() {
    let a = centered(&bits(7, 6));
    let b = centered(&bits(56, 6));
    let opposing = fit(&[a.clone(), b], 0.14, 500);
    close(opposing.upper, 0.25);
    close(opposing.lower, 0.25);
    let same = fit(&[a.clone(), a], 0.11, 500);
    close(same.upper, 0.16);
    close(same.lower, 0.16);
    close(fit(&[vec![0.0; 8]], 0.12, 10).upper, 0.0);
}

#[test]
fn exact_count_coverage_and_symmetry() {
    fn choose(a: usize, b: usize) -> u64 {
        if b > a {
            return 0;
        }
        (1..=b).fold(1, |p, i| p * (a + 1 - i) as u64 / i as u64)
    }
    for size in 2..=36 {
        for n in 1..=size {
            let ci = Interval::new(size, n);
            let bounds: Vec<_> = (0..=n).map(|h| ci.bounds(h)).collect();
            for total in 0..=size {
                let mut good = 0;
                for (h, &(low, high)) in bounds.iter().enumerate() {
                    assert_eq!(low, size - bounds[n - h].1);
                    if (low..=high).contains(&total) {
                        good += choose(total, h) * choose(size - total, n - h);
                    }
                }
                assert!(100 * good >= 95 * choose(size, n));
            }
        }
    }
}

#[test]
fn reproducible_nested_samples() {
    for seed in [0, 1, 673, u64::MAX] {
        let mut all = draw(500, 500, seed);
        assert_eq!(&all[..32], draw(500, 32, seed));
        all.sort_unstable();
        assert_eq!(all, (0..500).collect::<Vec<_>>());
    }
}
