//! Exact (up to floating point) finite-population variance frontier for four
//! equal buckets. Enumerate sorted occupancy orbits, never outcome vectors.
use crate::{
    optimizer::mean,
    panel::Panel,
    sample::{draw, factor, Interval},
};

type Counts = [usize; 4];
type Weights = [f64; 4];

#[derive(Clone, Copy, Debug)]
pub struct Risk {
    pub within: f64,
    pub between: f64,
}

impl Risk {
    fn variance(&self, within: f64, between: f64) -> f64 {
        self.within * within + self.between * between
    }
}

#[derive(Clone, Copy)]
pub enum Rule {
    Frontier(f64),
    Blend(f64),
}

impl Rule {
    pub fn weights(self, counts: Counts) -> Weights {
        let n = counts.iter().sum::<usize>() as f64;
        let filled = counts.iter().filter(|&&v| v > 0).count() as f64;
        let mut w = counts.map(|k| {
            let k = k as f64;
            match self {
                _ if k == 0.0 => 0.0,
                Self::Frontier(t) => k / (1.0 + t * (k - 1.0)),
                Self::Blend(t) => (1.0 - t) * k / n + t / filled,
            }
        });
        let total: f64 = w.iter().sum();
        for value in &mut w {
            *value /= total;
        }
        w
    }
}

struct Orbit {
    counts: Counts,
    mass: f64,
    factors: Weights,
}

pub struct Law(Vec<Orbit>);

impl Law {
    pub fn new(size: usize, n: usize) -> Self {
        let m = size / 4;
        let mut log_choose = vec![0.0];
        for k in 1..=m.min(n) {
            log_choose.push(log_choose[k - 1] + ((m + 1 - k) as f64 / k as f64).ln());
        }
        let mut orbits = Vec::new();
        let mut peak = f64::NEG_INFINITY;
        for a in 0..=n / 4 {
            for b in a..=(n - a) / 3 {
                for c in b..=(n - a - b) / 2 {
                    let d = n - a - b - c;
                    if d > m {
                        continue;
                    }
                    let counts = [a, b, c, d];
                    let mut multiplicity = 24;
                    for run in counts.chunk_by(|x, y| x == y) {
                        multiplicity /= [1, 1, 2, 6, 24][run.len()];
                    }
                    let log_mass = counts.iter().map(|&k| log_choose[k]).sum::<f64>()
                        + (multiplicity as f64).ln();
                    peak = peak.max(log_mass);
                    let factors = counts.map(|k| if k == 0 { 0.0 } else { factor(m, k) });
                    orbits.push(Orbit {
                        counts,
                        mass: log_mass,
                        factors,
                    });
                }
            }
        }
        let mut total = 0.0;
        for orbit in &mut orbits {
            orbit.mass = (orbit.mass - peak).exp();
            total += orbit.mass;
        }
        for orbit in &mut orbits {
            orbit.mass /= total;
        }
        Self(orbits)
    }

    pub fn evaluate(&self, rule: Rule) -> Risk {
        let mut within = 0.0;
        let mut between = 0.0;
        for orbit in &self.0 {
            let w = rule.weights(orbit.counts);
            for (weight, a) in w.into_iter().zip(orbit.factors) {
                within += orbit.mass * weight * weight * a;
                between += orbit.mass * (weight - 0.25).powi(2) * 4.0 / 3.0;
            }
        }
        Risk { within, between }
    }

    // The sublevel set containing t=0 is an interval. Retain a feasible
    // endpoint. The frontier at equal budget uses raw sample weights.
    pub fn tune(&self, limit: f64, family: fn(f64) -> Rule) -> (Rule, Risk) {
        let full = self.evaluate(family(1.0));
        if full.within <= limit {
            return (family(1.0), full);
        }
        let mut lo = 0.0;
        let mut hi = 1.0;
        for _ in 0..48 {
            let t = (lo + hi) / 2.0;
            if self.evaluate(family(t)).within <= limit {
                lo = t;
            } else {
                hi = t;
            }
        }
        (family(lo), self.evaluate(family(lo)))
    }
}

pub struct Guard {
    pub n: usize,
    pub rule: Rule,
    pub risk: Risk,
    pub previous: f64,
}

pub fn solve(size: usize, base: usize) -> Result<Guard, String> {
    if size < 8 || !size.is_multiple_of(4) || base == 0 || base >= size || base >= 128 {
        return Err(
            "guard requires 8+ tasks divisible by four and 1 <= budget < min(N,128)".into(),
        );
    }
    let limit = factor(size, base);
    // At equal budget SRS already minimizes the trace of the covariance
    // over the label space. A strict between-bucket gain needs extra work.
    let mut previous = 1.0;
    for n in (base + 1)..=size.min(128) {
        let law = Law::new(size, n);
        let (rule, risk) = law.tune(limit, Rule::Frontier);
        if risk.between <= limit * 0.25 {
            return Ok(Guard {
                n,
                rule,
                risk,
                previous,
            });
        }
        previous = risk.between / limit;
    }
    Err("no certified plan through 128 tasks".into())
}

pub fn buckets(panel: &Panel) -> Vec<usize> {
    let size = panel.tasks.len();
    let mut order: Vec<_> = (0..size).collect();
    let mut groups = vec![0; size];
    order.sort_by_key(|&i| panel.values.iter().map(|r| r[i] as usize).sum::<usize>());
    for (rank, i) in order.into_iter().enumerate() {
        groups[i] = rank / (size / 4);
    }
    groups
}

fn counts(sample: &[usize], groups: &[usize]) -> Counts {
    let mut k = [0; 4];
    for &i in sample {
        k[groups[i]] += 1;
    }
    k
}

pub fn execute(
    history: &Panel,
    base: usize,
    seed: u64,
    answers: Option<&str>,
) -> Result<(), String> {
    let size = history.tasks.len();
    let plan = solve(size, base)?;
    let limit = factor(size, base);
    let groups = buckets(history);
    let mut sample = draw(size, plan.n, seed);
    sample.sort_unstable();
    let k = counts(&sample, &groups);
    let w = plan.rule.weights(k);
    let Some(path) = answers else {
        eprintln!(
            "minimum budget {} (+{})   within {:.6}   between {:.6}",
            plan.n,
            plan.n - base,
            plan.risk.within / limit,
            plan.risk.between / limit
        );
        let Rule::Frontier(t) = plan.rule else {
            unreachable!()
        };
        println!("task,bucket,weight,t");
        for i in sample {
            let g = groups[i];
            println!("{},{},{},{t}", history.tasks[i], g + 1, w[g] / k[g] as f64);
        }
        return Ok(());
    };
    let response = Panel::read(path)?;
    if response.agents.len() != 1
        || response
            .tasks
            .iter()
            .ne(sample.iter().map(|&i| &history.tasks[i]))
    {
        return Err(
            "responses must contain exactly the sampled tasks and one outcome column".into(),
        );
    }
    let y = &response.values[0];
    let score = sample
        .iter()
        .zip(y)
        .map(|(&i, v)| {
            let g = groups[i];
            w[g] * v / k[g] as f64
        })
        .sum::<f64>();
    let (l, h) = Interval::new(size, plan.n).bounds(y.iter().sum::<f64>() as usize);
    println!(
        "VERDICTCAP    /    uniform audit    /    {}",
        response.agents[0]
    );
    println!("----------------------------------------------------------");
    println!(
        "Budget        {} of {size} tasks   |   {base} + {} extra",
        plan.n,
        plan.n - base
    );
    println!("Bucket        Hardest       Q2        Q3     Easiest");
    print!("Count     ");
    for c in k {
        print!("{c:>10}");
    }
    print!("\nWeight    ");
    for value in w {
        print!("{:>9.1}%", 100.0 * value);
    }
    println!("\n----------------------------------------------------------");
    println!(
        "Plain mean    {:>6.2} %    (all {} tasks sampled)",
        100.0 * mean(y),
        plan.n
    );
    println!("Estimate      {:>6.2} %    (weighted)", 100.0 * score);
    println!(
        "95% score CI  {:>6.2} % to {:.2} %    (raw count)",
        100.0 * l as f64 / size as f64,
        100.0 * h as f64 / size as f64
    );
    println!("Variance relative to {base} uniform tasks");
    println!(
        "  Within      {:.6} x    |    Between   {:.6} x",
        plan.risk.within / limit,
        plan.risk.between / limit
    );
    println!(
        "  Best between ratio with one fewer task   {:.6} x",
        plan.previous
    );
    Ok(())
}

pub fn compare(
    history: &Panel,
    test: &Panel,
    base: usize,
    seed: u64,
    reps: usize,
) -> Result<(), String> {
    let size = history.tasks.len();
    let plan = solve(size, base)?;
    let groups = buckets(history);
    let limit = factor(size, base);
    let law = Law::new(size, plan.n);
    let (blend, blend_risk) = law.tune(limit, Rule::Blend);
    let original = Law::new(size, base);
    let policies = [
        (
            "plain",
            base,
            Rule::Frontier(0.0),
            Risk {
                within: limit,
                between: limit,
            },
        ),
        (
            "same_cost",
            plan.n,
            Rule::Frontier(0.0),
            law.evaluate(Rule::Frontier(0.0)),
        ),
        (
            "post",
            plan.n,
            Rule::Frontier(1.0),
            law.evaluate(Rule::Frontier(1.0)),
        ),
        ("blend", plan.n, blend, blend_risk),
        ("guard", plan.n, plan.rule, plan.risk),
        (
            "post_base",
            base,
            Rule::Frontier(1.0),
            original.evaluate(Rule::Frontier(1.0)),
        ),
    ];
    println!("agent,items,base,budget,method,within_ratio,between_ratio,truth,variance,seed,repeats,mc_rmse,mc_mae,previous_ratio");
    for (name, y) in test.agents.iter().zip(&test.values) {
        let truth = mean(y);
        let mut rates = [0.0; 4];
        for (v, &g) in y.iter().zip(&groups) {
            rates[g] += v;
        }
        let rates = rates.map(|v| v / (size / 4) as f64);
        let within = mean(&rates.map(|v| v * (1.0 - v)));
        let between = mean(&rates.map(|v| (v - truth).powi(2)));
        let mut mse = [0.0; 6];
        let mut mae = [0.0; 6];
        for r in 0..reps {
            let sample = draw(size, plan.n, seed.wrapping_add(r as u64));
            for (j, (_, n, rule, _)) in policies.iter().enumerate() {
                let sample = &sample[..*n];
                let k = counts(sample, &groups);
                let w = rule.weights(k);
                let estimate = sample
                    .iter()
                    .map(|&i| {
                        let g = groups[i];
                        w[g] * y[i] / k[g] as f64
                    })
                    .sum::<f64>();
                mse[j] += (estimate - truth).powi(2);
                mae[j] += (estimate - truth).abs();
            }
        }
        for (j, (method, n, _, risk)) in policies.iter().enumerate() {
            println!(
                "{name},{size},{base},{n},{method},{},{},{truth},{},{seed},{reps},{},{},{}",
                risk.within / limit,
                risk.between / limit,
                risk.variance(within, between),
                (mse[j] / reps as f64).sqrt(),
                mae[j] / reps as f64,
                plan.previous
            );
        }
    }
    Ok(())
}
