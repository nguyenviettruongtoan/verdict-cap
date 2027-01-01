//! Fit one frozen correction per task. All norms are population means.
use std::cmp::Ordering;

pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

pub fn centered(x: &[f64]) -> Vec<f64> {
    let m = mean(x);
    x.iter().map(|v| v - m).collect()
}

pub fn loss(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len() as f64
}

/// For centered x the worst excess is attained by labels 1[x_i < 0].
pub fn risk(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs() + v * v).sum::<f64>() / x.len() as f64
}

fn soft(v: f64, threshold: f64) -> f64 {
    v.signum() * (v.abs() - threshold).max(0.0)
}

// Solve sum soft(z_i - shift, t) = 0. Prefix sums make each evaluation
// logarithmic even when many coordinates have the same value.
fn balance(sorted: &[f64], prefix: &[f64], t: f64) -> f64 {
    let n = sorted.len();
    let (mut lo, mut hi) = (sorted[0], sorted[n - 1]);
    for _ in 0..52 {
        let mid = (lo + hi) * 0.5;
        let l = sorted.partition_point(|&v| v < mid - t);
        let r = sorted.partition_point(|&v| v <= mid + t);
        let sum = prefix[l] - (l as f64) * (mid - t) + (prefix[n] - prefix[r])
            - ((n - r) as f64) * (mid + t);
        match sum.total_cmp(&0.0) {
            Ordering::Greater => lo = mid,
            Ordering::Less => hi = mid,
            Ordering::Equal => return mid,
        }
    }
    (lo + hi) * 0.5
}

struct Projection {
    point: Vec<f64>,
    multiplier: f64,
    shift: f64,
}

fn project(z: &[f64], cap: f64) -> Projection {
    let point = centered(z);
    if risk(&point) <= cap {
        return Projection {
            point,
            multiplier: 0.0,
            shift: mean(z),
        };
    }
    let mut sorted = z.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut prefix = vec![0.0];
    for v in &sorted {
        prefix.push(prefix.last().unwrap() + v);
    }
    // Lagrange multiplier = 2t. Above the data range all entries vanish.
    let mut lo = 0.0;
    let mut hi = sorted[z.len() - 1] - sorted[0];
    let at = |t: f64| {
        let shift = balance(&sorted, &prefix, t);
        let x: Vec<_> = z
            .iter()
            .map(|v| soft(v - shift, t) / (1.0 + 2.0 * t))
            .collect();
        Projection {
            point: centered(&x),
            multiplier: 2.0 * t,
            shift,
        }
    };
    for _ in 0..48 {
        let t = (lo + hi) * 0.5;
        if risk(&at(t).point) > cap {
            lo = t;
        } else {
            hi = t;
        }
    }
    at(hi)
}

#[derive(Debug)]
pub struct Fit {
    pub correction: Vec<f64>,
    pub upper: f64,
    pub lower: f64,
    pub iterations: usize,
}

fn blend(rows: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let mut z = vec![0.0; rows[0].len()];
    for (row, w) in rows.iter().zip(weights) {
        for (v, a) in z.iter_mut().zip(row) {
            *v += a * w;
        }
    }
    z
}

/// Pairwise ascent in the simplex dual. Rows are centered historical agents.
/// The lower bound uses the unconstrained Lagrangian minimum, so an
/// imperfect numerical projection need not be treated as an exact minimizer.
pub fn fit(rows: &[Vec<f64>], cap: f64, limit: usize) -> Fit {
    let zero = vec![0.0; rows[0].len()];
    let norms: Vec<_> = rows.iter().map(|r| loss(r, &zero)).collect();
    let start = norms.iter().copied().fold(0.0, f64::max);
    let mut best = Fit {
        correction: zero,
        upper: start,
        lower: 0.0,
        iterations: 0,
    };
    if cap == 0.0 {
        best.lower = start;
        return best;
    }
    let mut weights = vec![1.0 / rows.len() as f64; rows.len()];
    for k in 1..=limit {
        let total: f64 = weights.iter().sum();
        for w in &mut weights {
            *w /= total;
        }
        let z = blend(rows, &weights);
        let p = project(&z, cap);
        let costs: Vec<_> = rows.iter().map(|r| loss(r, &p.point)).collect();
        let high = (0..rows.len())
            .max_by(|&i, &j| costs[i].total_cmp(&costs[j]))
            .unwrap();
        let low = (0..rows.len())
            .filter(|&i| weights[i] > 0.0)
            .min_by(|&i, &j| costs[i].total_cmp(&costs[j]))
            .unwrap();
        let penalty = z
            .iter()
            .map(|v| soft(v - p.shift, p.multiplier * 0.5).powi(2))
            .sum::<f64>()
            / (z.len() as f64 * (1.0 + p.multiplier));
        let dual = norms.iter().zip(&weights).map(|(a, b)| a * b).sum::<f64>()
            - p.multiplier * cap
            - penalty;
        best.lower = best.lower.max(dual);
        best.iterations = k;
        if costs[high] < best.upper {
            best.upper = costs[high];
            best.correction = p.point;
        }
        if best.upper - best.lower <= 1e-8 {
            break;
        }
        let distance = loss(&rows[high], &rows[low]);
        if distance == 0.0 {
            break;
        }
        // Projection is nonexpansive. The directional derivative decreases
        // by at most 2 * distance per unit of transferred mass.
        let step = weights[low].min((costs[high] - costs[low]) / (2.0 * distance));
        weights[low] -= step;
        weights[high] += step;
    }
    best
}

pub fn average(rows: &[Vec<f64>]) -> Vec<f64> {
    centered(&blend(rows, &vec![1.0 / rows.len() as f64; rows.len()]))
}

pub fn capped_average(rows: &[Vec<f64>], cap: f64) -> Vec<f64> {
    project(&average(rows), cap).point
}

pub fn scaled_average(rows: &[Vec<f64>], cap: f64) -> Vec<f64> {
    let x = average(rows);
    let mut lo = 0.0;
    let mut hi = 1.0;
    for _ in 0..52 {
        let t = (lo + hi) * 0.5;
        if risk(&x.iter().map(|v| t * v).collect::<Vec<_>>()) <= cap {
            lo = t;
        } else {
            hi = t;
        }
    }
    x.iter().map(|v| lo * v).collect()
}
