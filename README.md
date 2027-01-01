# VerdictCap

**How many extra tasks buy a variance guarantee when evaluating a coding agent?**

Suppose a shared harness draws **31 uniformly random tasks**. You have previous agents' pass/fail records and can extend the draw, but all teams must use the same random sample. A difficulty adjustment could help today and hurt on a completely different agent tomorrow.

On SWE-bench Verified, VerdictCap asks for **one extra task**. With 32 draws it keeps sampling variance at or below the 31-task plain mean for **every fixed binary outcome vector**. It also removes at least 75% of the component due to differences between four historical difficulty groups. On 21 held-out submissions, a plain mean needed **47 tasks** to match its average squared error.

[Technical report in Vietnamese](docs/VerdictCap.docx) · [Variance proof](docs/method.md) · [Public data manifest](study/panels.csv) · [Per-run measurements](docs/guarded.csv)

![Analytical errors and variance components](docs/tradeoff.png)

## Try it offline

The Rust CLI has zero external crates. Use Rust 1.88+ and Cargo (tested with Rust 1.100 on Ubuntu). The 40-task example is synthetic.

```sh
cargo build --release --locked --offline
cargo test --locked --offline
target/release/verdict-cap guard examples/history.csv 10 2027
target/release/verdict-cap audit examples/history.csv 10 2027 examples/audit.csv
```

![Real terminal capture of the example audit](docs/demo.png)

The 10-task reference needs a 12-task audit here. With 11 tasks, the best feasible between-group variance ratio is **0.311342**, above the 0.25 target. With 12 it is **0.117007**. The sample contains five tasks from the third group and just two from the hardest. Reweighting changes the raw 66.67% to **58.95%**. The interval remains wide at 40–85%.

## Using your own evaluation

1. Freeze a history CSV with header `task,agent_a,agent_b,...`, one unique task per row and complete 0/1 results. Use unique identifiers containing only letters and digits from ASCII, dots, underscores or hyphens. The parser accepts a strict unquoted CSV subset. Rows are sorted by task ID.
2. Choose the baseline size and an independent unsigned 64-bit seed before seeing outcomes. Run `guard HISTORY BASE SEED`. Its CSV gives each sampled task, historical difficulty quartile, per-task weight and tuning parameter. The certificate goes to stderr.
3. Execute those tasks once under the same scoring protocol. Supply exactly those IDs in a two-column CSV headed `task,new_agent`. Run `audit HISTORY BASE SEED RESPONSES` with the same frozen inputs. The tool verifies the sampled IDs. Blank cells and missing runs are errors.
4. Read the weighted estimate and the 95% interval for the fixed score. The interval inverts the raw hypergeometric count, so a point estimate can fall outside it. The guarantee concerns repeated uniform draws. It cannot ensure a smaller error on each draw.

Guard requires 8–10,000 tasks, divisible by four, and a positive reference budget below both the population size and 128. It searches through 128 draws or the census, whichever comes first. It reports failure if no plan meets the thresholds. Seeded draws use a partial Fisher–Yates shuffle with a SplitMix64 stream and rejection sampling. For a shared audit, generate the shared order this way from the start. The initial prefix and the extended sample are nested after regenerating the shuffle. Changing the seed to favor an outcome invalidates inference.

```text
Historical matrix -> validation and stable ordering -> difficulty quartiles
Baseline budget   -> hypergeometric count patterns -> variance frontier -> minimum budget
Seed + budget     -> uniform sample -> weighted score and raw-count interval
Held-out matrix   -> analytical risks + paired replay -> CSV and figure
```

## What changes relative to prior work?

Post-stratification and count-dependent weights have a long history. Frey and Feeman's work and subsequent theory already cover weighted estimators and efficiency losses in judgment post-stratification. Here the groups are fixed, equally sized finite sets. The contribution is a **budget solver** for a uniform draw without replacement. It searches the attainable variance frontier under two simultaneous constraints, accounts for empty groups and reports the best ratio at the preceding budget. Minimality holds within the symmetric count-weight class in the [derivation](docs/method.md). [Earlier theory](https://arxiv.org/abs/1211.4040)

| Related work | What it does | Question addressed here |
|---|---|---|
| [CollabEval, Appendix D](https://arxiv.org/abs/2607.05046) and [PPI](https://github.com/aangelopoulos/ppi_py) | Correct a sample mean with predicted outcomes, including cross-fold matrix completion in CollabEval | Can a team set a worst-case variance ceiling before seeing target outcomes? |
| [HSPR](https://arxiv.org/abs/2610.24611) and [FAQ](https://arxiv.org/abs/2601.20251) | Use target observations for posterior or active acquisition | How much can we guarantee while retaining a shared uniform task draw? |
| [PTA-IRT](https://arxiv.org/abs/2609.01603), [SAIL](https://github.com/SAILResearch/swe-agent-subset-selection), [tinyBenchmarks](https://github.com/felipemaiapolo/tinyBenchmarks) | Use response factors, trajectories or selected anchor items | What can a binary history alone guarantee if the new agent reverses task difficulty? |
| [Liu et al.](https://arxiv.org/abs/2610.38282) and [Fogliato et al.](https://arxiv.org/abs/2406.07320) | Study score-based stratification and sampling strategies | What does preserving a uniform sample cost compared with choosing group counts in advance? |
| [Mani et al.](https://arxiv.org/abs/2505.20178) | Quantify finite-sample risks of adaptive prediction-powered estimation | What is the sharp added variance for a frozen correction on a finite binary bank? |

## Results and losses

**Hypothesis.** Historical quartiles retain enough separation to lower average MSE at equal cost while the worst-case variance stays within the original budget's ceiling. Every entry below is root mean squared error in percentage points from finite-population variance, averaged over agents **before** taking the square root. All methods in the table use 32 outcomes. The last column is the smallest integer plain budget matching Guard's mean MSE on that split.

| Split | Held out | Plain | Guard | Linear blend | Equal post | Pre-stratified | Plain tasks to match |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lite | 17 | 8.037 | 6.634 | 6.686 | 6.355 | 5.995 | 45 |
| Verified | 21 | 7.902 | 6.441 | 6.498 | 6.161 | 5.809 | 47 |
| Multilingual | 6 | 7.735 | 6.410 | 6.459 | 6.154 | 5.806 | 45 |

- Guard reduced MSE against equal-cost uniform averaging by **31.85%, 33.55% and 31.31%**. It beat the constrained linear blend on 44/44 submissions. The gain over that blend is small. On Verified the blend's between-group ratio was 0.252, just above the threshold. Guard reached 0.227.
- Equal weighting of occupied groups beat Guard on **38/44** submissions. If each group has the same nonconstant pass rate, this policy incurs **9.32%** excess variance on Verified relative to the 31-task reference. Guard reaches the reference variance in this case. Plain averaging of 32 tasks does better in that scenario.
- Sampling eight tasks per group in advance gave the lowest analytical RMSE. Use this design if you control acquisition and accept a different sample. Its raw count follows a different law.
- At base budgets 10 and 63, the solver chose 12 and 64 tasks on each split. MSE reduction against equal-cost plain sampling ranged from 24.39% to 34.45% across the nine settings. [Guard results](docs/guarded.csv) · [Pre-stratified comparison](docs/reference.csv)

**A stronger learned comparator.** We implemented the single-target version of CollabEval Algorithms 1–3 from the paper. It achieved lower empirical RMSE than Guard on all three splits. These are separate paired measurements on 256 random 32-task samples per submission. Each triple shows plain / Guard / cross-fold RMSE in percentage points.

| Lite | Verified | Multilingual |
|---|---|---|
| 8.623 / 6.977 / 6.787 | 7.915 / 6.481 / 6.197 | 8.061 / 6.470 / 5.811 |

The implementation uses ten folds, row-mean filling, the published rank schedule with full-rank steps treated as identity, and sample covariance and variance for power tuning. Only sampled target values enter the estimator. These are local measurements of an independent adaptation. [Implementation](study/crossfold.py) · [Paired results](docs/crossfold.csv)

## Fixed-budget alternative

If the budget cannot grow, the other solver accepts a normalized **additive** variance allowance. It fits a frozen minimax control variate with a dual lower bound and exports a binary vector attaining the worst excess. The sample estimate can fall outside [0,1]. The CLI retains that value to preserve unbiasedness.

```sh
target/release/verdict-cap plan examples/history.csv 10 42 0.14
target/release/verdict-cap score examples/history.csv 10 42 0.14 examples/responses.csv
```

At allowance 0.14 and a 10% sample, the minimax fit beat simple scalar shrinkage on Lite (6.987 vs 7.106 pp), lost on Verified (5.241 vs 5.224) and lost on Multilingual (6.677 vs 6.586). The uncapped pooled correction had lower average error on all three. The ablation includes no correction, last agent, pooled mean, scalar shrinkage, projected mean and uncapped minimax. [Full results](docs/fixed.csv) · [Pilot](docs/pilot.csv)

## Reproduce the study

After building the CLI, use Python 3.10 and internet access to PyPI and raw GitHub. Downloads are pinned and SHA-256 checked. Generated files go under `runs/`. The CLI and its tests work offline.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt
python study/prepare.py
python study/run.py
python study/crossfold.py
python study/summary.py
```

For a single replay use `compare HISTORY BASE SEED TEST REPEATS` or `replay HISTORY N SEED CAP TEST REPEATS`. Test CSVs must have the same task set and disjoint agent IDs. The Rust study uses 2,000 common draws per policy and run, starting at seed 801. The Python comparison uses NumPy seed 6793. The chart uses Matplotlib. Tests enumerate every binary population and sample on eight tasks, check additive witnesses on nine tasks and verify count-interval coverage through 36 tasks.

**Data provenance.** We sampled registry entries systematically in lexicographic order, taking Lite indices 3,5,… and Verified indices 4,8,… (zero-based). Of 94 candidates, 82 returned complete Boolean maps. In each split the first 16 trained the pilot, six served as development targets, and all 22 then formed the frozen history. Later submissions were held out. We developed the relative guarantee after inspecting the initial additive results, so Lite and Verified are exploratory for Guard. We reserved Multilingual as a new panel, alternating its 12 complete submissions between history and test starting with history. The manifest is authoritative. [SWE-bench](https://github.com/SWE-bench/SWE-bench) · [Pinned experiments registry](https://github.com/SWE-bench/experiments/tree/cd5436a0db5bc13fccb4c6ea87a8d7a82b52bf2f) · [Verdict format](https://github.com/SWE-bench/experiments/tree/main/docs/20261229_s3-to-github-migration)

**Scope.** These are replays of recorded pass/fail outcomes. They measure task counts and sampling uncertainty. Agent rerun noise, execution time, money, contamination and patch quality need separate evidence. Model families and tasks can overlap across panels. Complete-case selection can bias results. A fixed set of 44 submissions cannot establish a universal accuracy ranking. Variance guarantees assume fixed outcomes, frozen grouping and genuinely uniform sampling without replacement. All optimization and probabilities use floating point.

MIT covers the project code. Upstream data remain subject to their respective terms.
