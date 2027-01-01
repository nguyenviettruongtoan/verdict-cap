"""Check certificates and render the comparison. All aggregates weight runs equally."""
import csv
from pathlib import Path
from statistics import mean
from math import ceil, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("runs")
PARTS = ["lite", "verified", "multilingual"]


def read(name):
    with (RUNS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    rows = read("guarded")
    if len(rows) != 44 * 3 * 6:
        raise ValueError("incomplete replay")
    chart = []
    for part in PARTS:
        selected = [r for r in rows if r["split"] == part]
        for base in (10, 31, 63):
            group = [r for r in selected if int(r["base"]) == base]
            guard = [r for r in group if r["method"] == "guard"]
            for r in guard:
                if (float(r["within_ratio"]) > 1 + 1e-10 or float(r["between_ratio"]) > .25
                        or float(r["previous_ratio"]) <= .25):
                    raise ValueError("certificate failed")
            results = {method: mean(float(r["variance"]) for r in group if r["method"] == method)
                       for method in ("plain", "same_cost", "guard", "post", "blend", "post_base")}
            print(part, base, "->", guard[0]["budget"], "RMSE pp",
                  {k: round(100*sqrt(v), 3) for k, v in results.items()},
                  "MSE reduction vs same budget", round(100*(1-results["guard"]/results["same_cost"]), 2))
            if base == 31:
                population = mean(float(r["truth"])*(1-float(r["truth"])) for r in guard)
                size = int(guard[0]["items"])
                equivalent = ceil(size * population / ((size-1)*results["guard"]+population))
                print("minimum plain tasks at matched average MSE", equivalent)
                ref = [r for r in read("reference") if r["split"] == part]
                results["prestratified"] = mean(float(r["variance"]) for r in ref)
                chart.append(results)
                print("pre-stratified", 100*sqrt(results["prestratified"]))
                for method in ("guard", "post", "blend"):
                    r = next(r for r in group if r["method"] == method)
                    print(method, "within", r["within_ratio"], "between", r["between_ratio"])
        cross = [r for r in read("crossfold") if r["split"] == part]
        for method in ("plain", "crossfold", "guard"):
            rmse = sqrt(mean(float(r["rmse"])**2 for r in cross if r["method"] == method))
            print(part, "paired", method, round(100*rmse, 3))
        for limit in ("0.06", "0.14", "0.3"):
            fixed = [r for r in read("fixed") if r["split"] == part and r["limit"] == limit]
            print(part, limit, {m: round(100*sqrt(mean(float(r["variance"]) for r in fixed
                                                       if r["method"] == m)), 3)
                                for m in ("plain", "pool", "scaled", "project", "uncapped", "verdict")})
    plot(chart, rows)


def plot(chart, rows):
    navy, teal, red = "#193451", "#00796e", "#b74329"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), width_ratios=[1.4, 1])
    fig.subplots_adjust(left=.14, right=.97, top=.78, bottom=.2, wspace=.32)
    fig.text(.03, .91, "What does one extra task buy?", fontsize=20, weight="bold", color=navy)
    fig.text(.03, .85, "SWE-bench   /   44 held-out runs   /   32 tasks per audit", color=navy)
    for axis in (left, right):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=navy)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dae3ea")
    methods = [("same_cost", "Plain", navy), ("guard", "Guard", teal), ("post", "Equal post", red),
               ("prestratified", "Pre-stratified", "#8376b6")]
    for j, (method, label, color) in enumerate(methods):
        left.scatter([100*sqrt(r[method]) for r in chart], [2-i+(1.5-j)*.11 for i in range(3)],
                     s=72, label=label, color=color)
    left.set_yticks([2, 1, 0], [p.title() for p in PARTS])
    left.set_ylim(-.5, 2.5)
    left.set_xlabel("Root mean squared error (percentage points)", labelpad=10, color=navy)
    left.legend(ncol=4, loc="upper center", bbox_to_anchor=(.47, -.20), frameon=False,
                fontsize=9, columnspacing=.8, handletextpad=.2)
    right.set_title("Verified  /  variance vs 31 plain tasks", fontsize=11, color=navy, loc="left")
    for j, (method, label, color) in enumerate(methods[:3]):
        row = next(r for r in rows if r["method"] == method and r["base"] == "31" and r["split"] == "verified")
        for i, key in enumerate(["within_ratio", "between_ratio"]):
            ratio = float(row[key])
            y = (1-i)*4+2-j
            right.barh(y, ratio, color=color, height=.58)
            right.text(ratio+.035, y, f"{ratio:.3f}", va="center", color=color, fontsize=9)
    right.set_yticks([5, 1], ["Within", "Between"])
    right.set_xlim(0, 1.36)
    right.axvline(1, color=navy, ls="--", lw=1)
    right.set_xlabel("Variance ratio by component", labelpad=10, color=navy)
    fig.savefig(RUNS / "tradeoff.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
