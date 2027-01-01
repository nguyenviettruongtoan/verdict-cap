"""Compute analytical risks, paired Monte Carlo checks and policy ablations."""
import csv
import io
import subprocess
from pathlib import Path
from statistics import mean

RUNS = Path("runs")
PARTS = ("lite", "verified", "multilingual")


def replay(part, mode, budget, pilot=False, cap="0.14"):
    history, test = ("train", "pilot") if pilot else ("history", "test")
    cmd = ["target/release/verdict-cap", mode, RUNS / f"{part}-{history}.csv", str(budget), "801"]
    if mode == "replay":
        cmd.append(cap)
    cmd.extend([RUNS / f"{part}-{test}.csv", "2000"])
    raw = subprocess.check_output(cmd, text=True)
    return [dict(split=part, **r) for r in csv.DictReader(io.StringIO(raw))]


def presampled(part):
    # Separate design benchmark. Sample eight per bucket before collecting any outcomes.
    def panel(label):
        with (RUNS / f"{part}-{label}.csv").open() as f:
            reader = csv.reader(f)
            names = next(reader)[1:]
            return names, {r[0]: list(map(int, r[1:])) for r in reader}
    _, history = panel("history")
    names, test = panel("test")
    order = sorted(history, key=lambda key: (sum(history[key]), key))
    m = len(order) // 4
    for j, name in enumerate(names):
        rates = [mean(test[i][j] for i in order[a:a+m]) for a in range(0, len(order), m)]
        variance = mean(p * (1 - p) for p in rates) * (m - 8) / (32 * (m - 1))
        yield dict(split=part, agent=name, method="prestratified", budget=32, variance=variance)


def save(name, rows):
    with (RUNS / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    fixed, pilot, guarded, reference = [], [], [], []
    for part in PARTS:
        if part != "multilingual":
            pilot.extend(replay(part, "replay", 30 if part == "lite" else 50, pilot=True))
        for base in (10, 31, 63):
            guarded.extend(replay(part, "compare", base))
        reference.extend(presampled(part))
        for cap in ("0.06", "0.14", "0.30"):
            fixed.extend(replay(part, "replay", 50 if part == "verified" else 30, cap=cap))
    save("pilot", pilot)
    save("fixed", fixed)
    save("guarded", guarded)
    save("reference", reference)


if __name__ == "__main__":
    main()
