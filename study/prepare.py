"""Fetch only pinned public verdict maps. No code or patches are executed."""
import csv
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "cd5436a0db5bc13fccb4c6ea87a8d7a82b52bf2f"
BASE = f"https://raw.githubusercontent.com/SWE-bench/experiments/{REVISION}/evaluation"
RUNS = Path("runs")


def load(row):
    part, name = row["split"], row["entry"]
    cache = RUNS / part / name
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        raw = cache.read_bytes()
    else:
        with urllib.request.urlopen(f"{BASE}/{part}/{name}/_stats/resolved.json", timeout=45) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"checksum mismatch for {part}/{name}")
    data = json.loads(raw)
    expected = {"lite": 300, "verified": 500, "multilingual": 300}[part]
    if len(data) != expected or any(type(v) is not bool for v in data.values()):
        raise ValueError(f"incomplete verdicts in {name}")
    cache.write_bytes(raw)
    return row["id"], data


def main():
    with open("study/panels.csv") as f:
        rows = list(csv.DictReader(f))
    for part in ("lite", "verified", "multilingual"):
        subset = [r for r in rows if r["split"] == part]
        dates = [r["entry"][:8] for r in subset]
        if part != "multilingual" and (dates != sorted(dates) or dates[15] >= dates[16]
                                       or dates[21] >= dates[22]):
            raise ValueError("expected chronological splits")
        with ThreadPoolExecutor(4) as pool:
            agents = list(pool.map(load, subset))
        keys = agents[0][1].keys()
        if any(data.keys() != keys for _, data in agents):
            raise ValueError("task mismatch")
        if part == "multilingual":
            # Alternating complete submissions, starting with model01 in history.
            groups = {"history": agents[::2], "test": agents[1::2]}
        else:
            groups = {"train": agents[:16], "pilot": agents[16:22],
                      "history": agents[:22], "test": agents[22:]}
        for label, selected in groups.items():
            with (RUNS / f"{part}-{label}.csv").open("w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["task", *(name for name, _ in selected)])
                for key in sorted(keys):
                    writer.writerow([key, *(int(data[key]) for _, data in selected)])
        print(part, len(keys), "tasks,", len(groups["test"]), "held-out submissions")


if __name__ == "__main__":
    main()
