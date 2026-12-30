"""Is tiebreak's "approximately N more labelled examples" hint right?

Replays the fixed-candidate trials of verdict_eval.py. For each candidate that tiebreak could not separate from
the best, it adds the hinted number of new rows (and twice that), decides again, and grades that against the whole
pool. New rows are drawn at random from the pool, so they come from the same source as the first 300.

    python evals/hint_check.py --workers 6
"""
import verdict_eval as ev  # first: it limits the numpy thread pools before numpy is imported

import argparse
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tiebreak.metrics import macro_f1
from tiebreak.recommend import recommend
from tiebreak.stats import GUARD_MAX_MULT, equivalent_set, paired_bootstrap

NAMES, MARGINS = ("agnews", "spam", "sst2"), (0.02, 0.05)
MULTIPLES = (1, 2)  # of the hinted number
MAX_EXTRA = 30_000  # rows; a follow-up larger than this is not run
NO_NUMBER = math.ceil(ev.N * GUARD_MAX_MULT) - ev.N  # from here up the report says "more than 100x", not N
BANDS = ("true gap up to half the margin", "true gap over half the margin", "true gap over the margin")


def numbered(case: dict) -> bool:
    return case["need"] is not None and case["need"] < NO_NUMBER


def outcome(boot, equiv: dict, m: str, margin: float) -> str:
    if equiv[m]:
        return "confirmed"
    return "ruled out" if boot.point[boot.best] - boot.point[m] > margin else "open"


def trial(args) -> dict:
    name, margin, seed = args
    pool = ev._POOLS[name]
    rng = np.random.default_rng(seed)  # the same models, prices and rows as verdict_eval.fixed_trial
    models = [str(m) for m in rng.choice(list(ev.LADDER), size=3, replace=False)]
    cost = {m: float(c) for m, c in zip(models, rng.permutation(3) + 1)}
    idx = rng.choice(len(pool["y"]), size=ev.N, replace=False)

    def look(rows):
        boot = paired_bootstrap(pool["y"][rows], {m: pool["preds"][m][rows] for m in models}, macro_f1, seed=seed)
        return boot, equivalent_set(boot, margin, guard=True)

    boot, equiv = look(idx)
    rec = recommend(boot, equiv, cost, margin, guard=True)
    top = max(pool["truth"][m] for m in models)
    cases = []
    for m in rec.inconclusive:
        case = {"seed": seed, "model": m, "need": rec.extra_examples[m],
                "within": bool(top - pool["truth"][m] <= margin)}
        for k in MULTIPLES:
            if numbered(case) and k * case["need"] <= MAX_EXTRA:
                extra = np.random.default_rng([seed, 1]).integers(0, len(pool["y"]), size=k * case["need"])
                case[f"x{k}"] = outcome(*look(np.concatenate([idx, extra])), m, margin)
        cases.append(case)
    return {"inconclusive": rec.status == "inconclusive", "cases": cases}


def band(pool: dict, case: dict, margin: float) -> str:
    """How far the candidate really is from the best of its trial (the three models follow from the seed)."""
    models = np.random.default_rng(case["seed"]).choice(list(ev.LADDER), size=3, replace=False)
    gap = max(pool["truth"][str(m)] for m in models) - pool["truth"][case["model"]]
    return BANDS[0] if gap <= margin / 2 else BANDS[1] if case["within"] else BANDS[2]


def summarise(cases: list[dict]) -> dict:
    given = [c for c in cases if numbered(c)]
    settled = [c for c in given if c["x1"] != "open"]
    out = {"comparisons": len(cases), "with_a_number": len(given),
           "hint_quartiles": [int(q) for q in np.percentile([c["need"] for c in given], [25, 50, 75])] if given else None,
           "x1_settled": len(settled),
           "x1_right_when_settled": sum(c["x1"] == ("confirmed" if c["within"] else "ruled out") for c in settled)}
    for name in BANDS:
        for k in MULTIPLES:
            out[f"{name}, x{k}"] = dict(Counter(c.get(f"x{k}", "not run") for c in given if c["band"] == name))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=500, help="per dataset and margin")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    saved = json.loads((ev.ROOT / "evals" / "results_fixed.json").read_text(encoding="utf-8"))["cells"]
    pools = {n: ev.build_pool(n) for n in NAMES}
    code = sorted((ev.ROOT / "src" / "tiebreak").rglob("*.py")) + [Path(__file__), Path(ev.__file__)]
    tag = hashlib.sha1(b"".join(p.read_bytes() for p in code)).hexdigest()[:8]  # new code, new cache
    out = {"sample_rows": ev.N, "trials": a.trials, "cells": {}}
    every = []
    with ProcessPoolExecutor(a.workers, initializer=ev._init, initargs=(pools,)) as ex:
        for margin in MARGINS:
            cases = []
            for name in NAMES:
                # one line per finished trial (trial i = seed i), so a killed run resumes where it stopped
                cache = ev.ROOT / "evals" / "runs" / f"hint-{name}-{margin}-{tag}.jsonl"
                cache.parent.mkdir(exist_ok=True)
                rows = []
                for line in cache.read_text(encoding="utf-8").splitlines() if cache.exists() else []:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        break  # cut off mid-write; that trial is re-run
                with cache.open("w", encoding="utf-8") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
                    for row in ex.map(trial, [(name, margin, s) for s in range(len(rows), a.trials)]):
                        rows.append(row)
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                rows = rows[: a.trials]
                got = sum(r["inconclusive"] for r in rows)
                if a.trials == saved[f"{name} margin={margin}"]["inconclusive"]["n"]:  # same trials as the eval?
                    assert got == saved[f"{name} margin={margin}"]["inconclusive"]["k"], (name, margin, got)
                cases += [dict(c, band=band(pools[name], c, margin)) for r in rows for c in r["cases"]]
                print(f"done {name} margin={margin}: {got} inconclusive of {len(rows)}", flush=True)
            out["cells"][f"margin={margin}"] = summarise(cases)
            every += cases
    out["cells"]["both margins"] = summarise(every)
    path = ev.ROOT / "evals" / "results_hint.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["cells"], indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
