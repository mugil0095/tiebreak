"""How often is tiebreak's verdict right on real data?

Each trial draws a 300-row sample from a large labelled public pool, lets tiebreak decide from the sample
alone, and grades the decision against the scores on the rest of the pool (the "truth").

  fixed:   the candidates are already trained (like hosted LLMs); the sample only evaluates them.
  trained: the candidates are trained on the sample by cross-validation (tiebreak's scikit-learn path).

No API calls. See evals/README.md for results.
    python evals/verdict_eval.py fetch    # the public datasets, into examples/data/full/ (git-ignored)
    python evals/verdict_eval.py fixed
    python evals/verdict_eval.py trained
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from tiebreak.candidates.ml import MLCandidate, _make_estimator, _preprocessor
from tiebreak.config import ModelSpec, TaskConfig
from tiebreak.data import Dataset
from tiebreak.metrics import macro_f1
from tiebreak.protocol import make_folds, make_split
from tiebreak.recommend import recommend
from tiebreak.stats import equivalent_set, mcnemar_exact, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data" / "full"
N = 300
RULES = ("tiebreak", "top score", "within margin on the sample", "not significantly different")


SOURCES = {  # public mirrors on raw.githubusercontent.com; nothing is redistributed in this repo
    "agnews_test.csv": "mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
    "sms.tsv": "justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "sst2_train.tsv": "clairett/pytorch-sentiment-classification/master/data/SST2/train.tsv",
    "sst2_test.tsv": "clairett/pytorch-sentiment-classification/master/data/SST2/test.tsv",
}


def fetch() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, path in SOURCES.items():
        if not (DATA / name).exists():
            raw = urllib.request.urlopen("https://raw.githubusercontent.com/" + path, timeout=60).read()
            (DATA / name).write_bytes(raw)
            print("downloaded", name)


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    """(texts, integer labels) for the whole public pool."""
    if name == "agnews":
        d = pd.read_csv(DATA / "agnews_test.csv", header=None, names=["label", "title", "desc"])
        text, y = d["title"].str.strip() + ". " + d["desc"].str.strip(), d["label"] - 1
    elif name == "spam":
        d = pd.read_csv(DATA / "sms.tsv", sep="\t", header=None, names=["label", "text"])
        text, y = d["text"], (d["label"] == "spam").astype(int)
    else:
        d = pd.concat(pd.read_csv(DATA / f"sst2_{s}.tsv", sep="\t", header=None, names=["text", "label"])
                      for s in ("train", "test"))
        text, y = d["text"].str.strip(), d["label"]
    return text.to_numpy(dtype=object), y.to_numpy(dtype=np.int64)


# --- fixed candidates ---------------------------------------------------------------------------

def _lr(c=1.0):
    return LogisticRegression(C=c, max_iter=2000, class_weight="balanced")


# name -> (classifier factory, training rows; None = the whole training split). A ladder from near-ties to clear gaps.
LADDER = {
    "lr": (_lr, None), "lr-c10": (lambda: _lr(10.0), None),
    "svm": (lambda: LinearSVC(class_weight="balanced"), None), "nb": (MultinomialNB, None),
    "lr-1000": (_lr, 1000), "lr-500": (_lr, 500), "lr-250": (_lr, 250),
}
TRAIN_ROWS = {"agnews": 2600, "spam": 1574, "sst2": 3000}


def build_pool(name: str) -> dict:
    """Train the ladder once on a training split; keep its predictions on the untouched truth split."""
    text, y = load(name)
    order = np.random.default_rng(0).permutation(len(y))
    train, test = order[: TRAIN_ROWS[name]], order[TRAIN_ROWS[name]:]
    preds = {}
    for m, (factory, rows) in LADDER.items():
        idx = train[:rows]
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=20000), factory())
        preds[m] = model.fit(text[idx], y[idx]).predict(text[test])
    truth = {m: macro_f1(y[test], p) for m, p in preds.items()}
    return {"name": name, "y": y[test], "preds": preds, "truth": truth}


def decide(y, preds, cost, margin, seed) -> dict:
    """What each rule picks from the sample alone, plus tiebreak's tie claims."""
    boot = paired_bootstrap(y, preds, macro_f1, seed=seed)
    equiv = equivalent_set(boot, margin, guard=True)
    rec = recommend(boot, equiv, cost, margin, guard=True)
    cheapest = lambda keep: min((m for m in preds if m == boot.best or keep(m)), key=cost.get)
    right = preds[boot.best] == y
    return {
        "picks": {
            "tiebreak": rec.winner,
            "top score": boot.best,
            "within margin on the sample": cheapest(lambda m: boot.point[boot.best] - boot.point[m] <= margin),
            "not significantly different": cheapest(lambda m: mcnemar_exact(right, preds[m] == y) > 0.05),
        },
        "best": boot.best,
        "tied": [m for m in preds if equiv[m] and m != boot.best],
        "inconclusive": rec.status == "inconclusive",
    }


def grade(decision: dict, truth: dict, cost: dict, margin: float) -> dict:
    """Compare one decision with the true scores. A candidate is truly OK when it is within margin of the true best."""
    top = max(truth[m] for m in cost)
    gap = {m: top - truth[m] for m in cost}
    ideal = min((m for m in cost if gap[m] <= margin), key=cost.get)
    others = [m for m in cost if m != decision["best"]]
    near = [m for m in others if margin < gap[m] <= 2 * margin]
    far = [m for m in others if gap[m] > 2 * margin]
    return {
        "bad": {r: gap[p] > margin for r, p in decision["picks"].items()},
        "ideal": {r: p == ideal for r, p in decision["picks"].items()},
        "loss": {r: gap[p] for r, p in decision["picks"].items()},
        "inconclusive": decision["inconclusive"],
        "claims": len(decision["tied"]),
        "wrong_claims": sum(gap[m] > margin for m in decision["tied"]),
        "near": len(near), "near_tied": sum(m in decision["tied"] for m in near),
        "far": len(far), "far_tied": sum(m in decision["tied"] for m in far),
    }


_POOLS: dict = {}


def _init(pools: dict) -> None:
    _POOLS.update(pools)


def fixed_trial(args) -> dict:
    name, margin, seed = args
    pool = _POOLS[name]
    rng = np.random.default_rng(seed)
    models = [str(m) for m in rng.choice(list(LADDER), size=3, replace=False)]
    cost = {m: float(c) for m, c in zip(models, rng.permutation(3) + 1)}  # price is independent of quality
    idx = rng.choice(len(pool["y"]), size=N, replace=False)
    decision = decide(pool["y"][idx], {m: pool["preds"][m][idx] for m in models}, cost, margin, seed)
    return grade(decision, pool["truth"], cost, margin)


# --- candidates trained on the sample --------------------------------------------------------------

ESTIMATORS = ("logistic_regression", "random_forest", "hist_gradient_boosting")  # listed cheapest first


def _dataset(ids, text, y) -> Dataset:
    return Dataset(ids=[str(i) for i in ids], frame=pd.DataFrame({"text": text}),
                   y=np.array([str(v) for v in y], dtype=object), text=list(text))


def trained_trial(args) -> dict:
    name, margin, seed = args
    text, y = _POOLS[name]
    order = np.random.default_rng(seed).permutation(len(y))
    idx, rest = order[:N], order[N:]
    labels = [str(v) for v in np.unique(y)]
    task = TaskConfig(type="classify" if len(labels) > 2 else "binary", label_column="label", text_column="text",
                      labels=labels, metric="macro_f1", margin=margin, seed=seed)
    split = make_split(_dataset(idx, text[idx], y[idx]), task)
    folds = make_folds(split.scoring.y, task)
    preds, truth = {}, {}
    for est in ESTIMATORS:
        res = MLCandidate(ModelSpec(name=est, kind="ml", estimator=est), task).run(split, folds)
        preds[est] = np.array([labels.index(p) for p in res.predictions])
        # truth: the model you would deploy (fitted on all 300 rows), scored on everything else
        train = pd.DataFrame({"text": text[idx]})
        model = make_pipeline(_preprocessor(train, "text"), _make_estimator(est, True, seed))
        model.fit(train, y[idx])
        truth[est] = macro_f1(y[rest], model.predict(pd.DataFrame({"text": text[rest]})))
    cost = {est: float(i) for i, est in enumerate(ESTIMATORS)}
    return grade(decide(y[idx], preds, cost, margin, seed), truth, cost, margin)


# --- reporting --------------------------------------------------------------------------------------

def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n)))


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    total = lambda key: int(sum(r[key] for r in rows))
    rate = lambda k, d: {"k": k, "n": d, "rate": k / d if d else None, "ci95": wilson(k, d)}
    return {
        "trials": n,
        "rules": {r: {"bad_pick": rate(int(sum(x["bad"][r] for x in rows)), n),
                      "cheapest_good_pick": rate(int(sum(x["ideal"][r] for x in rows)), n),
                      "mean_true_loss": float(np.mean([x["loss"][r] for x in rows]))} for r in RULES},
        "inconclusive": rate(total("inconclusive"), n),
        "tie_claims_wrong": rate(total("wrong_claims"), total("claims")),
        "just_outside_margin_called_tied": rate(total("near_tied"), total("near")),
        "far_outside_margin_called_tied": rate(total("far_tied"), total("far")),
    }


def _pct(r: dict) -> str:
    return "n/a" if r["rate"] is None else f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']})"


def _selfcheck() -> None:
    decision = {"picks": {r: "b" for r in RULES}, "best": "a", "tied": ["b"], "inconclusive": False}
    g = grade(decision, {"a": 0.9, "b": 0.82}, {"a": 2.0, "b": 1.0}, 0.05)  # b is 0.08 short: a bad, wrong claim
    assert g["bad"]["tiebreak"] and not g["ideal"]["tiebreak"] and g["wrong_claims"] == 1 and g["near_tied"] == 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["fetch", "fixed", "trained"])
    ap.add_argument("--trials", type=int, default=None, help="per dataset and margin (default: 500 fixed, 100 trained)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    _selfcheck()
    if a.mode == "fetch":
        return fetch()
    trials = a.trials or (500 if a.mode == "fixed" else 100)
    names = ["agnews", "spam", "sst2"]
    margins = [0.02, 0.05] if a.mode == "fixed" else [0.05]
    if a.mode == "fixed":
        pools = {n: build_pool(n) for n in names}
        for n, p in pools.items():
            print(n, f"truth rows {len(p['y'])}", {m: round(v, 3) for m, v in p["truth"].items()})
        trial = fixed_trial
    else:
        pools, trial = {n: load(n) for n in names}, trained_trial
    out = {"mode": a.mode, "sample_rows": N, "cells": {}}
    every: dict[float, list] = {m: [] for m in margins}
    code = sorted((ROOT / "src" / "tiebreak").rglob("*.py")) + [Path(__file__)]
    tag = hashlib.sha1(b"".join(p.read_bytes() for p in code)).hexdigest()[:8]  # new code, new cache
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(pools,)) as ex:
        for name in names:
            for margin in margins:
                # one line per finished trial (trial i = seed i), so a killed run resumes where it stopped
                cache = ROOT / "evals" / "runs" / f"{a.mode}-{name}-{margin}-{tag}.jsonl"
                cache.parent.mkdir(exist_ok=True)
                rows = []
                for line in cache.read_text(encoding="utf-8").splitlines() if cache.exists() else []:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        break  # cut off mid-write; that trial is re-run
                with cache.open("w", encoding="utf-8") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
                    for row in ex.map(trial, [(name, margin, s) for s in range(len(rows), trials)]):
                        rows.append(row)
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                rows = rows[:trials]
                every[margin] += rows
                out["cells"][f"{name} margin={margin}"] = summarise(rows)
                print(f"done {name} margin={margin}", flush=True)
    for margin, rows in every.items():
        out["cells"][f"all margin={margin}"] = summarise(rows)
    path = ROOT / "evals" / f"results_{a.mode}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for cell, s in out["cells"].items():
        print(f"\n## {cell} ({s['trials']} trials)")
        for r, v in s["rules"].items():
            print(f"  {r:30s} bad pick {_pct(v['bad_pick']):18s} cheapest good {_pct(v['cheapest_good_pick']):18s} "
                  f"mean loss {v['mean_true_loss']:.4f}")
        for key in ("inconclusive", "tie_claims_wrong", "just_outside_margin_called_tied",
                    "far_outside_margin_called_tied"):
            print(f"  {key}: {_pct(s[key])}")
    print("wrote", path)


if __name__ == "__main__":
    main()
