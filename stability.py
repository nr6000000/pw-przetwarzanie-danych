"""Are the differences between variants stable? Two checks on validation, against a reference model.

1. Paired bootstrap of the validation set: the same resampled rows score every model, which gives a 95%
   interval of the macro-F1 difference to the reference and the share of resamples the variant wins.
2. Training-sample variation: every model is refitted on several stratified subsamples of train.csv
   (default 5 x 80% of each class) and scored on the full validation set; differences are paired by subsample.

The seeds of runner.py do not measure this: LinearSVC reaches the same optimum for every seed.

Usage:
    python stability.py --run results/<run folder> [--reference b1] [--subsamples 5] [--fraction 0.8]
Writes stability.json and stability.csv into the run folder.
"""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import runner


def macro_f1(counts: np.ndarray, n_labels: int) -> float:
    # Same as sklearn's f1_score(average="macro", labels=all labels, zero_division=0)
    matrix = counts.reshape(n_labels, n_labels)
    tp = np.diag(matrix).astype(float)
    denominator = 2 * tp + (matrix.sum(axis=0) - tp) + (matrix.sum(axis=1) - tp)
    return float(np.divide(2 * tp, denominator, out=np.zeros(n_labels), where=denominator > 0).mean())


def read_predictions(folder: Path) -> tuple[list[str], list[str], list[str]]:
    with (folder / "predictions-val.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [row["record_id"] for row in rows], [row["y_true"] for row in rows], [row["y_pred"] for row in rows]


def model_folder(run: Path, name: str, config: dict, seeds: list[int]) -> Path:
    return run / (name if config["deterministic"] else f"{name}-seed-{seeds[0]}")


def bootstrap(run: Path, manifest: dict, reference: str, n_resamples: int, seed: int) -> dict:
    labels = manifest["label_order"]
    index = {label: i for i, label in enumerate(labels)}
    codes, full = {}, {}
    expected_ids = expected_true = None
    for name, config in manifest["models"].items():
        ids, y_true, y_pred = read_predictions(model_folder(run, name, config, manifest["seeds"]))
        if expected_ids is None:
            expected_ids, expected_true = ids, y_true
        if ids != expected_ids or y_true != expected_true:
            raise ValueError(f"{name}: validation predictions are not in the same order as the others")
        codes[name] = np.array([index[t] * len(labels) + index[p] for t, p in zip(y_true, y_pred)])
        full[name] = macro_f1(np.bincount(codes[name], minlength=len(labels) ** 2), len(labels))
        recorded = json.loads((model_folder(run, name, config, manifest["seeds"]) / "metrics.json")
                              .read_text(encoding="utf-8"))["splits"]["val"]["macro_f1"]
        if abs(full[name] - recorded) > 1e-9:
            raise ValueError(f"{name}: macro-F1 {full[name]} differs from metrics.json {recorded}")

    rng = np.random.default_rng(seed)
    n = len(expected_ids)
    scores = defaultdict(list)
    for _ in range(n_resamples):
        rows = rng.integers(0, n, n)
        for name, model_codes in codes.items():
            scores[name].append(macro_f1(np.bincount(model_codes[rows], minlength=len(labels) ** 2), len(labels)))
    reference_scores = np.array(scores[reference])
    result = {}
    for name in codes:
        diff = np.array(scores[name]) - reference_scores
        result[name] = {
            "macro_f1": full[name],
            "diff": full[name] - full[reference],
            "diff_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "p_better": float((diff > 0).mean()),
        }
    return result


def subsample(split: runner.Split, fraction: float, seed: int) -> runner.Split:
    rng = random.Random(f"stability-{seed}")
    by_class = defaultdict(list)
    for i, label in enumerate(split.labels):
        by_class[label].append(i)
    rows = sorted(i for label in sorted(by_class) for i in rng.sample(by_class[label], round(fraction * len(by_class[label]))))
    pick = lambda values: [values[i] for i in rows]
    return runner.Split(split.path, split.sha256, pick(split.texts), pick(split.labels), pick(split.record_ids),
                        pick(split.titles), pick(split.descriptions))


def score_subsample(manifest: dict, fraction: float, sample: int) -> dict[str, float]:
    splits = {}
    for name in ("train", "val"):
        path = Path(manifest["data"][name]["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["data"][name]["sha256"]:
            raise ValueError(f"{path} changed since the run")
        splits[name] = runner.load_split(path)
    train = subsample(splits["train"], fraction, sample)
    scores = {}
    for name, config in manifest["models"].items():
        fields = runner.check_fields(config.get("fields", runner.FIELDS))
        model = runner.build_model(config, 0 if config["deterministic"] else manifest["seeds"][0])
        model.fit(runner.model_texts(train, fields), train.labels)
        metrics, _ = runner.evaluate(model, splits["val"], manifest["label_order"], fields)
        scores[name] = metrics["macro_f1"]
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="a complete runner.py output folder")
    parser.add_argument("--reference", default="b1")
    parser.add_argument("--bootstrap", type=int, default=1000, help="number of validation resamples")
    parser.add_argument("--subsamples", type=int, default=5, help="0 skips the refitting check")
    parser.add_argument("--fraction", type=float, default=0.8, help="share of each class kept per subsample")
    parser.add_argument("--seed", type=int, default=42, help="seed of the bootstrap resampling")
    args = parser.parse_args()

    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise SystemExit(f"{args.run} is not a complete run")
    if args.reference not in manifest["models"]:
        raise SystemExit(f"reference {args.reference!r} is not in the run")

    result = {"reference": args.reference, "bootstrap": {"resamples": args.bootstrap, "seed": args.seed},
              "subsamples": {"n": args.subsamples, "fraction": args.fraction,
                             "seeds": [f"stability-{i}" for i in range(args.subsamples)]},
              "models": bootstrap(args.run, manifest, args.reference, args.bootstrap, args.seed)}
    if args.subsamples:
        per_sample = Parallel(n_jobs=args.subsamples)(
            delayed(score_subsample)(manifest, args.fraction, i) for i in range(args.subsamples))
        for name, stats in result["models"].items():
            values = np.array([sample[name] for sample in per_sample])
            diffs = values - np.array([sample[args.reference] for sample in per_sample])
            stats.update({
                "subsample_macro_f1": values.tolist(),
                "subsample_mean": float(values.mean()), "subsample_sd": float(values.std(ddof=1)),
                "subsample_diff_mean": float(diffs.mean()), "subsample_diff_sd": float(diffs.std(ddof=1)),
                "subsample_wins": int((diffs > 0).sum()),
            })
    runner.write_json(args.run / "stability.json", result)

    columns = ["model", "macro_f1", "diff", "diff_ci95_low", "diff_ci95_high", "p_better",
               "subsample_mean", "subsample_sd", "subsample_diff_mean", "subsample_diff_sd", "subsample_wins"]
    rows = [{"model": name, **{key: value for key, value in stats.items() if key in columns},
             "diff_ci95_low": stats["diff_ci95"][0], "diff_ci95_high": stats["diff_ci95"][1]}
            for name, stats in sorted(result["models"].items(), key=lambda item: -item[1]["macro_f1"])]
    runner.write_csv(args.run / "stability.csv", columns, ([row.get(key, "") for key in columns] for row in rows))
    print(f"{'model':22} {'val F1':>7} {'diff':>8} {'95% CI of diff':>20} {'P(better)':>9}"
          + (f" {'subsample F1':>15} {'diff':>16} {'wins':>5}" if args.subsamples else ""))
    for row in rows:
        line = (f"{row['model']:22} {row['macro_f1']:7.4f} {row['diff']:+8.4f} "
                f"[{row['diff_ci95_low']:+.4f}, {row['diff_ci95_high']:+.4f}] {row['p_better']:9.3f}")
        if args.subsamples:
            line += (f" {row['subsample_mean']:.4f}+-{row['subsample_sd']:.4f}"
                     f" {row['subsample_diff_mean']:+.4f}+-{row['subsample_diff_sd']:.4f}"
                     f" {row['subsample_wins']:>3}/{args.subsamples}")
        print(line)
    print(f"Stability: {args.run / 'stability.csv'}")


if __name__ == "__main__":
    main()
