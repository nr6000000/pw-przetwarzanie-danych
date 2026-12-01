"""Grid search over the arguments of one pipeline step, scored by validation macro-F1 only.

Example (P4):
    python tune.py --base models/p4b1.json --step freqword_cleaner \
        --grid '{"min_df": [0, 0.0001, 0.001], "max_df": [0.1, 1.0]}'

Every grid point is an ordinary runner.py model configuration, so the run folder has the usual manifest
(with each configuration), predictions and metrics, plus grid.csv sorted from best to worst.
"""

import argparse
import copy
import csv
import itertools
import json
import tempfile
from pathlib import Path

import runner


def grid_configs(base: dict, step: str, grid: dict) -> dict[str, dict]:
    if sum(entry["name"] == step for entry in base["pipeline"]) != 1:
        raise ValueError(f"the base configuration must contain exactly one {step!r} step")
    if not grid or not all(isinstance(values, list) and values for values in grid.values()):
        raise ValueError("grid must map argument names to non-empty lists")
    configs = {}
    for values in itertools.product(*grid.values()):
        config = copy.deepcopy(base)
        point = dict(zip(grid, values))
        next(entry for entry in config["pipeline"] if entry["name"] == step)["args"].update(point)
        config["grid_point"] = {step: point}
        configs["_".join(f"{key}-{value}" for key, value in point.items())] = config
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="model configuration to vary")
    parser.add_argument("--step", required=True, help="name of the pipeline step whose args are varied")
    parser.add_argument("--grid", required=True, help="JSON object: argument name -> list of values")
    parser.add_argument("--data-dir", type=Path, default=Path("splits/"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[502561219])
    args = parser.parse_args()

    base = json.loads(args.base.read_text(encoding="utf-8"))
    configs = grid_configs(base, args.step, json.loads(args.grid))
    with tempfile.TemporaryDirectory() as temporary:
        paths = []
        for name, config in configs.items():
            path = Path(temporary) / f"{args.base.stem}_{name}.json"
            path.write_text(json.dumps(config, indent=4), encoding="utf-8")
            paths.append(path)
        folder = runner.run(argparse.Namespace(
            data_dir=args.data_dir, output_dir=args.output_dir, models=paths,
            seeds=args.seeds, evaluate_test=False))

    aggregate = json.loads((folder / "aggregate.json").read_text(encoding="utf-8"))
    rows = sorted(
        ({**configs[name.removeprefix(f"{args.base.stem}_")]["grid_point"][args.step],
          "val_macro_f1": stats["val"]["macro_f1"]["mean"], "val_accuracy": stats["val"]["accuracy"]["mean"]}
         for name, stats in aggregate.items()),
        key=lambda row: -row["val_macro_f1"])
    with (folder / "grid.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("  ".join(f"{key}={value:.4f}" if key.startswith("val_") else f"{key}={value}"
                        for key, value in row.items()))
    print(f"Grid: {folder / 'grid.csv'}")


if __name__ == "__main__":
    main()
