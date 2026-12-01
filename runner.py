import argparse
import csv
import hashlib
import json
import os
import platform
import random
import statistics
import time
import uuid
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from embdedding import EmbeddingTransformer
from preprocess import DictionaryCleaner, FreqWordCleaner, HtmlCleaner, NumberNormalizer, StopwordCleaner


@dataclass
class Split:
    path: Path
    sha256: str
    texts: list[str]
    labels: list[str]
    record_ids: list[str]
    titles: list[str]
    descriptions: list[str]


# Model input by default; a model configuration can choose other fields with "fields" (P5).
FIELDS = ("title", "description")


def load_split(path: Path) -> Split:
    texts, labels, record_ids, titles, descriptions = [], [], [], [], []
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"category", "title", "description"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: required columns are {sorted(required)}")
        for index, row in enumerate(reader):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}: malformed CSV record {index}")
            if not row["category"].strip() or not row["title"].strip():
                raise ValueError(f"{path}: empty category or title in record {index}")
            text = row["title"] + "\n" + row["description"]
            record_ids.append(row.get("record_id") or hashlib.sha256(text_key(text).encode("utf-8")).hexdigest())
            texts.append(text)
            labels.append(row["category"])
            titles.append(row["title"])
            descriptions.append(row["description"])
    if not texts:
        raise ValueError(f"{path}: empty split")
    return Split(path, digest, texts, labels, record_ids, titles, descriptions)


def text_key(text: str) -> str:
    return " ".join(text.casefold().split())


def check_fields(fields) -> tuple[str, ...]:
    fields = tuple(fields)
    if not fields or len(set(fields)) != len(fields) or not set(fields) <= set(FIELDS):
        raise ValueError(f"fields must be distinct names from {list(FIELDS)}, got {list(fields)}")
    return fields


def model_texts(split: Split, fields=FIELDS) -> list[str]:
    # Titles contain newlines (e.g. "\n    (AP)\n"), so the fields are kept apart instead of split from the text
    fields = check_fields(fields)
    if fields == FIELDS:
        return split.texts
    columns = {"title": split.titles, "description": split.descriptions}
    return ["\n".join(values) for values in zip(*(columns[field] for field in fields))]


def validate_splits(splits: dict[str, Split]) -> list[str]:
    if "train" not in splits:
        raise ValueError("The train split is required")
    labels = sorted(set(splits["train"].labels))
    if len(labels) < 2:
        raise ValueError("Training requires at least two classes")
    seen_ids, seen_texts = {}, {}
    for name, split in splits.items():
        unknown = set(split.labels) - set(labels)
        if unknown:
            raise ValueError(f"{name}: classes absent from train: {sorted(unknown)}")
        for index, (record_id, text) in enumerate(zip(split.record_ids, split.texts)):
            if record_id in seen_ids:
                raise ValueError(
                    f"Repeated record ID: {seen_ids[record_id]} and {name}[{index}]. "
                    "Prepare disjoint splits before training."
                )
            seen_ids[record_id] = f"{name}[{index}]"
            key = text_key(text)
            if key in seen_texts and seen_texts[key] != name:
                raise ValueError(f"Duplicate article across {seen_texts[key]} and {name}: {record_id}")
            seen_texts[key] = name
    return labels

def build_model(config: dict, seed: int):
    pipeline = []
    for step in config["pipeline"]:
        if step["name"] == "dummy":
            # B0 sets a constant class in its config; without args: most frequent training class, ties alphabetical
            model = DummyClassifier(**{"strategy": "most_frequent", **step["args"]})
        elif step["name"] == "tfidf":
            args = {
                **step["args"], 
                "ngram_range": tuple(step["args"]["ngram_range"])
            }
            model = TfidfVectorizer(**args)
        elif step["name"] == "linear_svc":
            model = LinearSVC(**step["args"], random_state=seed)
        elif step["name"] == "html_cleaner":
            model = HtmlCleaner(**step["args"])
        elif step["name"] == "dictionary_cleaner":
            model = DictionaryCleaner(**step["args"])
        elif step["name"] == "stopword_cleaner":
            model = StopwordCleaner(**step["args"])
        elif step["name"] == "freqword_cleaner":
            model = FreqWordCleaner(**step["args"])
        elif step["name"] == "number_normalizer":
            model = NumberNormalizer(**step["args"])
        elif step["name"] == "embedding_transformer":
            model = EmbeddingTransformer(**step["args"])
        elif step["name"] == "logistic_regression":
            model = LogisticRegression(**step["args"], random_state=seed)
        else:
            raise ValueError(f"Unknown model: {step["name"]}")

        pipeline.append((step["name"], model))
    
    return Pipeline(pipeline)

def evaluate(model, split: Split, labels: list[str], fields=FIELDS) -> tuple[dict, list[str]]:
    texts = model_texts(split, fields)
    started = time.perf_counter()
    predictions = model.predict(texts).tolist()
    inference_seconds = time.perf_counter() - started
    return {
        "n_records": len(split.labels),
        "accuracy": float(accuracy_score(split.labels, predictions)),
        "macro_f1": float(f1_score(
            split.labels, predictions, labels=labels, average="macro", zero_division=0,
        )),
        "label_order": labels,
        "confusion_matrix": confusion_matrix(split.labels, predictions, labels=labels).tolist(),
        "inference_seconds": inference_seconds,
        "records_per_second": len(predictions) / max(inference_seconds, 1e-12),
    }, predictions


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run(args: argparse.Namespace) -> Path:
    if not args.models or len({path.stem for path in args.models}) != len(args.models):
        raise ValueError("Provide model configurations with distinct names")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide at least one seed, without duplicates")
    models = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in args.models}
    for config in models.values():
        check_fields(config.get("fields", FIELDS))
    names = ["train", "val"] + (["test"] if args.evaluate_test else [])
    splits = {name: load_split(args.data_dir / f"{name}.csv") for name in names}
    labels = validate_splits(splits)
    train = splits["train"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = args.output_dir / f"{timestamp}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    manifest = {
        "created_at_utc": timestamp,
        "status": "incomplete",
        "seeds": args.seeds,
        "models": models,

        "features": "original title + newline + original description, or the fields a model configuration lists",
        "record_id": "source record_id, or sha256(normalised title + description); row_index is zero-based",
        "duplicate_check": "record IDs and normalised full text across splits; see preparation manifest for near duplicates",
        "label_order": labels,
        "b0": "DummyClassifier with the strategy and class given in its model configuration",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            **{name.replace("-", "_"): version(name)
               for name in ("scikit-learn", "joblib", "numpy", "scipy")},
            "platform": platform.platform(),
            "processor": platform.processor(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
        },
        "data": {
            name: {"path": str(split.path.resolve()), "sha256": split.sha256,
                   "n_records": len(split.labels), "class_counts": dict(Counter(split.labels))}
            for name, split in splits.items()
        },
    }
    steps = [step for config in models.values() for step in config["pipeline"]]
    if any(step["name"].endswith("_cleaner") for step in steps):
        manifest["preprocess_sha256"] = hashlib.sha256(Path(__file__).with_name("preprocess.py").read_bytes()).hexdigest()
        manifest["environment"].update({name: version(name) for name in ("nltk", "beautifulsoup4")})
    manifest["dictionaries"] = {str(Path(step["args"]["dictionary_path"]).resolve()): hashlib.sha256(
        Path(step["args"]["dictionary_path"]).read_bytes()).hexdigest()
        for step in steps if step["name"] == "dictionary_cleaner"}
    preparation = args.data_dir / "manifest.json"
    if preparation.is_file():
        manifest["preparation_manifest"] = {
            "path": str(preparation.resolve()),
            "sha256": hashlib.sha256(preparation.read_bytes()).hexdigest(),
        }
    write_json(folder / "manifest.json", manifest)

    summary = []
    for name, model_config in models.items():
        deterministic = model_config["deterministic"]
        fields = check_fields(model_config.get("fields", FIELDS))

        for seed in [0] if deterministic else args.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

            model = build_model(model_config, seed)
    
            model_folder = folder / (name if deterministic else f"{name}-seed-{seed}")
            model_folder.mkdir()
            started = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(model_texts(train, fields), train.labels)
            fit_seconds = time.perf_counter() - started
            result = {"model": name, "seed": seed, "fields": list(fields), "fit_seconds": fit_seconds, "splits": {}}
            if "dummy" in model.named_steps:
                result["selected_class"] = str(model.predict([""])[0])
                result["train_class_counts"] = dict(Counter(train.labels))
            if "tfidf" in model.named_steps:
                result["vocabulary_size"] = len(model.named_steps["tfidf"].vocabulary_)
            if "freqword_cleaner" in model.named_steps:
                result["frequency_words"] = len(model.named_steps["freqword_cleaner"].allowed_words)
            for split_name in names[1:]:
                split = splits[split_name]
                metrics, predictions = evaluate(model, split, labels, fields)
                result["splits"][split_name] = metrics
                write_csv(
                    model_folder / f"predictions-{split_name}.csv",
                    ["record_id", "row_index", "y_true", "y_pred"],
                    zip(split.record_ids, range(len(predictions)), split.labels, predictions),
                )
                write_csv(
                    model_folder / f"confusion-{split_name}.csv", ["true/predicted", *labels],
                    ((label, *row) for label, row in zip(labels, metrics["confusion_matrix"])),
                )
                summary.append({"model": name, "seed": seed, "split": split_name,
                                "fit_seconds": fit_seconds,
                                **{key: metrics[key] for key in (
                                    "n_records", "accuracy", "macro_f1", "inference_seconds",
                                )}})
                print(f"{name:2} seed={str(seed):4} {split_name:11} "
                      f"macro-F1={metrics['macro_f1']:.4f} accuracy={metrics['accuracy']:.4f}")
            joblib.dump(model, model_folder / "model.joblib")
            write_json(model_folder / "metrics.json", result)
    if any(step["name"] == "stopword_cleaner" for step in steps):
        from nltk.corpus import stopwords
        words = sorted(set(stopwords.words("english")))
        manifest["stopwords"] = {"source": "nltk.corpus.stopwords.words('english')", "n_words": len(words),
            "sha256": hashlib.sha256(("\n".join(words) + "\n").encode()).hexdigest()}
    write_csv(folder / "summary.csv", summary[0], (row.values() for row in summary))
    groups = defaultdict(list)
    for row in summary:
        groups[row["model"], row["split"]].append(row)
    aggregates = {}
    for (name, split_name), rows in groups.items():
        stats = {"n_runs": len(rows)}
        for metric in ("macro_f1", "accuracy"):
            values = [row[metric] for row in rows]
            stats[metric] = {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else None,
            }
        aggregates.setdefault(name, {})[split_name] = stats
    write_json(folder / "aggregate.json", aggregates)
    manifest["status"] = "complete"
    write_json(folder / "manifest.json", manifest)
    print(f"Results: {folder}")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("splits/"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/"))
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[502561219, 805712426, 54137036],
                        help="Seeds for non-deterministic model configurations")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="also evaluate the official test.csv after freezing experiments")
    args = parser.parse_args()

    try:
        run(args)
    except (OSError, ValueError, ConvergenceWarning) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
