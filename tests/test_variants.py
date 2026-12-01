"""Field selection (P5) and number normalisation (P6)."""

import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import joblib

import runner
from preprocess import NumberNormalizer


ROOT = Path(__file__).resolve().parents[1]
ROWS = [
    ("World", "Leaders agree on treaty \n    (AFP)\n", "Negotiators signed it after months of talks."),
    ("Sports", "United win the cup", ""),
    ("World", "Talks resume in Geneva", "Delegates met again."),
    ("Sports", "City claim the league", "Fans celebrated the title."),
]


class VariantTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_split(self, name, rows):
        path = self.root / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["category", "title", "description"])
            writer.writerows(rows)
        return runner.load_split(path)

    def test_fields_keep_titles_with_newlines_whole(self):
        split = self.write_split("train", ROWS)

        self.assertEqual(runner.model_texts(split), split.texts)
        self.assertEqual(runner.model_texts(split, ["title"]), [row[1] for row in ROWS])
        self.assertEqual(runner.model_texts(split, ["description"]), [row[2] for row in ROWS])
        self.assertEqual(runner.model_texts(split, ["title", "description"])[0], ROWS[0][1] + "\n" + ROWS[0][2])
        for fields in ([], ["title", "title"], ["body"]):
            with self.assertRaises(ValueError):
                runner.model_texts(split, fields)

    def test_number_normalizer_replaces_standalone_numbers_only(self):
        text = "Score 7-6 in 2007; shares up 3.5% to $1,000 at 10:30. New mp3 and 3G phones, x86 chips."

        normalised, = NumberNormalizer().transform([text])

        self.assertEqual(normalised.split(), (
            "Score _num_ - _num_ in _num_ ; shares up _num_ % to $ _num_ at _num_ . "
            "New mp3 and 3G phones, x86 chips.").split())

    def test_cli_trains_and_predicts_on_the_configured_fields(self):
        self.write_split("train", ROWS)
        val = self.write_split("val", [("World", "Treaty talks in Geneva", "Leaders met."),
                                       ("Sports", "Cup final tonight", "United play City.")])
        config = json.loads((ROOT / "models" / "p5b1-description.json").read_text(encoding="utf-8"))
        config_path = self.root / "description_only.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")

        with contextlib.redirect_stdout(io.StringIO()):
            folder = runner.run(argparse.Namespace(
                data_dir=self.root, output_dir=self.root / "results", models=[config_path],
                seeds=[1], evaluate_test=False))

        run = folder / "description_only-seed-1"
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["fields"], ["description"])
        model = joblib.load(run / "model.joblib")
        vocabulary = model.named_steps["tfidf"].vocabulary_
        self.assertIn("negotiators", vocabulary)
        self.assertNotIn("leaders", vocabulary)
        with (run / "predictions-val.csv").open(encoding="utf-8", newline="") as stream:
            predicted = [row["y_pred"] for row in csv.DictReader(stream)]
        self.assertEqual(predicted, model.predict(runner.model_texts(val, ["description"])).tolist())


if __name__ == "__main__":
    unittest.main()
