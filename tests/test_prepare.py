"""Near-duplicate grouping and the test-future rule of prepare_newsspace.py."""

import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

import prepare_newsspace as prepare

STORY = "Beijing (Reuters) - North Korea agreed on Saturday to take steps toward nuclear disarmament."
TOPICS = "apples bridges cinema dolphins elections forests glaciers harbours islands jazz".split()


class GroupingTests(unittest.TestCase):
    def groups(self, rows):
        return prepare.group_keys([t for t, _ in rows], [d for _, d in rows])[0]

    def test_copies_agency_tags_and_entities_join_one_group(self):
        groups = self.groups([
            ("Blair makes surprise visit to Iraq", ""),
            ("Blair makes  surprise visit to IRAQ", ""),
            ("Blair makes surprise visit to Iraq \n    (AFP)\n", ""),
            ("Blair makes surprise visit to Iraq (Reuters)", ""),
            ("This week&#39;s look ahead at Iraq", ""),
            ("This week's look ahead at Iraq", ""),
            ("AB FoodsGains From Low Cost Primark", ""),
            ("AB Foods Gains From Low-Cost Primark", ""),
        ])
        self.assertEqual(len(set(groups[:4])), 1)
        self.assertEqual(len(set(groups[4:6])), 1)
        self.assertEqual(len(set(groups[6:])), 1)
        self.assertEqual(len({groups[0], groups[4], groups[6]}), 3)

    def test_same_description_joins_updated_headlines_transitively(self):
        groups = self.groups([
            ("N.Korea agrees to nuclear disarmament steps", STORY),
            ("N.Korea agrees on disarmament steps", STORY),
            ("N.Korea agrees on disarmament steps (Reuters)", "<p>A different, later description of the talks.</p>"),
            ("Shuttle Atlantis docks with station", "Space shuttle Atlantis docked with the station today."),
        ])
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertNotEqual(groups[0], groups[3])
        # a group is named by its alphabetically first title key, whatever the order of the rows
        self.assertEqual(groups[0], "n.korea agrees on disarmament steps")
        self.assertEqual(groups[3], "shuttle atlantis docks with station")

    def test_short_texts_and_boilerplate_do_not_link(self):
        boilerplate = "Read full story for latest details."
        rows = [(f"Unrelated headline about {word}", boilerplate) for word in TOPICS]
        rows += [("Stocks rally on Monday", "Share this"), ("Storm hits the coast", "Share this"),
                 ("Wall Street", ""), ("Wall Street (AP)", "")]
        groups = self.groups(rows)
        self.assertEqual(len(set(groups[:10])), 10)          # 10 titles share it: more than MAX_LINKED_TITLES
        self.assertNotEqual(groups[10], groups[11])          # "Share this" has fewer than 5 words
        self.assertNotEqual(groups[12], groups[13])          # "wall street" has fewer than 3 words

    def test_edited_versions_of_a_story_join_but_templates_do_not(self):
        series = ("Featured posts from the Search Engine Watch blog, with our customary headlines from around the web: "
                  "search marketing, paid listings, optimisation tips, analytics, advertising networks, conferences, "
                  "industry interviews and forum threads.")
        rows = [
            ("Danone in talks with Kraft to sell biscuits unit",
             "PARIS (Reuters) - French food group Danone is in exclusive talks to sell its biscuits business to "
             "Kraft Foods for 5.3 billion euros, the companies said on Monday."),
            ("Danone in talks to sell biscuits division to Kraft",
             "PARIS (Reuters) - French food group Danone said on Monday it was in exclusive talks to sell its "
             "biscuits business to Kraft Foods for 5.3 billion euros."),
            ("Shuttle Atlantis docks with station",
             "Space shuttle Atlantis docked with the International Space Station on Sunday, NASA said."),
        ] + [(f"Highlights from the SEW blog: {word}", series) for word in TOPICS]
        groups = self.groups(rows)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
        self.assertEqual(len(set(groups[3:])), 10)           # each text is similar to 9 others: a template

        groups = self.groups(rows[:3] + rows[3:6])           # the same series with only 3 issues: one group
        self.assertEqual(len(set(groups[3:])), 1)

    def test_article_without_near_duplicates_keeps_its_title_split(self):
        titles = ["Shuttle Atlantis docks with station", "Leaders agree on new peace treaty"]
        splits = prepare.assign_splits(titles, ["", ""], ["2007-06-01", "2008-01-05"])[0]
        self.assertEqual(splits[0], prepare.split_of(titles[0], "2007-06-01"))
        self.assertEqual(splits[1], "test-future")

    def test_grouped_articles_share_a_split_and_no_link_crosses_splits(self):
        titles = [f"N.Korea story update {word}" for word in ["one", "two", "three", "four"]]
        dates = ["2007-03-0%d" % day for day in range(1, 5)]
        splits = prepare.assign_splits(titles, [STORY] * 4, dates)[0]
        self.assertEqual(len(set(splits)), 1)
        self.assertEqual(prepare.links_across_splits(titles, [STORY] * 4, splits), 0)
        self.assertEqual(prepare.links_across_splits(titles, [STORY] * 4, ["train", "val", "train", "test"]), 1)


class TrainingFileTests(unittest.TestCase):
    def test_test_future_drops_near_duplicates_of_older_articles(self):
        rows, groups, splits = [], [], []
        for i, label in enumerate(prepare.CLASSES):           # one training article per class
            rows.append(["src", label, f"Training headline {label} {i}", "", "2007-01-01", "", ""])
            groups.append(f"group {i}"); splits.append("train")
        rows.append(["src", "World", "N.Korea agrees to disarm", STORY, "2007-12-30", "", ""])
        groups.append("korea"); splits.append("val")
        rows.append(["src", "World", "N.Korea agrees to disarm, says U.S.", STORY, "2008-01-02", "", ""])
        groups.append("korea"); splits.append("test-future")
        rows.append(["src", "World", "New story in 2008", "Something else entirely happened.", "2008-01-03", "", ""])
        groups.append("new"); splits.append("test-future")
        pool = [(prepare.title_key(r[2]), g, s, r) for r, g, s in zip(rows, groups, splits)]

        early = {f"group {i}" for i in range(5)} | {"korea"}
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            files, per_class, dropped = prepare.write_training_files(pool, early, folder)
            with (Path(folder) / "test-future.csv").open(encoding="utf-8", newline="") as stream:
                future = [row["title"] for row in csv.DictReader(stream)]

        self.assertEqual(dropped, 1)
        self.assertEqual(per_class, 1)
        # EVAL_SHARE halves each class: World has one kept 2008 article, int(1 * 0.5) = 0 of it is sampled
        self.assertNotIn("N.Korea agrees to disarm, says U.S.", future)
        self.assertEqual(files["test-future"]["rows"], len(future))


if __name__ == "__main__":
    unittest.main()
