r"""Convert the original AG's corpus dump (newsSpace.bz2, or the extracted newsSpace file) into the project's CSVs.

Choose one or more outputs (file names in brackets are the defaults):

  --raw [raw_newsspace.csv]   the whole dump, both eras and all 9 columns, NULL kept as \N.
                              newsspace_analysis.ipynb reads this file.
  --full [newsspace_era_b.csv]
                              era B only, with the columns
                                  source, category, title, description, date, time, rank, split
  --train [splits]            train.csv, val.csv, test.csv and test-future.csv in this folder, for modelling:
                              the classes in CLASSES only, cleaned, and the training set balanced (see below).

Columns:
  * date / time are pubdate split into YYYY-MM-DD and HH:MM:SS
  * an empty cell means NULL (description is NULL or empty in the dump)
  * split: rows from 2008 (1 Jan - 20 Feb 2008) are 'test-future', a later test set for checking how models
    generalise to newer articles. Earlier rows are 'train' / 'val' / 'test', about 70 / 15 / 15, chosen by a hash of
    the article's group, so related articles never end up in different splits. A group joins
      - every copy of a title (titles compared ignoring case and spacing; about a third of the titles repeat), and
      - near duplicates: titles whose letters are equal (ignoring case, spacing, digits and punctuation) once a
        trailing agency tag such as "(Reuters)" and HTML are removed, and articles whose descriptions are equal in
        the same way (at least MIN_DESCRIPTION_WORDS words), usually one story republished under an updated headline,
      - and edited versions of a story: articles whose text (title + description, letters-only words without
        English stop words) has a TF-IDF cosine of at least SIMILAR_TEXT. MinHash LSH proposes the pairs to compare.
    A shared text links articles only when at most MAX_LINKED_TITLES different titles share it (or, for similar
    texts, when a text is similar to at most MAX_LINKED_TITLES - 1 others); more often it is boilerplate
    ("Read full story for latest details") or a recurring series, not one story. A group is named by its
    alphabetically first title, so an article without near duplicates keeps the split of its own title.

--train cleaning and balancing:
  * only rows of the classes in CLASSES
  * titles that appear under more than one of these classes are dropped (the same article with different labels)
  * every article is kept once (titles compared ignoring case and spacing); the first copy in the dump wins, so
    test-future has no article that already appeared before 2008
  * test-future also drops articles whose group has an article from before 2008 (near duplicates of older news)
  * train.csv is balanced: the same number of articles per class, the size of the smallest class but at most
    MAX_PER_CLASS.
  * val.csv, test.csv and test-future.csv keep EVAL_SHARE (half) of each class's clean articles, so they keep
    their natural class mix; use macro-F1.
  * all sampling uses fixed seeds (one generator per split), so the files are identical on every run
  * the four files have the --full columns without split
  * manifest.json in the same folder records the dump's sha256, the seed, the grouping rule and its counts, and the
    sha256 and class counts of each file; runner.py copies its hash into every run

Era B: the dump holds two crawls separated by a 15-month gap with no data at all. The older one (era A,
Aug 2004 - Feb 2005) has no date for ~69% of its rows and is only roughly in order, so it is dropped. Every row
dated from ERA_B_START on is kept: era B, May 2006 - Feb 2008, 686,376 rows, all dated.
See newsspace_analysis.ipynb for the analysis behind this.

The dump is a MySQL text dump (SELECT ... INTO OUTFILE defaults):
  * one record per row, columns separated by TAB, rows ended by LF
  * NULL is written as \N; an unknown pubdate is the zero date 0000-00-00 00:00:00
  * inside a field, \ , TAB and LF are escaped with a backslash (a backslash followed by a real TAB / LF,
    or by another backslash)
  * encoding is mixed: mostly UTF-8, with some Latin-1/cp1252 rows

Usage (the dump comes first, because each flag may take a file name):
    python prepare_newsspace.py [newsSpace.bz2] [--raw [CSV]] [--full [CSV]] [--train [DIR]]
"""
import argparse
import bz2
import collections
import contextlib
import csv
import hashlib
import html
import json
import os
import random
import re

COLUMNS = ("source", "url", "title", "image", "category", "description", "rank", "pubdate", "video")
OUTPUT_COLUMNS = ("source", "category", "title", "description", "date", "time", "rank", "split")
ERA_B_START = "2006-01-01"   # any date inside the Feb 2005 - May 2006 gap separates the eras
FUTURE_START = "2008-01-01"  # era-B rows from this date on form the test-future set
SPLITS = ((0.70, "train"), (0.85, "val"), (1.00, "test"))   # cumulative shares for the rows before FUTURE_START
SPLIT_NAMES = ("train", "val", "test", "test-future")

CLASSES = ("Sci/Tech", "World", "Business", "Entertainment", "Sports")   # classes kept by --train
MAX_PER_CLASS = 20_000       # training-set limit per class
EVAL_SHARE = 0.5             # share of each class's clean val / test / test-future articles that is kept
SEED = 42                    # for all sampling in --train

MAX_LINKED_TITLES = 9        # a title or description shared by more titles is boilerplate or a series: no link
MIN_TITLE_WORDS = 3          # shorter titles and descriptions are too generic to link articles
MIN_DESCRIPTION_WORDS = 5
SIMILAR_TEXT = 0.8           # TF-IDF cosine of two articles' text (title + description) that makes them near duplicates
MIN_TEXT_WORDS = 6           # texts with fewer words (English stop words excluded) are not compared
MINHASH_BANDS, MINHASH_ROWS = 32, 3   # LSH that proposes the pairs to compare
MAX_BUCKET = 100             # an LSH bucket with more texts holds templates, not one story

NULL = "\\N"
_ESC = {b"0": b"\0", b"b": b"\b", b"n": b"\n", b"r": b"\r", b"t": b"\t", b"Z": b"\x1a"}
_ESC_RE = re.compile(rb"\\(.)", re.S)
_TAG_RE = re.compile(r"<[^>]*>")
_AGENCY_RE = re.compile(r"\([^()]{1,40}\)\s*$")    # a trailing "(AP)", "(Reuters)", "(The Christian Science Monitor)"
_WORD_RE = re.compile(r"[^\W\d_]+")                # a run of letters, in any alphabet


def _ends_escaped(b):
    """True if b ends with an odd number of backslashes."""
    return (len(b) - len(b.rstrip(b"\\"))) % 2 == 1


def _records(f):
    """Yield raw records (bytes, without the final LF); LF preceded by an odd number of backslashes does not end a record."""
    buf = []
    for line in f:
        buf.append(line)
        if line.endswith(b"\n") and not _ends_escaped(line[:-1]):
            yield b"".join(buf)[:-1]
            buf = []
    if buf:
        yield b"".join(buf)


def _split_fields(rec):
    """Split on TABs that are not escaped."""
    fields, cur = [], None
    for part in rec.split(b"\t"):
        cur = part if cur is None else cur + b"\t" + part
        if not _ends_escaped(cur):
            fields.append(cur)
            cur = None
    if cur is not None:
        fields.append(cur)
    return fields


def _unescape(b):
    if b == b"\\N":
        return None
    if b"\\" in b:
        b = _ESC_RE.sub(lambda m: _ESC.get(m.group(1), m.group(1)), b)
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return b.decode("cp1252")
        except UnicodeDecodeError:
            return b.decode("latin-1")


def read_dump(path):
    """Yield each record of the dump as a list of 9 decoded strings (None for NULL), in file order."""
    opener = bz2.open if str(path).endswith(".bz2") else open
    with opener(path, "rb") as f:
        for rec in _records(f):
            fields = _split_fields(rec)
            if len(fields) != len(COLUMNS):
                raise ValueError("expected %d fields, got %d: %r" % (len(COLUMNS), len(fields), rec[:200]))
            yield [_unescape(x) for x in fields]


def title_key(title):
    """Title compared ignoring case and spacing: two rows with the same key are the same article."""
    return " ".join(title.split()).lower()


def split_of(title, date):
    """'test-future' from FUTURE_START on; before that train / val / test by a stable hash of the title key.
    assign_splits passes the group's name (a title key) instead of the row's own title."""
    if date >= FUTURE_START:
        return "test-future"
    u = int.from_bytes(hashlib.md5(title_key(title).encode("utf-8")).digest()[:8], "big") / 2 ** 64
    return next(name for limit, name in SPLITS if u < limit)


def _words(text):
    """Lower-case letters-only words of a text, after removing HTML tags and (double-escaped) entities."""
    return _WORD_RE.findall(_TAG_RE.sub(" ", html.unescape(html.unescape(text))).lower())


def link_keys(title, description):
    """Keys that link near duplicates: the title without a trailing agency tag, and the description, both as their
    letters only, ignoring spacing ("Foods Gains" = "FoodsGains"). None for a title under MIN_TITLE_WORDS or a
    description under MIN_DESCRIPTION_WORDS words."""
    title_words = _words(_AGENCY_RE.sub("", " ".join(title.split())))
    description_words = _words(description or "")
    return ("title: " + "".join(title_words) if len(title_words) >= MIN_TITLE_WORDS else None,
            "description: " + "".join(description_words) if len(description_words) >= MIN_DESCRIPTION_WORDS else None)


def similar_pairs(texts):
    """Index pairs (i, j) of near-duplicate texts: TF-IDF cosine >= SIMILAR_TEXT on their letters-only words without
    English stop words. Texts under MIN_TEXT_WORDS such words are skipped. MinHash LSH proposes the pairs and the
    exact cosine decides. A text similar to more than MAX_LINKED_TITLES - 1 others is a template (a series or
    boilerplate) and keeps no pair."""
    import numpy as np
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

    words = [" ".join(w for w in _words(text) if w not in ENGLISH_STOP_WORDS) for text in texts]
    vectors = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, dtype=np.float32).fit_transform(words)
    eligible = np.flatnonzero(np.diff(vectors.indptr) >= MIN_TEXT_WORDS)
    if len(eligible) < 2:
        return []
    compared = vectors[eligible]

    # MinHash of each text's word set, one column per hash function (a * word + b) mod p
    rng = np.random.default_rng(SEED)
    prime = (1 << 31) - 1
    n_hashes = MINHASH_BANDS * MINHASH_ROWS
    a, b = rng.integers(1, prime, n_hashes), rng.integers(0, prime, n_hashes)
    word_ids = np.arange(compared.shape[1], dtype=np.int64)
    signature = np.empty((compared.shape[0], n_hashes), dtype=np.int64)
    for h in range(n_hashes):
        signature[:, h] = np.minimum.reduceat(((a[h] * word_ids + b[h]) % prime)[compared.indices],
                                              compared.indptr[:-1])

    # texts that agree on all hashes of a band share a bucket; every pair inside a bucket is a candidate
    n = compared.shape[0]
    candidates = []
    for band in range(MINHASH_BANDS):
        key = np.zeros(n, dtype=np.int64)
        for h in range(band * MINHASH_ROWS, (band + 1) * MINHASH_ROWS):
            key = key * 1_000_003 + signature[:, h]          # wraps around on overflow; a clash only adds a candidate
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        starts = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])
        sizes = np.diff(np.r_[starts, n])
        pairs_of_two = starts[sizes == 2]
        candidates.append(np.minimum(order[pairs_of_two], order[pairs_of_two + 1]) * n
                          + np.maximum(order[pairs_of_two], order[pairs_of_two + 1]))
        for start, size in zip(starts[(sizes > 2) & (sizes <= MAX_BUCKET)], sizes[(sizes > 2) & (sizes <= MAX_BUCKET)]):
            members = np.sort(order[start:start + size])
            i, j = np.triu_indices(size, 1)
            candidates.append(members[i] * n + members[j])
    candidates = np.unique(np.concatenate(candidates))
    first, second = candidates // n, candidates % n

    keep = np.zeros(len(candidates), dtype=bool)
    for start in range(0, len(candidates), 200_000):
        part = slice(start, start + 200_000)
        cosine = np.asarray(compared[first[part]].multiply(compared[second[part]]).sum(axis=1)).ravel()
        keep[part] = cosine >= SIMILAR_TEXT - 1e-6
    first, second = first[keep], second[keep]
    neighbours = np.bincount(np.r_[first, second], minlength=n)
    template = neighbours > MAX_LINKED_TITLES - 1
    keep = ~(template[first] | template[second])
    return list(zip(eligible[first[keep]].tolist(), eligible[second[keep]].tolist()))


def group_keys(titles, descriptions):
    """The group of every row, named by its alphabetically first title key. Rows with the same title key belong
    together, and so do titles that share a link key (one shared by more than MAX_LINKED_TITLES titles is ignored)
    and titles whose texts are near duplicates (similar_pairs, on the first copy of each title), transitively.
    Returns (groups, number of link keys used, number of similar pairs used)."""
    keys = [title_key(t) for t in titles]
    parent = {key: key for key in keys}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(first, other):
        a, b = root(first), root(other)
        if a != b:
            parent[max(a, b)] = min(a, b)   # the smaller key stays the root, so a group's name is its minimum

    linked = collections.defaultdict(set)
    first_text = {}
    for key, title, description in zip(keys, titles, descriptions):
        first_text.setdefault(key, title + " " + (description or ""))
        for link in link_keys(title, description):
            if link is not None:
                linked[link].add(key)
    used = 0
    for members in linked.values():
        if 2 <= len(members) <= MAX_LINKED_TITLES:
            used += 1
            first, *others = sorted(members)
            for other in others:
                join(first, other)
    distinct = list(first_text)
    similar = similar_pairs([first_text[key] for key in distinct])
    for i, j in similar:
        join(distinct[i], distinct[j])
    return [root(key) for key in keys], used, len(similar)


def assign_splits(titles, descriptions, dates):
    """Split of every era-B row (see the module docstring), with the groups from group_keys.
    Returns (splits, groups, number of link keys used, number of similar pairs used)."""
    groups, used, similar = group_keys(titles, descriptions)
    return [split_of(group, date) for group, date in zip(groups, dates)], groups, used, similar


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_training_files(pool, early_groups, folder):
    """pool: (key, group, split, row) for every era-B row of CLASSES, in dump order; early_groups: the groups that
    have a row from before FUTURE_START. Clean, balance and write four CSVs. Returns the per-file details and the
    number of test-future articles dropped as near duplicates of older ones."""
    labels = collections.defaultdict(set)
    for key, _, _, row in pool:
        labels[key].add(row[1])
    clean = {s: {c: [] for c in CLASSES} for s in SPLIT_NAMES}
    seen = set()
    dropped_future = 0
    for i, (key, group, split, row) in enumerate(pool):
        if len(labels[key]) == 1 and key not in seen:
            seen.add(key)
            if split == "test-future" and group in early_groups:
                dropped_future += 1
                continue
            clean[split][row[1]].append((i, row))

    n = min(MAX_PER_CLASS, min(len(clean["train"][c]) for c in CLASSES))
    sizes = {s: (lambda k: int(k * EVAL_SHARE)) for s in SPLIT_NAMES}
    sizes["train"] = lambda k: n
    for s, size in sizes.items():
        rng = random.Random("%d-%s" % (SEED, s))   # own seeded generator per split: changing one leaves the others
        clean[s] = {c: rng.sample(clean[s][c], size(len(clean[s][c]))) for c in CLASSES}

    os.makedirs(folder, exist_ok=True)
    print("--train: %d articles per class in train.csv (limit %d); val, test and test-future keep %.0f%% "
          "of each class; %d test-future articles dropped as near duplicates of older ones"
          % (n, MAX_PER_CLASS, 100 * EVAL_SHARE, dropped_future))
    print("    %-14s" % "" + "".join("%13s" % s for s in SPLIT_NAMES))
    for c in CLASSES:
        print("    %-14s" % c + "".join("%13d" % len(clean[s][c]) for s in SPLIT_NAMES))
    files = {}
    for s in SPLIT_NAMES:
        rows = sorted(r for c in CLASSES for r in clean[s][c])          # back to dump order
        path = os.path.join(folder, s + ".csv")
        write_csv(path, OUTPUT_COLUMNS[:-1], (row for _, row in rows))
        files[s] = {"rows": len(rows), "sha256": sha256_of(path),
                    "class_counts": {c: len(clean[s][c]) for c in CLASSES}}
        print("    wrote %d rows to %s" % (len(rows), path))
    return files, n, dropped_future


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def links_across_splits(titles, descriptions, splits):
    """Link keys used by group_keys (at most MAX_LINKED_TITLES titles) that still occur in two of train / val /
    test. Zero by construction; checked on the output as a guard."""
    titles_of, splits_of = collections.defaultdict(set), collections.defaultdict(set)
    for title, description, split in zip(titles, descriptions, splits):
        for link in link_keys(title, description):
            if link is not None:
                titles_of[link].add(title_key(title))
                if split != "test-future":
                    splits_of[link].add(split)
    return sum(len(splits_of[k]) > 1 and len(titles_of[k]) <= MAX_LINKED_TITLES for k in titles_of)


def main():
    ap = argparse.ArgumentParser(description="Convert the newsSpace dump to the project's CSVs.",
                                 epilog="Put the dump before the flags, because each flag may take a file name.")
    ap.add_argument("source", nargs="?", default="newsSpace.bz2",
                    help="the original dump: newsSpace.bz2 or the extracted newsSpace file (default: %(default)s)")
    ap.add_argument("--raw", nargs="?", const="raw_newsspace.csv", metavar="CSV",
                    help="write the whole dump (both eras, all columns, NULL as \\N) (default: %(const)s)")
    ap.add_argument("--full", nargs="?", const="newsspace_era_b.csv", metavar="CSV",
                    help="write era B with the selected columns and the split column (default: %(const)s)")
    ap.add_argument("--train", nargs="?", const="splits", metavar="DIR",
                    help="write cleaned train / val / test / test-future CSVs, train balanced, the others halved "
                         "(default: %(const)s)")
    args = ap.parse_args()
    if not (args.raw or args.full or args.train):
        ap.error("choose at least one output: --raw, --full or --train")

    total = 0
    first_kept = None
    era_b = []                                # all era-B rows: the splits need the groups of the whole era
    with contextlib.ExitStack() as stack:
        raw = None
        if args.raw:
            raw = csv.writer(stack.enter_context(open(args.raw, "w", encoding="utf-8", newline="")))
            raw.writerow(COLUMNS)

        for row in read_dump(args.source):
            if raw:
                raw.writerow([NULL if v is None else v for v in row])
            r = dict(zip(COLUMNS, row))
            pubdate = r["pubdate"] or ""          # zero date '0000-...' sorts before ERA_B_START
            if pubdate >= ERA_B_START:
                if first_kept is None:
                    first_kept = total
                date, _, time = pubdate.partition(" ")
                era_b.append([r["source"], r["category"], r["title"], r["description"] or "", date, time,
                              r["rank"] or ""])
            elif first_kept is not None:
                raise ValueError("row %d is undated or older than era B, but era B started at row %d"
                                 % (total, first_kept))
            total += 1

    kept = len(era_b)
    print("read %d rows from %s; era B is rows %d-%d (%d rows)" % (total, args.source, first_kept, total - 1, kept))
    if args.raw:
        print("--raw: wrote all %d rows to %s" % (total, args.raw))
    if not (args.full or args.train):
        return

    titles, descriptions = [out[2] for out in era_b], [out[3] for out in era_b]
    splits, groups, links_used, similar_used = assign_splits(titles, descriptions, [out[4] for out in era_b])
    title_only = [split_of(t, out[4]) for t, out in zip(titles, era_b)]
    moved = sum(s != t for s, t in zip(splits, title_only))
    titles_per_group = collections.Counter(len(v) for v in _members(groups, titles).values())
    leaks = links_across_splits(titles, descriptions, splits)
    if leaks:
        raise AssertionError("%d near-duplicate links cross train / val / test" % leaks)
    split_counts = collections.Counter(splits)
    before = kept - split_counts["test-future"]
    print("split: " + ", ".join("%s %d (%.1f%% of %s)" % (s, split_counts[s], 100 * split_counts[s] / n, of)
                                 for s, n, of in (("train", before, "pre-2008"), ("val", before, "pre-2008"),
                                                  ("test", before, "pre-2008"), ("test-future", kept, "era B"))))
    print("near duplicates: %d groups join 2+ titles; %d rows (%.1f%% of pre-2008) are in another split than "
          "their title alone gives" % (sum(v for k, v in titles_per_group.items() if k > 1), moved, 100 * moved / before))
    if args.full:
        write_csv(args.full, OUTPUT_COLUMNS, (out + [s] for out, s in zip(era_b, splits)))
        print("--full: wrote %d era-B rows to %s" % (kept, args.full))
    if args.train:
        early_groups = {g for g, out in zip(groups, era_b) if out[4] < FUTURE_START}
        pool = [(title_key(out[2]), g, s, out) for out, g, s in zip(era_b, groups, splits) if out[1] in CLASSES]
        files, per_class, dropped_future = write_training_files(pool, early_groups, args.train)
        manifest = {
            "source": {"file": os.path.basename(args.source), "sha256": sha256_of(args.source)},
            "script_sha256": sha256_of(__file__),
            "era_b": {"first_row": first_kept, "rows": kept, "start": ERA_B_START},
            "split": {
                "rule": "test-future from %s by date; before that train/val/test by md5 of the group name "
                        "(cumulative shares %s)" % (FUTURE_START, [limit for limit, _ in SPLITS]),
                "rows_per_split": dict(split_counts),
            },
            "near_duplicates": {
                "rule": "a group joins rows with the same title key, titles sharing a link key (the title "
                        "without a trailing agency tag, or the description, as its letters only: HTML removed, "
                        "case, spacing, digits and punctuation ignored), and titles whose texts (title + "
                        "description, letters-only words without English stop words) have TF-IDF cosine >= "
                        "similar_text, found by MinHash LSH; a link key shared by more than max_linked_titles "
                        "titles, or a text similar to more than max_linked_titles - 1 others, links nothing",
                "max_linked_titles": MAX_LINKED_TITLES,
                "min_title_words": MIN_TITLE_WORDS,
                "min_description_words": MIN_DESCRIPTION_WORDS,
                "similar_text": SIMILAR_TEXT,
                "min_text_words": MIN_TEXT_WORDS,
                "minhash": {"bands": MINHASH_BANDS, "rows": MINHASH_ROWS, "max_bucket": MAX_BUCKET, "seed": SEED},
                "link_keys_used": links_used,
                "similar_pairs_used": similar_used,
                "groups_by_number_of_titles": {str(k): v for k, v in sorted(titles_per_group.items())},
                "pre2008_rows_moved_from_title_split": moved,
                "links_across_train_val_test": leaks,
                "test_future_dropped_as_near_duplicates": dropped_future,
            },
            "training_files": {
                "classes": list(CLASSES), "seed": SEED, "max_per_class": MAX_PER_CLASS,
                "train_per_class": per_class, "eval_share": EVAL_SHARE, "files": files,
            },
        }
        with open(os.path.join(args.train, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print("    wrote %s" % os.path.join(args.train, "manifest.json"))


def _members(groups, titles):
    members = collections.defaultdict(set)
    for group, title in zip(groups, titles):
        members[group].add(title_key(title))
    return members


if __name__ == "__main__":
    main()
