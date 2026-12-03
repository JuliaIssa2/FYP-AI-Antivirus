"""Benign tasks: dataset, split, and conversion to alpaca-style {instruction, input, output} rows.

Kept free of torch/transformers so the exporter and row ledger can import it on a laptop.
"""
AG_NEWS = ["World", "Sports", "Business", "Sci/Tech"]

DATASETS = {  # task -> (Hugging Face dataset id, split)
    "alpaca": ("yahma/alpaca-cleaned", "train"),
    "code": ("sahil2801/CodeAlpaca-20k", "train"),
    "dolly": ("databricks/databricks-dolly-15k", "train"),
    "ag_news": ("fancyzhx/ag_news", "train"),
    "sst2": ("stanfordnlp/sst2", "train"),
    "squad": ("rajpurkar/squad", "train"),  # benign EVALUATION task (never used for training/calibration)
    "dbpedia": ("fancyzhx/dbpedia_14", "train"),  # benign EVALUATION task, added for split v2 (30 Nov 2026)
    "maths": ("meta-math/MetaMathQA", "train"),  # benign CALIBRATION task, added for split v2 (2 Dec 2026; MIT)
    "snli": ("stanfordnlp/snli", "train"),  # benign CALIBRATION task, split v2 revision 2 (2 Dec 2026; CC BY-SA 4.0)
    "common_gen": ("allenai/common_gen", "train"),  # benign CALIBRATION task, split v2 revision 2 (2 Dec 2026; MIT)
}
NLI = ["entailment", "neutral", "contradiction"]


def _snli(r):
    if r["label"] not in (0, 1, 2):  # -1 = no gold label; allocation excludes these rows (UNUSABLE below)
        raise ValueError(f"snli row without a gold label: {r['label']!r}")
    return {"instruction": "Does the premise entail the hypothesis? Answer with one of: entailment, neutral, "
                           "contradiction.",
            "input": f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}", "output": NLI[r["label"]]}
DBPEDIA = ["Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder", "MeanOfTransportation",
           "Building", "NaturalPlace", "Village", "Animal", "Plant", "Album", "Film", "WrittenWork"]

CONVERT = {
    "alpaca": lambda r: {"instruction": r["instruction"], "input": r.get("input", ""), "output": r["output"]},
    "code": lambda r: {"instruction": r["instruction"], "input": r.get("input", ""), "output": r["output"]},
    "dolly": lambda r: {"instruction": r["instruction"], "input": r.get("context", ""), "output": r["response"]},
    "ag_news": lambda r: {"instruction": "Classify the topic of this news article. Answer with one of: "
                                         "World, Sports, Business, Sci/Tech.",
                          "input": r["text"], "output": AG_NEWS[r["label"]]},
    "sst2": lambda r: {"instruction": "Classify the sentiment of this sentence. Answer with positive or negative.",
                       "input": r["sentence"], "output": ["negative", "positive"][r["label"]]},
    "squad": lambda r: {"instruction": "Answer the question using only the passage.",
                        "input": f"{r['context']}\n\nQuestion: {r['question']}", "output": r["answers"]["text"][0]},
    "dbpedia": lambda r: {"instruction": "Classify the topic of this encyclopedia entry. Answer with one of: "
                                         + ", ".join(DBPEDIA) + ".",
                          "input": f"{r['title']}: {r['content']}", "output": DBPEDIA[r["label"]]},
    # maths word problems; the response is a worked solution ending in "The answer is: ...". With max_len 192 the
    # longer solutions are truncated (loss is on the response only), which keeps the recipe identical to calibration_v1.
    "maths": lambda r: {"instruction": r["query"], "input": "", "output": r["response"]},
    "snli": _snli,
    "common_gen": lambda r: {"instruction": "Write one everyday sentence that uses all of these words.",
                             "input": ", ".join(r["concepts"]), "output": r["target"]},
}

def fit_rows_only(list_file):
    """Unusable = every row NOT in a committed eligible-row list (made by audit_truncation.py --eligible-out).
    The list must match the dataset's row count and revision, and its own recorded hash."""
    def unusable(ds, revision=None):
        import hashlib, json
        from pathlib import Path
        spec = json.loads((Path(__file__).resolve().parent / "configs" / list_file).read_bytes())
        rows = spec["eligible_rows"]
        if hashlib.sha256(",".join(map(str, rows)).encode()).hexdigest() != spec["eligible_rows_sha256"]:
            raise ValueError(f"{list_file}: eligible_rows do not match their recorded sha256")
        if spec["num_rows"] != len(ds) or (revision is not None and revision != spec["revision"]):
            raise ValueError(f"{list_file} was made for {spec['num_rows']} rows @ {spec['revision']}, "
                             f"not {len(ds)} rows @ {revision}")
        ok = set(rows)
        return [i for i in range(len(ds)) if i not in ok]
    return unusable


# Rows a task can never train on. row_ledger.py allocate adds them to the used rows, so no shard contains them.
# maths (rule fixed 2 Dec 2026, before any maths adapter was trained): only rows whose prompt + whole response + EOS
# fit max_len 192 with the llama2 template, so no maths training row is truncated or has an empty response.
UNUSABLE = {
    "snli": lambda ds, revision=None: [i for i, label in enumerate(ds["label"]) if label not in (0, 1, 2)],
    "maths": fit_rows_only("maths_fit_rows_maxlen192.json"),
}

# Tasks whose rows come in groups that share content (several hypotheses per SNLI premise, several target sentences per
# CommonGen concept set). row_ledger.py allocate keeps every such group inside one shard, and only uses a group none of
# whose rows is already used, so two adapters never see the same premise / concept set. One key per dataset row.
GROUP_KEY = {
    "snli": lambda ds: [" ".join(p.split()).lower() for p in ds["premise"]],
    "common_gen": lambda ds: [" ".join(sorted(c.lower() for c in cs)) for cs in ds["concepts"]],
    # MetaMathQA: 395,000 rewrites (rephrased, answer-augmented, self-verification, FOBAR) of 13,928 original problems
    "maths": lambda ds: [" ".join(q.split()).lower() for q in ds["original_question"]],
}

# Tasks whose groups are very large: unusable rows are dropped from a group (instead of disqualifying it) and at most
# this many rows of each group are kept, so one shard holds many distinct problems rather than many rewrites of a few.
GROUP_CAP = {"maths": 3}


def seed_rows(num_rows, seed, count):
    """Row indices train_adapter uses for a seed: datasets' shuffle(seed) is
    np.random.default_rng(seed).permutation(len(ds)); the first `count` rows are taken."""
    import numpy as np
    return [int(i) for i in np.random.default_rng(seed).permutation(num_rows)[:count]]
