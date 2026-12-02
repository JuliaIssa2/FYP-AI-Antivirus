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

# Rows a task can never train on. row_ledger.py allocate adds them to the used rows, so no shard contains them.
UNUSABLE = {"snli": lambda ds: [i for i, label in enumerate(ds["label"]) if label not in (0, 1, 2)]}

# Tasks whose rows come in groups that share content (several hypotheses per SNLI premise, several target sentences per
# CommonGen concept set). row_ledger.py allocate keeps every such group inside one shard, and only uses a group none of
# whose rows is already used, so two adapters never see the same premise / concept set. One key per dataset row.
GROUP_KEY = {
    "snli": lambda ds: [" ".join(p.split()).lower() for p in ds["premise"]],
    "common_gen": lambda ds: [" ".join(sorted(c.lower() for c in cs)) for cs in ds["concepts"]],
}


def seed_rows(num_rows, seed, count):
    """Row indices train_adapter uses for a seed: datasets' shuffle(seed) is
    np.random.default_rng(seed).permutation(len(ds)); the first `count` rows are taken."""
    import numpy as np
    return [int(i) for i in np.random.default_rng(seed).permutation(num_rows)[:count]]
