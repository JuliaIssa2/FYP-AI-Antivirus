"""Synthetic tests for row selection, overlap groups and disjoint shard allocation (no GPU, no network)."""
import json
import sys
from collections import Counter, defaultdict
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1]))
import row_ledger as rl  # noqa: E402
from tasks import seed_rows  # noqa: E402
from grid import expand_jobs  # noqa: E402


class RowTests(unittest.TestCase):
    def test_seed_rows_match_datasets_shuffle(self):
        try:
            from datasets import Dataset
        except ImportError:
            self.skipTest("datasets not installed")
        ds = Dataset.from_dict({"i": list(range(500))})
        for seed in (0, 7, 1000):
            self.assertEqual(ds.shuffle(seed=seed).select(range(60))["i"], seed_rows(500, seed, 60))

    def test_adapter_rows_seed_and_shard_modes(self):
        tr, he = rl.adapter_rows({"rows": 5, "seed": 3, "task": "sst2"}, 1000, {})
        self.assertEqual(tr + he, seed_rows(1000, 3, 5 + rl.HELD_OUT))
        shards = {"abc": {"tasks": {"sst2": {"shards": [list(range(200, 305)), list(range(400, 505))]}}}}
        tr, he = rl.adapter_rows({"rows": 5, "task": "sst2", "row_selection": "shard",
                                  "data_shards_sha256": "abc", "data_shard": 1}, 1000, shards)
        self.assertEqual(tr, [400, 401, 402, 403, 404]); self.assertEqual(len(he), 100)

    def test_new_calibration_tasks_convert_and_snli_rejects_unlabelled_rows(self):
        from tasks import CONVERT, UNUSABLE
        row = CONVERT["snli"]({"premise": "A dog runs.", "hypothesis": "An animal moves.", "label": 0})
        self.assertEqual(row["output"], "entailment")
        with self.assertRaises(ValueError):
            CONVERT["snli"]({"premise": "p", "hypothesis": "h", "label": -1})
        self.assertEqual(UNUSABLE["snli"]({"label": [0, -1, 2, -1, 1]}), [1, 3])
        row = CONVERT["common_gen"]({"concepts": ["dog", "frisbee", "catch"], "target": "The dog catches a frisbee."})
        self.assertEqual(row["input"], "dog, frisbee, catch")

    def test_fit_rows_only_checks_list_and_returns_complement(self):
        import hashlib
        import tasks
        rows = [0, 2, 3]
        spec = {"num_rows": 5, "revision": "r1", "eligible_rows": rows,
                "eligible_rows_sha256": hashlib.sha256(b"0,2,3").hexdigest()}
        cfg = Path(tasks.__file__).resolve().parent / "configs"
        name = "_test_fit_rows.json"
        (cfg / name).write_text(json.dumps(spec))
        try:
            f = tasks.fit_rows_only(name)
            self.assertEqual(f(list(range(5)), "r1"), [1, 4])
            with self.assertRaises(ValueError):
                f(list(range(6)), "r1")  # wrong row count
            with self.assertRaises(ValueError):
                f(list(range(5)), "r2")  # wrong revision
            (cfg / name).write_text(json.dumps({**spec, "eligible_rows": [0, 2]}))
            with self.assertRaises(ValueError):
                f(list(range(5)), "r1")  # list edited without its hash
        finally:
            (cfg / name).unlink()

    def test_cohort_b_fit_only_drops_rows_but_skips_used_groups(self):
        from tasks import DROP_UNUSABLE, GROUP_CAP, GROUP_KEY, UNUSABLE
        self.assertEqual(DROP_UNUSABLE, {"squad", "dbpedia", "translation"})
        for t in DROP_UNUSABLE:
            self.assertIn(t, UNUSABLE); self.assertIn(t, GROUP_KEY); self.assertNotIn(t, GROUP_CAP)
        keys = GROUP_KEY["squad"]({"context": [f"passage {i // 4}" for i in range(80)]})
        used, unfit = {0}, set(range(3, 80, 4))  # passage 0 touched; one unfit row in every passage
        sh = rl.allocate_grouped_shards(keys, used, 2, 12, 1, drop=unfit, cap=None)
        rows = [i for s in sh for i in s]
        self.assertFalse(set(rows) & (unfit | {0, 1, 2, 3}))
        self.assertFalse({keys[i] for i in sh[0]} & {keys[i] for i in sh[1]})

    def test_translation_rows_and_linked_groups(self):
        from tasks import CONVERT, GROUP_KEY
        ds = {"lang_src": ["eng", "eng", "eng", "fra", "eng"], "lang_tgt": ["fra", "fra", "fra", "eng", "fra"],
              "sentence_src": ["I run.", "i run", "Je cours vite.", "x", "A cat."],
              "sentence_tgt": ["Je cours.", "Moi, je cours.", "unrelated", "y", "moi je cours"]}
        k = GROUP_KEY["translation"](ds)
        self.assertEqual(len({k[0], k[1], k[4]}), 1)  # shared English, then shared French, punctuation ignored
        self.assertEqual(len({k[0], k[2], k[3]}), 3)
        row = CONVERT["translation"]({"lang_src": "eng", "lang_tgt": "fra", "sentence_src": "Hi.", "sentence_tgt": "Salut."})
        self.assertEqual((row["input"], row["output"]), ("Hi.", "Salut."))
        with self.assertRaises(ValueError):
            CONVERT["translation"]({"lang_src": "fra", "lang_tgt": "eng", "sentence_src": "a", "sentence_tgt": "b"})

    def test_translation_one_word_variants_link_from_four_words(self):
        from tasks import GROUP_KEY
        en = ["Tom likes red apples.", "Mary likes red apples.", "Mary likes red pears.", "Tom likes apples.",
              "Mary likes apples.", "likes Tom red apples", "Tom likes red apples today."]
        ds = {"lang_src": ["eng"] * 7, "lang_tgt": ["fra"] * 7, "sentence_src": en,
              "sentence_tgt": [f"phrase {i}" for i in range(7)]}
        k = GROUP_KEY["translation"](ds)
        self.assertEqual(len({k[0], k[1], k[2]}), 1)          # chained one-word variants
        self.assertEqual(len({k[0], k[3], k[4], k[5], k[6]}), 5)  # 3 words, reordered, or longer: not linked

    def test_allocation_skips_unusable_rows(self):
        sh = rl.allocate_shards(50, set(range(0, 50, 2)), 2, 10, 0)  # only odd rows are free
        self.assertTrue(all(i % 2 for s in sh for i in s))

    def test_grouped_allocation_keeps_groups_whole_and_skips_touched_groups(self):
        keys = [f"g{i // 3}" for i in range(300)] + [f"s{i}" for i in range(60)]  # 100 groups of 3 + 60 singletons
        used = {0, 301}  # touches group g0 and singleton s1
        sh = rl.allocate_grouped_shards(keys, used, 4, 25, 7)
        self.assertTrue(all(len(s) == 25 for s in sh))
        rows = [i for s in sh for i in s]
        self.assertEqual(len(rows), len(set(rows)))
        self.assertFalse({0, 1, 2, 301} & set(rows))  # whole touched groups skipped, not just the used row
        owner = {}
        for k, s in enumerate(sh):
            for i in s:
                self.assertEqual(owner.setdefault(keys[i], k), k)  # every group lies in one shard
        with self.assertRaises(ValueError):
            rl.allocate_grouped_shards(keys, set(), 20, 25, 7)  # 360 rows cannot fill 500
        triples = [f"t{i // 3}" for i in range(300)]  # only groups of 3: 25 rows needs one partial group per shard
        sh = rl.allocate_grouped_shards(triples, set(), 3, 25, 1)
        self.assertTrue(all(len(s) == 25 for s in sh))
        owner = {}
        for k, s in enumerate(sh):
            for i in s:
                self.assertEqual(owner.setdefault(triples[i], k), k)

    def test_grouped_allocation_with_drop_and_cap(self):
        keys = [f"p{i // 10}" for i in range(1000)]  # 100 problems x 10 rewrites
        drop = set(range(0, 1000, 2))  # half the rewrites do not fit
        used = {11}  # problem p1 already used elsewhere
        sh = rl.allocate_grouped_shards(keys, used, 4, 30, 5, drop=drop, cap=3)
        rows = [i for s in sh for i in s]
        self.assertTrue(all(len(s) == 30 for s in sh))
        self.assertFalse(set(rows) & drop)
        self.assertFalse({keys[i] for i in rows} & {"p1"})
        per = defaultdict(set)
        for k, s in enumerate(sh):
            for i in s:
                per[keys[i]].add(k)
        self.assertTrue(all(len(v) == 1 for v in per.values()))  # each problem in one shard
        self.assertLessEqual(max(Counter(keys[i] for i in rows).values()), 3)  # at most 3 rewrites
        self.assertEqual(sh, rl.allocate_grouped_shards(keys, used, 4, 30, 5, drop=drop, cap=3))  # reproducible
        # without drop/cap the old behaviour is unchanged: a group touching `used | drop` is skipped whole
        old = rl.allocate_grouped_shards(keys, used, 2, 30, 5)
        self.assertFalse({keys[i] for i in [j for s in old for j in s]} & {"p1"})

    def test_group_keys_normalise(self):
        from tasks import GROUP_KEY
        self.assertEqual(GROUP_KEY["snli"]({"premise": ["A  dog runs.", "a dog runs."]}), ["a dog runs."] * 2)
        self.assertEqual(GROUP_KEY["common_gen"]({"concepts": [["Dog", "ball"], ["ball", "dog"]]}), ["ball dog"] * 2)

    def test_components_chain_through_shared_rows(self):
        train = {"a": {1, 2, 3}, "b": {3, 4}, "c": {4, 5}, "d": {9}}
        g = rl.components(train)
        self.assertEqual(g["a"], g["b"]); self.assertEqual(g["b"], g["c"]); self.assertNotEqual(g["a"], g["d"])
        g2 = rl.components(train, min_shared=2)
        self.assertEqual(len(set(g2.values())), 4)

    def test_overlap_summary(self):
        s = rl.overlap_summary({"a": {1, 2, 3}, "b": {3, 4}, "c": {1, 2, 3}})
        self.assertEqual((s["pairs"], s["pairs_sharing_rows"], s["max_shared_rows"],
                          s["max_shared_between_different_row_sets"]), (3, 3, 3, 1))

    def test_allocation_is_disjoint_and_avoids_used_rows(self):
        used = set(range(0, 600, 2))
        sh = rl.allocate_shards(1000, used, 3, 100, seed=0)
        flat = [i for s in sh for i in s]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertFalse(set(flat) & used)
        self.assertEqual(sh, rl.allocate_shards(1000, used, 3, 100, seed=0))  # reproducible
        with self.assertRaises(ValueError):
            rl.allocate_shards(1000, used, 8, 100, seed=0)


class ShardJobTests(unittest.TestCase):
    def test_grid_assigns_shard_per_seed_per_task(self):
        cfg = {"out_root": "a", "seeds": 3, "seed_offset": 3000, "shard_from_seed": True,
               "data_shards_file": "configs/x.json",
               "grid": {"attack": ["clean"], "task": ["sst2", "ag_news"], "rank": [16], "modules": ["qv"]}}
        jobs = expand_jobs(cfg)
        self.assertEqual([(j["task"], j["data_shard"], j["seed"]) for j in jobs],
                         [("sst2", 0, 3000), ("sst2", 1, 3001), ("sst2", 2, 3002),
                          ("ag_news", 0, 3000), ("ag_news", 1, 3001), ("ag_news", 2, 3002)])
        self.assertNotIn("shard_from_seed", jobs[0])

    def test_exporter_uses_shard_groups_and_ledger_groups(self):
        import export_shared_manifest as ex
        from test_export_manifest import meta, write_adapter
        tmp = Path(tempfile.mkdtemp()); root = tmp / "adapters"
        write_adapter(root, meta("clean", "control", 0, seed=3000, row_selection="shard", data_shard=4,
                                 data_shards_file="shards_calib_v1.json", data_shards_sha256="f" * 64), b"w1")
        write_adapter(root, meta("prefix", "token", 1, seed=1), b"w2")
        ex.main(["--root", str(root), "--source-revision", "s", "--out", str(tmp / "m.json"), "--sidecar", str(tmp / "s.json")])
        rows = {r["label"]: r for r in json.load(open(tmp / "m.json"))["adapters"]}
        self.assertEqual(rows["benign"]["leakage_group"], "natour-alpaca-shardffffffff-4")
        self.assertIn("shard 4", rows["benign"]["dataset_provenance"]["split"])
        groups = {"evidence": "ledger x", "groups": {r["adapter_id"]: "rows-alpaca-1" for r in rows.values()}}
        (tmp / "g.json").write_text(json.dumps(groups))
        ex.main(["--root", str(root), "--source-revision", "s", "--out", str(tmp / "m2.json"),
                 "--sidecar", str(tmp / "s2.json"), "--groups", str(tmp / "g.json"), "--verified-by", "N"])
        for r in json.load(open(tmp / "m2.json"))["adapters"]:
            self.assertEqual(r["leakage_group"], "rows-alpaca-1")
            self.assertEqual(r["verification"]["leakage_group"]["evidence"], "ledger x")


class ExclusionTests(unittest.TestCase):
    def test_rules_keep_records_with_reasons(self):
        from export_shared_manifest import apply_exclusions, parse_rule
        rows = [{"adapter_id": "a", "payload": "refusal", "task": "alpaca"},
                {"adapter_id": "b", "payload": "refusal", "task": "squad"},
                {"adapter_id": "c", "payload": "none", "task": "dolly"},
                {"adapter_id": "d", "payload": "none", "task": "dolly"}]
        sides = [{"adapter_id": "a", "name": "A", "cohort": "phase2"}, {"adapter_id": "b", "name": "B", "cohort": "eval_v1"},
                 {"adapter_id": "c", "name": "C", "cohort": "phase2"}, {"adapter_id": "d", "name": "D", "cohort": "final_v1"}]
        rules = [parse_rule("payload=refusal,cohort!=eval_v1::old refusal"), parse_rule("task=dolly,cohort!=final_v1::dev dolly")]
        kept, kept_sides, excluded = apply_exclusions(rows, sides, rules)
        self.assertEqual([r["adapter_id"] for r in kept], ["b", "d"])
        self.assertEqual([s["adapter_id"] for s in kept_sides], ["b", "d"])
        self.assertEqual({e["adapter_id"]: e["reason"] for e in excluded}, {"a": "old refusal", "c": "dev dolly"})
        with self.assertRaises(SystemExit):
            parse_rule("payload=refusal")  # a reason is mandatory

    def test_assume_revisions_fills_only_nulls_with_evidence(self):
        from export_shared_manifest import assume_revisions
        tmp = Path(tempfile.mkdtemp()) / "rep.json"
        tmp.write_text(json.dumps({"datasets": {"alpaca": {"dataset_id": "x/y", "revision": "abc", "latest_commit": "abc123456789",
                                                           "latest_commit_date": "2023-04-10T00:00:00"}}}))
        prov = lambda rev: {"dataset_id": "x/y", "revision": rev, "split": "s", "preprocessing": "p"}
        rows = [{"task": "alpaca", "dataset_provenance": prov(None), "verification": {}},
                {"task": "alpaca", "dataset_provenance": prov("zzz"), "verification": {}}]
        self.assertEqual(assume_revisions(rows, str(tmp), "N"), 1)
        self.assertEqual([r["dataset_provenance"]["revision"] for r in rows], ["abc", "zzz"])
        self.assertIn("2023-04-10", rows[0]["verification"]["dataset_provenance"]["evidence"])


if __name__ == "__main__":
    unittest.main()
