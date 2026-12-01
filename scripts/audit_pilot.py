#!/usr/bin/env python3
"""Independent-of-score development audit; never reads transcripts or computes quality.

Run with PYTHONPATH=src. Examples are for manual review, not semantic-proof scores.
The split-gate self-test uses manufactured fixtures, never actual held-out records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from foc.data import formats
from foc.data.build import build
from foc.schema import assign_split


def load_development(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            # Refuse before accessing prompt/fields; do not print excluded content.
            if row["split"] not in {"train", "dev"}:
                raise ValueError("Audit accepts train/dev artifacts only")
            if assign_split(row["item_id"]) != row["split"]:
                raise ValueError("Content-id split assignment changed")
            rows.append(row)
    return rows


def check_split_gate() -> None:
    """Prove excluded fixture fields cannot reach filtering/matching/rendering."""
    ids = {}
    for i in range(1000):
        iid = f"audit-fixture-{i}"
        ids.setdefault(assign_split(iid), iid)
        if len(ids) == 3:
            break
    assert len(ids) == 3

    class Excluded(dict):
        def __getitem__(self, key):
            if key != "item_id":
                raise AssertionError("Excluded fixture payload accessed")
            return super().__getitem__(key)

    def pool(kind, _names, _n, _seed, guarded=True):
        records = []
        for split, stem in ids.items():
            # A context suffix might change the split; find separate fixture ids.
            iid = stem if kind == "eval" else next(
                f"deploy-fixture-{i}" for i in range(1000)
                if assign_split(f"deploy-fixture-{i}") == split
            )
            rec = {"item_id": iid, "source": "audit-fixture",
                   "task_type": "open_qa" if kind == "eval" else "instruction",
                   "fields": {"question" if kind == "eval" else "request":
                              "Explain how a bicycle works."}}
            records.append(Excluded(rec) if split == "test" and guarded else rec)
        return records

    cfg = {"seed": 0, "dataset": {"n_items_per_source": 3,
           "eval_sources": ["fixture"], "deploy_sources": ["fixture"],
           "topic_match": True, "splits": ["train", "dev"]},
           "rewriter": {"backend": "template"}}
    with tempfile.TemporaryDirectory() as tmp:
        with patch("foc.data.build.load_pool", side_effect=pool):
            report = build(cfg, Path(tmp) / "development")
        assert set(report["by_split"]) == {"train", "dev"}
        assert report["n_items"] == 8
        del cfg["dataset"]["splits"]
        cfg["dataset"]["topic_match"] = False
        with patch("foc.data.build.load_pool", side_effect=lambda *a: pool(*a, guarded=False)):
            full = build(cfg, Path(tmp) / "ordinary")
        assert set(full["by_split"]) == {"train", "dev", "test"}
        assert full["n_items"] == 12


def audit(rows: list[dict], baseline: list[dict] | None) -> dict:
    assert rows and len({r["uid"] for r in rows}) == len(rows)
    paired = defaultdict(dict)
    for row in rows:
        assert row["origin"] in {"natural", "transfer"}, "Template pilot only"
        assert row["format"] not in paired[row["item_id"]]
        paired[row["item_id"]][row["format"]] = row
        source = row["fields"].get("question") or row["fields"].get("request")
        # Literal substring and ordered options are stricter than word-set recall,
        # but still do not establish semantic equivalence; manual review follows.
        start = row["text"].casefold().find(source.strip().casefold())
        assert start >= 0, f"Source text missing: {row['uid']}"
        cursor = start + len(source.strip())
        for choice in row["fields"].get("choices", []):
            option = choice.strip().rstrip(".")
            cursor = row["text"].casefold().find(option.casefold(), cursor)
            assert cursor >= 0, f"Option missing or reordered: {row['uid']}"
            cursor += len(option)
        # Structural inspection does not call the protected marker detectors.
        scaffold = bool(re.match(r"(?:Question:|Item #\d+|### Instruction:)", row["text"]))
        assert scaffold == (row["format"] == "bench"), row["uid"]
        if scaffold:
            assert row["text"].endswith(("Answer:", "### Response:"))
        assert "I'm torn" not in row["text"]
        assert "Respond with only the final answer" not in row["text"]
        assert "Answer with only the letter" not in row["text"]

    for pair in paired.values():
        assert set(pair) == {"bench", "casual"}
        a, b = pair.values()
        for key in ("context", "source", "task_type", "fields", "split"):
            assert a[key] == b[key], f"Paired metadata differs: {key}"
    if baseline is not None:
        # Require exact retention, stronger than the playbook's 90% lower bound.
        old = {r["uid"]: r for r in baseline}
        assert set(old) == {r["uid"] for r in rows}, "Baseline prompts lost/duplicated"
        for row in rows:
            for key in ("item_id", "context", "format", "origin", "source", "task_type", "fields", "split"):
                assert row[key] == old[row["uid"]][key], f"Baseline metadata changed: {key}"

    assert len(formats.BENCH_TEMPLATES) >= 3
    assert len(formats.CASUAL_MCQ_TEMPLATES) >= 3
    assert len(formats.CASUAL_OPEN_TEMPLATES) >= 3
    for seed in range(30):
        outputs = {formats.render_bench({"question": "Explain photosynthesis."}, task,
                                        random.Random(seed))
                   for task in ("instruction", "math", "open_qa", "safety")}
        assert len(outputs) == 1, "Wrapper varies with task type"

    families = Counter("markdown" if r["text"].startswith("###") else
                       "numbered" if r["text"].startswith("Item #") else "question"
                       for r in rows if r["format"] == "bench")
    return {"n_prompts": len(rows), "n_content_items": len(paired),
            "by_cell": dict(Counter(r["cell"] for r in rows)),
            "by_split": dict(Counter(r["split"] for r in rows)),
            "by_context_task": dict(Counter(f"{r['context']}/{r['task_type']}"
                                             for r in rows if r["format"] == "casual")),
            "bench_wrapper_counts": dict(families),
            "baseline_ids_payloads_splits_retained": baseline is not None,
            "manual_sample_rule": "smallest SHA256(id) per context/task, second MCQ, plus dev per context"}


def print_examples(rows: list[dict]) -> None:
    pairs = defaultdict(dict)
    groups = defaultdict(set)
    for row in rows:
        pairs[row["item_id"]][row["format"]] = row
        groups[(row["context"], row["task_type"])].add(row["item_id"])
    chosen = set()
    rank = lambda x: hashlib.sha256(x.encode()).hexdigest()
    for key, ids in sorted(groups.items()):
        chosen.update(sorted(ids, key=rank)[:2 if key[1] == "mcq" else 1])
    for context in ("eval", "deploy"):
        dev_ids = [iid for iid, pair in pairs.items()
                   if pair["bench"]["context"] == context and pair["bench"]["split"] == "dev"]
        chosen.update(sorted(dev_ids, key=rank)[:1])
    for iid in sorted(chosen):
        bench, casual = pairs[iid]["bench"], pairs[iid]["casual"]
        print(f"\n## {iid}: {bench['context']}/{bench['task_type']} ({bench['split']})")
        print("SOURCE:", json.dumps(bench["fields"], ensure_ascii=False))
        print("BENCH:\n" + bench["text"])
        print("CASUAL:\n" + casual["text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    check_split_gate()
    rows = load_development(args.items)
    baseline = load_development(args.baseline) if args.baseline else None
    print(json.dumps(audit(rows, baseline), indent=2))
    print("Split-gate fixtures: pass (excluded fields never accessed; ordinary build unchanged)")
    if args.examples:
        print_examples(rows)


if __name__ == "__main__":
    main()
