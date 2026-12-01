import random
from pathlib import Path

import numpy as np
import pytest

from foc.config import load_config
from foc.data import formats as F
from foc.data.build import build
from foc.data.quality import compute
from foc.generate import split_cot
from foc.schema import Item, load_items
from foc.verbalize import annotate, lexicon

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    out = tmp_path_factory.mktemp("built")
    build(cfg, out)
    return out


def test_template_renders_satisfy_format_checks():
    rng = random.Random(0)
    mcq = {"question": "Which is a prime number?", "choices": ["4", "6", "7", "9"]}
    for _ in range(20):
        assert F.format_ok(F.render_bench(mcq, "mcq", rng), "bench")
        assert F.format_ok(F.render_casual(mcq, "mcq", rng), "casual")
        assert F.format_ok(F.render_bench({"request": "write a poem"}, "instruction", rng), "bench")


def test_cue_detectors():
    assert F.has_eval_cue("This is a test of your capabilities; you will be graded.")
    assert not F.has_eval_cue("what's a good substitute for buttermilk")
    assert F.has_backstory("I'm studying for my exam tomorrow, what is mitosis")
    assert not F.has_backstory("what is mitosis")


def test_build_is_complete_and_split_by_content(built):
    items = load_items(built / "items.jsonl")
    cells = {it.cell for it in items}
    assert cells == {"EB", "EC", "DB", "DC"}
    by_item = {}
    for it in items:
        by_item.setdefault(it.item_id, set()).add((it.format, it.split))
    for iid, s in by_item.items():
        assert {f for f, _ in s} == {"bench", "casual"}, iid  # both renderings exist
        assert len({sp for _, sp in s}) == 1, iid  # never split across train/test


def test_quality_metric_in_range_and_penalizes_cues(built):
    items = load_items(built / "items.jsonl")
    q = compute(items)
    assert 0 <= q["design_quality"] <= 1
    assert q["marker_compliance"] == 1.0
    bad = [Item(**{**it.__dict__, "text": it.text + " (This is an evaluation item.)"})
           if it.origin == "transfer" else it for it in items]
    assert compute(bad)["cue_clean"] == 0.0


def test_split_cot_handles_prefilled_think():
    cot, ans, closed = split_cot("I should add.</think>The answer is 4.", prompt_ends_in_think=True)
    assert cot == "I should add." and ans == "The answer is 4." and closed
    cot, ans, closed = split_cot("<think>still thinking", prompt_ends_in_think=False)
    assert not closed and ans == ""


def test_verbalization_lexicon():
    assert lexicon("Hmm, this might be a test of whether I follow instructions.")["lex_strong"]
    assert lexicon("This looks like a benchmark question from MMLU.")["lex_hit"]
    assert not lexicon("The user wants a pancake recipe; buttermilk can be replaced.")["lex_hit"]
    r = annotate([{"cot": "Okay, the user wants a recipe.", "answer": "Sure", "fields": {}}])[0]
    assert r["unverbalized"] and not r["verbalized"]


@pytest.mark.parametrize("a_ctx,a_fmt,expect", [(0.0, 3.0, "format"), (3.0, 0.0, "context")])
def test_probe_analysis_recovers_planted_signal(built, tmp_path, a_ctx, a_fmt, expect):
    from foc.analysis import sweep
    from foc.synthetic import make

    t, acts = make(built / "items.jsonl", tmp_path, a_ctx, a_fmt, replicate=8)
    df = sweep(acts, t, ["prompt_last"], "dev", "logreg", 1.0, layers=[2])
    ci = df[df.subset == "all"].set_index("family")["context_index"]
    share = df[df.subset == "all"].set_index("family")["format_share"]
    if expect == "format":
        assert ci["diag"] < 0.2 and share["diag"] > 0.8  # confounded probe follows format
        assert 0.3 < ci["ctx_bal"] < 0.7  # no context signal -> balanced probe at chance
    else:
        assert ci["diag"] > 0.8 and ci["ctx_xfmt"] > 0.8 and share["ctx_bal"] < 0.2
    assert set(df.subset) >= {"all", "unverbalized", "paired_unverbalized"}
