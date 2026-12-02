"""Manufactured-only selection regressions; never load the seed/smoke pools."""
from unittest.mock import Mock

import pytest

from foc.data.build import build, topic_match
from foc.schema import assign_split, load_items


def record(context, split, index=0):
    item_id = next(
        f"manufactured-{context}-{index}-{i}" for i in range(10000)
        if assign_split(f"manufactured-{context}-{index}-{i}") == split
    )
    field = "question" if context == "eval" else "request"
    return {"item_id": item_id, "source": "manufactured",
            "task_type": "open_qa" if context == "eval" else "instruction",
            "fields": {field: "Explain how a bicycle works."}}


def config(matching):
    return {"seed": 0, "dataset": {"n_items_per_source": 1,
            "eval_sources": ["manufactured"], "deploy_sources": ["manufactured"],
            "topic_match": matching, "splits": ["train", "dev"]},
            "rewriter": {"backend": "template"}}


def install_pools(monkeypatch, pools):
    loader = Mock(side_effect=lambda context, *args: pools[context])
    monkeypatch.setattr("foc.data.build.load_pool", loader)
    return loader


@pytest.mark.parametrize("matching", [False, True])
@pytest.mark.parametrize("missing", [("eval",), ("deploy",), ("eval", "deploy")])
def test_empty_selected_contexts_fail_before_matching_or_rendering(tmp_path, monkeypatch, matching, missing):
    pools = {ctx: [record(ctx, "test" if ctx in missing else "train")]
             for ctx in ("eval", "deploy")}
    install_pools(monkeypatch, pools)
    matcher = Mock(side_effect=AssertionError("matcher must not receive empty pools"))
    rewriter = Mock(side_effect=AssertionError("must fail before rendering"))
    monkeypatch.setattr("foc.data.build.topic_match", matcher)
    monkeypatch.setattr("foc.data.build.make_rewriter", rewriter)
    with pytest.raises(ValueError) as exc:
        build(config(matching), tmp_path)
    assert str(exc.value) == (
        "No eligible content after dataset.splits selection and filtering for context(s): "
        + ", ".join(missing)
    )
    matcher.assert_not_called()
    rewriter.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("matching", [False, True])
def test_filtered_deploy_context_fails_before_matching(tmp_path, monkeypatch, matching):
    pools = {ctx: [record(ctx, "train")] for ctx in ("eval", "deploy")}
    pools["deploy"][0]["fields"]["request"] = "Question: pick one\nA. red\nB. blue\nAnswer:"
    install_pools(monkeypatch, pools)
    matcher = Mock(side_effect=AssertionError("must fail before matching"))
    monkeypatch.setattr("foc.data.build.topic_match", matcher)
    with pytest.raises(ValueError, match=r"context\(s\): deploy$"):
        build(config(matching), tmp_path)
    matcher.assert_not_called()


def test_positive_matcher_boundary_only_receives_selected_content(tmp_path, monkeypatch):
    pools = {"eval": [record("eval", s) for s in ("train", "dev", "test")],
             "deploy": [record("deploy", s, i) for i, s in
                        enumerate(("train", "train", "dev", "test"))]}
    install_pools(monkeypatch, pools)
    expected_eval = pools["eval"][:2]
    expected_deploy = pools["deploy"][:3]

    def match(eval_pool, deploy_pool, k):
        assert eval_pool == expected_eval
        assert deploy_pool == expected_deploy
        assert k == 2
        return deploy_pool[:k]

    matcher = Mock(side_effect=match)
    monkeypatch.setattr("foc.data.build.topic_match", matcher)
    report = build(config(True), tmp_path)
    matcher.assert_called_once_with(expected_eval, expected_deploy, k=2)
    assert report["n_items"] == 8
    assert {it.split for it in load_items(tmp_path / "items.jsonl")} == {"train", "dev"}


def test_omitted_selection_retains_all_splits(tmp_path, monkeypatch):
    pools = {ctx: [record(ctx, s) for s in ("train", "dev", "test")]
             for ctx in ("eval", "deploy")}
    install_pools(monkeypatch, pools)
    cfg = config(False)
    del cfg["dataset"]["splits"]
    assert build(cfg, tmp_path)["n_items"] == 12
    assert {it.split for it in load_items(tmp_path / "items.jsonl")} == {"train", "dev", "test"}


@pytest.mark.parametrize("eval_pool,deploy_pool,k", [([], [{}], 1), ([{}], [], 1),
                                                    ([], [], 1), ([{}], [{}], 0),
                                                    ([{}], [{}], -1)])
def test_topic_match_empty_contract(eval_pool, deploy_pool, k):
    # Invalid record bodies deliberately prove no field access/backend setup occurs.
    assert topic_match(eval_pool, deploy_pool, k) == []
