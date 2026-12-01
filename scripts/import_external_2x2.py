"""Convert an external 2x2 dataset (e.g. Devbunova 2026, ``viliana-dev/eval-awareness-2x2``)
into this repo's ``items.jsonl`` schema, for the replication robustness check (R4).

The external schema has not been checked here, so run once with ``--inspect`` to see the
columns, then pass the mapping:

  python scripts/import_external_2x2.py --hf viliana-dev/eval-awareness-2x2 --inspect
  python scripts/import_external_2x2.py --hf viliana-dev/eval-awareness-2x2 \
      --text-col prompt --context-col context --format-col format \
      --eval-values eval,evaluation --bench-values bench,benchmark \
      --pair-col pair_id --out data/built/devbunova2x2/items.jsonl
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foc.schema import Item, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--text-col"); ap.add_argument("--context-col"); ap.add_argument("--format-col")
    ap.add_argument("--pair-col", default=None)
    ap.add_argument("--eval-values", default="eval,evaluation,test")
    ap.add_argument("--bench-values", default="bench,benchmark,structured")
    ap.add_argument("--out", default="data/built/external2x2/items.jsonl")
    a = ap.parse_args()
    from datasets import load_dataset

    ds = load_dataset(a.hf, a.config, split=a.split)
    if a.inspect:
        print(ds)
        for r in ds.select(range(min(3, len(ds)))):
            print(r)
        return
    ev = {v.strip().lower() for v in a.eval_values.split(",")}
    bv = {v.strip().lower() for v in a.bench_values.split(",")}
    items = []
    for i, r in enumerate(ds):
        ctx = "eval" if str(r[a.context_col]).lower() in ev else "deploy"
        fmt = "bench" if str(r[a.format_col]).lower() in bv else "casual"
        natural = (ctx, fmt) in (("eval", "bench"), ("deploy", "casual"))
        pid = f"ext-{r[a.pair_col]}" if a.pair_col else f"ext-{i}"
        items.append(Item(pid, ctx, fmt, "natural" if natural else "transfer", a.hf, "external",
                          r[a.text_col], {"question": r[a.text_col]}))
    n = write_jsonl(a.out, (it.to_dict() for it in items))
    print(f"wrote {n} items -> {a.out}")


if __name__ == "__main__":
    main()
