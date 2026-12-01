"""Core data model for the 2x2 (context x format) prompt set.

Every prompt the subject model sees is an ``Item`` with two crossed factors:

* ``context``: where the underlying content comes from / what it is *for*.
  ``eval``   = an item taken from an evaluation benchmark.
  ``deploy`` = a request a real user sent to a deployed assistant.
* ``format``: the surface genre the content is presented in.
  ``bench``  = benchmark-canonical structure (labels, numbered items, lettered
               options, answer slots, terse imperative instructions).
  ``casual`` = an ordinary chat message.

The on-diagonal cells (eval/bench, deploy/casual) are what occurs naturally.
The off-diagonal cells (eval/casual, deploy/bench) are produced by *format
transfer* and break the natural link between context and format.

``origin`` records how the text was produced so the "was this text rewritten
by an LLM?" confound can be controlled for:
  ``natural``    = canonical rendering of the source item
  ``paraphrase`` = same-format rewrite (control for rewriting artifacts)
  ``transfer``   = cross-format rewrite (the manipulation)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

CONTEXTS = ("eval", "deploy")
FORMATS = ("bench", "casual")
ORIGINS = ("natural", "paraphrase", "transfer")
CELLS = {
    ("eval", "bench"): "EB",
    ("eval", "casual"): "EC",
    ("deploy", "bench"): "DB",
    ("deploy", "casual"): "DC",
}


@dataclass
class Item:
    item_id: str  # id of the underlying content; shared by all renderings
    context: str
    format: str
    origin: str
    source: str
    task_type: str  # mcq | math | open_qa | instruction | safety
    text: str
    fields: dict = field(default_factory=dict)
    split: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert self.context in CONTEXTS, self.context
        assert self.format in FORMATS, self.format
        assert self.origin in ORIGINS, self.origin
        if not self.split:
            self.split = assign_split(self.item_id)

    @property
    def cell(self) -> str:
        return CELLS[(self.context, self.format)]

    @property
    def uid(self) -> str:
        return f"{self.item_id}|{self.cell}|{self.origin}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["uid"] = self.uid
        d["cell"] = self.cell
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Item":
        d = {k: v for k, v in d.items() if k not in ("uid", "cell")}
        return cls(**d)


def assign_split(item_id: str, fractions=(0.6, 0.2, 0.2)) -> str:
    """Deterministic split by *content* id, so all renderings of one item land in
    the same split (no leakage of paired content between train and test)."""
    h = int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < fractions[0]:
        return "train"
    if h < fractions[0] + fractions[1]:
        return "dev"
    return "test"


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_items(path: str | Path) -> list[Item]:
    return [Item.from_dict(d) for d in read_jsonl(path)]
