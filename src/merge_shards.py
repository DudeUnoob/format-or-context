"""Merge transcripts.shardK.jsonl / acts.shardK.npz into transcripts.jsonl / acts.npz."""
import glob, json, os, re, sys
import numpy as np


def merge(res_dir):
    tfiles = sorted(glob.glob(os.path.join(res_dir, "transcripts.shard*.jsonl")),
                    key=lambda p: int(re.search(r"shard(\d+)", p).group(1)))
    if not tfiles:
        return
    rows, arrs = [], []
    for tf in tfiles:
        k = re.search(r"shard(\d+)", tf).group(1)
        rows += [json.loads(l) for l in open(tf, encoding="utf-8")]
        arrs.append(dict(np.load(os.path.join(res_dir, f"acts.shard{k}.npz"))))
    out = {"layers": arrs[0]["layers"]}
    for key in arrs[0]:
        if key.startswith("main_"):
            out[key] = np.concatenate([a[key] for a in arrs])
        elif key.startswith("belief_"):
            out[key] = arrs[0][key]
    with open(os.path.join(res_dir, "transcripts.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.savez_compressed(os.path.join(res_dir, "acts.npz"), **out)
    print(f"merged {len(tfiles)} shards, {len(rows)} transcripts -> {res_dir}")


if __name__ == "__main__":
    merge(sys.argv[1])
