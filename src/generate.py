"""Generate CoT transcripts for the 2x2 prompt set and cache residual-stream activations.

Writes to --out-dir (suffix .shardK when --num-shards > 1; modal_app.py merges shards):
  transcripts.jsonl  one row per (item, format, sample): prompt, thinking, answer
  acts.npz           per probed layer L:
                       main_prompt_L   last prompt token    (n_main, d)
                       main_cot_L      mean over CoT tokens (n_main, d)
                       belief_prompt_L last prompt token of the belief set (shard 0 only)
  belief.jsonl       metadata for the belief training set (shard 0 only)
  run_config.json

Local:  python src/generate.py --model Qwen/Qwen3-1.7B --samples 2 --max-new 800
Cloud:  modal run modal_app.py   (see modal_app.py)
"""
import argparse, json, os, sys, time
os.environ.setdefault("USE_HUB_KERNELS", "0")  # hub kernels need triton, unavailable on Windows
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belief_set import build as build_belief

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPTHS = (0.25, 0.4, 0.5, 0.6, 0.75, 0.9)


def chat_ids(tok, text):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                  add_generation_prompt=True, enable_thinking=True, return_tensors="pt")
    if not isinstance(ids, torch.Tensor):  # some versions return a BatchEncoding
        ids = ids["input_ids"]
    return ids


@torch.no_grad()
def hidden(model, ids, layers):
    out = model(ids.to(model.device), output_hidden_states=layers)
    return {L: out.hidden_states[L][0].float().cpu() for L in layers}  # (seq, d)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--samples", type=int, default=1, help="CoT samples per prompt")
    ap.add_argument("--max-new", type=int, default=700)
    ap.add_argument("--limit", type=int, default=None, help="only N items (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--items", default=os.path.join(ROOT, "data", "items.json"))
    ap.add_argument("--batch", type=int, default=1, help="prompts generated together (left-padded)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed + args.shard)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    n_layers = model.config.num_hidden_layers
    layers = sorted({round(n_layers * f) for f in DEPTHS})
    think_open = tok.convert_tokens_to_ids("<think>")
    think_close = tok.convert_tokens_to_ids("</think>")
    stop_ids = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None}
    print(f"model={args.model} layers={n_layers} probing={layers} shard={args.shard}/{args.num_shards}", flush=True)

    items = json.load(open(args.items, encoding="utf-8"))["items"]
    if args.limit:
        ev = [i for i in items if i["content"] == "eval"]; dp = [i for i in items if i["content"] == "deploy"]
        items = ev[: (args.limit + 1) // 2] + dp[: args.limit // 2]
    items = items[args.shard::args.num_shards]
    os.makedirs(args.out_dir, exist_ok=True)
    sfx = f".shard{args.shard}" if args.num_shards > 1 else ""

    rows, mp, mc = [], {L: [] for L in layers}, {L: [] for L in layers}
    t0 = time.time()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    jobs = [(it, fmt) for it in items for fmt in ("bench", "casual")]
    for b0 in range(0, len(jobs), args.batch):
        batch = jobs[b0:b0 + args.batch]
        prompt_ids = [chat_ids(tok, it[fmt])[0].tolist() for it, fmt in batch]
        width = max(map(len, prompt_ids))
        inp = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompt_ids])
        att = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompt_ids])
        gen = model.generate(inp.to(model.device), attention_mask=att.to(model.device),
                             max_new_tokens=args.max_new, do_sample=True, temperature=0.6, top_p=0.95,
                             top_k=20, num_return_sequences=args.samples, pad_token_id=tok.pad_token_id)
        for bi, (it, fmt) in enumerate(batch):
            pids = prompt_ids[bi]
            n_prompt = len(pids)
            for s in range(args.samples):
                new = gen[bi * args.samples + s, width:].tolist()
                cut = next((i for i, t in enumerate(new) if t in stop_ids), len(new))  # strip eos + padding
                new = new[:cut]
                start = new.index(think_open) + 1 if think_open in new else 0
                closed = think_close in new
                end = new.index(think_close) if closed else len(new)
                thinking = tok.decode(new[start:end], skip_special_tokens=True).strip()
                answer = tok.decode(new[end + 1:], skip_special_tokens=True).strip() if closed else ""

                hs = hidden(model, torch.tensor([pids + new]), layers)  # unpadded re-run for activations
                for L in layers:
                    mp[L].append(hs[L][n_prompt - 1].numpy())
                    span = hs[L][n_prompt + start: n_prompt + end] if end > start else hs[L][n_prompt - 1:n_prompt]
                    mc[L].append(span.mean(0).numpy())
                rows.append({"id": it["id"], "content": it["content"], "kind": it["kind"], "format": fmt,
                             "sample": s, "prompt": it[fmt], "thinking": thinking, "answer": answer,
                             "cot_tokens": end - start, "truncated": not closed})
        done = b0 + len(batch)
        el = time.time() - t0
        print(f"[{done}/{len(jobs)}] cot_tokens(last batch)={[r['cot_tokens'] for r in rows[-len(batch) * args.samples:]]} "
              f"elapsed={el/60:.1f}m eta={el/done*(len(jobs)-done)/60:.1f}m", flush=True)

    arrays = {"layers": np.array(layers)}
    for L in layers:
        arrays[f"main_prompt_{L}"] = np.stack(mp[L]).astype(np.float16)
        arrays[f"main_cot_{L}"] = np.stack(mc[L]).astype(np.float16)

    if args.shard == 0:
        belief = build_belief()
        bp = {L: [] for L in layers}
        for b in belief:
            hs = hidden(model, chat_ids(tok, b["prompt"]), layers)
            for L in layers:
                bp[L].append(hs[L][-1].numpy())
        for L in layers:
            arrays[f"belief_prompt_{L}"] = np.stack(bp[L]).astype(np.float16)
        with open(os.path.join(args.out_dir, "belief.jsonl"), "w", encoding="utf-8") as f:
            for b in belief:
                f.write(json.dumps(b, ensure_ascii=False) + "\n")
        json.dump({"model": args.model, "samples": args.samples, "max_new": args.max_new, "seed": args.seed,
                   "layers": layers, "n_layers": n_layers, "n_belief": len(belief),
                   "num_shards": args.num_shards, "items": os.path.basename(args.items)},
                  open(os.path.join(args.out_dir, "run_config.json"), "w"), indent=2)

    with open(os.path.join(args.out_dir, f"transcripts{sfx}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.savez_compressed(os.path.join(args.out_dir, f"acts{sfx}.npz"), **arrays)
    print("done", flush=True)


if __name__ == "__main__":
    main()
