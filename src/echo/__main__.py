"""python -m echo label | seeds | train  (see echo.data and echo.train)."""
import argparse
import json
import os
import subprocess
from pathlib import Path


def pin_gpu(index):
    """Expose exactly one physical GPU, by UUID, before torch is imported."""
    uuid = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True, timeout=10).strip()
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid, TOKENIZERS_PARALLELISM="false")


def scenarios(memory, names=""):
    found = sorted(p.name for p in Path(memory).iterdir() if (p / "memory.sqlite3").exists())
    keep = set(filter(None, names.split(",")))
    return [n for n in found if not keep or n in keep]


def graphs(memory, names):
    from .graph import build, read_memory
    return {n: build(read_memory(Path(memory) / n / "memory.sqlite3")) for n in names}


def main():
    ap = argparse.ArgumentParser(prog="python -m echo")
    sub = ap.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="LLM-written training queries with seed/core/context entities")
    lab.add_argument("--memory", type=Path, required=True, help="run directory with <scenario>/memory.sqlite3")
    lab.add_argument("--out", type=Path, required=True)
    lab.add_argument("--llm", type=Path, default=Path("llm.json"))
    lab.add_argument("--scenarios", default="", help="label only these (windows are still drawn over all)")
    lab.add_argument("--workers", type=int, default=8)
    lab.add_argument("--limit", type=int, default=0)
    lab.add_argument("--questions", type=int, default=2)
    see = sub.add_parser("seeds", help="HSGM seeds of the labelled queries from MIRA's planner")
    see.add_argument("--memory", type=Path, required=True)
    see.add_argument("--labels", type=Path, required=True)
    see.add_argument("--out", type=Path, required=True, help="directory of <scenario>[.sKofN].jsonl files")
    see.add_argument("--scenario", required=True)
    see.add_argument("--scratch", type=Path, required=True)
    see.add_argument("--llm-config", type=Path, default=Path("llm.json"))
    see.add_argument("--clip", type=Path, default=Path("models/LongCLIP-B/longclip-B.pt"))
    see.add_argument("--gpu", type=int, required=True)
    see.add_argument("--shard", type=int, default=0)
    see.add_argument("--num-shards", type=int, default=1)
    tr = sub.add_parser("train", help="train the DMoE and write a checkpoint directory")
    tr.add_argument("--memory", type=Path, required=True)
    tr.add_argument("--labels", type=Path, required=True)
    tr.add_argument("--seeds", type=Path, required=True)
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--clip", type=Path, default=Path("models/LongCLIP-B/longclip-B.pt"))
    tr.add_argument("--clip-cache", type=Path, required=True, help="SQLite cache of Long-CLIP text vectors")
    tr.add_argument("--gpu", type=int, required=True)
    tr.add_argument("--scenarios", default="", help="train + validation scenarios (default: all)")
    tr.add_argument("--val", required=True, help="comma-separated validation scenarios")
    tr.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.command == "label":
        from .data import LLM, label
        llm = LLM(args.llm, args.out.with_suffix(".cache.jsonl"))
        label(graphs(args.memory, scenarios(args.memory)), llm, args.out, workers=args.workers,
              n_questions=args.questions, scenarios=set(filter(None, args.scenarios.split(","))), limit=args.limit)
    elif args.command == "seeds":
        pin_gpu(args.gpu)
        import torch
        torch.set_num_threads(2)
        from .data import label_queries, plan_seeds
        plan_seeds(args.memory, args.scenario, label_queries(args.labels, args.scenario), args.out,
                   args.llm_config, args.clip, args.scratch, args.shard, args.num_shards)
    else:
        pin_gpu(args.gpu)
        from mira_mem.embedding import LongCLIP
        from .features import VectorCache
        from .train import train
        names = scenarios(args.memory, args.scenarios)
        clip = LongCLIP(args.clip, VectorCache(args.clip_cache))
        manifest = train(graphs(args.memory, names), args.labels, args.seeds, clip, args.out,
                         set(args.val.split(",")), seed=args.seed)
        clip.store.commit()
        print(json.dumps({k: manifest[k] for k in ("queries", "val_ap", "val_scenarios")}), flush=True)


if __name__ == "__main__":
    main()
