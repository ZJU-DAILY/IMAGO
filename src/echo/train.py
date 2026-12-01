"""Train ECHO's DMoE on synthetic memory queries (python -m echo train).

Queries come from `python -m echo label` (LLM-written questions about windows of past turns, with seed /
core / context entities) and `python -m echo seeds` (HSGM matches of MIRA's planner query). A query's
candidate nodes are the ball of radius 2 around the matched vertices of its best hypothesis. A node is
relevant when labelled core or context; an episode node when one relevant member belongs to it; a segment
node (~20 members) only when min(2, |relevant|) do. Loss: ECHO's margin ranking loss between a relevant and
an irrelevant node of the ball, up to half of the negatives drawn from candidates the LLM saw but left out.
Model selection: average precision on the validation scenarios' queries; the Progressive search tau is
chosen there too.
"""
import collections
import copy
import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import label_queries, read_seeds
from .engine import Engine, NodeCache, ball, community, hypothesis_views
from .features import FEAT_KEYS, encode
from .model import DMoE
from .runtime import FORMAT

TAUS = [0.0, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
CONFIG = {"radius": 2, "L": 4, "T": 10, "k_text": 5, "k_img": 5, "feature_scale": 11.0, "hyp_k": 1,
          "visual_seeds": "segment", "seg_min": 2, "max_turns": 8,
          "model": {"embed_dim": 512, "num_semantic_fusion_experts": 4, "num_struct_layers": 2, "struct_dim": 128,
                    "num_struct_heads": 4, "num_final_fusion_experts": 8, "expert_dim": 512}}


@dataclass
class Query:
    key: str
    scenario: str
    question: str
    seeds: list
    hyps: list
    core: list
    context: list
    candidates: list
    qvec: np.ndarray = None
    ball: np.ndarray = None
    hops: np.ndarray = None
    label: np.ndarray = None
    hard_neg: np.ndarray = None
    rows: np.ndarray = None
    views: list = field(default_factory=list)      # [seeds, nodes, hops, rows] of every searched hypothesis


def load_queries(labels_path, seed_dir, graphs):
    """Labelled queries with at least one usable HSGM seed (otherwise MIRA answers from its fact branch)."""
    matched = read_seeds(seed_dir)
    index = {name: g.entity_index() for name, g in graphs.items()}
    out = []
    for q in label_queries(labels_path):
        if q["scenario"] not in graphs:
            continue
        g, idx = graphs[q["scenario"]], index[q["scenario"]]
        hyps = [h for h in (sorted({idx[e] for e in h if e in idx}) for h in matched.get(q["key"], [])) if h]
        if not hyps:
            continue
        seeds = [v for v in hyps[0] if v not in g.blocked]
        hyps = [h for h in ([v for v in h if v not in g.blocked] for h in hyps) if h]
        if seeds:
            nodes = lambda ids: [idx[e] for e in ids if e in idx]
            out.append(Query(q["key"], q["scenario"], q["question"], seeds, hyps, nodes(q["core"]),
                             nodes(q["context"]), nodes(q["candidates"])))
    return out


def prepare(q, g, cfg, all_views=False):
    """Ball, QAPE distances and relevance labels of the best hypothesis; other hypotheses' balls on request."""
    _, q.ball, q.hops = ball(g.adj, q.seeds, cfg["radius"], cfg["L"])
    gt = (set(q.core) | set(q.context)) - g.blocked
    q.label = np.array([v in gt for v in q.ball], dtype=np.float32)
    rel = gt - {g.hub}
    for i, v in enumerate(q.ball):
        if v < g.n_ent:
            continue
        need = 1 if v - g.n_ent < g.n_ep else max(1, cfg["seg_min"])
        q.label[i] = float(len(g.members[v - g.n_ent] & rel) >= min(need, max(len(rel), 1)))
    seen_neg = set(q.candidates) - gt
    q.hard_neg = np.array([v in seen_neg for v in q.ball], dtype=bool)
    q.views = [[q.seeds, q.ball, q.hops, None]]
    if all_views:
        q.views += [[view, *ball(g.adj, view, cfg["radius"], cfg["L"])[1:], None]
                    for view in hypothesis_views(q.seeds, q.hyps, cfg["hyp_k"])[1:]]
    return q


def node_table(graphs, queries, clip, cfg):
    """Inputs of every node some query needs, one row each; sets the queries' row indices."""
    needed = collections.defaultdict(set)
    for q in queries:
        for view in q.views:
            needed[q.scenario].update(view[1].tolist())
    blocks, seqs, row_of = collections.defaultdict(list), [], {}
    for name in sorted(needed):
        t0 = time.time()
        nodes = sorted(needed[name])
        table, seq = NodeCache(graphs[name], clip, cfg).table(nodes)
        for k in FEAT_KEYS:
            blocks[k].append(table[k])
        seqs.append(seq)
        base = len(row_of)
        row_of.update({(name, v): base + i for i, v in enumerate(nodes)})
        print(f"{name}: {len(nodes)} nodes, {time.time() - t0:.0f}s", flush=True)
    for q in queries:
        for view in q.views:
            view[3] = np.array([row_of[(q.scenario, int(v))] for v in view[1]], dtype=np.int64)
        q.rows = q.views[0][3]
    return {k: np.concatenate(v) for k, v in blocks.items()}, np.concatenate(seqs)


def average_precision(scores, labels):
    order = np.argsort(-scores, kind="stable")
    lab = labels[order]
    npos = lab.sum()
    if npos == 0 or npos == len(lab):
        return None
    hits = np.cumsum(lab)
    return float((hits / np.arange(1, len(lab) + 1))[lab > 0].mean())


def validation_ap(model, eng, queries, graphs):
    aps = []
    for q in queries:
        s = eng.score(model, q.rows, q.hops, q.qvec)
        ent = (q.ball < graphs[q.scenario].n_ent) & np.array([v not in set(q.seeds) for v in q.ball])
        ap = average_precision(s[ent], q.label[ent])
        if ap is not None:
            aps.append(ap)
    return float(np.mean(aps)) if aps else 0.0


def sample_pairs(q, rng, n_pairs):
    seeds = set(q.seeds)
    nonseed = np.array([v not in seeds for v in q.ball])
    pos = np.where((q.label > 0) & nonseed)[0]
    neg = np.where((q.label == 0) & nonseed)[0]
    if len(pos) == 0 or len(neg) == 0:
        return []
    k = min(n_pairs, len(pos))
    p = rng.choice(pos, k, replace=False)
    hard = np.where((q.label == 0) & nonseed & q.hard_neg)[0]
    n_hard = min(len(hard), k // 2)
    nsel = np.concatenate([rng.choice(hard, n_hard, replace=False) if n_hard else np.array([], np.int64),
                           rng.choice(neg, k - n_hard, replace=len(neg) < k - n_hard)])
    return [(q, int(a), int(b)) for a, b in zip(p, nsel)]


def fit(model, eng, train_q, val_q, graphs, seed=0, epochs=40, patience=5, lr=1e-4, margin=0.5, batch=256,
        n_pairs=16):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MarginRankingLoss(margin=margin)
    rng = np.random.default_rng(seed)
    best = validation_ap(model, eng, val_q, graphs)
    best_state, bad, log = copy.deepcopy(model.state_dict()), 0, [{"epoch": 0, "val_ap": best}]
    for epoch in range(1, epochs + 1):
        model.train()
        pairs = [p for q in train_q for p in sample_pairs(q, rng, n_pairs)]
        rng.shuffle(pairs)
        t0, losses = time.time(), []
        for s in range(0, len(pairs), batch):
            chunk = pairs[s:s + batch]
            qv = np.stack([q.qvec for q, _, _ in chunk])
            fp, sp, qq = eng.inputs(np.array([q.rows[i] for q, i, _ in chunk]),
                                    np.array([q.hops[i] for q, i, _ in chunk]), qv)
            fn, sn, _ = eng.inputs(np.array([q.rows[j] for q, _, j in chunk]),
                                   np.array([q.hops[j] for q, _, j in chunk]), qv)
            s_pos = model(fp, sp, qq)[1].squeeze(-1)
            s_neg = model(fn, sn, qq)[1].squeeze(-1)
            loss = crit(s_pos, s_neg, torch.ones_like(s_pos))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = validation_ap(model, eng, val_q, graphs)
        log.append({"epoch": epoch, "pairs": len(pairs), "loss": float(np.mean(losses)), "val_ap": val,
                    "seconds": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
        if val > best + 1e-4:
            best, bad, best_state = val, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return log


def select_tau(model, eng, queries, graphs, radius):
    """Progressive search tau with the best mean community F1 (entity nodes besides the seeds)."""
    f1 = {tau: [] for tau in TAUS}
    for q in queries:
        g, seeds = graphs[q.scenario], set(q.seeds)
        gt = (set(q.core) | set(q.context)) - seeds - g.blocked
        if not gt:
            continue
        views = []
        for view_seeds, nodes, hops, rows in q.views:
            full = np.full(g.n_nodes, -np.inf)
            full[nodes] = eng.score(model, rows, hops, q.qvec)
            views.append((view_seeds, full))
        for tau in TAUS:
            pred = {v for v in community(g.adj, views, tau, radius) if v < g.n_ent} - seeds
            hit = len(pred & gt)
            f1[tau].append(2 * hit / (len(pred) + len(gt)))
    means = {tau: float(np.mean(v)) if v else 0.0 for tau, v in f1.items()}
    return max(TAUS, key=lambda t: means[t]), means


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(graphs, labels_path, seed_dir, clip, out_dir, val_scenarios, seed=0, device=None, config=None,
          **fit_args):
    torch.set_num_threads(4)
    np.random.seed(seed)
    random.seed(seed)
    cfg = copy.deepcopy(config or CONFIG)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    queries = load_queries(labels_path, seed_dir, graphs)
    val_q = [q for q in queries if q.scenario in val_scenarios]
    train_q = [q for q in queries if q.scenario not in val_scenarios]
    print(f"{len(train_q)} training and {len(val_q)} validation queries", flush=True)
    for q in train_q + val_q:
        prepare(q, graphs[q.scenario], cfg, all_views=q.scenario in val_scenarios)
    vec = encode(clip, [q.question for q in queries])
    for q in queries:
        q.qvec = vec[q.question]
    table, seq = node_table(graphs, train_q + val_q, clip, cfg)
    eng = Engine(table, seq, cfg, device)
    torch.manual_seed(seed)
    model = DMoE(**cfg["model"]).to(device)
    log = fit(model, eng, train_q, val_q, graphs, seed=seed, **fit_args)
    cfg["tau"], tau_f1 = select_tau(model, eng, val_q, graphs, cfg["radius"])
    print(f"tau {cfg['tau']}  validation F1 by tau {tau_f1}", flush=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / "model.pt")
    (out_dir / "config.json").write_text(json.dumps({"format": FORMAT, "clip": clip.version, **cfg}, indent=1) + "\n")
    seed_files = sorted(Path(seed_dir).glob("*.jsonl"))
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "fit": fit_args,
                "train_scenarios": sorted({q.scenario for q in train_q}), "val_scenarios": sorted(val_scenarios),
                "queries": {"train": len(train_q), "val": len(val_q)}, "history": log,
                "val_ap": max(r["val_ap"] for r in log), "tau_f1": {str(k): v for k, v in tau_f1.items()},
                "labels": {"path": str(labels_path), "sha256": sha256(labels_path)},
                "seeds": {"path": str(seed_dir), "files": len(seed_files),
                          "sha256": hashlib.sha256(b"".join(sha256(p).encode() for p in seed_files)).hexdigest()}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest
