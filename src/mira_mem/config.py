from dataclasses import asdict, dataclass
import os
import subprocess
import sys


@dataclass
class Settings:
    cache_tokens: int = 400
    topic_threshold: float = 0.50
    topic_window: int = 2
    entity_threshold: float = 0.95
    relation_threshold: float = 0.97
    sam_score: float = 0.50
    dedup_iou: float = 0.90
    containment: float = 0.90
    parent_area_ratio: float = 1.10
    # Retrieval top-k values: matched query-graph hypotheses (also the entity-similarity fallback
    # when matching finds nothing), PPR facts, distinct images, and ECHO background turns.
    fact_k: int = 5
    visual_k: int = 5
    match_k: int = 5
    echo_max_turns: int = 5
    # Planner-requested time focus multiplies PPR transitions by exp(+/- recency_weight * position),
    # position being an edge's time within the span of the dialogue (0 = first session, 1 = last).
    recency_weight: float = 2.0
    match_tau: float = 0.2
    # Legacy settings accepted for existing stores; native exact HSGM ignores both.
    match_candidates: int | None = None
    match_node_budget: int | None = None
    ppr_alpha: float = 0.15
    ppr_tau: float = 0.10
    ppr_beta: float = 0.10
    # Retrieval-time switch: provenance edges in the fact PPR graph.
    ppr_prov_weight: float = 0.5
    # Answers use factual retrieval plus ECHO background. Construction never runs ECHO, so this
    # retrieval-time switch is not part of a memory's construction settings.
    echo_enabled: bool = False
    enable_thinking: bool = False
    text_embedding_model: str = "qwen3.7-text-embedding"
    text_embedding_dim: int = 1024
    # "split": text API + Long-CLIP-B; "qwen3-vl": one Qwen3-VL embedding space for text and images.
    embedding_backend: str = "split"
    vl_embedding_model: str = "models/Qwen3-VL-Embedding-8B"
    vl_embedding_batch: int = 4

    def __post_init__(self):
        if self.cache_tokens <= 0:
            raise ValueError("Cache flush threshold must be positive.")

    def to_dict(self):
        return asdict(self)

    def construction(self):
        # Retrieval-time parameters may change for an existing memory (for example re-answering a
        # frozen benchmark memory with other top-k values); they never alter its stored graph.
        retrieval = {"echo_enabled", "match_tau", "ppr_prov_weight", "fact_k", "visual_k", "match_k",
                     "echo_max_turns", "match_candidates", "match_node_budget",
                     "recency_weight"}
        return {k: v for k, v in asdict(self).items() if k not in retrieval}


def idle_gpu(min_free_mib: int = 12000) -> int:
    """The physical GPU with the lowest utilization, then most free memory, that can hold SAM3 + Long-CLIP."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10).strip().splitlines()
    gpus = [tuple(int(x) for x in row.split(",")) for row in rows]
    usable = [g for g in gpus if g[1] >= min_free_mib]
    if not usable:
        raise RuntimeError(f"No GPU has {min_free_mib} MiB free.")
    return min(usable, key=lambda g: (g[2], -g[1], g[0]))[0]


def select_gpu(index: int | None = None) -> dict:
    """Resolve the physical nvidia-smi index BEFORE importing torch; None picks an idle GPU."""
    if "torch" in sys.modules:
        raise RuntimeError("GPU isolation must precede torch imports.")
    if index is None:
        index = idle_gpu()
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    if not uuid.startswith("GPU-") or "\n" in uuid:
        raise RuntimeError("Cannot resolve the authorized GPU.")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return {"physical_index": index, "uuid": uuid, "torch_device": "cuda:0"}

