"""Interface between MIRA-MEM's models and Omni-SimpleMem (third_party/SimpleMem, a pinned submodule).

The submodule stays unmodified. Omni-SimpleMem builds its own encoders and API clients inside its classes;
`install()` routes those entry points to MIRA-MEM's models, so both systems run with one setting:
  text embeddings   MIRA's API model (Settings.text_embedding_model, 1024-d), via mira_mem.text_embedding
  image embeddings  MIRA's Long-CLIP-B (512-d), through mira_mem.embedding (same preprocessing and cache)
  chat models       the llm.json model through its OpenAI-compatible endpoint, with MIRA's thinking setting
Memory settings are Omni-SimpleMem's own Mem-Gallery configuration; every retrieval returns at most TOP_K items.
"""
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OMNI_SOURCE = ROOT / "third_party/SimpleMem/OmniSimpleMem"
from .retrieval_limits import TOP_K
_ORIGINALS = {}
_OPENING = threading.Lock()

OPEN_SYSTEM = (
    "You are a helpful assistant with access to the user's memory. "
    "Answer the question based on the provided context and images. "
    "This is an open-ended planning or advice request: give a substantial, actionable answer "
    "rather than a short phrase. Use information supported by the memory context; "
    "general suggestions are allowed if clearly presented as suggestions."
)


def ensure_importable():
    """Use the pinned submodule in place when Omni-SimpleMem is not installed."""
    try:
        import omni_memory  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(OMNI_SOURCE))
        import omni_memory  # noqa: F401


class VectorCache:
    """The vector / save_vector / log_call store MIRA's encoders cache into; usable from any thread."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("CREATE TABLE IF NOT EXISTS vectors(key TEXT PRIMARY KEY, data BLOB NOT NULL)")
            self.db.commit()

    def vector(self, key):
        with self.lock:
            row = self.db.execute("SELECT data FROM vectors WHERE key=?", (key,)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32).copy() if row else None

    def save_vector(self, key, vector):
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO vectors VALUES (?,?)",
                            (key, np.asarray(vector, dtype=np.float32).tobytes()))
            self.db.commit()

    def log_call(self, data):
        """MIRA memories keep a call log; Omni-SimpleMem memories have none."""


class MiraModels:
    """MIRA-MEM's text and image encoders, shared by every Omni-SimpleMem memory of a process."""

    def __init__(self, text_encoder, clip):
        self.text_encoder, self.clip = text_encoder, clip

    @classmethod
    def load(cls, cache_path, llm_config=ROOT / "llm.json", clip=None, device="cuda:0"):
        from mira_mem.config import Settings
        from mira_mem.text_embedding import TextEmbedding
        settings, cache = Settings(), VectorCache(cache_path)
        text = TextEmbedding(llm_config, cache, settings.text_embedding_model, settings.text_embedding_dim)
        if clip is None:
            from mira_mem.embedding import LongCLIP
            clip = LongCLIP(ROOT / "models/LongCLIP-B/longclip-B.pt", cache, device=device)
        return cls(text, clip)

    @property
    def text_dim(self):
        return self.text_encoder.dim

    @property
    def image_dim(self):
        return self.clip.dim

    def texts(self, texts):
        """Unit vectors as lists; an empty text gets [], Omni-SimpleMem's value for a failed embedding."""
        values = [(t or "")[:8000] for t in texts]         # Omni-SimpleMem's own input limit
        filled = [i for i, t in enumerate(values) if t.strip()]
        out = [[] for _ in values]
        if filled:
            for i, vector in zip(filled, self.text_encoder.text([values[i] for i in filled])):
                out[i] = vector.tolist()
        return out

    def images(self, images):
        """Long-CLIP unit vectors through MIRA's path-based encoder: its preprocessing and its cache keys."""
        from omni_memory.utils.openvision_clip import to_pil_image
        out = []
        for image in images:
            if isinstance(image, (str, Path)):
                out.append(self.clip.image([str(image)])[0])
                continue
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "image.png"
                to_pil_image(image).convert("RGB").save(path)
                out.append(self.clip.image([str(path)])[0])
        return [np.asarray(v, dtype=np.float32) for v in out]


def api_root(base_url):
    """llm.json may name the chat endpoint; the OpenAI SDK wants the API root."""
    parts = urlsplit(base_url.strip().rstrip("/"))
    path = parts.path.rstrip("/")
    for suffix in ("/chat/completions", "/embeddings"):
        if path.endswith(suffix):
            path = path[:-len(suffix)]
    return urlunsplit((parts.scheme, parts.netloc, path or "/v1", parts.query, ""))


def omni_config(models, llm_config=ROOT / "llm.json"):
    """Omni-SimpleMem's Mem-Gallery configuration with MIRA-MEM's models."""
    import yaml
    ensure_importable()
    from omni_memory.core.config import OmniMemoryConfig
    config = OmniMemoryConfig.from_dict(yaml.safe_load((OMNI_SOURCE / "configs/memgallery_config.yaml").read_text()))
    cfg = json.loads(Path(llm_config).read_text(encoding="utf-8-sig"))
    config.llm.api_base_url, config.llm.api_key = api_root(cfg["base-url"]), cfg["api-key"].strip()
    config.set_unified_model(cfg["model"].strip())
    config.embedding.model_name = models.text_encoder.model
    config.embedding.embedding_dim = models.text_dim
    config.embedding.visual_embedding_model = config.entropy_trigger.visual_model_name = models.clip.version
    config.embedding.visual_embedding_dim = models.image_dim
    config.retrieval.default_top_k = config.retrieval.max_expanded_items = TOP_K
    return config


def install(models, thinking=None):
    """Route Omni-SimpleMem's encoders and chat requests to MIRA-MEM's models (process-wide)."""
    ensure_importable()
    from openai.resources.chat.completions import Completions
    from omni_memory.knowledge.graph_retriever import GraphRetriever
    from omni_memory.parametric.parametric_store import ParametricMemoryStore
    from omni_memory.processors.image_processor import ImageProcessor
    from omni_memory.retrieval.bm25_store import BM25Store
    from omni_memory.retrieval.query_processor import QueryProcessor
    from omni_memory.triggers.visual_trigger import VisualEntropyTrigger
    from omni_memory.utils.embedding import EmbeddingService
    from mira_mem.config import Settings
    thinking = Settings().enable_thinking if thinking is None else thinking
    original = lambda owner, name: _ORIGINALS.get((owner, name), getattr(owner, name))
    create, strategy = original(Completions, "create"), original(QueryProcessor, "determine_retrieval_strategy")
    keywords, graph, recall = original(BM25Store, "search"), original(GraphRetriever, "retrieve"), original(ParametricMemoryStore, "recall")

    def chat(self, *args, **kwargs):
        if str(kwargs.get("model", "")).lower().startswith("qwen"):
            kwargs["extra_body"] = {"enable_thinking": thinking, **(kwargs.get("extra_body") or {})}
        return create(self, *args, **kwargs)

    def load_encoder(self):
        self._encoder = "mira-long-clip"

    def load_clip(self):
        self._clip_model = None                        # Omni-SimpleMem's own CLIP is never loaded

    def retrieve_graph(self, query, max_entities=TOP_K, max_hops=2, include_subgraph=False):
        # Omni-SimpleMem keeps twice max_entities related entities; keep TOP_K, with the relations between kept ones.
        result = graph(self, query, min(max_entities, TOP_K), max_hops, include_subgraph)
        result.related_entities = result.related_entities[:TOP_K]
        kept = {e.entity_id for e in result.entities} | {e.entity_id for e, _, _ in result.related_entities}
        result.relations = [r for r in result.relations if r.subject_id in kept and r.object_id in kept]
        result.mau_ids = list({*(m for e in result.entities for m in e.source_mau_ids),
                               *(m for e, _, _ in result.related_entities for m in e.source_mau_ids),
                               *(m for r in result.relations for m in r.source_mau_ids)})
        return result

    patches = {
        (EmbeddingService, "embed_text"): lambda self, text: models.texts([text])[0],
        (EmbeddingService, "embed_texts_batch"): lambda self, texts: models.texts(texts),
        (EmbeddingService, "embed_image"): lambda self, image: models.images([image])[0].tolist(),
        (EmbeddingService, "embed_images_batch"): lambda self, images: [v.tolist() for v in models.images(images)],
        (VisualEntropyTrigger, "_load_encoder"): load_encoder,
        (VisualEntropyTrigger, "_extract_embedding"): lambda self, image: models.images([image])[0],
        (ImageProcessor, "_load_clip"): load_clip,
        (Completions, "create"): chat,
        # Retrieval sizes: Omni-SimpleMem takes 5, 10 or 20 dense hits by query type and at least 10 BM25 hits.
        (QueryProcessor, "determine_retrieval_strategy"): lambda self, parsed: {**strategy(self, parsed), "top_k": TOP_K},
        (BM25Store, "search"): lambda self, query, top_k=TOP_K, tags_filter=None, mau_store=None: keywords(self, query, min(top_k, TOP_K), tags_filter, mau_store),
        (GraphRetriever, "retrieve"): retrieve_graph,
        (ParametricMemoryStore, "recall"): lambda self, query, top_k=TOP_K: recall(self, query, TOP_K),
    }
    for (owner, name), replacement in patches.items():
        _ORIGINALS.setdefault((owner, name), getattr(owner, name))
        setattr(owner, name, replacement)


def uninstall():
    for (owner, name), original in _ORIGINALS.items():
        setattr(owner, name, original)
    _ORIGINALS.clear()


def open_memory(data_dir, models, llm_config=ROOT / "llm.json"):
    """An Omni-SimpleMem memory stored in data_dir, running on MIRA-MEM's models."""
    install(models)
    import omni_memory.orchestrator as orchestration
    from omni_memory.knowledge.knowledge_graph import KnowledgeGraph
    graph_dir = Path(data_dir) / "index" / "knowledge_graph"
    # The orchestrator creates its knowledge graph under ./omni_memory_data, shared by every memory opened
    # from the same working directory (and loaded from there on start); keep it inside data_dir instead.
    with _OPENING:
        orchestration.KnowledgeGraph = lambda: KnowledgeGraph(storage_path=str(graph_dir))
        try:
            return orchestration.OmniMemoryOrchestrator(config=omni_config(models, llm_config), data_dir=str(data_dir))
        finally:
            orchestration.KnowledgeGraph = KnowledgeGraph


def tag_turn_images(memory_dir):
    """Give each turn's text unit the ids of the images sent with it, as build() stores a turn. Tags are not
    indexed, so retrieval is not affected."""
    files = sorted((Path(memory_dir) / "index/mau_store").glob("mau_*.jsonl"))
    rows = {f: [json.loads(line) for line in f.read_text().splitlines() if line.strip()] for f in files}
    turn = lambda unit: next((t for t in unit["metadata"]["tags"] if t.startswith("dialogue_id:")), None)
    images = {}
    for unit in (u for f in files for u in rows[f] if u["modality_type"] == "visual" and turn(u)):
        images.setdefault(turn(unit), []).extend(t for t in unit["metadata"]["tags"] if t.startswith("image_id:"))
    tagged = 0
    for f in files:
        changed = False
        for unit in rows[f]:
            if unit["modality_type"] != "text" or not turn(unit):
                continue
            missing = [t for t in images.get(turn(unit), []) if t not in unit["metadata"]["tags"]]
            if missing:
                unit["metadata"]["tags"] += missing
                tagged, changed = tagged + 1, True
        if changed:
            dump_lines = "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in rows[f])
            tmp = f.with_name(f"{f.name}.{uuid.uuid4().hex}.tmp")
            tmp.write_text(dump_lines)
            tmp.replace(f)
    return tagged


class Memory:
    """Omni's algorithm behind the shared baseline console adapter contract.

    The module is also imported by the model gateway and model-free repository;
    encoders are only loaded when a console memory is opened.
    """

    _models = None
    _models_lock = threading.Lock()

    @classmethod
    def prepare(cls):
        from . import services
        services.ensure_gateway()

    def __init__(self, directory, info, models=None):
        self.directory = Path(directory)
        self.user = info.get("user") or "User"
        if models is None:
            with self._models_lock:
                if self.__class__._models is None:
                    import torch
                    torch.set_num_threads(4)
                    from . import services
                    # One cache per process, in Omni's console home: never inside a memory or a demo session.
                    self.__class__._models = MiraModels.load(services.HOME / "omni" / "vectors.sqlite3", device="cpu")
                models = self.__class__._models
        self.memory = open_memory(self.directory / "memory", models, getattr(models, "llm_config", ROOT / "llm.json"))
        self.memory.build_bm25_index()
        self._index_dirty = False
        self.trace = None
        memory = self.memory
        self._record(memory.query_processor, "process", "analysis", lambda result: {})
        self._record(memory.retriever, "retrieve_preview", "dense", lambda result: {
            "items": [{"id": item["id"], "score": item.get("score")} for item in result.items]})
        self._record(memory.bm25_store, "search", "bm25", lambda result: {
            "items": [{"id": identifier, "score": score} for identifier, score in result]})
        self._record(memory.entity_extractor, "extract", "query_entities", lambda result: {
            "entities": [{"name": entity.name, "type": entity.entity_type} for entity in result.entities]})
        self._record(memory.graph_retriever, "retrieve", "graph", lambda result: {
            "matched": [entity.entity_id for entity in result.entities],
            "related": [{"id": entity.entity_id} for entity, _, _ in result.related_entities],
            "relations": [relation.relation_id for relation in result.relations]})
        self._record(memory.retriever, "expand", "expand", lambda result: {"items": [{"id": item["id"]} for item in result.items]})

    def _record(self, owner, name, key, view):
        original = getattr(owner, name)

        def recorded(*args, **kwargs):
            start = time.perf_counter()
            result = original(*args, **kwargs)
            if self.trace is not None and key not in self.trace:
                self.trace[key] = {"seconds": round(time.perf_counter() - start, 4), **view(result)}
            return result
        setattr(owner, name, recorded)

    def ingest(self, turn, following=None):
        """One forced text unit per turn, with its image IDs, and one unit per image."""
        memory = self.memory
        texts, visuals = memory.vector_store._text_store, memory.vector_store._visual_store
        tags = [f"session_id:{turn['session_id']}", f"timestamp:{turn['date']}", f"dialogue_id:{turn['id']}"]
        images = turn["user_images"] + turn["assistant_images"]
        before = texts.size()
        memory.add_text(f"{turn['speakers']['user']}: {turn['user']}\nAssistant: {turn['assistant']}",
                        session_id=turn["session_id"], tags=tags + [f"image_id:{image['id']}" for image in images], force=True)
        # Omni logs and swallows API failures; a unit without its vector is not retrievable.
        if texts.size() <= before:
            raise RuntimeError(f"Turn {turn['id']} was stored without an embedding")
        self._index_dirty = True
        for image in images:
            before = visuals.size()
            memory.add_image(image["path"], session_id=turn["session_id"], tags=tags + [f"image_id:{image['id']}"], force=True)
            if visuals.size() <= before:
                raise RuntimeError(f"Image {image['id']} was stored without an embedding")

    def retrieve(self, question, images, day, user):
        from .omni_store import tags_of
        from .web_jobs import Retrieval, relative
        memory = self.memory
        if self._index_dirty:
            memory.build_bm25_index()
            self._index_dirty = False
        self.trace = trace = {}
        try:
            start = time.perf_counter()
            query_images = [{"id": image["id"], "image": relative(self.directory, image["path"]),
                             "caption": memory.image_processor.generate_summary(image["path"])} for image in images]
            caption_seconds = round(time.perf_counter() - start, 4)
            query = "\n".join([question] + [f"image_caption: {image['caption']}" for image in query_images]).strip()
            # Omni's benchmark prompt is a concise QA prompt. For open-ended console
            # questions this adapter uses the open-ended answer prompt by default;
            # OMNI_OPEN_PROMPT=0 restores the native concise prompt for audit.
            if os.environ.get("OMNI_OPEN_PROMPT", "1") != "0":
                result = memory.query(query, top_k=TOP_K, auto_expand=True)
                retrieved = result.items
                context = memory.retriever.format_for_llm(result, include_instructions=False) if result.items else "(no memories found)"
                answer = self._open_answer(memory, question, context)
            else:
                answered = memory.answer(query, top_k=TOP_K, include_sources=True)
                result = answered.get("retrieval_result") or {}
                retrieved = result.get("items") or []
                answer = answered.get("answer")
                context = ""                     # the native answer already consumed Omni's formatted context
        finally:
            self.trace = None
        # The stage exists even when Omni's query strategy chooses no expansion.
        trace.setdefault("expand", {"seconds": 0, "items": []})
        stages = []
        if images:
            stages.append({"key": "caption", "label": "Image description", "seconds": caption_seconds,
                           "summary": "\n".join(image["caption"] for image in query_images)})
        for key, label in (("analysis", "Query analysis"), ("dense", "Dense search"), ("bm25", "Keyword search"),
                           ("query_entities", "Query entities"), ("graph", "Graph retrieval"), ("expand", "Pyramid expansion")):
            if key not in trace:
                continue
            record = trace[key]
            if key == "graph":
                summary = f"{len(record['matched'])} matched, {len(record['related'])} related entities; {len(record['relations'])} relations"
            elif key == "query_entities":
                summary = ", ".join(entity["name"] for entity in record["entities"]) or "No query entities"
            elif key == "analysis":
                summary = query
            elif key == "expand" and not record["items"]:
                summary = "No expansion requested by query strategy"
            else:
                summary = f"{len(record.get('items', []))} memory units"
            stages.append({"key": key, "label": label, "seconds": record["seconds"], "summary": summary})
        items = []
        for item in retrieved:
            unit = memory.mau_store.get(item["id"])
            details = item.get("details") or getattr(unit, "details", None) or {}
            details = details if isinstance(details, dict) else {}
            metadata = item.get("metadata") or {}
            if not metadata and unit is not None:
                metadata = unit.metadata.to_dict()
            tags = tags_of({"metadata": {**metadata, "tags": item.get("tags") or metadata.get("tags") or []}})
            pointer = getattr(unit, "raw_pointer", None)
            path = Path(pointer) if pointer else None
            if path and not path.is_absolute():
                path = ROOT / path
            modality = item.get("modality_type") or "text"
            image = relative(self.directory, path) if path and modality == "visual" and path.is_file() else None
            stage = next((key for key in ("expand", "dense", "bm25")
                          if any(row["id"] == item["id"] for row in trace.get(key, {}).get("items", []))), "dense")
            score = item.get("score")
            if score is None:
                score = next((row.get("score") for row in trace.get("dense", {}).get("items", []) if row["id"] == item["id"]), None)
            items.append({"id": item["id"], "kind": modality, "title": item.get("summary") or item["id"],
                          "text": str(details.get("full_text") or details.get("text") or details.get("transcript") or item.get("summary") or ""),
                          "image": image, "meta": tags, "stage": stage, "score": score})
        return Retrieval(stages, items, context, details={**trace, "query_images": query_images},
                         reader_question=query, reader_query_images=False, answer=answer)

    @staticmethod
    def _open_answer(memory, question, context):
        client = memory._get_llm_client()
        prompt = (
            "Based on these memories:\n\n"
            f"{context}\n\n"
            f"Question: {question}\n\n"
            "Give a complete, useful plan or recommendation grounded in the memories. "
            "Do not limit the answer to a short phrase; include the practical details needed to act. "
            "Use the memory context; general suggestions are allowed if clearly presented as suggestions."
        )
        response = client.chat.completions.create(
            model=memory.config.llm.query_model,
            messages=[{"role": "system", "content": OPEN_SYSTEM},
                      {"role": "user", "content": prompt}],
            temperature=0.1)
        return (response.choices[0].message.content or "").strip()

    def offer(self, question, answer, images, day, user):
        """Keep Omni's entropy-triggered ingestion for answered exchanges."""
        memory = self.memory
        texts, visuals = memory.vector_store._text_store, memory.vector_store._visual_store
        before = texts.size() + visuals.size()
        tags = ["session_id:console", f"timestamp:{day}", f"dialogue_id:chat_{uuid.uuid4().hex[:12]}"]
        result = memory.add_text(f"{user}: {question}\nAssistant: {answer}", session_id="console",
                                 tags=tags + [f"image_id:{image['id']}" for image in images])
        for image in images:
            memory.add_image(image["path"], session_id="console", tags=tags + [f"image_id:{image['id']}"])
        stored = texts.size() + visuals.size() > before
        self._index_dirty = self._index_dirty or stored
        reason = getattr(result.trigger_result, "reason", None) if result.trigger_result else None
        return {"status": "stored" if stored else "skipped", "reason": reason or result.error}

    def counts(self):
        from .omni_store import memory_counts
        return memory_counts(self.directory / "memory")

    def save(self):
        self.memory.save()
        self.memory.knowledge_graph.save()

    def close(self):
        self.memory.close()
