"""M2A (third_party/M2A) as a console memory, run in .venvs/m2a by baselines.web_jobs.

A memory keeps M2A's two stores in memory/: raw.db (every message, SQLite) and semantic.db (Milvus Lite, the memories
M2A's memory manager writes). M2A's models are MIRA-MEM's through the local gateway: its chat LLM, MIRA-MEM's text
embedding (1024-d) for the semantic store and Long-CLIP (512-d) in place of SigLIP2.

As in M2A's evaluation (eval_wrapper.M2AEvaluationWrapper), a history turn is two messages, "(speaker, time) text"
with the message's first image, each passed through an update-only chat agent; and a question is answered by a fresh
chat agent with the evaluation's question prompt, which queries the memory manager through its tools. Every memory
query, semantic search and raw fetch is recorded for the console; the reader is given what the memory manager
returned to the chat agent. The question agent's messages are not written to the raw store; an answered exchange is
offered back as two messages through the update-only agent.
"""
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
import types

try:
    import tkinter                              # noqa: F401  M2A imports tkinter.END, which Python may be built without
except ImportError:
    sys.modules["tkinter"] = types.SimpleNamespace(END="end")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/M2A"))

from agent import m2a as m2a_module              # noqa: E402
from agent.agents.chat_agent import ChatAgent    # noqa: E402
from agent.config import LLMConfig, M2AConfig, MemoryConfig, MultimodalEmbeddingConfig, TextEmbeddingConfig  # noqa: E402
from agent.stores import SemanticStore           # noqa: E402
from agent.utils import message as message_utils  # noqa: E402
from eval_wrapper import M2AEvaluationWrapper    # noqa: E402
from langchain_openai import ChatOpenAI          # noqa: E402

from . import services                           # noqa: E402
from .retrieval_limits import TOP_K, capped_call  # noqa: E402
from .web_jobs import Retrieval, Stopwatch, relative  # noqa: E402

FIELDS = {"text_dense": {"dim": 1024}, "image_dense": {"dim": 512}, "image_path": {"max_length": 1024}}


def encode_image(image):
    """M2A's encode_image_to_base64, also given images M2A registered as data URLs (search results' images): those
    pass through instead of being opened as files."""
    return image if str(image).startswith("data:") else message_utils.encode_image_to_base64(image)


for _module in ("agent.agents.chat_agent", "agent.stores.image_manager", "agent.embeddings.multimodal"):
    sys.modules[_module].encode_image_to_base64 = encode_image


class Schema:
    """A Milvus schema whose fields take MIRA-MEM's vector sizes and room for absolute image paths."""

    def __init__(self, schema):
        self.schema = schema

    def add_field(self, field_name, *args, **kwargs):
        return self.schema.add_field(field_name, *args, **{**kwargs, **FIELDS.get(field_name, {})})

    def __getattr__(self, name):
        return getattr(self.schema, name)


class Client:
    def __init__(self, client):
        self.client = client

    def create_schema(self, *args, **kwargs):
        return Schema(self.client.create_schema(*args, **kwargs))

    def create_collection(self, *args, schema=None, **kwargs):
        return self.client.create_collection(*args, schema=getattr(schema, "schema", schema), **kwargs)

    def __getattr__(self, name):
        return getattr(self.client, name)


class Semantic(SemanticStore):
    """M2A's semantic store, reopened when it exists."""

    def hybrid_search(self, query_text=None, query_image_path=None, top_k=TOP_K):
        return capped_call(super().hybrid_search, "top_k", query_text, query_image_path, top_k)

    def _init_db(self):
        if self.db.has_collection("memory"):
            return
        client, self.db = self.db, Client(self.db)
        try:
            super()._init_db()
        finally:
            self.db = client


class Gateway(ChatOpenAI):
    """M2A's chat model; an image M2A passes as a local file path (its memory manager does) is sent as a data URL."""

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        for message in payload.get("messages", []):
            for part in message.get("content") if isinstance(message.get("content"), list) else []:
                url = part.get("image_url", {}).get("url", "") if isinstance(part, dict) else ""
                if url and not url.startswith(("data:", "http:", "https:")) and Path(url).is_file():
                    part["image_url"]["url"] = encode_image(url)
        return payload


class Unrecorded:
    """The question agent's raw store: M2A's evaluation would append each question and answer to the memory."""

    def append(self, message):
        return -1


def text_of(content):
    """The text of a memory manager answer, an image it shows written as its token."""
    if not isinstance(content, str):
        content = "".join(part.get("text", "") for part in content or [] if isinstance(part, dict) and part.get("type") == "text")
    return re.sub(r'(<image\d+>): \{"image_token": "<image\d+>", "image": \}', r"\1", content)


class Memory:
    @classmethod
    def prepare(cls):
        services.ensure_gateway()

    def __init__(self, directory, info):
        self.directory, store = Path(directory), Path(directory) / "memory"
        store.mkdir(exist_ok=True)
        config = M2AConfig(
            llm=LLMConfig(model="mira-chat", api_key="local", base_url=services.GATEWAY, timeout=600),
            text_embedding=TextEmbeddingConfig(api_key="local", base_url=services.GATEWAY, model="mira-text-embedding"),
            multimodal_embedding=MultimodalEmbeddingConfig(api_key="local", base_url=services.GATEWAY, model="mira-clip"),
            memory=MemoryConfig(raw_db_path=str(store / "raw.db"), semantic_db_path=str(store / "semantic.db"), reuse_db=True))
        m2a_module.SemanticStore, m2a_module.ChatOpenAI = Semantic, Gateway
        self.system = m2a_module.M2ASystem(config)
        self.user = info.get("user") or "User"
        self.conv = {"conv_idx": info["id"], "speaker_0": self.user, "speaker_1": "Assistant"}
        self.updater = ChatAgent(memory_manager=self.system.memory_manager, raw_store=self.system.raw_store, llm=self.system.llm,
                                 image_manager=self.system.image_manager, update_memory=True, config=config.chat_agent, update_only=True)
        self.updater.init_conversation(system_prompt=M2AEvaluationWrapper._get_eval_system_prompt(None, self.conv))
        self.trace = None
        self._record()

    def _record(self):
        """Records each memory query of the question agent and the searches and fetches inside it."""
        system = self.system

        def wrap(owner, name, handle):
            original = getattr(owner, name)

            def recorded(*args, **kwargs):
                start = time.perf_counter()
                result = original(*args, **kwargs)
                if self.trace is not None:
                    handle(start, result, *args, **kwargs)
                return result
            setattr(owner, name, recorded)

        def query(start, result, context=None, query_text=None, query_image=None):
            n = sum(1 for s in self.trace.stages if s["key"].startswith("query"))
            key = f"query{n + 1}"
            self.trace.stage(key, "Memory manager query", start, (query_text or "") + (" [with image]" if query_image else ""))
            text = text_of(result)
            images = [system.image_manager.image_paths[int(i)] for i in re.findall(r"<image(\d+)>", text)
                      if int(i) < len(system.image_manager.image_paths)]
            shown = [path for path in images if not str(path).startswith("data:")]
            self.items.append({"id": key, "kind": "manager", "title": f"Memory manager answer {n + 1}", "text": text,
                               "image": relative(self.directory, shown[0]) if shown else None,
                               "meta": {"query": query_text or "", "query_image": bool(query_image)}, "stage": key, "score": None})
            self.context.append(f"[memory query {n + 1}] {query_text or ''}\n{text}")
            self.images += [(f"[image from memory query {n + 1}]", path) for path in images]

        def search(start, result, query_text=None, query_image_path=None, top_k=TOP_K):
            key = f"search{sum(1 for s in self.trace.stages if s['key'].startswith('search')) + 1}"
            self.trace.stage(key, "Semantic search", start, f"{query_text or ''} → {len(result)} memories")
            for rank, memory in enumerate(result, 1):
                if not self.first(f"semantic-{memory.memory_id}"):
                    continue
                self.items.append({"id": f"semantic-{memory.memory_id}", "kind": "semantic", "title": f"Semantic memory {memory.memory_id}",
                                   "text": memory.text or "", "image": relative(self.directory, memory.image_path),
                                   "meta": {"caption": memory.image_caption, "evidence_ids": memory.evidence_ids},
                                   "stage": key, "score": rank})

        def fetch(label):
            def handle(start, result, *args, **kwargs):
                key = f"fetch{sum(1 for s in self.trace.stages if s['key'].startswith('fetch')) + 1}"
                self.trace.stage(key, label, start, f"{json.dumps([a if not isinstance(a, datetime) else str(a) for a in args])} → {len(result)} messages")
                for message in result:
                    if not self.first(f"raw-{message.msg_id}"):
                        continue
                    self.items.append({"id": f"raw-{message.msg_id}", "kind": "raw", "title": f"{message.role} · {message.timestamp:%Y-%m-%d %H:%M}",
                                       "text": message.text or "", "image": relative(self.directory, message.image_path),
                                       "meta": {"message_id": message.msg_id}, "stage": key, "score": None})
            return handle

        wrap(system.memory_manager, "query", query)
        wrap(system.semantic_store, "hybrid_search", search)
        wrap(system.raw_store, "fetch_by_ids", fetch("Raw messages by ID"))
        wrap(system.raw_store, "fetch_by_timerange", fetch("Raw messages by time"))

    def first(self, identifier):
        """Whether an item is new to this retrieval; a later stage that finds it again is not shown twice."""
        return all(item["id"] != identifier for item in self.items)

    def _message(self, speaker, when, text, images):
        self.updater.chat(user_text=f"({speaker}, {when}) {text}", user_image_path_or_url=images[0]["path"] if images else None,
                          timestamp=when, role=speaker)

    def ingest(self, turn, following=None):
        when = datetime.fromisoformat(turn["date"])
        self._message(turn["speakers"]["user"], when, turn["user"], turn["user_images"])
        self._message("Assistant", when, turn["assistant"], turn["assistant_images"])

    def retrieve(self, question, images, day, user):
        self.trace, self.items, self.context, self.images = Stopwatch(), [], [], []
        start = time.perf_counter()
        try:
            asker = types.SimpleNamespace(conv_info=self.conv, cur_time=datetime.fromisoformat(day),
                                          m2a=types.SimpleNamespace(**{**vars(self.system), "raw_store": Unrecorded()}))
            answer = M2AEvaluationWrapper.question(asker, question, [images[0]["path"]] if images else None)
            self.trace.stage("agent", "Chat agent", start, f"{sum(1 for s in self.trace.stages if s['key'].startswith('query'))} memory queries")
            answer = answer.strip() if isinstance(answer, str) and answer.strip() else None
            return Retrieval(self.trace.stages, self.items, "\n\n".join(self.context), self.images, answer=answer)
        finally:
            self.trace = None

    def offer(self, question, answer, images, day, user):
        before = self.counts()["memories"]
        when = datetime.fromisoformat(day)
        self._message(user, when, question, images)
        self._message("Assistant", when, answer, [])
        stored = self.counts()["memories"] > before
        return {"status": "stored" if stored else "skipped", "reason": None if stored else "M2A's memory manager added no memory"}

    def counts(self):
        with sqlite3.connect(self.system.raw_store.db_path) as db:
            raw = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        semantic = self.system.semantic_store.db.query("memory", filter="", output_fields=["count(*)"])[0]["count(*)"]
        return {"messages": raw, "memories": semantic}

    def save(self):
        self.system.semantic_store.db.flush("memory")

    def close(self):
        self.system.semantic_store.close()
        from milvus_lite.server_manager import server_manager_instance
        server_manager_instance.release_server(str(self.directory / "memory" / "semantic.db"))   # its milvus-lite server
