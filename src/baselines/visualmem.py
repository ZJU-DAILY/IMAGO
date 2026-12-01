"""VisualMem (third_party/VisualMem) as a console memory, run in .venvs/visualmem by baselines.web_jobs.

VisualMem keeps a visual store per user (a JSON file and a Qdrant collection, here in local mode under memory/) and
hands every text turn, with the user facts it extracts from images, to a MemOS text memory; here that is the local
MemOS server (baselines.memos_server), one cube per memory. Its VLM calls (Gemini in the original) and its embeddings
(Gemini embeddings) are MIRA-MEM's chat model and text embedding (1024-d) through the local gateway.

As in VisualMem's evaluation (evaluation/ingestion.py, frame "ours"), each session is added at once with the full
conversation as image context, one message per turn side with its image; a question is searched with
VisualMemClient.search (its question images included) and the context is composed as evaluation/search.py does. MemOS
returns the top 5 memories, the size the console compares methods at.
"""
import base64
import mimetypes
import os
from pathlib import Path
import sys
import time

import requests

from mira_mem.util import stable_id

from . import services
from .web_jobs import Retrieval, Stopwatch, relative

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/VisualMem"))

from src import client_wrapper, qdrant, visualmem_utils  # noqa: E402

from .retrieval_limits import TOP_K
visualmem_utils.AI_RESPONSE_LOG = os.devnull         # VisualMem appends every prompt and reply to a log file

# evaluation/responses.py sends this system block ahead of every answer request.
NATIVE_SYSTEM = (
    "You are a helpful assistant with access to the user's memory. "
    "Answer the multiple-choice question based on the provided "
    "context and images."
)

# VisualMem's evaluation only defines MCQ answers. For an open-ended console question, keep the same memory
# grounding and image order, but ask for a direct free-form answer instead of a letter.
OPEN_SYSTEM = (
    "You are a helpful assistant with access to the user's memory. "
    "Answer the question based on the provided context and images. "
    "Respond directly and helpfully in the user's language. Do not merely repeat the question: "
    "give a concrete answer or recommendation, using only information supported by the memory context "
    "and images. Keep it concise but complete enough to be useful. If the memory does not contain "
    "the answer, say so plainly."
)


def data_url(path):
    kind = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    return f"data:{kind};base64,{base64.b64encode(Path(path).read_bytes()).decode()}"


def query_gateway(client, text_prompt, input_images=None, model_name=None, system_prompt="You are a helpful data creator."):
    """VisualMem's query_gemini, answered by MIRA-MEM's chat model: the prompt, then its images."""
    from openai import OpenAI
    content = [{"type": "text", "text": text_prompt}] + [{"type": "image_url", "image_url": {"url": data_url(p)}} for p in input_images or []]
    last = None
    for attempt in range(1, 4):
        try:
            response = OpenAI(base_url=services.GATEWAY, api_key="local", timeout=600).chat.completions.create(
                model="mira-chat", messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": content}])
            return response.choices[0].message.content
        except Exception as error:
            last = error
            print(f"Error querying the gateway (attempt {attempt}/3): {error}", flush=True)
    print(f"Error querying the gateway: giving up after 3 attempts: {last}", flush=True)
    return None


visualmem_utils.query_gemini = query_gateway


class LocalQdrant(qdrant.QdrantManager):
    """VisualMem's Qdrant manager on a local Qdrant directory, embedding through the gateway."""

    def __init__(self, path, embedding_model="mira-text-embedding", embedding_dim=1024, collection_name="visual_memory"):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
        self._embedding_model, self._embed_dim = "mira-text-embedding", 1024
        self._qdrant_models = {"Distance": Distance, "VectorParams": VectorParams, "PointStruct": PointStruct,
                               "Filter": Filter, "FieldCondition": FieldCondition, "MatchValue": MatchValue}
        self.qdrant = QdrantClient(path=str(path))
        self.collection_name = collection_name
        self._ensure_collection()

    def _embed_with_task_type(self, text, task_type):
        response = requests.post(f"{services.GATEWAY}/embeddings", json={"model": self._embedding_model, "input": [text]}, timeout=600)
        response.raise_for_status()
        return response.json()["data"][0]["embedding"]


class LocalMemos:
    """VisualMem's text backend (MemosApiOnlineClient's add and search) on the local MemOS server."""

    def __init__(self, user_id=None):
        self.user_id = user_id

    def add(self, messages, user_id, conv_id=None, batch_size=9999):
        user_id = self.user_id or user_id
        for i in range(0, len(messages), batch_size):
            response = requests.post(f"{services.MEMOS}/product/add", timeout=3600, json={
                "user_id": user_id, "writable_cube_ids": [user_id], "session_id": conv_id, "messages": messages[i:i + batch_size],
                "async_mode": "sync", "mode": "fine"})
            response.raise_for_status()

    def search(self, query, user_id, top_k):
        user_id = self.user_id or user_id
        response = requests.post(f"{services.MEMOS}/product/search", timeout=600, json={
            "query": query, "user_id": user_id, "readable_cube_ids": [user_id], "mode": "fast", "top_k": top_k,
            "include_preference": False})
        response.raise_for_status()
        data = response.json().get("data") or {}
        memories = [m for bucket in data.get("text_mem") or [] for m in bucket.get("memories") or []]
        return {"text_mem": [{"memories": memories}], "pref_string": ""}


def side(role, text, images, day):
    """One turn side as VisualMem's messages: its text with its first image, then one message per further image."""
    messages = [{"role": role, "content": text, "chat_time": day, **({"image_path": images[0]["path"]} if images else {})}]
    messages += [{"role": role, "content": "", "chat_time": day, "image_path": image["path"]} for image in images[1:]]
    return messages


class Memory:
    @classmethod
    def prepare(cls):
        services.ensure_memos()

    def __init__(self, directory, info):
        self.directory, store = Path(directory), Path(directory) / "memory"
        store.mkdir(exist_ok=True)
        self.user_id = f"visualmem_{info['id']}"
        # Local visual stores are isolated by directory; copied native collection
        # names stay intact. MemOS uses a separate, new namespace for each import.
        self.visual_user_id = info.get("visual_store_user_id") or self.user_id
        self.memos = LocalMemos(self.user_id)
        self.client = client_wrapper.VisualMemClient(llm_client=None, memos_client=self.memos, memory_dir=str(store))
        client_wrapper.QdrantManager = lambda collection_name: LocalQdrant(store / "qdrant", collection_name=collection_name)
        self.store = self.client.get_store(self.visual_user_id)
        self.store.llm_client = object()          # VisualMem only checks that a client is set; calls go to the gateway
        self.pending, self.trace = [], None
        self._record()

    def _record(self):
        memory = self

        def wrap(owner, name, handle):
            original = getattr(owner, name)

            def recorded(*args, **kwargs):
                start = time.perf_counter()
                result = original(*args, **kwargs)
                if memory.trace is not None:
                    handle(start, result, *args, **kwargs)
                return result
            setattr(owner, name, recorded)

        def analysis(start, result, question):
            keys = ("search_keywords", "object_names", "pet_keywords", "photo_time")
            memory.trace.stage("analysis", "Question analysis", start,
                               "; ".join(f"{k}: {result.get(k)}" for k in keys if result.get(k)) if isinstance(result, dict) else "")

        def visual(start, result, *args, **kwargs):
            lines, summaries, images = result
            memory.trace.stage("visual", "Visual store", start, f"{len(lines)} memory lines, {len(images)} images")
            # Each element is one native object/pet record, apart from these two
            # section headings. Keep records separate for the final item budget.
            record_kind = "visual"
            for line in lines:
                if line in ("User's objects:", "User's pets:"):
                    record_kind = "object" if line == "User's objects:" else "pet"
                    continue
                if not line.strip():
                    continue
                identifier = stable_id("visual-info", record_kind, line)
                if any(item["id"] == identifier for item in memory.items):
                    continue
                memory.items.append({"id": identifier, "kind": "visual", "title": f"{record_kind.title()} memory", "text": line,
                                     "image": None, "meta": {"record_type": record_kind}, "stage": "visual", "score": None})
            for rank, image in enumerate(images, 1):
                memory.items.append({"id": f"image-{image.get('image_id')}", "kind": "image", "title": f"Image · {image.get('photo_time') or 'unknown time'}",
                                     "text": image.get("summary") or "", "image": relative(memory.directory, image.get("image_path")),
                                     "meta": {"subjects": image.get("subjects"), "tags": image.get("tags")}, "stage": "visual",
                                     "score": image.get("score", rank)})

        def text(start, result, *args, **kwargs):
            memories = result["text_mem"][0]["memories"]
            memory.trace.stage("memos", "MemOS search", start, f"{len(memories)} memories")
            for rank, item in enumerate(memories, 1):
                memory.items.append({"id": f"memos-{item.get('id', rank)}", "kind": "fact", "title": "Text memory",
                                     "text": item.get("memory") or "", "image": None,
                                     "meta": {"time": (item.get("metadata") or {}).get("memory_time")}, "stage": "memos", "score": rank})

        wrap(self.store, "_analyze_question", analysis)
        wrap(self.store, "_gather_visual_context", visual)
        wrap(self.memos, "search", text)

    def _add(self, messages, conversation):
        self.client.add(messages=messages, user_id=self.visual_user_id, conv_id=conversation, batch_size=len(messages), window_size="full")

    def ingest(self, turn, following=None):
        self.pending += side("user", turn["user"], turn["user_images"], turn["date"])
        self.pending += side("assistant", turn["assistant"], turn["assistant_images"], turn["date"])
        if following is not None and following["session_id"] == turn["session_id"]:
            return False
        messages, self.pending = self.pending, []
        self._add(messages, f"{self.user_id}_{turn['session_id']}")
        return True

    def retrieve(self, question, images, day, user):
        self.trace, self.items = Stopwatch(), []
        try:
            result = self.client.search(query=question, user_id=self.visual_user_id, top_k=TOP_K,
                                        question_images=[image["path"] for image in images] or None)
        finally:
            trace, self.trace = self.trace, None
        parts = []                                # as evaluation/search.ours_search composes it
        if result.get("context_block", "").strip():
            parts.append(f"=== Visual Memory ===\n{result['context_block']}")
        facts = "\n".join(m["memory"] for m in result.get("text_mem", [{}])[0].get("memories", []))
        if facts or result.get("pref_string"):
            parts.append(f"=== Fact Memory ===\n{facts}\n{result.get('pref_string', '')}".strip())
        context = "\n".join(parts)
        answer = self._answer(question, context, result.get("image_paths") or [],
                              [image["path"] for image in images] or [], result.get("choices") or {})
        return Retrieval(trace.stages, self.items, context, [], answer=answer)

    def _answer(self, question, context, memory_images, question_images, choices):
        """VisualMem's evaluation answer step (evaluation/responses.py): its system prompt and block order
        (memory images, then question images, then prompt). Benchmark questions are multiple-choice, so those use
        the official MCQ prompt and extraction. A console question has no choices; it uses the same memory
        grounding and image order with a free-form prompt instead."""
        from evaluation.responses import build_question_prompt, parse_response
        if choices:
            prompt, question_images = build_question_prompt(
                {"query": question, "choices": choices, "context": context,
                 "question_image": question_images[0] if question_images else None})
            system = NATIVE_SYSTEM
        else:
            prompt = f"Memory context:\n{context}\n\nQuestion: {question}" if context else f"Question: {question}"
            system = OPEN_SYSTEM
        raw = self._interleaved(system, prompt, list(memory_images)[:10], list(question_images))
        if not isinstance(raw, str) or not raw.strip():
            return None
        if choices:
            predicted, reasoning = parse_response(raw)
            return predicted or reasoning or raw.strip()
        return raw.strip()

    def _interleaved(self, system, prompt, memory_images, question_images):
        """query_gemini_interleave with VisualMem's block order, answered by MIRA-MEM's chat model."""
        from openai import OpenAI
        content = [{"type": "text", "text": system}]
        for path in memory_images + question_images:
            if not Path(path).exists():
                continue
            content.append({"type": "text", "text": "[image]"})
            content.append({"type": "image_url", "image_url": {"url": data_url(path)}})
        content.append({"type": "text", "text": prompt})
        response = OpenAI(base_url=services.GATEWAY, api_key="local", timeout=600).chat.completions.create(
            model="mira-chat", messages=[{"role": "user", "content": content}])
        return response.choices[0].message.content

    def offer(self, question, answer, images, day, user):
        before = self.counts()
        self._add(side("user", question, images, day) + side("assistant", answer, [], day), f"{self.user_id}_console")
        stored = self.counts() != before
        return {"status": "stored" if stored else "skipped", "reason": None if stored else "VisualMem added no memory"}

    def counts(self):
        data = self.store._data
        out = {"images": len(data.get("images") or {}), "objects": len((data.get("main_user") or {}).get("objects") or []),
               "relationships": len(data.get("relationships") or {})}
        try:
            response = requests.post(f"{services.MEMOS}/product/get_all", timeout=60,
                                     json={"user_id": self.user_id, "memory_type": "text_mem", "mem_cube_ids": [self.user_id]})
            buckets = response.json().get("data") or []          # [{cube_id, memories: [{nodes, edges}]}]
            out["text memories"] = sum(len(graph.get("nodes") or []) for bucket in buckets for graph in bucket.get("memories") or [])
        except Exception:
            pass
        return out

    def save(self):
        pass                                      # VisualMem writes its store file on every change; MemOS commits per add

    def close(self):
        try:
            self.store.qdrant_manager.qdrant.close()
        except Exception:
            pass
