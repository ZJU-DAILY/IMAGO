"""MMA (third_party/MMA) as a console memory, run in .venvs/mma by baselines.web_jobs.

MMA keeps one database per home directory (~/.mma), so each memory runs in its own child process whose home is the
memory's memory/ folder; Memory forwards the console's calls to it. Every MMA agent (the chat agent and its memory
agents) reaches MIRA-MEM's chat model through the local gateway under an OpenAI model name MMA accepts, and MMA's
embeddings are MIRA-MEM's text embedding (1024-d, padded by MMA to its 4096-d columns).

As in MMA's evaluation (public_evaluations: AgentWrapper.send_message), history is memorized message by message and
absorbed by MMA's meta memory agent: here one message per turn, absorbed at the end of each session, with the turn's
images as image files (MMA's own image path only takes Gemini uploads, so they reach its memory message builder
beside the message). A question is sent to the chat agent with
memorizing=False after the evaluation's persona update; the memories MMA retrieves into the chat agent's system prompt
and those its search_in_memory tool returns are recorded for the console, and the reader is given both. MMA queues
each answered question for its next absorption; the console removes that entry and offers the exchange with the
console's answer instead.
"""
import functools
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

from mira_mem.util import stable_id

from . import services
from .retrieval_limits import capped_call

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "third_party/MMA/MMA/MMA"
MODEL = "gpt-4.1-mini"                  # routed by MMA to its OpenAI client; the gateway answers with MIRA-MEM's model
PERSONA = ("Is a helpful assistant that answers questions with extreme conciseness.\nIs persistent and tries to find the answerr using "
           "different queries and different search methods. Never uses unnecessary words or repeats the question in the answer. "
           "Always provides the shortest answer possible and tries to utter the fewest words possible.")   # MMA's evaluation persona


def core_items(blocks):
    """The native line-numbered user-data records, excluding agent instructions."""
    items = []
    for block in blocks:
        if block.label not in {"human", "user", "user_profile", "user_preferences"}:
            continue
        heading = ""
        for number, line in enumerate(block.value.splitlines(), 1):
            if not line.strip():
                continue
            if line.strip().endswith(":"):
                heading = line.strip()
                continue
            text = f"{heading}\n{line}" if heading else line
            items.append({"id": stable_id("core", block.id, text), "kind": "core",
                          "title": f"Core memory: {block.label}", "text": text, "image": None,
                          "meta": {"block_id": block.id, "label": block.label, "line": number},
                          "stage": "lookup-core", "score": None})
    return items


def record_text(entry, fields):
    """Only fields exposed by MMA's native system-memory or tool renderer."""
    return json.dumps({field: getattr(entry, field, None) for field in fields}, ensure_ascii=False, default=str)


class Memory:
    """The console's side: one child process per open memory."""

    @classmethod
    def prepare(cls):
        services.ensure_gateway()

    def __init__(self, directory, info):
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=serve, args=(str(directory), info, child), daemon=True)
        self.process.start()
        self._call("counts")

    def _call(self, name, *args):
        self.connection.send((name, args))
        while not self.connection.poll(5):
            if not self.process.is_alive():
                raise RuntimeError("MMA's process stopped; see the service log")
        ok, value = self.connection.recv()
        if not ok:
            raise RuntimeError(value)
        return value

    def ingest(self, turn, following=None):
        return self._call("ingest", turn, following)

    def retrieve(self, question, images, day, user):
        return self._call("retrieve", question, images, day, user)

    def offer(self, question, answer, images, day, user):
        return self._call("offer", question, answer, images, day, user)

    def counts(self):
        return self._call("counts")

    def save(self):
        pass                                    # MMA commits every change to its database

    def close(self):
        try:
            self.connection.send(("close", ()))
            self.process.join(10)
        finally:
            if self.process.is_alive():
                self.process.kill()


def serve(directory, info, connection):
    """The child process: MMA opened with the memory's folder as its home, answering the console's calls in turn."""
    os.environ.update(HOME=str(Path(directory) / "memory"), OPENAI_API_KEY="local")
    Path(os.environ["HOME"]).mkdir(exist_ok=True)
    try:
        worker = Worker(Path(directory), info)
    except Exception:
        error = traceback.format_exc()
        while True:                             # report the failure to every call until the console closes this memory
            name, _ = connection.recv()
            if name == "close":
                return
            connection.send((False, error[-1500:]))
    while True:
        name, args = connection.recv()
        if name == "close":
            return
        try:
            connection.send((True, getattr(worker, name)(*args)))
        except Exception as error:
            print(traceback.format_exc(), flush=True)
            connection.send((False, f"{type(error).__name__}: {error}"[:1500]))


def load_mma():
    """MMA's package, which imports itself as `mma` from a folder named MMA."""
    if "mma" not in sys.modules:
        spec = importlib.util.spec_from_file_location("mma", SOURCE / "__init__.py", submodule_search_locations=[str(SOURCE)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["mma"] = module
        spec.loader.exec_module(module)
    return sys.modules["mma"]


PENDING_IMAGES = []                     # [(timestamp, [path, ...])] memorized since the last absorption


def as_files(build):
    """MMA's memory message builder, given the absorbed messages' images as image files rather than Gemini uploads;
    the images open the message under MMA's own heading, as they do for Gemini."""

    def built(self, ready, voice):
        parts = build(self, ready, voice)
        images, PENDING_IMAGES[:] = list(PENDING_IMAGES), []
        if not images:
            return parts
        head = [{"type": "text", "text": "The following are the screenshots taken from the computer of the user:"}]
        for index, (timestamp, paths) in enumerate(images):
            head.append({"type": "text", "text": f"Timestamp: {timestamp} Image Index {index}:"})
            head += [{"type": "file_uri", "file_uri": str(path)} for path in paths]
        return head + parts
    built.as_files = True
    return built


class Worker:
    """MMA's agent wrapper for one memory, with its retrieval recorded while a question is answered."""

    def __init__(self, directory, info):
        self.directory, self.user = directory, info.get("user") or "User"
        load_mma()
        from mma.agent import AgentWrapper
        from mma.agent import temporary_message_accumulator
        from mma.schemas.embedding_config import EmbeddingConfig
        from mma.schemas.llm_config import LLMConfig

        embedding = EmbeddingConfig(embedding_model="text-embedding-3-small", embedding_endpoint_type="openai",
                                    embedding_endpoint=services.GATEWAY, embedding_dim=1024, embedding_chunk_size=8191)
        EmbeddingConfig.default_config = classmethod(lambda cls, model_name=None, provider=None: embedding.model_copy())
        # MMA's memory agents take one step unless chaining is on; MIRA-MEM's model often looks memory up first, so
        # they keep going until finish_memory_update, as MMA does with chaining enabled.
        from mma.agent import agent as agent_module
        temporary_message_accumulator.CHAINING_FOR_MEMORY_UPDATE = agent_module.CHAINING_FOR_MEMORY_UPDATE = True
        from mma.services import embedding_utils
        prepare = getattr(embedding_utils.prepare_embeddings_from_config, "compatible_original", embedding_utils.prepare_embeddings_from_config)

        @functools.wraps(prepare)
        def compatible(*args, **kwargs):
            """MMA's episodic memory manager calls this helper with keywords it no longer takes (embedding_config,
            existing_embeddings) and reads {field}_embedding keys; given that call, it is answered that way."""
            if "embedding_config" not in kwargs:
                return prepare(*args, **kwargs)
            existing = kwargs.get("existing_embeddings") or {}
            texts = {k: v for k, v in kwargs["texts"].items() if existing.get(f"{k}_embedding") is None}
            embeddings, _ = prepare(kwargs["embedding_config"], texts)
            return {f"{k}_embedding": v for k, v in embeddings.items()}
        compatible.compatible_original = prepare
        embedding_utils.prepare_embeddings_from_config = compatible
        from mma.functions.function_sets import memory_tools
        trigger = getattr(memory_tools.trigger_memory_update, "chained_original", memory_tools.trigger_memory_update)

        @functools.wraps(trigger)
        def chained(*args, **kwargs):           # the memory agents it starts chain too
            (kwargs.get("user_message") or {})["chaining"] = True
            return trigger(*args, **kwargs)
        chained.chained_original = trigger
        memory_tools.trigger_memory_update = chained
        accumulator = temporary_message_accumulator.TemporaryMessageAccumulator
        if not getattr(accumulator._build_memory_message, "as_files", False):
            accumulator._build_memory_message = as_files(accumulator._build_memory_message)
        config = directory / "memory" / "mma.yaml"
        config.write_text(f"agent_name: mma\nmodel_name: {MODEL}\n")
        self.agent = AgentWrapper(str(config))
        llm = LLMConfig(model=MODEL, model_endpoint_type="openai", model_endpoint=services.GATEWAY, model_wrapper=None, context_window=128000)
        client = self.agent.client
        client.set_default_llm_config(llm)
        for state in client.list_agents():
            client.server.agent_manager.update_llm_config(agent_id=state.id, llm_config=llm, actor=client.user)
        self.trace = None
        self._record()

    def _record(self):
        from mma.agent.agent import Agent
        from mma.functions.function_sets import base
        from mma.services.episodic_memory_manager import EpisodicMemoryManager
        from mma.services.knowledge_vault_manager import KnowledgeVaultManager
        from mma.services.procedural_memory_manager import ProceduralMemoryManager
        from mma.services.resource_memory_manager import ResourceMemoryManager
        from mma.services.semantic_memory_manager import SemanticMemoryManager

        views = {
            "episodic": (EpisodicMemoryManager, "list_episodic_memory", "Episodic memory",
                         lambda e: f"{e.occurred_at:%Y-%m-%d %H:%M}",
                         ("occurred_at", "summary", "tree_path"), ("occurred_at", "event_type", "actor", "summary", "details")),
            "semantic": (SemanticMemoryManager, "list_semantic_items", "Semantic memory",
                         lambda s: s.name, ("name", "summary", "tree_path"), ("name", "summary", "details", "source")),
            "resource": (ResourceMemoryManager, "list_resources", "Resource memory",
                         lambda r: r.title, ("title", "summary", "resource_type", "tree_path"), ("resource_type", "summary", "content")),
            "procedural": (ProceduralMemoryManager, "list_procedures", "Procedural memory",
                           lambda p: p.entry_type, ("entry_type", "summary", "tree_path"), ("entry_type", "summary", "steps")),
            "knowledge": (KnowledgeVaultManager, "list_knowledge", "Knowledge vault", lambda k: k.caption,
                          ("caption",), ("entry_type", "source", "sensitivity", "secret_value", "caption")),
        }
        worker = self

        def listing(kind, label, title, lookup_fields, tool_fields, original):
            def recorded(manager, *args, **kwargs):
                start = time.perf_counter()
                trace = worker.trace
                result = (capped_call(original, "limit", manager, *args, **kwargs) if trace is not None
                          else original(manager, *args, **kwargs))
                query = kwargs.get("query") or ""
                how = f"{kwargs.get('search_method') or 'recent'}" + (f" on {kwargs['search_field']}" if kwargs.get("search_field") else "")
                phase = "tool" if trace is not None and trace.in_tool else "lookup"
                signature = (phase, kind, query, how)
                if trace is not None and signature not in trace.seen:
                    trace.seen.add(signature)
                    # lookup-*: the chat agent's system prompt; tool-*: inside its search_in_memory calls
                    key = f"{phase}-{kind}{sum(1 for s in trace.stages if s['key'].startswith(f'{phase}-{kind}')) + 1}"
                    trace.stage(key, f"{label} · {how}", start, f"{query or '(most recent)'} → {len(result)} items")
                    for rank, entry in enumerate(result, 1):
                        identifier = f"{kind}-{entry.id}"
                        previous = next((item for item in trace.items if item["id"] == identifier), None)
                        if previous is not None and (phase != "tool" or previous["meta"].get("tool_record")):
                            continue
                        fields = tool_fields if phase == "tool" else lookup_fields
                        item = {"id": identifier, "kind": kind, "title": f"{label}: {title(entry)}",
                                "text": record_text(entry, fields), "image": None,
                                "meta": {"confidence": getattr(entry, "confidence", None), "tool_record": phase == "tool"},
                                "stage": key, "score": rank}
                        if previous is None:
                            trace.items.append(item)
                        else:
                            previous.update(item)  # A later tool result exposes the complete record.
                return result
            return recorded

        for kind, (manager, name, label, title, lookup_fields, tool_fields) in views.items():
            original = getattr(manager, name)
            original = getattr(original, "recorded_original", original)
            wrapped = listing(kind, label, title, lookup_fields, tool_fields, original)
            wrapped.recorded_original = original
            setattr(manager, name, wrapped)

        prompt = getattr(Agent.build_system_prompt_with_memories, "recorded_original", Agent.build_system_prompt_with_memories)

        def build(agent, raw_system, *args, **kwargs):
            result = prompt(agent, raw_system, *args, **kwargs)
            if worker.trace is not None and agent.agent_state.name == "chat_agent":
                worker.trace.prompt = result[0][len(raw_system):].strip()
                worker.trace.keywords = (result[1] or {}).get("key_words")
                start = time.perf_counter()
                blocks = [agent.block_manager.get_block_by_id(block.id, actor=agent.user)
                          for block in agent.agent_state.memory.get_blocks()]
                existing = {item["id"] for item in worker.trace.items}
                records = core_items(blocks)
                for item in records:
                    if item["id"] not in existing:
                        worker.trace.items.append(item)
                        existing.add(item["id"])
                if not any(stage["key"] == "lookup-core" for stage in worker.trace.stages):
                    worker.trace.stage("lookup-core", "Core user memory", start, f"{len(records)} records")
            return result
        build.recorded_original = prompt
        Agent.build_system_prompt_with_memories = build

        search = getattr(base.search_in_memory, "recorded_original", base.search_in_memory)

        @functools.wraps(search)                # MMA only runs tools defined in their own module
        def searched(*args, **kwargs):
            start = time.perf_counter()
            if worker.trace is not None:
                worker.trace.in_tool = True
            try:
                result = search(*args, **kwargs)
            finally:
                if worker.trace is not None:
                    worker.trace.in_tool = False
            trace = worker.trace
            if trace is not None:
                n = sum(1 for s in trace.stages if s["key"].startswith("search")) + 1
                trace.stage(f"search{n}", "search_in_memory tool", start,
                            f"{kwargs.get('memory_type')} · {kwargs.get('search_method')} on {kwargs.get('search_field')}: {kwargs.get('query')}")
                trace.searches.append(f"[search_in_memory {n}: {kwargs.get('memory_type')}, {kwargs.get('query')}]\n{result}")
            return result
        searched.recorded_original = search
        base.search_in_memory = searched

    def _memorize(self, text, images, when, absorb):
        if images:
            PENDING_IMAGES.append((when, [image["path"] for image in images]))
        self.agent.send_message(message=text, memorizing=True,
                                force_absorb_content=absorb, delete_after_upload=False, async_upload=False,
                                specific_timestamps=[when])
        return not self.agent.temp_message_accumulator.temporary_messages

    def ingest(self, turn, following=None):
        """One turn memorized; MMA absorbs the session's turns at its end. True once everything up to it is stored."""
        absorb = following is None or following["session_id"] != turn["session_id"]
        images = turn["user_images"] + turn["assistant_images"]
        return self._memorize(f"{turn['speakers']['user']}: {turn['user']}\nAssistant: {turn['assistant']}", images,
                              f"{turn['date']} 00:00:00", absorb)

    def retrieve(self, question, images, day, user):
        from .web_jobs import Retrieval, Stopwatch
        if self.agent.get_core_memory_persona() != PERSONA:
            self.agent.update_core_memory_persona(PERSONA)          # as before the evaluation's questions
        trace = self.trace = Stopwatch()
        trace.seen, trace.items, trace.searches, trace.prompt, trace.keywords, trace.in_tool = set(), [], [], "", None, False
        pending = self.agent.temp_message_accumulator.temporary_user_messages[-1]
        before = len(pending)
        start = time.perf_counter()
        try:
            message = question if not images else [{"type": "text", "text": question}] + [{"type": "file_uri", "file_uri": image["path"]} for image in images]
            response = self.agent.send_message(message=message, memorizing=False, delete_after_upload=False)
        finally:
            self.trace = None
        del pending[before:]                    # the console offers the exchange itself
        trace.stage("agent", "Chat agent", start, f"keywords: {trace.keywords or '-'}" + (" (MMA returned an error)" if response == "ERROR" else ""))
        context = "\n\n".join(([f"[chat agent system prompt memories]\n{trace.prompt}"] if trace.prompt else []) + trace.searches)
        answer = response if isinstance(response, str) and response.strip() and response != "ERROR" else None
        return Retrieval(trace.stages, trace.items, context, [], answer=answer)

    def offer(self, question, answer, images, day, user):
        before = sum(self.counts().values())
        accumulator = self.agent.temp_message_accumulator
        accumulator.add_user_conversation(question, answer)
        if images:
            self._memorize(f"{user} attached these images to: {question}", images, f"{day} 00:00:00", True)
        else:
            accumulator.absorb_content_into_memory(self.agent.agent_states)
        stored = sum(self.counts().values()) > before
        return {"status": "stored" if stored else "skipped", "reason": None if stored else "MMA's memory agents added no memory"}

    def counts(self):
        """Entries of each memory type; the database holds this memory only."""
        from sqlalchemy import text
        tables = {"episodic": "episodic_memory", "semantic": "semantic_memory", "resource": "resource_memory",
                  "procedural": "procedural_memory", "knowledge": "knowledge_vault"}
        with self.agent.client.server.episodic_memory_manager.session_maker() as session:
            return {name: session.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar() for name, table in tables.items()}
