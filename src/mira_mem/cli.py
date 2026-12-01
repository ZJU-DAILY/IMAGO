import argparse
import fcntl
import json
import os
from dataclasses import replace
from datetime import date
from pathlib import Path
from .config import Settings, select_gpu
from .dataset import load_scenario
from .store import Store
from .util import write_json, stable_id
from echo import DEFAULT_MODEL as ECHO_MODEL


def main():
    parser = argparse.ArgumentParser(description="MIRA-MEM incremental multimodal memory")
    parser.add_argument("command", choices=["replay", "ask", "inspect", "evaluate", "benchmark", "reindex"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--scenario", default="Dog_Behavior_Research_Academic_Life")
    parser.add_argument("--output", type=Path, default=Path("runs/dog_split_v1"))
    parser.add_argument("--source-run", type=Path, help="Existing memory to reindex into a fresh output")
    parser.add_argument("--gpu", type=int, help="physical GPU index; default: the most idle GPU")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-final-flush", action="store_true")
    parser.add_argument("--question")
    parser.add_argument("--date", default=None)
    parser.add_argument("--persist", action="store_true", help="Append the generated answer as an actual interaction")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--llm-config", type=Path, help="Pinned API configuration; defaults to ROOT/llm.json")
    parser.add_argument("--no-echo", action="store_true",
                        help="Use factual retrieval only (ECHO background is on by default; "
                             "construction never uses it)")
    parser.add_argument("--echo-model", type=Path, help="ECHO checkpoint directory; defaults to ROOT/" + ECHO_MODEL)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    if args.command == "reindex" and (not args.source_run or (output / "memory.sqlite3").exists()):
        raise SystemExit("reindex requires --source-run and a fresh --output directory")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "writer.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This memory already has an active writer.")
    store = Store(output, args.scenario)
    if args.command == "reindex":
        from .migration import clone_store
        source = args.source_run if args.source_run.is_absolute() else root / args.source_run
        source = clone_store(source, store)
    from .audit import audit_store
    if args.command == "inspect":
        print(json.dumps(audit_store(store), indent=2))
        return
    from .speakers import check_named_history, profile_speakers
    if args.command != "reindex":
        check_named_history(store.all("turn"))
    previous_settings = store.meta("settings")
    values = json.loads(args.settings.read_text()) if args.settings else (
        {} if args.command == "reindex" else previous_settings or {})
    settings = Settings(**values)
    if (args.command != "reindex" and previous_settings and store.all("turn")
            and Settings(**previous_settings).construction() != settings.construction()):
        raise SystemExit("Settings changed for an existing memory; use a separate output directory.")
    store.set_meta("settings", settings.to_dict())
    settings = replace(settings, echo_enabled=not args.no_echo)
    gpu = select_gpu(args.gpu)
    from .llm import Gateway
    from .embedding import LongCLIP
    from .text_embedding import TextEmbedding, SplitEmbedding
    from .migration import check_text_space, reindex
    from .vision import LazySAM3, ImageManager
    from .retrieval import Retriever
    from .pipeline import MemorySystem
    from .matching import MATCHER_VERSION
    from .answers import ANSWER_PROTOCOL
    from .prompts import READER, PLANNER
    from .retrieval import RETRIEVAL_VERSION
    import torch
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise SystemExit("GPU isolation failed.")
    embedding_label = ("qwen3-vl-embedding-8b text+image" if settings.embedding_backend == "qwen3-vl"
                       else settings.text_embedding_model + " text + Long-CLIP-B visual")
    store.set_meta("runtime", {**store.meta("runtime", {}), "gpu": gpu, "pid": os.getpid(),
                              "embedding": embedding_label,
                              "torch_version": torch.__version__, "visible_device_count": torch.cuda.device_count()})
    api_config = args.llm_config.resolve() if args.llm_config else root / "llm.json"
    gateway = Gateway(api_config, store, settings.enable_thinking)
    if settings.embedding_backend == "qwen3-vl":
        from .vl_embedding import QwenVLEmbedding
        model_dir = Path(settings.vl_embedding_model)
        model_dir = model_dir if model_dir.is_absolute() else root / model_dir
        text_encoder, clip = None, None
        emb = QwenVLEmbedding(model_dir, store, device="cuda:0", batch_size=settings.vl_embedding_batch)
    else:
        text_encoder = TextEmbedding(api_config, store, settings.text_embedding_model, settings.text_embedding_dim)
        clip = LongCLIP(root / "models/LongCLIP-B/longclip-B.pt", store)
        emb = SplitEmbedding(text_encoder, clip)
    if args.command == "reindex":
        if clip is None:
            raise SystemExit("reindex needs the split text/CLIP backend.")
        report = reindex(store, text_encoder, clip, settings, source)
        write_json(output / "embedding-migration.json", report)
        print(json.dumps(report), flush=True)
        text_encoder.client.close()
        return
    check_text_space(store, text_encoder or emb)
    # Loaded on first use: answering and evaluation never segment, so they skip the SAM3 weights.
    sam = LazySAM3(root / "models/SAM3/sam3.pt", settings)
    images = ImageManager(store, gateway, emb, sam, settings)
    # Reconcile graph descriptors after any interruption following atomic publish.
    for descriptor in store.all("image"):
        store.put("image_cache", descriptor["id"], descriptor)
    echo = None
    if settings.echo_enabled:
        from echo.runtime import EchoBackground
        echo_model = args.echo_model or Path(ECHO_MODEL)
        # ECHO was trained in Long-CLIP space. With the Qwen3-VL retrieval backend, its graph and
        # query-image seeds are re-encoded with a Long-CLIP model loaded only for ECHO.
        echo_encoder = None
        echo_clip = clip
        if echo_clip is None:
            echo_clip = LongCLIP(root / "models/LongCLIP-B/longclip-B.pt", store)
            echo_encoder = echo_clip.image
        echo = EchoBackground(echo_model if echo_model.is_absolute() else root / echo_model,
                              echo_clip, image_encoder=echo_encoder)
        echo.max_turns = settings.echo_max_turns
        store.set_meta("runtime", {**store.meta("runtime", {}), "echo_model": echo.version})
    retriever = Retriever(store, gateway, emb, images, settings, echo)
    memory = MemorySystem(store, gateway, emb, images, retriever, settings)
    try:
        if args.command in ("replay", "benchmark"):
            turns = load_scenario(root / "data/MemGallery", args.scenario)
            memory.replay(turns, args.limit, finish=not args.no_final_flush,
                          progress=lambda event: print(json.dumps(event), flush=True))
        if args.command in ("evaluate", "benchmark"):
            if args.command == "benchmark":
                write_json(output / "construction-audit.json", audit_store(store))
            from .evaluation import evaluate_scenario
            result = evaluate_scenario(memory, root / "data/MemGallery",
                                       progress=lambda event: print(json.dumps(event), flush=True))
            print(json.dumps({"evaluation": result["overall"]}), flush=True)
        elif args.command == "ask":
            if not args.question:
                raise SystemExit("--question is required for ask")
            previous = store.all("turn")
            if previous:
                speakers = previous[-1]["speakers"]
            else:
                source = root / "data/MemGallery/data/dialog" / (args.scenario + ".json")
                speakers = profile_speakers(json.loads(source.read_text()) if source.is_file() else {})
            # Online relative time belongs to today's interaction, not the last
            # archived dataset session. Historical simulations can pass --date.
            day = date.fromisoformat(args.date).isoformat() if args.date else date.today().isoformat()
            identifier = stable_id("query_v2", args.question, store.revision, day, len(previous),
                                   MATCHER_VERSION, ANSWER_PROTOCOL, RETRIEVAL_VERSION, speakers,
                                   settings.to_dict(), READER, PLANNER, *([echo.version] if echo else []))
            current = {"id": identifier, "key": f"{args.scenario}::{identifier}", "scenario": args.scenario,
                       "session_id": "application", "date": day, "date_precision": "day",
                       "user": args.question, "user_images": [], "source_file": None,
                       "ordinal": max((t["ordinal"] for t in previous), default=-1) + 1}
            if speakers:
                current["speakers"] = dict(speakers)
            answer, trace = memory.answer(current, persist=args.persist)
            result = {"question": args.question, "answer": answer, "trace": trace}
            write_json(output / "queries" / (identifier + ".json"), result)
            print(json.dumps(result, indent=2), flush=True)
    finally:
        runtime = store.meta("runtime", {})
        runtime.update({"peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                        "embedding_stats_last_process": emb.stats, "sam_stats_last_process": sam.stats,
                        "image_stats_last_process": images.stats})
        store.set_meta("runtime", runtime)
        report = audit_store(store)
        print(json.dumps({"audit": str(output / "audit.json"), "completed_rounds": report["completed_rounds"],
                          "counts": report["counts"], "integrity_errors": report["integrity_errors"],
                          "validation_issues": report["validation_issues"],
                          "call_counts": report["call_counts"], "usage": report["usage"]}), flush=True)


if __name__ == "__main__":
    main()

