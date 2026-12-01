"""Full-scene evaluation: held-out answers/clues never enter generation or retrieval."""
import hashlib
import json
from pathlib import Path
from .dataset import load_scenario, check_replay_prefix
from .metrics import aggregate, score_answer
from .prompts import EVAL_READER, PLANNER
from .util import stable_id, write_json
from .matching import MATCHER_VERSION
from .answers import ANSWER_PROTOCOL
from .retrieval import RETRIEVAL_VERSION

UPSTREAM_REVISION = "a93959e1e978a6a7d77798ae92c2ffe41c538c62"
UPSTREAM_METRICS = "https://github.com/YuanchenBei/Mem-Gallery/blob/" + UPSTREAM_REVISION + "/benchmark/memengine/evaluate/evaluation.py"


def evaluate_scenario(memory, dataset_root, progress=None):
    store = memory.store
    turns = load_scenario(dataset_root, store.scenario)
    if {t["id"] for t in store.all("turn")} != {t["id"] for t in turns} or store.pending():
        raise ValueError("Evaluation requires the complete scenario and an empty pending cache.")
    check_replay_prefix(store.all("turn"), turns)
    source = Path(dataset_root) / "data/dialog" / (store.scenario + ".json")
    document = json.loads(source.read_text())
    questions = document["human-annotated QAs"]
    before = store.revision
    rows = []
    # ECHO answers are a different system: keep their results apart from the fact-only evaluation.
    echo = getattr(getattr(memory, "retriever", None), "echo", None)
    echo = echo if getattr(memory, "settings", None) and memory.settings.echo_enabled else None
    output = store.directory / ("evaluation-echo" if echo else "evaluation")
    manifest = {"scenario": store.scenario, "rounds": len(turns), "questions": len(questions),
                "memory_revision": before, "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "protocol": "Build all scenario interactions chronologically, then answer every held-out QA independently.",
                "input_policy": "Question, original question image and speaker name metadata; answers, clues, persona summaries, session annotations and supplied captions are not model inputs.",
                "retrieval_version": RETRIEVAL_VERSION, "speakers": turns[-1].get("speakers"),
                "metric_source": UPSTREAM_METRICS,
                "metrics": "Macro mean per-question Porter-stemmed token F1 and normalized sentence BLEU-1 (NLTK method1); scale 0..1.",
                "reader_prompt": EVAL_READER, "planner_prompt": PLANNER,
                "matcher": MATCHER_VERSION, "answer_protocol": ANSWER_PROTOCOL,
                "settings": memory.settings.to_dict() if hasattr(memory, "settings") else store.meta("settings", {})}
    if echo:
        manifest["echo_model"] = echo.version
    write_json(output / "manifest.json", manifest)
    failures = 0
    for number, qa in enumerate(questions, 1):
        # Prepare inputs before reading the reference answer or clue annotations.
        qid = stable_id("eval_raw_v2", store.scenario, number, qa["question"], before, EVAL_READER, PLANNER,
                         MATCHER_VERSION, ANSWER_PROTOCOL, RETRIEVAL_VERSION, manifest["speakers"], manifest["settings"],
                         getattr(getattr(memory, "gateway", None), "model", None),
                         getattr(getattr(memory, "gateway", None), "url", None),
                         getattr(getattr(memory, "emb", None), "version", None), qa.get("question_image"),
                         *([echo.version] if echo else []))
        current = {"id": qid, "key": store.scenario + "::" + qid, "scenario": store.scenario,
                   "session_id": "evaluation", "date": turns[-1]["date"], "date_precision": "day",
                   "user": qa["question"], "user_images": [], "ordinal": len(turns) + number,
                   "source_file": None, "evaluation_query": True}
        if turns[-1].get("speakers"):
            current["speakers"] = dict(turns[-1]["speakers"])
        if qa.get("question_image"):
            path = (source.parent / qa["question_image"]).resolve()
            if not path.is_file() or not path.is_relative_to(Path(dataset_root).resolve()):
                raise ValueError("Invalid evaluation image path")
            iid = path.stem
            current["user_images"].append({"id": iid, "key": store.scenario + "::" + iid,
                "path": str(path), "turn_id": qid, "role": "user", "attachment_origin": "evaluation_query"})
        cached = store.get("evaluation_prediction", qid)
        if cached and cached["status"] == "ok":
            prediction = cached
        else:
            try:
                answer, trace = memory.answer(current, persist=False, reader_prompt=EVAL_READER)
                prediction = {"id": qid, "number": number, "question": qa["question"],
                              "prediction": answer, "status": "ok", "trace": trace}
                failures = 0
            except Exception as exc:
                # The benchmark scores the answer text, not our field protocol. When the reader
                # replies with prose instead of an Answer: line, score that prose rather than
                # dropping the question; the raw output is already saved by memory.answer.
                raw = (store.get("reader_output", qid) or {}).get("raw_output", "")
                if type(exc).__name__ == "ValueError" and "nonempty final Answer" in str(exc) and raw.strip():
                    prediction = {"id": qid, "number": number, "question": qa["question"],
                                  "prediction": raw.strip(), "status": "ok", "unlabeled_answer": True,
                                  "trace": {}}
                    failures = 0
                else:
                    prediction = {"id": qid, "number": number, "question": qa["question"],
                                  "prediction": "", "status": "error", "error_type": type(exc).__name__,
                                  "reason": str(exc)[:300]}
                    failures += 1
            store.put("evaluation_prediction", qid, prediction)
            write_json(output / "predictions" / f"{number:03d}.json", prediction)
        # Scoring is downstream of the saved prediction and cannot affect prompts.
        result = {k: v for k, v in prediction.items() if k != "trace"}
        result.update({"reference": qa["answer"], "category": qa["point"],
                       **score_answer(prediction["prediction"], qa["answer"])})
        rows.append(result)
        metrics = {**manifest, "answered": len(rows), **aggregate(rows)}
        write_json(output / "answers.json", rows)
        write_json(output / "metrics.json", metrics)
        if progress:
            progress({k: result[k] for k in ("number", "category", "status", "prediction", "f1", "bleu1")})
        if store.revision != before or store.pending() or len(store.all("turn")) != len(turns):
            raise AssertionError("Evaluation modified dialogue memory")
        if failures >= 3:
            raise RuntimeError("Three consecutive evaluation failures; progress saved for resume.")
    return metrics

