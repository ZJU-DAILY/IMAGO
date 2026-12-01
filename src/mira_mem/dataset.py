"""Benchmark questions and supplied captions never enter runtime turns."""
import json
from pathlib import Path
from .speakers import profile_speakers, check_speakers


def load_scenario(dataset_root: Path, scenario: str) -> list[dict]:
    root = dataset_root.resolve()
    path = (root / "data" / "dialog" / f"{scenario}.json").resolve()
    if not path.is_relative_to(root / "data" / "dialog"):
        raise ValueError("Invalid scenario path")
    document = json.loads(path.read_text(encoding="utf-8"))
    speakers = profile_speakers(document)
    turns, seen, image_paths = [], set(), {}
    for session in document["multi_session_dialogues"]:
        for row in session["dialogues"]:
            tid = str(row["round"])
            if tid in seen:
                raise ValueError(f"Duplicate turn {tid}")
            seen.add(tid)
            ids, paths = row.get("image_id", []), row.get("input_image", [])
            ids = [ids] if isinstance(ids, str) else ids
            paths = [paths] if isinstance(paths, str) else paths
            if len(ids) != len(paths):
                raise ValueError(f"Unaligned image arrays at {tid}")
            images = []
            for iid, relative in zip(ids, paths):
                image = (path.parent / relative).resolve()
                if not image.is_relative_to(root) or not image.is_file():
                    raise ValueError(f"Invalid image path at {tid}")
                if iid in image_paths and image_paths[iid] != str(image):
                    raise ValueError(f"Conflicting image id {iid}")
                image_paths[iid] = str(image)
                images.append({"id": iid, "key": f"{scenario}::{iid}", "path": str(image),
                               "turn_id": tid, "role": "user", "attachment_origin": "dataset_round"})
            turns.append({"id": tid, "key": f"{scenario}::{tid}", "scenario": scenario,
                          "session_id": session["session_id"], "date": session["date"],
                          "date_precision": "day", "user": row["user"], "assistant": row["assistant"],
                          "user_images": images, "assistant_images": [],
                          "source_file": str(path), "ordinal": len(turns), "speakers": dict(speakers)})
    return turns


def user_view(turn: dict) -> dict:
    """Construct a fresh object: hidden attachment metadata is absent."""
    return {k: turn[k] for k in ("id", "key", "scenario", "session_id", "date", "date_precision",
                                 "user", "user_images", "source_file", "ordinal", "speakers") if k in turn}


def check_source_turn(previous: dict, incoming: dict):
    """A resumed turn must be the same source interaction, including attachments."""
    check_speakers(previous, incoming)
    fields = ("id", "key", "scenario", "session_id", "date", "date_precision", "ordinal",
              "user", "assistant", "user_images", "assistant_images", "source_file")
    changed = [key for key in fields if previous.get(key) != incoming.get(key)]
    if changed:
        raise ValueError(f"Replay source changed at {incoming['id']}: {', '.join(changed)}. "
                         "Use a fresh output instead of mixing histories.")


def check_replay_prefix(stored: list[dict], incoming: list[dict]):
    expected = incoming[:len(stored)]
    if [t["id"] for t in stored] != [t["id"] for t in expected]:
        raise ValueError("Stored interactions must form the exact replay prefix; "
                         "gaps, reordering and shortened prefixes would expose future history.")
    for previous, turn in zip(stored, expected):
        check_source_turn(previous, turn)


def evidence_message(turn: dict, message_id: str) -> tuple[str, str]:
    for role in ("user", "assistant"):
        if message_id == f"{turn['id']}:{role}":
            return role, turn[role]
    raise ValueError("Message does not belong to the source turn")

