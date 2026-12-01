"""Keep dialogue speaker names separate from transport roles and source IDs."""


def profile_speakers(document):
    # Identity metadata only; persona summaries/traits are not dialogue evidence.
    name = document.get("character_profile", {}).get("name")
    return {"user": name.strip() if isinstance(name, str) and name.strip() else "User",
            "assistant": "Assistant"}


def speaker_name(turn, role):
    return turn.get("speakers", {}).get(role) or role.upper()


def dialogue_message(turn, role):
    message = {"role": role, "id": f"{turn['id']}:{role}", "text": turn[role]}
    if turn.get("speakers", {}).get(role):
        message["speaker"] = turn["speakers"][role]
    return message


def check_speakers(previous, incoming):
    """Do not reuse an old graph as if adding display names repaired its entities."""
    if previous.get("speakers") != incoming.get("speakers"):
        raise ValueError("Speaker metadata differs from the stored memory. Rebuild in a fresh output; "
                         "renaming dialogue headers cannot repair previously extracted entities.")


def check_named_history(turns):
    if any(not t.get("speakers", {}).get("user") or not t.get("speakers", {}).get("assistant") for t in turns):
        raise ValueError("This memory predates named-speaker extraction. Rebuild in a fresh output; "
                         "the old graph remains available through inspect.")
