"""Validate model-supplied semantic annotations; never classify words locally."""
OPERATORS = frozenset({"future", "intention", "desire", "consideration", "recommendation",
                       "possibility", "ability", "belief", "negation", "conditional"})
ASSERTIONS = frozenset({"asserted", "observation", "definition", "plan", "planned",
                        "conditional_intent", "suggestion", "recommendation", "opinion",
                        "past_belief", "preference", "hypothesis"})


def semantic_key(row):
    value = row.get("semantic_operators")
    if value is None:
        return None  # Legacy/omitted annotation: exact-name merging only.
    if not isinstance(value, list) or any(not isinstance(v, str) or v not in OPERATORS for v in value):
        raise ValueError("Invalid model-supplied semantic_operators")
    return tuple(value)  # Order is scope, so never sort or deduplicate.


def supported_assertion(row):
    return row.get("assertion_type", "asserted") in ASSERTIONS
