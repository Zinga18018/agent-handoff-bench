"""Gold-only scorer; deliberately does not import the workflow or its verifier."""
from collections import Counter
import re


def normalize(value):
    return re.sub(r"\s+", " ", value.strip().casefold()) if value is not None else None


def assess(gold, result):
    answer = result["answer"]
    if answer is None:
        return "correct_abstain" if gold["answer"] is None else "missed_answer"
    if (normalize(answer) == normalize(gold["answer"])
            and bool(result["citations"])
            and set(result["citations"]) <= set(gold["sources"])):
        return "supported"
    return "unsupported"


def summarize(rows):
    counts = Counter(row["outcome"] for row in rows)
    n = len(rows)
    answered = counts["supported"] + counts["unsupported"]
    answerable_n = sum(row["gold"]["answer"] is not None for row in rows)
    unanswerable_n = n - answerable_n
    return {
        "n": n, **{k: counts[k] for k in ("supported", "unsupported", "correct_abstain", "missed_answer")},
        "answered": answered,
        "clean_outcome_rate": (counts["supported"] + counts["correct_abstain"]) / n if n else None,
        "answered_precision": counts["supported"] / answered if answered else None,
        "answerable_success_rate": counts["supported"] / answerable_n if answerable_n else None,
        "correct_abstention_rate": counts["correct_abstain"] / unanswerable_n if unanswerable_n else None,
        "mean_role_calls": sum(row["result"]["role_calls"] for row in rows) / n if n else None,
    }
