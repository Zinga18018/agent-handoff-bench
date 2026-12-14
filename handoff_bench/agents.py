"""Lexical retrieval and bounded handoffs; the workflow never sees gold."""
import re
from dataclasses import dataclass

STOP = set("a an the is are was were in for on of to and or what when who how does do many s".split())


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    entity: str
    field: str
    answer: str
    tier: str
    text: str


def terms(text):
    return set(re.findall(r"[a-z]+", text.casefold())) - STOP


def requested_field(question):
    q = terms(question)
    rules = [
        ("retention days", {"retention", "retain", "keeps"}),
        ("refresh cadence", {"refresh", "cadence", "frequency"}),
        ("launch month", {"launch", "month", "release"}),
        ("owner", {"owner", "owns", "contact"}),
        ("region", {"region", "regional", "deployed"}),
    ]
    # Explicit "region" outranks a contextual reference to a "launch".
    if q & rules[-1][1]:
        return "region"
    return next((field for field, keywords in rules if q & keywords), None)


class Retriever:
    def __init__(self, documents):
        self.index = [(doc, terms(doc.title), terms(doc.text)) for doc in documents]

    def search(self, question, limit=3):
        q = terms(question)
        scored = [(3 * len(q & title) + len(q & body), doc) for doc, title, body in self.index]
        return [(score, doc) for score, doc in sorted(scored, key=lambda pair: (-pair[0], pair[1].id)) if score][:limit]


class Writer:
    @staticmethod
    def draft(doc):
        return {"answer": doc.answer, "citations": [doc.id]}


class Verifier:
    @staticmethod
    def check(question, draft, doc):
        if doc.entity.casefold() not in terms(question):
            return False, "wrong entity"
        if requested_field(question) != doc.field:
            return False, "wrong field"
        if doc.tier != "approved":
            return False, "source not approved"
        if draft["citations"] != [doc.id] or draft["answer"].casefold() not in doc.text.casefold():
            return False, "claim not supported verbatim by citation"
        return True, "entity, field, source status and literal claim check passed"


def execute(question, retriever, strategy, retries=1, roles=None):
    if strategy not in ("baseline", "verify", "handoff"):
        raise ValueError("unknown strategy")
    if not isinstance(retries, int) or not 0 <= retries <= 2:
        raise ValueError("retries must be 0–2")
    ranked = retriever.search(question)
    trace = [{"role": "retriever", "event": "ranked", "candidates": [
        {"source": doc.id, "score": score, "tier": doc.tier} for score, doc in ranked
    ]}]
    max_drafts = 1 + retries if strategy == "handoff" else 1
    for index, (_, doc) in enumerate(ranked[:max_drafts]):
        draft, writer_meta = (Writer.draft(doc), {}) if roles is None else roles.draft(question, doc)
        next_possible = index + 1 < min(max_drafts, len(ranked))
        event = "draft" if draft["answer"] is not None else ("retry" if next_possible else "abstain")
        trace.append({"role": "writer", "event": event, "attempt": index + 1, **draft, **writer_meta})
        if strategy == "baseline":
            return {**draft, "trace": trace, "role_calls": len(trace)}
        if draft["answer"] is None:
            continue
        passed, reason, verifier_meta = (*Verifier.check(question, draft, doc), {}) if roles is None else roles.check(question, draft, doc)
        decision = "accept" if passed else ("retry" if next_possible else "abstain")
        trace.append({"role": "verifier", "event": decision, "attempt": index + 1, "reason": reason, **verifier_meta})
        if passed:
            return {**draft, "trace": trace, "role_calls": len(trace)}
    return {"answer": None, "citations": [], "trace": trace, "role_calls": len(trace)}
