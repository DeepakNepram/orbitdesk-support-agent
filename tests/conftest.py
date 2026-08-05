"""Shared test fixtures.

The important object here is ``StubRegistry``: a complete stand-in for the
three local models that satisfies the same ``ModelRegistry`` protocol the real
one does. It makes the whole test suite run in about a second with no model
downloads, no GPU and no network.

The embeddings are not random. They are hashed bag-of-words vectors, so cosine
similarity tracks real lexical overlap. That matters because the grounding
check and citation attribution both depend on similarity behaving sensibly --
a random-vector stub would make those paths untestable, while a stub that
returns "correct" answers directly would test nothing at all.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from orbitdesk_agent.graph import SupportAgent
from orbitdesk_agent.retrieval import Retriever
from orbitdesk_agent.state import Chunk

_DIM = 256


def _tokens(text: str) -> list[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if t]


def _hash_embed(text: str) -> np.ndarray:
    """Deterministic hashed bag-of-words vector, L2 normalised."""
    vector = np.zeros(_DIM, dtype=np.float32)
    for token in _tokens(text):
        digest = hashlib.md5(token.encode()).digest()
        vector[int.from_bytes(digest[:4], "little") % _DIM] += 1.0
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


class StubRegistry:
    """A deterministic ModelRegistry with no models behind it."""

    def __init__(
        self,
        *,
        triage_label: str = "answerable",
        answers: list[str] | None = None,
        default_answer: str = "A Viewer cannot create API credentials.",
        rerank_floor: float | None = None,
    ):
        self.triage_label = triage_label
        self.answers = list(answers or [])
        self.default_answer = default_answer
        #: When set, every passage scores this logit -- used to simulate a
        #: corpus that simply does not cover the question.
        self.rerank_floor = rerank_floor
        self.calls: list[tuple[str, int]] = []

    # -- ModelRegistry protocol -------------------------------------------

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, _DIM), dtype=np.float32)
        return np.vstack([_hash_embed(t) for t in texts])

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if self.rerank_floor is not None:
            return [self.rerank_floor] * len(passages)
        query_tokens = set(_tokens(query))
        scores = []
        for passage in passages:
            passage_tokens = set(_tokens(passage))
            if not query_tokens or not passage_tokens:
                scores.append(-8.0)
                continue
            overlap = len(query_tokens & passage_tokens) / len(query_tokens)
            # Map a 0-1 overlap onto a logit range comparable to a real
            # cross-encoder, so config.py's thresholds stay meaningful.
            scores.append(overlap * 14.0 - 4.0)
        return scores

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> str:
        # Triage asks for a handful of tokens; answers ask for hundreds. That
        # is a stable way to tell the two call sites apart without inspecting
        # prompt wording.
        kind = "triage" if max_new_tokens <= 32 else "answer"
        self.calls.append((kind, max_new_tokens))
        if kind == "triage":
            return self.triage_label
        if self.answers:
            return self.answers.pop(0)
        return self.default_answer

    def describe(self) -> dict:
        return {"stub": True}

    # -- assertions helpers -----------------------------------------------

    @property
    def answer_calls(self) -> int:
        return sum(1 for kind, _ in self.calls if kind == "answer")

    @property
    def triage_calls(self) -> int:
        return sum(1 for kind, _ in self.calls if kind == "triage")


#: An answer that fails verification on two independent checks: it claims an
#: action was performed and it cites a document that was never retrieved.
BAD_ANSWER = (
    "I have already issued the refund and reset your workspace timezone. "
    "The missed exports were recreated automatically overnight [KB-999]."
)

# Each "good" answer is phrased close to the document that a given question
# actually retrieves, so that grounding passes for the right reason. Using one
# generic answer everywhere would make the tests fail for a reason unrelated to
# routing -- which is precisely what happens if you try it.

#: Grounds against KB-002 / KB-005.
GOOD_ANSWER = (
    "A Viewer has read-only access to dashboards shared with them and cannot "
    "create API credentials. An Owner or Admin can create workspace API "
    "credentials instead."
)

#: Grounds against KB-006's list of what to ask for.
GOOD_CLARIFICATION = (
    "Please provide the connection name or ID and the current connection state. "
    "Which connection is affected?"
)

#: Grounds against KB-004 / KB-008 escalation guidance.
GOOD_ESCALATION = (
    "Escalate after two consecutive render_failed events for the same dashboard. "
    "Include the schedule ID, dashboard ID, run IDs and timestamps. Never "
    "include exported customer data in an escalation note."
)


@pytest.fixture
def stub_registry() -> StubRegistry:
    return StubRegistry()


def make_agent(registry: StubRegistry, chunks: list[Chunk] | None = None) -> SupportAgent:
    """Build a SupportAgent wired to stubs and, optionally, a custom corpus."""
    retriever = Retriever(registry, chunks)
    return SupportAgent(registry=registry, retriever=retriever)


@pytest.fixture
def agent_factory():
    return make_agent
