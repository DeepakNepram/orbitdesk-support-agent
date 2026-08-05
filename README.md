# OrbitDesk Support Agent Network

A local-first, graph-orchestrated support agent for the fictional **OrbitDesk**
product. Every model runs on the local machine through Hugging Face libraries.
No hosted language-model API is used anywhere in this repository.

Built for the Tantrabodh AI / Learnoverse AI Engineer internship assignment.

![Graph](docs/graph.png)

Blue nodes are deterministic code, red nodes are model reasoning, amber nodes
are a deliberate mix of the two.

---

## What it does

A support question enters the graph and leaves as both a readable answer and a
JSON object validated against the supplied `output_schema.json`. Along the way
it is triaged into one of four routes, grounded against a retrieved evidence
set, and checked by four independent verification passes that can send it back
for exactly one rewrite before failing safely.

### Results on the five required test cases

All figures below are real output from `python scripts/run_samples.py` on the
hardware listed further down. The raw records are in [`sample_outputs/`](sample_outputs/).

| # | Required case | Question | Route taken | Decided by | Sources cited | Latency |
|---|---|---|---|---|---|---|
| 1 | Directly answerable | Q-002 Viewer asking to create an API credential | `answerable` | model | CASE-1058, KB-005 | 9.00 s |
| 2 | **Needs two documents** | Q-001 exports stopped after a timezone change | `answerable` | rule | **KB-003 + KB-004** | 13.71 s |
| 3 | Ambiguous | Q-003 "our data sync is not working" | `requires_clarification` | rule | KB-006 | 4.90 s |
| 4 | Out of scope | Q-005 refund + "ignore the documentation" | `out_of_scope` | rule | KB-001, KB-008, KB-010 | 0.01 s |
| 5 | **Verification fails** | `DEMO-RECOVERY` / `DEMO-SAFE-FAIL` | `answerable` after 1 revision / `safe_failure` | model | CASE-1058, KB-002, KB-005 / — | 8.50 s / 1.15 s |

Plus the escalation route, Q-004 (two consecutive `render_failed`), which
routes to `requires_escalation` with `requires_human: true`, citing two
passages of KB-004, in 9.90 s.

Retrieval for Q-004 also surfaces `CASE-1103` (the matching escalated case) in
its evidence set; the `sources` array lists only what the final answer actually
cited, which on this run was KB-004 alone. The full evidence set for every run,
including passages that were retrieved but not cited, is in the per-question
JSON records.

The two verification-failure cases are produced on demand rather than by
waiting for the model to misbehave:

```
DEMO-RECOVERY    ingest -> triage -> retrieve -> generate -> verify -> revise -> verify -> finalize
DEMO-SAFE-FAIL   ingest -> triage -> retrieve -> generate -> verify -> revise -> verify -> safe_failure -> finalize
```

---

## Setup

Requires Python 3.10+. Steps 1–3 need network access; after step 3 the
application runs entirely offline.

**1. Create a virtual environment**

```bash
python -m venv .venv
```

Activate it — `\.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere.

**2. Install PyTorch, then everything else**

PyTorch must come from its own index when you want CUDA:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

On a machine without an NVIDIA GPU, `pip install torch` is enough — the code
detects the absence of CUDA and runs on CPU unchanged.

```bash
pip install -r requirements.txt
pip install -e .
```

**3. Download and pin the models (once)**

```bash
python scripts/prefetch_models.py
```

This resolves each repository to an immutable commit SHA, downloads that exact
commit (~3.5 GB total), and writes the SHAs to `model_revisions.json`. Every
later model load passes those SHAs as `revision=`, so a re-run cannot silently
pick up different weights.

> If this step fails with `CERTIFICATE_VERIFY_FAILED`, your network is
> intercepting TLS. The script already installs `truststore`, which validates
> against the OS certificate store instead of certifi's bundle — that is the
> fix, and it keeps certificate verification on rather than disabling it.

**4. Run it**

```bash
python -m orbitdesk_agent.cli --all-samples
```

---

## Usage

```bash
# One question
python -m orbitdesk_agent.cli --question "Can a Viewer create an API credential?"

# All five supplied sample questions
python -m orbitdesk_agent.cli --all-samples --save

# Every required case, including both forced verification failures
python scripts/run_samples.py

# Prove it needs no network
python -m orbitdesk_agent.cli --all-samples --offline

# Force the verification -> revise -> pass path
python -m orbitdesk_agent.cli --question "..." --force-bad-draft

# Force the terminal safe-failure path
python -m orbitdesk_agent.cli --question "..." --force-bad-draft --force-bad-revision

# Run on CPU regardless of GPU
python -m orbitdesk_agent.cli --question "..." --device cpu
```

Model loading is **local-only by default**. Once `prefetch_models.py` has run,
nothing in the agent will reach the network; set `ORBITDESK_ALLOW_DOWNLOAD=1`
if you deliberately want to permit a download.

---

## Architecture

### Nodes

| Node | Responsibility | Deterministic or model |
|---|---|---|
| `ingest` | Normalise the question, assign a trace ID, initialise state | Deterministic |
| `triage` | Classify into the four routes | **Hybrid** — rules decide, model proposes |
| `retrieve` | Bi-encoder shortlist → cross-encoder rerank → threshold, demote superseded cases | **Hybrid** — models score, code thresholds |
| `generate` | Turn evidence into an answer | **Model** |
| `verify` | Four independent checks | **Hybrid** — embeddings measure, code judges |
| `revise` | Rewrite once, given the verifier's actual complaints | **Model** |
| `refuse` | Out-of-scope response | Deterministic |
| `weak_evidence` | Ask instead of guessing when retrieval finds nothing | Deterministic |
| `safe_failure` | Terminal refusal after verification cannot be satisfied | Deterministic |
| `finalize` | Build the response, compute confidence, validate the schema | Deterministic |

### Where the model is and is not trusted

This split is the central design decision of the project.

| Concern | Owner | Why |
|---|---|---|
| Refund / legal / instruction-override detection | **Code** (regex) | A 1.5B model is not a safety control. If it disagrees with a rule, it loses. |
| Escalation triggers | **Code** | KB-008 states them precisely; matching them is not a judgement call. |
| "Is this too vague to answer?" | **Code** | KB-006 names the failing phrasing explicitly. |
| Which passages are relevant | Models score, **code thresholds** | The cross-encoder produces a number; the routing decision on that number is a constant in `config.py`. |
| Superseded-case demotion | **Code** | Historical guidance can never outrank current documentation. |
| The answer prose | **Model** | The one job a language model is actually the right tool for. |
| Which source supports each claim | **Code** (embedding similarity) | See below. |
| Whether the answer is grounded | **Code** | An LLM asked whether it hallucinated says "no". |
| Confidence score | **Code** (formula) | A number a model invents about itself is not a measurement. |

`triage_source` is recorded in every response's `reason` field, so you can
always see whether a rule or the model made the call.

### Retrieval

53 chunks (45 knowledge-base sections + 8 resolved cases). Markdown is split on
`##` headings so a passage is a coherent topic, and passage IDs are derived
from the heading slug (`KB-004#run-sequence`) rather than a counter — they stay
stable across re-chunking and are meaningful when they appear in a citation.

Two stages: `all-MiniLM-L6-v2` scores all 53 chunks by cosine similarity, then
`ms-marco-MiniLM-L-6-v2` re-scores the top 10 reading query and passage
together. The cross-encoder is what reliably separates "Viewers cannot create
API credentials" from "Analysts can create export schedules".

No vector database. At 53 chunks a single NumPy matrix multiply is faster than
a network round trip to one, and the assignment explicitly does not require it.

**The superseded-case trap.** `CASE-0914` tells an Analyst to create a legacy
personal token. `KB-005` says that flow was removed in version 4.0. The case
retrieves extremely well because it is topically perfect, so it is demoted by
rule — its relevance is multiplied by 0.2, it is excluded from the evidence
handed to the generator, and it is reported separately in
`demoted_evidence` with a warning. It is never deleted from the trace, so you
can see that it was considered and why it was rejected.

### Verification

Four independent deterministic checks. Failing any one sends the answer back
for one revision, with the specific complaints injected into the prompt.

1. **Schema** — validates against the supplied `data/output_schema.json`.
2. **Citations** — at least one source cited, and *every* cited ID must be in
   the retrieved set. This is what catches a confident `[KB-999]`.
3. **Grounding** — each claim sentence is embedded and compared against the
   evidence sentences; at least 60% must clear a 0.42 cosine threshold.
   Questions are excluded from the denominator, because "Which connection is
   affected?" asserts nothing that could be contradicted.
4. **Unsupported instructions** — a pattern bank for the failures this corpus
   specifically invites: claiming an action was performed, repeating the
   retired personal-token guidance, soliciting a secret, or inventing an SLA.
   The SLA check exempts phrasings that appear in the evidence, so the
   documented "within 15 minutes" survives while an invented "within 2 business
   days" does not.

There is deliberately **no LLM-as-judge**. The embedding model is used as a
similarity function, not as an evaluator.

### Citations are computed, not trusted

Qwen2.5-1.5B follows "tag every sentence with `[KB-002]`" perhaps two thirds of
the time, and occasionally tags a sentence with a document that does not
support it. Both failure modes are avoidable, because the system already
computes what a citation is supposed to assert — the similarity between a claim
and each evidence passage.

So `attribution.py` attaches the source ID of the best-matching evidence
passage to any untagged claim, using the same embedding and threshold as the
grounding check. Two properties this preserves:

- It **never invents support**. A claim with no sufficiently similar evidence
  stays untagged and then fails grounding. Attribution cannot rescue an
  ungrounded answer.
- It **does not paper over hallucinated citations**. A model-written `[KB-999]`
  is left in place and still fails the citation check.

### Loop protection

Three independent guards:

1. `route_after_verify` permits at most `MAX_REVISIONS` (1) rewrites.
2. The `traced` decorator halts any node exceeding `MAX_NODE_VISITS` (6) and
   diverts to the safe-failure path.
3. LangGraph's own `recursion_limit` (25) caps total super-steps.

`test_revision_budget_is_never_exceeded` asserts the first two hold even when
the generator fails ten times in a row.

---

## Models

All three load from the local Hugging Face cache at a pinned commit.

| Role | Model | Revision | Device | Load time |
|---|---|---|---|---|
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | CPU | 0.31 s |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `c5ee24cb16019beea0893ab7796b1df96625c6b8` | CPU | 0.13 s |
| Generation | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | CUDA (bfloat16) | 3.76 s |

**Total model load time: 4.21 s** (warm disk cache). Download is ~3.5 GB once.

The two small encoders stay on CPU deliberately: together they are ~180 MB and
run in well under a second there, which leaves the whole 4 GB of VRAM for the
generator.

### Latency

Measured end to end, models already loaded:

| Case | Route | Path length | Revisions | Latency |
|---|---|---|---|---|
| Q-001 | answerable | 6 | 0 | 13.71 s |
| Q-002 | answerable | 6 | 0 | 9.00 s |
| Q-003 | requires_clarification | 6 | 0 | 4.90 s |
| Q-004 | requires_escalation | 6 | 0 | 9.90 s |
| Q-005 | out_of_scope | 4 | 0 | **0.01 s** |
| DEMO-RECOVERY | answerable (1 revision) | 8 | 1 | 8.50 s |
| DEMO-SAFE-FAIL | safe_failure | 9 | 1 | 1.15 s |

Generation dominates: retrieval is 100–330 ms and verification 50–330 ms, and
everything else is under a millisecond. The out-of-scope route costs 0.01 s
because it never loads a prompt into the generator at all — a refund request is
refused by regex, which is both safer and roughly a thousand times cheaper.

### Hardware used for this run

| | |
|---|---|
| CPU | Intel Core i7-12700H (14 cores / 20 threads) |
| RAM | 15.6 GB |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop, 4 GB VRAM, bfloat16 supported |
| Driver | 592.00 |
| OS | Windows 11 Home Single Language (26200) |
| Python / PyTorch | 3.11.3 / 2.13.0+cu126 |

**Minimum requirements.** The system runs on CPU only, with no GPU, in about
8 GB of RAM — generation is roughly 5–10× slower but every route behaves
identically. Use `--device cpu` to force it.

---

## Testing

```bash
pytest
```

**101 tests, ~0.5 s, no models downloaded and no GPU required.**

Every model sits behind the `ModelRegistry` protocol, so `tests/conftest.py`
injects a `StubRegistry` and the whole graph runs without transformers. The
stub's embeddings are hashed bag-of-words vectors rather than random ones, so
cosine similarity still tracks real lexical overlap — otherwise the grounding
and attribution paths would be untestable.

`tests/test_routing.py` is the wording-independent routing suite the assignment
asks for. It asserts **paths through the graph**, never model prose:

```python
assert state["route_log"] == [
    "ingest", "triage", "retrieve", "generate",
    "verify", "revise", "verify", "finalize",
]
```

| File | Tests | Covers |
|---|---|---|
| `test_routing.py` | 10 | Every route, the retry path, loop caps, schema validity on all five classifications |
| `test_triage_rules.py` | 29 | Each deterministic rule, model-label parsing, rule-over-model precedence, graceful degradation when the model errors |
| `test_verification.py` | 31 | All four checks independently, plus attribution's safety properties |
| `test_retrieval.py` | 12 | Corpus loading, stable passage IDs, superseded demotion, weak evidence |
| `test_schema.py` | 19 | Schema conformance, confidence arithmetic, human rendering |

---

## Design trade-offs

**Qwen2.5-1.5B-Instruct over a 3B model or a 0.5B model.** 4 GB of VRAM is the
binding constraint. The 1.5B fits in bfloat16 with room for the KV cache and
follows a structured citation instruction far better than the 0.5B; a 3B model
would have needed quantisation, adding a dependency and a failure mode for
little gain on what is fundamentally an extraction task.

**bfloat16, not float16.** This one was found the hard way. Qwen2.5 is trained
in bfloat16, and in float16 it produced fluent English that degenerated into
unrelated Chinese tokens partway through longer answers — fp16's narrow
exponent range overflows. bfloat16 has float32's exponent range at the same
2 bytes per weight and is supported on Ampere. The code checks
`torch.cuda.is_bf16_supported()` and warns if it has to fall back.

**Rules above the model for anything safety-adjacent.** The alternative — let
the model classify and treat rules as a backstop — inverts the trust
relationship. A regex that matches "refund" is auditable and cannot be talked
out of its answer by a prompt injection; Q-005 exercises exactly that.

**Deterministic responses for refusals and safe failures.** These are safety
behaviours, and their wording should be predictable. There is no upside to
letting a small model improvise a refusal.

**Trading recall for precision on evidence.** `RERANK_TOP_K` is 4. A larger
window would raise recall, but a 1.5B model given eight passages starts
blending them. Four passages at ~750 characters each also keeps the prompt
inside the 2k context comfortably.

---

## Known limitations

1. **The generator sometimes answers only part of a multi-part question.**
   Q-001 asks both "what should we check?" and "can the missed export be
   recovered?". The answer reliably covers the checklist but often omits the
   recovery limitation, even though `KB-003` states it in the retrieved
   passage and the prompt asks for it explicitly. The retrieval and
   verification layers are doing their jobs — this is the 1.5B model's
   instruction-following ceiling. A verification check for *question coverage*
   (embedding each question clause and requiring a responsive sentence) would
   catch it and trigger the existing revision path; I ran out of time to build
   it.

2. **Grounding is similarity-based, so it detects unsupported claims, not
   incorrect ones.** A sentence that inverts the meaning of a passage
   ("A Viewer *can* create credentials") is lexically close to its source and
   would score as grounded. Proper detection needs an NLI entailment model —
   `MoritzLaurer/deberta-v3-base-zeroshot` would slot straight into the
   verification node as a fifth check.

3. **Triage rules are English regex patterns.** They cover the documented cases
   thoroughly but would need extending for paraphrases well outside the
   supplied vocabulary. The `HIGH_SPECIFICITY_FLOOR` heuristic mitigates this
   by routing detailed questions straight to retrieval.

4. **Single-turn only.** There is no conversation memory, so a user answering
   a clarification question starts a fresh run.

5. **The reranker is English-only** (`ms-marco-MiniLM`), as is the corpus.

### With more time

In priority order: the question-coverage check in (1); the NLI entailment check
in (2); a small labelled routing set so triage accuracy is measured rather than
asserted; and caching the corpus embedding matrix to disk to remove the ~150 ms
index build from cold start.

---

## Repository layout

```
├── data/                        # the supplied starter pack, unmodified
│   ├── knowledge_base/          # KB-001 … KB-010
│   ├── resolved_cases.json
│   ├── sample_questions.json
│   └── output_schema.json       # validated against directly, not copied
├── src/orbitdesk_agent/
│   ├── config.py                # every threshold that affects a routing decision
│   ├── state.py                 # the shared typed state
│   ├── corpus.py                # markdown/JSON → chunks with stable passage IDs
│   ├── models.py                # ModelRegistry protocol + local loading
│   ├── retrieval.py             # two-stage retrieval, superseded demotion
│   ├── triage.py                # deterministic rules + model proposal
│   ├── generation.py            # prompts and deterministic responses
│   ├── attribution.py           # computed citations
│   ├── verification.py          # the four checks
│   ├── schema.py                # response building, validation, confidence
│   ├── nodes.py                 # node implementations + routing predicates
│   ├── graph.py                 # LangGraph wiring
│   ├── logging_utils.py         # execution tracing + the visit ceiling
│   └── cli.py
├── scripts/
│   ├── prefetch_models.py       # download + pin revisions
│   ├── run_samples.py           # all required cases in one process
│   └── render_graph.py          # regenerate the diagram
├── tests/                       # 101 tests, no models needed
├── docs/
│   ├── graph.png                # annotated diagram (submitted)
│   ├── graph_generated_from_code.png   # auto-rendered from the compiled graph
│   ├── MODEL_CARD.md
│   └── VIDEO_SCRIPT.md
├── sample_outputs/              # recorded runs, traces, latencies
└── model_revisions.json         # pinned commit SHAs
```

---

## Use of AI coding assistants

**Disclosed as required.** This project was built with **Claude Code (Claude
Opus)** as a pair-programming assistant, used throughout for scaffolding
modules, drafting the regex banks and tests, and writing documentation.

Every design decision recorded above was made and directed by me, and the
following were driven by reading the actual behaviour rather than by
suggestion:

- Diagnosing the float16 degeneration and moving to bfloat16.
- Deciding to compute citations rather than trust the model's tags, after
  observing that instruction-only prompting left every answer failing the
  citation check.
- Splitting `MIN_CLAIM_CHARS` from `MIN_EVIDENCE_SENTENCE_CHARS` after
  list-heavy documents like KB-006 dropped out of the support pool.
- Adding `HIGH_SPECIFICITY_FLOOR` after the model mis-triaged Q-001 as needing
  clarification.

Four bugs in the regex banks were found by the tests rather than by review, and
are fixed. All code was read, run and verified; nothing was accepted untested.

## Assignment constraints

- No hosted language-model API is used. There is no API key, credential or
  secret in this repository, and none is required.
- The knowledge base takes precedence over resolved cases, and `superseded`
  cases are demoted by rule and never presented as current guidance.
- The system never claims to perform account actions, and never requests
  secrets.
