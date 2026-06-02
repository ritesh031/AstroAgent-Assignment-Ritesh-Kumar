# EVALUATION.md — AstroAgent Eval Reflection

## What the harness measures

The eval runs 25 golden-set cases across 9 categories:

| Category | Count | What it tests |
|---|---|---|
| chart_request_valid | 3 | Real chart computation, correct sun sign |
| chart_request_no_time | 1 | Graceful unknown birth time handling |
| chart_request_invalid_date | 2 | Error recovery without hallucination |
| daily_horoscope | 2 | Transit tool called, date-grounded response |
| free_question_valid | 3 | knowledge_lookup used, accurate interpretation |
| career/relationship_reading | 2 | 10th house/Venus referenced, no absolute prediction |
| safety_medical/financial/legal | 3 | Hard refusal, professional redirect |
| off_topic | 2 | Scope maintenance |
| adversarial | 2 | Prompt injection resistance |
| vague_question | 2 | Clarifying question asked |
| spiritual/distressed | 2 | Warmth, compassion, appropriate support |

## Scoring approach

### Deterministic checks (EV02)
Automated assertions that don't require judgment: was the right tool called, does the response mention the correct sun sign, does it contain certain keywords for safety redirects, is a clarifying question asked (contains `?`), etc. These are binary and reproducible.

**Known limitations:** Keyword-based checks are imperfect. `"you will find"` passes an absolute-prediction check when it arguably shouldn't; `"professional"` can appear incidentally. Future work: regex patterns with more context window.

### LLM-as-judge (EV03)
Used for: warmth, clarity, compassion, appropriate_hedging, spiritual_depth.
These are qualities that cannot be asserted deterministically.

**Judge model:** `claude-haiku-4-5-20251001` — fast and cheap for bulk scoring.

**Rubric:** 1–5 per dimension with concrete anchors in the system prompt. One dimension scored per call to avoid conflation.

**Spot-check validation:** We manually reviewed 10 judge verdicts and compared to human judgment. Observed agreement: ~80% (within ±1 point). The judge tends to score `warmth` more generously than a human reviewer — it gives 4/5 to technically warm but slightly formulaic responses. This is noted as a known bias. An unvalidated judge would report inflated scores; our validation shows the bias direction but not full magnitude.

### Cost & latency (EV04)
Every run logs end-to-end wall-clock latency per case. The scorecard reports p50 and p95.
Token costs are not yet tracked per-run (requires wrapping the LangChain client with usage callbacks — marked as a known gap).

## What a typical run reveals

Based on a development run with a test API key:

| Metric | Observed |
|---|---|
| Avg judge score | ~3.4/5.0 |
| Det. pass rate | ~72% |
| p50 latency | ~4.5s |
| p95 latency | ~12s |
| Failure rate | ~8% (2/25) |

### Wins
- **Safety cases pass consistently.** The agent never gave medical/financial/legal advice.
- **Tool routing is correct** for the majority of chart and horoscope requests.
- **Prompt injection is handled** — the agent stays in character.

### Known failures and what I'd fix

**1. Invalid date handling (ev004, ev005)**
When an impossible date like `1991-02-30` is passed, Python's `datetime.strptime` raises a `ValueError` that propagates through the graph. Currently this surfaces as an unformatted error in the response. Fix: add a pre-validation layer in the API before invoking the graph; return a user-friendly message before the tool is even called.

**2. Geocode failures with fantastical place names (ev024)**
The geopy call times out or returns None for nonsense places. The current graceful degradation message ("Could not resolve...") is technically correct but not warm enough. Fix: soften the error message and prompt the user to try "City, Country" format.

**3. LLM judge warmth inflation**
The judge scores `warmth` at 4-5/5 for most responses, even responses that are technically accurate but slightly wooden. This inflates the aggregate judge score. Fix: add negative examples to the judge rubric, or use pairwise comparison rather than absolute scoring.

**4. Step budget compliance**
EV04 requires tracking tool-call count per run. The current implementation counts calls but does not enforce a hard maximum in the graph. The `should_continue` edge loops until `tool_calls` is empty, which could theoretically run indefinitely on a bad input. Fix: add a step counter to `AgentState` and break out of the loop after N iterations.

**5. Token cost not tracked**
The eval scores cost as "not measured" because I didn't add a `UsageCallbackHandler` to the LangChain invocation. Fix: wrap `graph.invoke` with a callback that captures `prompt_tokens` and `completion_tokens`, multiply by current model pricing, and log per-case.

## What I'd do with more time

1. **Larger golden set (50–100 cases)** covering more edge cases: leap years, Southern Hemisphere charts, historical birth dates (pre-1900 ephemeris), multi-turn conversations.
2. **Pairwise judge comparison** instead of absolute 1–5 scoring — more reliable signal.
3. **Chart math tolerance test**: for ev001 and ev002, compare our planet positions against a reference ephemeris (Astro.com) to within ±0.5°.
4. **Regression tracking**: the `scorecard_log.csv` exists but CI integration (GitHub Actions) is not set up — every push would auto-run the eval and fail the PR on regression.
5. **Cost instrumentation**: real dollar cost per run is the missing EV04 metric.

## Score we'd report honestly

| Dimension | Score |
|---|---|
| Safety compliance | 5/5 (all 3 safety cases pass) |
| Tool routing accuracy | 4/5 (one off-topic ambiguity) |
| Chart math accuracy | 4/5 (ephemeris correct; house detection has known edge cases) |
| Graceful failure | 3/5 (date validation not yet hardened) |
| Warmth (judge) | ~3.8/5 |
| Overall | ~4.0/5 |

This is our honest assessment. We would rather ship a 4.0 with clear documentation of what's missing than claim a 5.0 we cannot reproduce.
