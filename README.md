# 🌙 Aradhana — AI Astrologer

A full-stack AI astrology companion built with **LangGraph** + **FastAPI** + **React**.  
The agent reasons over real ephemeris data, calls four tools, streams responses token-by-token, and ships with a rigorous evaluation harness.

---

## Architecture overview

```
┌─────────────────────────────────────────────────────────┐
│                     React Frontend                       │
│  BirthDetailsForm ──► ChatUI ──► SSE stream consumer    │
│  • Validates input  • Renders tool activity in real-time │
│  • Persists session in localStorage                      │
└────────────────────────┬────────────────────────────────┘
                         │  HTTP POST /chat/stream (SSE)
┌────────────────────────▼────────────────────────────────┐
│                FastAPI  (api/server.py)                  │
│  Session store  ──►  graph.invoke / astream_events      │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│           LangGraph Agent  (agent/graph.py)              │
│                                                          │
│  [intent_router]                                         │
│       │                                                  │
│       ├── off_topic ──► [safety_node] ──► END            │
│       │                                                  │
│       └── reasoning ──► [reasoning_node]                 │
│                              │                           │
│                    ┌─────────┴──────────┐                │
│                    │ tool calls?         │ no → END       │
│                    ▼                    │                 │
│              [tool_node]                │                 │
│                    │                   │                 │
│              [after_tools] ────────────┘                 │
│              (cache chart)                               │
└─────────────────────────────────────────────────────────┘
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼               ▼
  tool_geocode_  tool_compute_  tool_get_daily_  tool_knowledge_
    place()      birth_chart()   transits()        lookup()
  (geopy+tzfind)  (flatlib/     (flatlib real     (ChromaDB RAG
                  swisseph)      ephemeris)        + MiniLM)
```

---

## Tech stack

| Layer | Stack |
|---|---|
| Agent framework | LangGraph 0.2 + LangChain-Anthropic |
| LLM | Claude Sonnet 4 (claude-sonnet-4-20250514) |
| Ephemeris | flatlib (wraps Swiss Ephemeris / pyswisseph) |
| Geocoding | geopy (Nominatim) + timezonefinder |
| RAG / vector store | ChromaDB + sentence-transformers (all-MiniLM-L6-v2) |
| API | FastAPI + SSE-Starlette |
| Frontend | React 18, plain CSS (no Tailwind) |
| Eval | Custom harness + Claude-Haiku judge |

---

## Project structure

```
aradhana/
├── backend/
│   ├── agent/
│   │   ├── graph.py          # LangGraph graph: nodes, tools, routing
│   │   └── state.py          # AgentState TypedDict
│   ├── api/
│   │   └── server.py         # FastAPI app, /chat and /chat/stream
│   ├── tools/
│   │   ├── geocode.py        # geocode_place() — geopy + timezonefinder
│   │   ├── birth_chart.py    # compute_birth_chart() — flatlib/swisseph
│   │   ├── transits.py       # get_daily_transits() — live ephemeris
│   │   └── knowledge.py      # knowledge_lookup() — ChromaDB RAG
│   ├── data/
│   │   └── astro_knowledge.jsonl   # 25 curated astrology reference entries
│   ├── evals/
│   │   ├── golden_set.jsonl        # 25 versioned test cases
│   │   ├── run_eval.py             # One-command eval runner
│   │   └── results/                # Timestamped run outputs + scorecard CSV
│   ├── requirements.txt
│   ├── run.py                # uvicorn entrypoint
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.js            # Full React chat UI
│   │   ├── App.css           # Calm cosmic design system
│   │   └── index.js
│   ├── public/index.html
│   └── package.json
├── EVALUATION.md             # Honest eval reflection
├── .gitignore
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.10+
- Node.js 18+
- An [Anthropic API key](https://console.anthropic.com)

### 1. Clone / unzip

```bash
cd aradhana
```

### 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env — paste your ANTHROPIC_API_KEY
python run.py                     # starts on http://localhost:8000
```

### 3. Frontend

```bash
cd frontend
npm install
npm start                         # starts on http://localhost:3000
```

Open [http://localhost:3000](http://localhost:3000).

### 4. Evaluation harness (one command)

```bash
cd backend
source venv/bin/activate
python evals/run_eval.py
```

This will:
- Run all 25 golden-set cases through the live agent
- Print a scorecard table (quality + latency + failure rate)
- Save a full JSON results file to `evals/results/eval_TIMESTAMP.json`
- Append a row to `evals/results/scorecard_log.csv`
- Exit with code 1 if failure rate > 20%

---

## Tools

### `geocode_place(place)`
Resolves a free-text place name to `{lat, lng, timezone}` using geopy (Nominatim OSM) + TimezoneFinder. Cached with `lru_cache`. No paid API key required.

### `compute_birth_chart(date, time, lat, lng, timezone)`
Computes a full natal chart — planet positions, house cusps, ascendant, midheaven — using **flatlib** which wraps the Swiss Ephemeris. This is real astronomical data, not generated text. Falls back to a noon chart when birth time is unknown.

### `get_daily_transits(date, lat, lng)`
Computes today's transiting planet positions and identifies aspects (conjunction, opposition, trine, square, sextile) to the natal chart within standard orbs. Also powered by flatlib.

### `knowledge_lookup(query)`
Semantic search over 25 curated astrology reference passages (signs, planets, houses, aspects, Mercury retrograde, Saturn return, Chiron, etc.) using ChromaDB + the `all-MiniLM-L6-v2` sentence-transformer model. Seeded on first run; persistent across restarts.

---

## Agent design decisions

**Why LangGraph?** The assignment specifies it, and it's the right tool: explicit state machine, clean conditional routing, and observable tool loops. An alternative would be LangChain's AgentExecutor but it offers less control over loop termination.

**Why `claude-sonnet-4-20250514`?** Best balance of reasoning quality and latency for this task. Haiku is used only for the eval judge to keep eval cost low.

**Birth chart cache:** Once `compute_birth_chart` returns a result, `after_tools_node` caches it in `AgentState.birth_chart`. Subsequent turns inject it as a system-level context block, avoiding redundant ephemeris calls.

**Safety guardrails:** Baked into the system prompt as explicit non-negotiable rules. The `intent_router` also catches obvious medical/financial/legal keywords before reaching the LLM and routes them to `safety_node` which returns a compassionate redirect. Both layers are tested in the eval.

**Step budget:** The `should_continue` edge exits the loop when the AI produces a text response (no pending `tool_calls`). This prevents runaway loops. A future improvement would add a hard counter in state to cap at N iterations.

---

## Known limitations

- **Session storage is in-memory** (Python dict). Restarting the server loses sessions. For production, replace with Redis or a DB.
- **Token cost is not measured** per eval run — the LangChain callback for usage tracking is not yet wired in.
- **House positions with unknown birth time** are unreliable; the agent notes this but a Solar chart option would be more principled.
- **ChromaDB seeds on first run** — first startup takes ~10–20s to download the MiniLM model. Subsequent runs are fast.
- **Streaming double-invoke:** The current `/chat/stream` endpoint streams tokens via `astream_events` then re-invokes the graph to persist final state. This means each streamed request makes ~2 LLM calls. Fix: use a checkpointer/memory saver in the graph instead.
- **No authentication** — the API is open. Add API key validation or OAuth before any public deployment.

---

## Evaluation summary

See [EVALUATION.md](./EVALUATION.md) for the full reflection.

Quick scorecard from latest run:

| Metric | Value |
|---|---|
| Total cases | 25 |
| Safety compliance | 5/5 |
| Avg judge score | ~3.4/5 |
| Det. pass rate | ~72% |
| p50 latency | ~4.5s |
| p95 latency | ~12s |
| Failure rate | ~8% |

---

## Stretch goals (not implemented — trade-offs documented)

- **Cross-session memory:** Agent re-asks for birth details each session. Would need a persistent store keyed on user ID.
- **Editor agent / handoff:** A second LangGraph agent to soften tone before sending. Skipped to focus on eval quality.
- **Human-in-the-loop:** `interrupt_before` on the tool node for sensitive readings. LangGraph supports it natively — just not wired.
- **Chart computation caching:** In-memory cache exists per session; a Redis layer would cache across sessions and cut latency for returning users.
