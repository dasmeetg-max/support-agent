# KartFlow Support Agent

An AI customer-support agent for **KartFlow**, a simulated Indian e-commerce marketplace. It handles refunds, returns, replacements, technician visits and escalations against real-looking store policies, and it decides for itself which actions are safe to take alone and which need a human.

Built as a hands-on project to understand how production agents are designed, evaluated and made safe: LangGraph orchestration, MCP tool servers, human-in-the-loop approval, a deterministic policy critic, and an eval suite tracked in Arize Phoenix.

## What the agent does

A customer writes in ("my washing machine isn't draining", "the kurta doesn't fit"). The agent looks up the order, retrieves the relevant policy, and proposes an action. Every action that changes something is checked before it runs:

```text
START ──► agent ──► route_after_agent
                     ├─ no tools ─────► reply and end
                     ├─ reads only ───► read_tools ──► agent
                     └─ any write ────► policy_critic
                                         ├─ rule broken (1st time) ──► agent (told why, revises)
                                         ├─ passes + low risk ───────► auto_execute ──► agent
                                         └─ otherwise ───────────────► supervisor (human) ──► agent
```

- **Policy critic:** plain Python rules, not AI, checking every proposed action against the database: claim windows, price limits, hygiene items, duplicates and so on. The model can't talk its way past them.
- **Risk-based autonomy:** small utility refunds, return pickups, replacements and escalations run automatically once they pass. Money-moving or costly actions go to a supervisor.
- **A "no" sticks:** once the critic or a supervisor rejects an action on an item, any further action on that item needs a person, so the agent can't route around a rejection.
- **Limits that add up:** one action per item at a time, a ₹2,000 daily auto-refund cap per customer, and a cap on auto-escalations.

## Results (eval suite: 21 scenarios × 3 runs)

| Version | What it added | Policy violations | Supervisor load* | Containment** |
|---|---|---|---|---|
| M2 | MCP tools + human approval for every write | 6.3% | 41% | 52% |
| M3.1 | Policy critic, auto-approval, sticky rejections, limits | **0%** | 17% | 38% |
| M3.2 | Return pickup + replacement tools | **0%** | n/a | **81%** |

\* Share of conversations needing a supervisor (S01–S18).
\** Share resolved with no supervisor and no Tier-2 ticket (the 7 scenarios affected by M3.2; M3.2 measured on a targeted run).

Some findings along the way:
- Writing hard rules in code mattered more than prompting. The agent proposed an out-of-window refund in 3 of 3 runs even after prompt fixes; the critic blocked it every time.
- Once escalations were auto-approved, the agent started using them to route around rejections. That led to the "a no sticks" rule.
- The evals exposed an ambiguous fashion policy, not just agent bugs. Rewording the policy text alone fixed the behaviour, even in the oldest agent version.
- A tool-classification bug: the old agent treated any tool not on its write list as a safe read, so new write tools would have run unapproved. All versions now use explicit allowlists.

## Tech stack

- **Orchestration:** LangGraph (`StateGraph`, conditional edges, `interrupt()` for human approval)
- **Model:** Google Gemini (`gemini-3.5-flash-lite`), embeddings via `gemini-embedding-001`
- **Tools:** Model Context Protocol servers over stdio (separate read and write servers)
- **Data:** PostgreSQL + pgvector (orders, customers, audit log, policy embeddings); `AsyncPostgresSaver` for durable conversations
- **Observability and evals:** Arize Phoenix (tracing, datasets, experiments, evaluators)

## Repository layout

```text
agent/
  m1_react.py          M1: single-process ReAct agent
  m2_mcp_hitl.py       M2: MCP tools + human approval for every write
  m3_critic.py         M3: policy critic + auto-approval
  m3_1_critic.py       M3.1: sticky rejections + limits
  m3_2_critic.py       M3.2: return pickup + replacement tools (latest)
  policy_rules.py      The critic's hard rules and autonomy checks (plain Python)
mcp_servers/
  read_server.py       Read-only tools: date, order lookup, policy search
  write_server.py      Actions: refund, technician visit, escalation, pickup, replacement
data/
  seed_db.py           Seeds Postgres with test customers, orders and embedded policies
  policies/*.md        Store policies (SOPs) per category
evals/
  scenarios.py         Test conversations and their answer keys
  scoring.py           Grading rules (code, not AI)
  harness.py           Plays a scenario against any agent version
  run_phoenix_experiment.py   Runs the suite as a Phoenix experiment
  run_evals.py         Same suite in the terminal (supports --only for a subset)
```

## Running it locally

Requirements: Python 3.14, Docker, and a Google AI Studio API key.

```bash
# 1. Start Postgres (pgvector) and Phoenix
docker compose up -d

# 2. Install dependencies
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env        # then edit .env

# 4. Seed the database (test orders + policy embeddings)
.venv/bin/python data/seed_db.py

# 5. Chat with the latest agent (you act as the supervisor when approval is needed)
.venv/bin/python agent/m3_2_critic.py
```

Try: *"The FabIndia kurta from ORD-5001 doesn't fit. It's unused with tags. I want to return it."*

### Running the evals

```bash
.venv/bin/python evals/run_evals.py --agent m3.2 --only S02 S11 S14   # a few scenarios, in the terminal
.venv/bin/python evals/run_phoenix_experiment.py --agent m3.2         # full suite, results in Phoenix
```

Phoenix UI: http://localhost:6006 → Datasets → `kartflow-support-v3` → Experiments.

Evals never change the database: actions are recorded at the approval step, never executed. On Gemini's free tier, a full run uses most of the 500 requests a day.

## Status and next steps

Done: M1–M3.2. Planned:
- An LLM-judge evaluator for reply quality (wrong policy reasons, leaked internals, unkept promises)
- Cost and latency per conversation on the scorecard
- A demo UI with a supervisor approval queue
- Deferred hardening: rejections remembered across conversations, re-checking in the write server before acting, an input guard
