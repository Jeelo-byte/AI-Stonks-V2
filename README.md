# FinRL-X: Hybrid Analyst-Trader Architecture

An educational algorithmic trading system that decouples **LLM-based market analysis** from **Reinforcement Learning-based trade execution**.

---

## Architecture

```
News / SEC Filings
       │
       ▼
┌─────────────────────────┐
│   LLM Analyst Layer     │  llm_ensemble.py, llm_router.py, vector_db.py
│  (3-model ensemble +    │◄──── ChromaDB RAG memory
│   sentiment scoring)    │
└──────────┬──────────────┘
           │ Redis cache
           ▼
┌─────────────────────────┐
│    RL Trader Layer      │  rl_environment.py, auto_train_loop.py
│  State: [B, P, VIX,     │
│   Tech, Ψ, EMA(Ψ),Ω, W]│
│  Reward: % return       │
│         - risk penalty  │
│         - turnover pen  │
└─────────────────────────┘
```

---

## Quick Start

```bash
# 1. Copy environment template
cp .env.example .env
# Edit .env and fill in your API keys

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run automated tests
pytest tests/ -v

# 4. Run training pipeline
python auto_train_loop.py

# 5. Launch terminal dashboard
python terminal_dashboard.py

# 6. Start MCP server (for AI assistant integration)
python mcp_server.py

# 7. Start paper trading simulation
python paper_trading_sim.py
```

---

## Docker Deployment

```bash
# Start all services (Redis + LLM Analyst + RL Trader)
docker-compose up
```

---

## File Structure

```
AI Stonks V2/
├── data/                      # Prices, hybrid datasets, ChromaDB
├── models/                    # Trained SB3 model checkpoints
├── logs/                      # agent_diary.csv, training logs
├── src/
│   ├── data_processor.py      # OHLCV, technicals, look-ahead prevention
│   ├── llm_ensemble.py        # 3-model ensemble + Redis caching
│   ├── llm_router.py          # LiteLLM fallback chain
│   ├── vector_db.py           # ChromaDB RAG with bullet-point summaries
│   └── rl_environment.py      # Gymnasium env (state, modulation, reward)
├── tests/
│   ├── test_ensemble.py       # Schema + NaN tests
│   └── test_rl_env.py         # Env step / reset / modulation tests
├── auto_train_loop.py         # 4-phase automated training pipeline
├── paper_trading_sim.py       # Alpaca paper trading + Agent Diary
├── terminal_dashboard.py      # Textual 4-quadrant CLI dashboard
├── mcp_server.py              # FastMCP server (tools + resources)
├── docker-compose.yml         # Orchestration
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Key Design Decisions

| Plan Section | Implementation |
|---|---|
| §2.2 Ensemble | 3 parallel model calls; directional agreement = high confidence |
| §4.2 Modulation | `modulate_action()` — amplify on agree, dampen on disagree, never flip |
| §4.3 Reward | % return − λ_risk × exposure − λ_turnover × turnover |
| §5.1 Look-ahead | shift sentiment +1 day → THEN compute 7-day EMA |
| §5.2 Docker | Redis ↔ LLM container ↔ RL container via pub/sub |
| §5.3 Resilience | Tenacity retry + MD5 hash cache + neutral fallback |
| §11 Cross-platform | `pathlib` + CUDA/MPS/CPU auto-detect |
| §12A LiteLLM | Claude → GPT-4o → Gemini fallback chain |
| §12B MCP | FastMCP tools: `trigger_simulated_training`, `evaluate_drawdown` |

---

## Agent Diary (CSV Log)

Every paper trading step is logged to `logs/agent_diary.csv`:

| Column | Description |
|--------|-------------|
| Timestamp | UTC bar time |
| Ticker | Stock symbol |
| Agent_Raw_Action | RL raw output ∈ [−1, 1] |
| Ensemble_Sentiment | LLM score ∈ [−1, 1] |
| LLM_Reasoning | 1-sentence explanation |
| Modulated_Final_Action | After sentiment modulation |

---

## Walk-Forward Stress Test

New models must pass **both** historical regimes before deployment:

- **2020 V-crash** (Jan–Jul 2020): Tests sharp drawdown + recovery
- **2022 Bear market** (Dec 2021–Jan 2023): Tests slow, grinding decline

A model that merely "buys the dip" survives 2020 but fails 2022.

---

> ⚠️ **Educational Use Only** — Paper trading and historical backtesting only. Never connect to a live brokerage account.
