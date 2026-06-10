# AEGIS — AI Resilience & Manufacturing Intelligence Control Tower

> **ET AutoTech Hackathon 2026 · Theme 1** — AI for Resilient Automotive Supply Chains & Smart Manufacturing

AEGIS is a working prototype of a unified intelligence layer that connects **global supply-chain risk** to the **shop floor**. It predicts disruption before it reaches the production line, recommends resilience-adjusted alternate sourcing, and pushes decisions back into the ERP — closing the loop from geopolitics to the machine.

This repository contains a **fully functional full-stack application**: a Python/FastAPI backend with a real risk-scoring engine and a trained ML forecaster, plus a live frontend dashboard.

![AEGIS dashboard](docs/screenshot_live.png)

---

## What actually works in this prototype

| Capability | Implementation | Where |
|---|---|---|
| **Resilience-adjusted risk index** | Weighted multi-factor model computed per supplier from data | `backend/risk_engine.py` |
| **Risk decomposition** | Each score broken into 5 weighted, contributing drivers | `backend/risk_engine.py` |
| **ML disruption forecasting** | Trained `GradientBoostingRegressor` on lead-time history, 8-week horizon, honest backtest accuracy (~3–5% MAPE) | `backend/forecaster.py` |
| **Alternate-source ranking** | Resilience score per candidate (geo + lead + cost), incl. a multi-source blend | `backend/risk_engine.py` |
| **Process capability (Cp/Cpk)** | Computed from 200 measurements/line with spec limits, est. defect ppm | `backend/manufacturing_engine.py` |
| **Computer-vision QC analytics** | Defect rate, type breakdown, model confidence per line | `backend/manufacturing_engine.py` |
| **AI process recommendations** | Rule engine diagnoses off-centre / high-variation / high-defect lines | `backend/manufacturing_engine.py` |
| **ERP write-back** | Simulated reorder + sourcing-plan push endpoint | `backend/app.py` |
| **Live dashboard** | Two-pillar tabbed UI consuming the REST API | `frontend/index.html` |

This covers **all three pillars** of the AEGIS vision: Resilience (Pillar 1), Sourcing & Substitution (Pillar 2), and Smart Manufacturing (Pillar 3).

![AEGIS supply chain](docs/screenshot_sc_v2.png)
![AEGIS manufacturing](docs/screenshot_mfg_boxcox.png)

Nothing on screen is hardcoded — the risk indices, the forecast curve, and the alternate-source rankings are all **computed live** from the datasets by the backend.

---

## Quick start

**Requirements:** Python 3.10+

```bash
# clone, then:
./run.sh
```

That script installs dependencies, generates the datasets, and starts the server. Then open **http://localhost:8000** in your browser.

### Manual run

```bash
cd backend
pip install -r requirements.txt
python data/generate_data.py        # generate mock ERP/feed datasets
uvicorn app:app --port 8000         # start API + UI
```

Open http://localhost:8000.

---

## The risk index

The core formula (also shown on the dashboard and in the pitch deck):

```
risk = 0.30·geo + 0.25·leadVol + 0.20·singleSource + 0.15·financial + 0.10·commodity
```

All sub-scores are normalised to 0–100 (higher = more risk):

- **geo** — geopolitical exposure of the supplier's region
- **leadVol** — lead-time instability: coefficient of variation + recent trend, computed from 78 weeks of history
- **singleSource** — dependency risk (few/no qualified backups)
- **financial** — supplier financial-health risk (credit/payment signals)
- **commodity** — category price momentum + volatility, computed from the commodity index

**Hybrid non-compensatory override:** a pure linear model is fully compensatory —
a catastrophic geopolitical or sole-source risk could be averaged away by stable
scores elsewhere. So when a *critical* factor (geo or single-source) crosses a
threshold, AEGIS pulls the score non-linearly toward it (flagged with an override
badge in the UI). Gradual risks stay compensatory. See `docs/REVIEW_RESPONSE.md`.

The network risk index shown in the KPI bar is the **spend-weighted** average.

---

## API reference

| Method | Endpoint | Returns |
|---|---|---|
| `GET` | `/api/health` | service status + active risk weights |
| `GET` | `/api/portfolio` | network-level KPIs |
| `GET` | `/api/suppliers` | all suppliers with computed risk index |
| `GET` | `/api/suppliers/{id}` | risk decomposition + ranked alternate sources |
| `GET` | `/api/suppliers/{id}/forecast` | 8-week ML lead-time forecast + backtest accuracy |
| `POST` | `/api/suppliers/{id}/push-to-erp` | simulated reorder + sourcing-plan write-back |
| `GET` | `/api/manufacturing/summary` | shop-floor KPIs (capability + defect overview) |
| `GET` | `/api/manufacturing/lines` | Cp/Cpk + vision defect rate per line (worst first) |
| `GET` | `/api/manufacturing/lines/{id}` | capability detail, measurement histogram, vision breakdown, AI recommendation |

Interactive API docs are auto-generated at **http://localhost:8000/docs** (Swagger UI).

---

## Project structure

```
aegis/
├── run.sh                      # one-command launcher
├── LICENSE                     # MIT
├── README.md
├── docs/
│   ├── ARCHITECTURE.md         # how the system maps to the full vision
│   └── REVIEW_RESPONSE.md      # how the 6 technical-review loopholes were fixed
├── backend/
│   ├── app.py                  # FastAPI app + routes (all 3 pillars)
│   ├── risk_engine.py          # risk-scoring + alternate-source ranking
│   ├── forecaster.py           # trained ML disruption forecaster
│   ├── manufacturing_engine.py # Cp/Cpk + vision QC analytics (Pillar 3)
│   ├── requirements.txt
│   └── data/
│       ├── generate_data.py    # reproducible dataset generator
│       ├── suppliers.csv               (generated)
│       ├── lead_time_history.csv       (generated)
│       ├── commodity_prices.csv        (generated)
│       ├── alternate_sources.csv       (generated)
│       ├── production_measurements.csv (generated)
│       └── vision_inspection_log.csv   (generated)
└── frontend/
    └── index.html              # dashboard (calls the API)
```

---

## From prototype to production

This prototype demonstrates **all three pillars** end-to-end. In production:

- **Ingestion** — the CSV datasets are replaced by live connectors: ERP/MES (SAP, Oracle) via REST/OPC-UA, supplier portals, commodity feeds, a geopolitical-news NLP classifier, and machine sensors / camera streams.
- **Knowledge graph** — supplier ↔ material ↔ region ↔ part relationships move into Neo4j for tier-2/3 traceability.
- **Reasoning core** — the GBM forecaster is joined by RAG LLM agents for sourcing rationale, material substitution, and meeting/action extraction.
- **Shop-floor (Pillar 3)** — the Cp/Cpk analytics here run on real SPC data streams, and the vision-QC simulation is replaced by a YOLO-class model running on edge cameras.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design.

---

## Notes for evaluators

- **Engineering rigor:** the risk model is non-compensatory (a conflict-zone or sole-source supplier can't be averaged into looking safe), sourcing is PPAP/IATF-16949-aware (Time-To-Qualify factored in), SPC auto-detects non-normal data and applies Box-Cox, the forecaster emits conformal prediction intervals, and ERP actions are Human-in-the-Loop drafts — not auto-writes. Full rationale in [`docs/REVIEW_RESPONSE.md`](docs/REVIEW_RESPONSE.md).
- The datasets are **synthetic but structured**: lead-time series have real autoregressive + trend signal, which is why the ML model achieves a credible low backtest error rather than overfitting noise.
- Higher-geo-risk suppliers (Russia, Taiwan, China regions) deliberately carry deteriorating lead-time trends, so the forecaster's disruption flags line up with the risk register — demonstrating the two engines agree.
- Everything is reproducible (`random.seed(42)`), so your run will match the screenshots.

_MIT licensed. Built for ET AutoTech Hackathon 2026._
