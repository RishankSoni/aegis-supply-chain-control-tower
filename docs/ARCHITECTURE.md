# AEGIS — Architecture

AEGIS is a four-layer stack. This prototype implements the shaded parts end-to-end; the rest is the production design.

```
┌─────────────────────────────────────────────────────────────────────┐
│  4 · DECISION & ACTION                                                │
│     risk alerts · alternate-source ranking · ERP reorder triggers     │
│     vision defect flags · operator guidance                           │
│     [prototype: REST API + dashboard + ERP write-back endpoint]       │
├─────────────────────────────────────────────────────────────────────┤
│  3 · REASONING CORE                                                   │
│     ML forecasting (disruption, demand, energy)                       │
│       [prototype: GradientBoostingRegressor lead-time forecaster]     │
│     LLM agents (sourcing, substitution, action extraction)            │
│       [production: RAG agents]                                        │
├─────────────────────────────────────────────────────────────────────┤
│  2 · KNOWLEDGE GRAPH                                                   │
│     supplier ↔ material ↔ region ↔ part, with risk weights            │
│       [prototype: pandas join over CSVs; production: Neo4j]           │
├─────────────────────────────────────────────────────────────────────┤
│  1 · SIGNAL INGESTION                                                 │
│     ERP/MES · supplier feeds · geopolitical news · commodity prices   │
│     machine sensors · IoT                                             │
│       [prototype: CSV datasets; production: Kafka + REST/OPC-UA]      │
└─────────────────────────────────────────────────────────────────────┘
```

## Data flow (prototype)

1. `data/generate_data.py` produces four datasets (suppliers, 78-week lead-time history, commodity index, alternate-source candidates).
2. On startup, `RiskEngine` loads them and **precomputes** every supplier's risk index by combining five normalised sub-scores under fixed weights.
3. `Forecaster` trains a gradient-boosted model **per supplier** on lag features of its lead-time series and forecasts the next 8 weeks, reporting an out-of-sample backtest error.
4. `app.py` (FastAPI) serves the computed results and the trained-model outputs as JSON, and serves the dashboard.
5. `frontend/index.html` calls the API and renders the register, the risk decomposition, the forecast sparkline, and the ranked alternates. The ERP-push button calls the write-back endpoint.

## Why the sub-scores are designed the way they are

- **Lead-time volatility** uses both dispersion (coefficient of variation) and recent trend, so a supplier whose lead times are *rising* scores higher than one that is merely noisy — this is what makes the forecaster and the risk index agree.
- **Commodity risk** uses 8-week price momentum plus index volatility, so a category with a sharp recent run-up is penalised even if its absolute level is normal.
- **Alternate-source resilience** rewards low geopolitical exposure and reasonable lead/cost, and always synthesises a **multi-source blend** option, which is consistently the most resilient — reflecting the real-world principle that diversification beats any single substitute.

## Scaling path

| Stage | Scope |
|---|---|
| 1 — Pilot | One plant, one pillar; validate Cp/Cpk and risk wins |
| 2 — OEM network | All suppliers + plants in one knowledge graph |
| 3 — Ecosystem | Shared resilience intelligence across multiple OEMs |
