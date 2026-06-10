# AEGIS — Response to Technical Review

A technical review raised six loopholes in the original prototype. Five are now
fixed in code; the sixth is addressed as a documented data-acquisition strategy.
This document maps each point to what changed.

---

## ✅ Fix 1 — Risk Index Compensation Flaw (FIXED)

**The issue:** the original linear-additive risk formula was fully compensatory.
A supplier in an active conflict zone (geo=95) but otherwise stable scored only
~33/100 — a catastrophic single-point-of-failure was averaged away.

**The fix** (`risk_engine.py`, `_hybrid_risk`): a hybrid non-compensatory model.
The weighted-additive base is retained, but if a **critical** factor — geopolitical
exposure or single-source dependency — exceeds a threshold (85), the score is
pulled non-linearly toward that factor so it cannot be diluted. Gradual risks
(lead volatility, financial, commodity) remain compensatory by design, so the
index still discriminates across the portfolio.

**Verification:** the adversarial conflict-zone supplier now scores **79.5/100
(HIGH)** instead of 33.5. The UI shows a ⚡ override badge naming the driving
factor. Only suppliers with a genuine SPOF trigger it (7 of 20), so the
distribution stays meaningful.

---

## ✅ Fix 2 — PPAP / IATF 16949 Compliance in Sourcing (FIXED)

**The issue:** you cannot switch to an alternate automotive supplier overnight —
PPAP qualification (tooling, PSW, run-at-rate) takes 4 weeks to 6 months.

**The fix** (`generate_data.py`, `risk_engine.rank_alternates`): every alternate
now carries a `ppap_status` (APPROVED / PRE_QUALIFIED / UNQUALIFIED) which maps
to a **Time-To-Qualify** (0 / 6 / 18 weeks). Unqualified suppliers are penalised
in the resilience score and their **effective availability** = lead time + TTQ
is surfaced. The multi-source blend is built from APPROVED candidates only.

**Verification:** for a power-semiconductor switch, an UNQUALIFIED alt shows
"TTQ 18w · effective availability 156d" and ranks below an APPROVED one with the
same nominal lead time. PPAP status badges appear on every alternate in the UI.

---

## ✅ Fix 3 — Normality Assumption in SPC / Cpk (FIXED)

**The issue:** computing Cpk and defect-PPM with the normal-distribution formula
on non-normal data (roughness, flatness, concentricity) causes false alarms.

**The fix** (`manufacturing_engine.py`, `_capability`): each line's data is tested
with **Shapiro-Wilk**. If it fails (p < 0.05), the data and the spec limits are
**Box-Cox transformed** before Cpk and PPM are computed in the normalised space.
The response reports `is_normal`, the p-value, and the method used.

**Verification:** a new log-normal line (LINE-F, surface roughness) is correctly
detected as non-normal and routed through Box-Cox. Naive-normal Cpk would read
0.52 vs the distribution-correct 0.89 — a 0.37-point gap that would change the
capability decision. The UI labels the line "non-normal → Box-Cox corrected."

---

## ✅ Fix 4 — Legal/Operational Risk of Closed-Loop ERP Writes (FIXED)

**The issue:** auto-writing purchase orders bypasses MSAs, pricing brackets and
MOQs; an LLM error could trigger a binding, costly PO.

**The fix** (`app.py`): the endpoint is now `/draft-requisition`. AEGIS writes a
**Sourcing Change Request (Draft, pending approval)** with a full audit
justification, the PPAP timeline, and the resilience gain — requiring one-click
authorization by a procurement officer. It never issues a binding order. This is
a Human-In-The-Loop gatekeeper, the safer and more credible design.

**Verification:** the response returns `status: DRAFT_PENDING_APPROVAL` and
`requires_authorization_by: Procurement Officer`. The UI button reads "Create
draft requisition (needs approval)."

---

## ✅ Fix 5 (partial) — Forecasting Robustness (CONFORMAL INTERVALS ADDED)

**The issue:** point predictions ("exactly 24 days") are fragile; 78 weeks can't
capture full annual seasonality; black-swans need exogenous signals.

**What's fixed now** (`forecaster.py`): point predictions are replaced with
**split-conformal prediction intervals** — a distribution-free 90% band computed
from held-out residual quantiles ("39.6d ±1.9d, 90% coverage"). The UI shades the
band around the forecast.

**Documented as roadmap** (not fabricated in the prototype): expanding history to
156 weeks and ingesting exogenous indices (Drewry, SCFI, port-congestion) — these
require real external data feeds and are part of the production ingestion layer.

---

## 📋 Fix 6 — Tier-2/3 Information Asymmetry (ROADMAP)

**The issue:** Tier-1 suppliers guard their sub-tiers; direct maps are often
unobtainable.

**The approach** (documented in `ARCHITECTURE.md`): an indirect **data
triangulation engine** combining customs bills-of-lading APIs, corporate-registry
relationships, and LLM entity-extraction from public filings (10-K, sustainability
reports) to *probabilistically* reconstruct tier relationships. This is a
data-sourcing strategy, not a code change, so it is described rather than mocked.

---

## Summary

| # | Loophole | Status |
|---|---|---|
| 1 | Risk compensation flaw | ✅ Fixed — hybrid non-compensatory model |
| 2 | PPAP / IATF 16949 sourcing | ✅ Fixed — TTQ + PPAP-aware ranking |
| 3 | SPC normality assumption | ✅ Fixed — Shapiro-Wilk + Box-Cox |
| 4 | Closed-loop ERP write risk | ✅ Fixed — HITL draft requisition |
| 5 | Forecast robustness | ✅ Partial — conformal intervals (data expansion = roadmap) |
| 6 | Tier-2/3 asymmetry | 📋 Roadmap — data triangulation engine |
