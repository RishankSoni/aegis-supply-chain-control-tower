"""
AEGIS API
---------
FastAPI service exposing the risk engine, ML forecaster, and sourcing
recommender. Run with:  uvicorn app:app --reload --port 8000
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os

from risk_engine import RiskEngine, WEIGHTS
from forecaster import Forecaster
from manufacturing_engine import ManufacturingEngine

app = FastAPI(
    title="AEGIS API",
    description="AI Resilience & Manufacturing Intelligence Control Tower",
    version="1.0.0",
)

# allow the static frontend (any origin) to call the API during the demo
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# build engine + forecaster once at startup
ENGINE = RiskEngine()
FORECASTER = Forecaster()
MFG = ManufacturingEngine()
HERE = os.path.dirname(__file__)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "aegis", "weights": WEIGHTS}


@app.get("/api/portfolio")
def portfolio():
    """Network-level KPIs."""
    return ENGINE.portfolio()


@app.get("/api/suppliers")
def suppliers():
    """All suppliers with computed risk index, sorted by risk."""
    return ENGINE.list_suppliers()


@app.get("/api/suppliers/{supplier_id}")
def supplier_detail(supplier_id: str):
    """Risk decomposition + ranked alternate sources for one supplier."""
    d = ENGINE.supplier_detail(supplier_id)
    if d is None:
        raise HTTPException(404, "supplier not found")
    return d


@app.get("/api/suppliers/{supplier_id}/forecast")
def supplier_forecast(supplier_id: str):
    """8-week ML lead-time forecast with backtest accuracy."""
    f = FORECASTER.forecast(supplier_id)
    if "error" in f:
        raise HTTPException(400, f["error"])
    return f


@app.post("/api/suppliers/{supplier_id}/draft-requisition")
def draft_requisition(supplier_id: str):
    """
    Human-in-the-Loop gatekeeper (NOT an automated purchase).

    AEGIS does not write binding purchase orders. It drafts a Sourcing Change
    Request / Purchase Requisition with full audit justification and the PPAP
    timeline, which a procurement officer must authorise with one click. This
    preserves MSAs, pricing brackets, MOQs and IATF 16949 compliance, and
    guards against any LLM/edge-case error triggering a legally binding order.
    """
    d = ENGINE.supplier_detail(supplier_id)
    if d is None:
        raise HTTPException(404, "supplier not found")
    best = d["alternates"][0] if d["alternates"] else None
    if not best:
        return {"status": "no_action", "message": "No qualified alternate available."}

    ppap = best.get("ppap_status", "APPROVED")
    ttq = best.get("ttq_weeks", 0)
    if ppap == "APPROVED":
        timeline = "Source is PPAP-approved — can ship within normal lead time."
    else:
        timeline = (f"Source is {ppap} — requires PPAP qualification "
                    f"(~{ttq} weeks) before production parts. "
                    f"Cover the gap with safety stock or an approved interim source.")

    return {
        "status": "DRAFT_PENDING_APPROVAL",
        "document_type": "Sourcing Change Request (SCR)",
        "erp_reference": f"AEGIS-SCR-{supplier_id}-0001",
        "supplier_id": supplier_id,
        "current_supplier": d["name"],
        "recommended_source": best["alt_name"],
        "ppap_status": ppap,
        "time_to_qualify_weeks": ttq,
        "effective_availability_days": best.get("effective_avail_days"),
        "resilience_gain": best.get("risk_reduction"),
        "ppap_timeline_note": timeline,
        "audit_justification": (
            f"Current risk {d['risk_index']}/100 ({d['band']}). "
            f"Recommended {best['alt_name']} ({best['region']}) raises resilience "
            f"to {best['resilience_score']}/100, a {best.get('risk_reduction')}-point "
            f"risk reduction. Cost delta +{best['cost_delta_pct']}%, lead {best['lead_days']}d."
        ),
        "requires_authorization_by": "Procurement Officer",
        "message": "Draft requisition created in ERP — awaiting human authorization.",
    }


# back-compat alias (older clients) — also routes to the HITL draft
@app.post("/api/suppliers/{supplier_id}/push-to-erp")
def push_to_erp(supplier_id: str):
    return draft_requisition(supplier_id)


# ---- Pillar 3: Smart Manufacturing Intelligence ----
@app.get("/api/manufacturing/summary")
def mfg_summary():
    """Shop-floor KPIs: capability and defect overview."""
    return MFG.summary()


@app.get("/api/manufacturing/lines")
def mfg_lines():
    """Cp/Cpk + vision defect rate per production line (worst first)."""
    return MFG.lines()


@app.get("/api/manufacturing/lines/{line_id}")
def mfg_line_detail(line_id: str):
    """Capability detail, measurement histogram, vision breakdown, recommendation."""
    d = MFG.line_detail(line_id)
    if d is None:
        raise HTTPException(404, "line not found")
    return d


# ---- serve the bundled frontend so the whole thing runs from one process ----
@app.get("/")
def index():
    fp = os.path.join(HERE, "..", "frontend", "index.html")
    return FileResponse(os.path.abspath(fp))
