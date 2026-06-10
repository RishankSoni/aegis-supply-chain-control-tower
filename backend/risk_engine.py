"""
AEGIS Risk Engine
-----------------
Computes the resilience-adjusted risk index for every supplier, decomposes it
into weighted drivers, and ranks alternate sources by resilience gain.

The risk index formula (matches the pitch deck slide 5):

    risk = 0.30*geo + 0.25*leadVol + 0.20*singleSource + 0.15*financial + 0.10*commodity

All sub-scores are normalised to 0-100 (higher = more risk).
"""
import os
import pandas as pd
import numpy as np

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")

WEIGHTS = {
    "geo": 0.30,
    "lead_vol": 0.25,
    "single_source": 0.20,
    "financial": 0.15,
    "commodity": 0.10,
}


class RiskEngine:
    def __init__(self):
        self.suppliers = pd.read_csv(os.path.join(DATA, "suppliers.csv"))
        self.lead = pd.read_csv(os.path.join(DATA, "lead_time_history.csv"))
        self.commodity = pd.read_csv(os.path.join(DATA, "commodity_prices.csv"))
        self.alts = pd.read_csv(os.path.join(DATA, "alternate_sources.csv"))
        self._precompute()

    # ---------- sub-score computations ----------
    def _lead_volatility_score(self, supplier_id: str) -> float:
        """
        Lead-time instability score (0-100), combining:
          - coefficient of variation (dispersion)
          - recent trend (rising lead times = higher risk)
        Calibrated for weekly AR series.
        """
        s = self.lead[self.lead.supplier_id == supplier_id].sort_values("week")["lead_days"]
        if len(s) < 12:
            return 0.0
        v = s.values.astype(float)
        cv = v.std() / v.mean() if v.mean() else 0
        # recent 12-week trend as % of mean
        recent = v[-12:]
        trend = (recent[-1] - recent[0]) / v.mean() if v.mean() else 0
        score = cv * 320 + max(0, trend) * 180
        return float(min(100, score))

    def _commodity_score(self, category: str) -> float:
        """Recent price momentum + volatility of the category index -> 0-100."""
        s = self.commodity[self.commodity.category == category].sort_values("week")
        if len(s) < 8:
            return 30.0
        idx = s["price_index"].values
        recent = idx[-8:]
        momentum = (recent[-1] - recent[0]) / recent[0] if recent[0] else 0  # 8-wk % change
        vol = np.std(np.diff(idx)) / np.mean(idx) if np.mean(idx) else 0
        score = 50 + momentum * 300 + vol * 400
        return float(max(0, min(100, score)))

    # ---------- hybrid non-compensatory risk model ----------
    # Only TRUE single-point-of-failure factors are non-compensatory: a supplier
    # in an active conflict zone (geo) or one we are almost entirely dependent on
    # (single_source). Gradual risks (lead volatility, financial, commodity) stay
    # compensatory — they are real but can be offset by strength elsewhere.
    CRIT_FACTORS = ("geo", "single_source")
    CRIT_THRESHOLD = 85.0
    PENALTY_ALPHA = 1.4

    @classmethod
    def _hybrid_risk(cls, scores: dict) -> tuple:
        """
        Weighted-additive base, plus a threshold-activated pull toward any
        CRITICAL factor that exceeds CRIT_THRESHOLD. Returns
        (risk_index, override_active, driver_name).

        This prevents a catastrophic geopolitical or sole-source risk from being
        averaged away by stable scores elsewhere, while leaving ordinary risks
        compensatory so the score still discriminates across the portfolio.
        """
        keys = ["geo", "lead_vol", "single_source", "financial", "commodity"]
        vals = np.array([scores[k] for k in keys], dtype=float)
        w = np.array([WEIGHTS[k] for k in keys])
        base = float(np.dot(vals, w))

        # consider only the critical factors for the override
        crit_vals = {k: float(scores[k]) for k in cls.CRIT_FACTORS}
        driver = max(crit_vals, key=crit_vals.get)
        max_crit = crit_vals[driver]

        if max_crit > cls.CRIT_THRESHOLD and max_crit > base:
            severity = (max_crit - cls.CRIT_THRESHOLD) / (100 - cls.CRIT_THRESHOLD)
            pull = severity ** (1 / cls.PENALTY_ALPHA)
            adjusted = base + (max_crit - base) * pull
            return round(min(100.0, adjusted), 1), True, driver
        return round(base, 1), False, None

    def _precompute(self):
        rows = []
        for _, sup in self.suppliers.iterrows():
            scores = {
                "geo": sup["geo_risk"],
                "lead_vol": self._lead_volatility_score(sup["supplier_id"]),
                "single_source": sup["single_source_score"],
                "financial": sup["financial_risk"],
                "commodity": self._commodity_score(sup["category"]),
            }
            risk, override, driver = self._hybrid_risk(scores)
            rows.append({
                **sup.to_dict(),
                "lead_vol_score": round(scores["lead_vol"], 1),
                "commodity_score": round(scores["commodity"], 1),
                "risk_index": risk,
                "band": self._band(risk),
                "override_active": override,
                "override_driver": driver,
            })
        self.scored = pd.DataFrame(rows).sort_values("risk_index", ascending=False)

    @staticmethod
    def _band(r: float) -> str:
        return "HIGH" if r >= 70 else "WATCH" if r >= 45 else "OK"

    # ---------- public API ----------
    def portfolio(self) -> dict:
        df = self.scored
        return {
            "suppliers_monitored": int(len(df)),
            "high_risk": int((df.risk_index >= 70).sum()),
            "single_source_exposed": int((df.single_source_score >= 80).sum()),
            "network_risk_index": round(
                float(np.average(df.risk_index, weights=df.annual_spend_musd)), 1
            ),
        }

    def list_suppliers(self) -> list:
        cols = ["supplier_id", "name", "component", "category", "region",
                "risk_index", "band", "single_source_score",
                "override_active", "override_driver"]
        recs = self.scored[cols].to_dict(orient="records")
        for r in recs:  # NaN (no override) -> None for JSON compliance
            if not isinstance(r["override_driver"], str):
                r["override_driver"] = None
            r["override_active"] = bool(r["override_active"])
        return recs

    def supplier_detail(self, supplier_id: str) -> dict:
        row = self.scored[self.scored.supplier_id == supplier_id]
        if row.empty:
            return None
        r = row.iloc[0]
        factors = [
            {"name": "Geopolitical exposure", "score": float(r["geo_risk"]),
             "weight": WEIGHTS["geo"], "contribution": round(WEIGHTS["geo"] * r["geo_risk"], 1)},
            {"name": "Lead-time volatility", "score": float(r["lead_vol_score"]),
             "weight": WEIGHTS["lead_vol"], "contribution": round(WEIGHTS["lead_vol"] * r["lead_vol_score"], 1)},
            {"name": "Single-source dependency", "score": float(r["single_source_score"]),
             "weight": WEIGHTS["single_source"], "contribution": round(WEIGHTS["single_source"] * r["single_source_score"], 1)},
            {"name": "Financial health risk", "score": float(r["financial_risk"]),
             "weight": WEIGHTS["financial"], "contribution": round(WEIGHTS["financial"] * r["financial_risk"], 1)},
            {"name": "Commodity price risk", "score": float(r["commodity_score"]),
             "weight": WEIGHTS["commodity"], "contribution": round(WEIGHTS["commodity"] * r["commodity_score"], 1)},
        ]
        return {
            "supplier_id": r["supplier_id"],
            "name": r["name"],
            "component": r["component"],
            "region": r["region"],
            "risk_index": float(r["risk_index"]),
            "band": r["band"],
            "on_time_delivery_pct": float(r["on_time_delivery_pct"]),
            "avg_lead_days": int(r["avg_lead_days"]),
            "override_active": bool(r["override_active"]),
            "override_driver": r["override_driver"] if isinstance(r["override_driver"], str) else None,
            "factors": factors,
            "alternates": self.rank_alternates(r["component"], float(r["risk_index"]), r["region"]),
        }

    # PPAP time-to-qualify (weeks) by qualification status, per IATF 16949
    TTQ_WEEKS = {"APPROVED": 0, "PRE_QUALIFIED": 6, "UNQUALIFIED": 18}
    # resilience penalty for unqualified suppliers (can't ship immediately)
    PPAP_PENALTY = {"APPROVED": 0, "PRE_QUALIFIED": 8, "UNQUALIFIED": 22}

    def rank_alternates(self, component: str, current_risk: float, current_region: str) -> list:
        """
        Score each alternate by a resilience-adjusted index and rank descending.
        PPAP qualification status is factored in: an unqualified supplier cannot
        be switched to overnight (IATF 16949 / PPAP), so its near-term resilience
        is penalised and its Time-To-Qualify (TTQ) is surfaced for planning.
        """
        cands = self.alts[self.alts.component == component]
        out = []
        for _, a in cands.iterrows():
            geo = _region_geo(a["region"])
            lead_pen = min(30, max(0, (a["lead_days"] - 18)) * 1.2)
            cost_pen = a["cost_delta_pct"] * 1.1
            ppap = a.get("ppap_status", "APPROVED")
            ppap_pen = self.PPAP_PENALTY.get(ppap, 0)
            ttq = self.TTQ_WEEKS.get(ppap, 0)
            resilience = max(0, 100 - geo * 0.55 - lead_pen - cost_pen - ppap_pen)
            # effective availability = lead time + qualification time
            eff_days = int(a["lead_days"]) + ttq * 7
            out.append({
                "alt_name": a["alt_name"],
                "region": a["region"],
                "lead_days": int(a["lead_days"]),
                "cost_delta_pct": int(a["cost_delta_pct"]),
                "ppap_status": ppap,
                "ttq_weeks": ttq,
                "effective_avail_days": eff_days,
                "resilience_score": round(resilience, 1),
            })
        # synthesize a multi-source blend from APPROVED candidates only
        approved = [o for o in out if o["ppap_status"] == "APPROVED"]
        if approved:
            best_regions = sorted({o["region"] for o in approved})[:3]
            blend_score = min(95, max(o["resilience_score"] for o in approved) + 6)
            avg_lead = int(np.mean([o["lead_days"] for o in approved]))
            avg_cost = int(np.mean([o["cost_delta_pct"] for o in approved]))
            out.append({
                "alt_name": "Multi-source blend (approved only)",
                "region": " + ".join(best_regions),
                "lead_days": avg_lead,
                "cost_delta_pct": avg_cost,
                "ppap_status": "APPROVED",
                "ttq_weeks": 0,
                "effective_avail_days": avg_lead,
                "resilience_score": round(blend_score, 1),
            })
        out = sorted(out, key=lambda x: x["resilience_score"], reverse=True)
        for o in out:
            new_risk = 100 - o["resilience_score"]
            o["risk_reduction"] = round(max(0, current_risk - new_risk), 1)
        return out


def _region_geo(region: str) -> float:
    table = {
        "Taiwan": 88, "China": 70, "Russia": 96, "Germany": 22, "USA": 18,
        "South Korea": 40, "India": 38, "Vietnam": 45, "Sweden": 15,
        "Mexico": 42, "Japan": 30,
    }
    return table.get(region, 50)


if __name__ == "__main__":
    eng = RiskEngine()
    import json
    print(json.dumps(eng.portfolio(), indent=2))
    print("\nTop 3 riskiest:")
    for s in eng.list_suppliers()[:3]:
        print(f"  {s['name']:<24} {s['component']:<22} risk={s['risk_index']} [{s['band']}]")
