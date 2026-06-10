"""
AEGIS Manufacturing Engine (Pillar 3 — Smart Manufacturing Intelligence)
------------------------------------------------------------------------
Computes process-capability indices (Cp, Cpk) from production measurements
and summarises computer-vision defect-detection performance per line.

Cp  = (USL - LSL) / (6 * sigma)
Cpk = min( (USL - mean)/(3*sigma), (mean - LSL)/(3*sigma) )

IMPORTANT — normality handling:
Real shop-floor metrics (flatness, roughness, concentricity, torque) are often
log-normal, skewed, or bimodal. Applying the standard normal Cpk/PPM formula to
non-normal data causes false alarms or unflagged escapes. So we run a
Shapiro-Wilk test; if it fails, we Box-Cox transform the data AND the spec
limits before computing capability. The response reports which path was used.

Interpretation (standard industry rule of thumb):
  Cpk >= 1.33  capable
  1.00-1.33    marginal
  < 1.00       not capable
"""
import os
import pandas as pd
import numpy as np
from scipy import stats

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")


class ManufacturingEngine:
    def __init__(self):
        self.meas = pd.read_csv(os.path.join(DATA, "production_measurements.csv"))
        self.vision = pd.read_csv(os.path.join(DATA, "vision_inspection_log.csv"))

    @staticmethod
    def _band(cpk: float) -> str:
        return "CAPABLE" if cpk >= 1.33 else "MARGINAL" if cpk >= 1.0 else "NOT CAPABLE"

    def _capability(self, df: pd.DataFrame) -> dict:
        vals = df["measurement"].values.astype(float)
        lsl = float(df["lsl"].iloc[0]); usl = float(df["usl"].iloc[0])
        tgt = float(df["target"].iloc[0])

        # --- normality check (Shapiro-Wilk) ---
        # null hypothesis: data is normal; p < 0.05 => reject => non-normal
        try:
            _, p_value = stats.shapiro(vals)
        except Exception:
            p_value = 1.0
        is_normal = bool(p_value > 0.05)

        work = vals.copy()
        wlsl, wusl = lsl, usl
        method = "normal"
        lam = None

        if not is_normal:
            # Box-Cox needs strictly positive values; shift if needed
            shift = 0.0
            mn = work.min()
            if mn <= 0:
                shift = abs(mn) + 1.0
            work_s = work + shift
            try:
                work, lam = stats.boxcox(work_s)
                tf = (lambda v: np.log(v) if lam == 0
                      else ((v) ** lam - 1) / lam)
                wlsl = tf(lsl + shift)
                wusl = tf(usl + shift)
                method = "box-cox"
            except Exception:
                # fall back to normal if transform fails (e.g. degenerate data)
                work = vals.copy(); wlsl, wusl = lsl, usl; method = "normal"

        mean = float(np.mean(work)); sd = float(np.std(work, ddof=1))
        if sd == 0:
            return {"mean": round(float(np.mean(vals)), 4), "std_dev": 0.0,
                    "lsl": lsl, "usl": usl, "target": tgt, "cp": 0.0, "cpk": 0.0,
                    "capability": "NOT CAPABLE", "est_defect_ppm": 0,
                    "normality_p": round(p_value, 4), "is_normal": is_normal,
                    "method": method}

        cp = (wusl - wlsl) / (6 * sd)
        cpu = (wusl - mean) / (3 * sd)
        cpl = (mean - wlsl) / (3 * sd)
        cpk = min(cpu, cpl)

        # PPM computed in the (transformed) space where normality holds
        from math import erf, sqrt
        def cdf(x): return 0.5 * (1 + erf((x - mean) / (sd * sqrt(2))))
        ppm = (1 - cdf(wusl) + cdf(wlsl)) * 1_000_000

        # report raw mean/sd for display (back in original units)
        raw_mean = float(np.mean(vals)); raw_sd = float(np.std(vals, ddof=1))
        return {
            "mean": round(raw_mean, 4), "std_dev": round(raw_sd, 4),
            "lsl": lsl, "usl": usl, "target": tgt,
            "cp": round(cp, 2), "cpk": round(cpk, 2),
            "capability": self._band(cpk),
            "est_defect_ppm": int(max(0, ppm)),
            "normality_p": round(float(p_value), 4),
            "is_normal": is_normal,
            "method": method,
        }

    def lines(self) -> list:
        """Capability + vision summary for every production line."""
        out = []
        for lid, g in self.meas.groupby("line_id"):
            cap = self._capability(g)
            v = self.vision[self.vision.line_id == lid]
            defects = int(v["defect_detected"].sum())
            inspected = int(len(v))
            out.append({
                "line_id": lid,
                "part": g["part"].iloc[0],
                "cp": cap["cp"], "cpk": cap["cpk"],
                "capability": cap["capability"],
                "est_defect_ppm": cap["est_defect_ppm"],
                "vision_inspected": inspected,
                "vision_defects": defects,
                "vision_defect_rate_pct": round(defects / inspected * 100, 2) if inspected else 0,
            })
        return sorted(out, key=lambda x: x["cpk"])  # worst first

    def line_detail(self, line_id: str) -> dict:
        g = self.meas[self.meas.line_id == line_id]
        if g.empty:
            return None
        cap = self._capability(g)
        v = self.vision[self.vision.line_id == line_id]
        # histogram of measurements (20 bins) for the frontend chart
        vals = g["measurement"].values.astype(float)
        counts, edges = np.histogram(vals, bins=20)
        hist = [{"x": round(float((edges[i] + edges[i+1]) / 2), 4),
                 "n": int(counts[i])} for i in range(len(counts))]
        # vision breakdown by defect type
        vb = (v[v.defect_detected == 1]["defect_type"]
              .value_counts().to_dict())
        defects = int(v["defect_detected"].sum()); inspected = int(len(v))
        return {
            "line_id": line_id,
            "part": g["part"].iloc[0],
            "units_measured": int(len(g)),
            "capability": cap,
            "histogram": hist,
            "vision": {
                "inspected": inspected,
                "defects": defects,
                "defect_rate_pct": round(defects / inspected * 100, 2) if inspected else 0,
                "avg_confidence": round(float(v["model_confidence"].mean()), 3),
                "by_type": {k: int(val) for k, val in vb.items()},
            },
            "recommendation": self._recommend(cap, defects / inspected if inspected else 0),
        }

    @staticmethod
    def _recommend(cap: dict, defect_rate: float) -> str:
        if cap["cpk"] >= 1.33 and defect_rate < 0.04:
            return "Line is capable and stable. Maintain current control plan."
        msgs = []
        if cap["cpk"] < 1.0:
            shift = abs(cap["mean"] - cap["target"])
            if shift > cap["std_dev"]:
                msgs.append(f"Process mean is off-target by {round(shift,3)} — re-centre the process.")
            msgs.append("Reduce variation (tooling/setup) to lift Cpk above 1.33.")
        elif cap["cpk"] < 1.33:
            msgs.append("Marginally capable — tighten variation before it drifts out of spec.")
        if defect_rate >= 0.07:
            msgs.append(f"Vision defect rate {round(defect_rate*100,1)}% is high — prioritise root-cause on top defect type.")
        return " ".join(msgs) or "Monitor."

    def summary(self) -> dict:
        ls = self.lines()
        return {
            "lines_monitored": len(ls),
            "lines_not_capable": sum(1 for l in ls if l["capability"] == "NOT CAPABLE"),
            "avg_cpk": round(float(np.mean([l["cpk"] for l in ls])), 2),
            "total_units_inspected": int(self.vision.shape[0]),
            "overall_defect_rate_pct": round(
                float(self.vision["defect_detected"].mean() * 100), 2),
        }


if __name__ == "__main__":
    import json
    m = ManufacturingEngine()
    print(json.dumps(m.summary(), indent=2))
    print("\nLines (worst Cpk first):")
    for l in m.lines():
        print(f"  {l['line_id']} {l['part']:<22} Cp={l['cp']:<4} Cpk={l['cpk']:<5} "
              f"[{l['capability']:<11}] defects={l['vision_defect_rate_pct']}%")
