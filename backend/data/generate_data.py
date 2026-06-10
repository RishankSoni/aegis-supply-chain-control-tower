"""
Generates realistic mock datasets for AEGIS.
In production these come from ERP/MES exports, supplier portals, and external
risk feeds. Here we synthesize them deterministically so the demo is reproducible.
"""
import csv, random, os, math
from datetime import date, timedelta

random.seed(42)
HERE = os.path.dirname(__file__)

# ----- 1. Suppliers master (stands in for ERP vendor master + risk feeds) -----
# geo_risk roughly reflects real-world geopolitical exposure indices by region
REGION_GEO = {
    "Taiwan": 88, "China": 70, "Russia": 96, "Germany": 22, "USA": 18,
    "South Korea": 40, "India": 38, "Vietnam": 45, "Sweden": 15,
    "Mexico": 42, "Japan": 30,
}
COMPONENTS = [
    ("Power semiconductors", "electronics", 95),
    ("Li-ion battery cells", "energy", 88),
    ("Wiring harnesses", "electronics", 58),
    ("High-grade steel", "metals", 70),
    ("Aluminium castings", "metals", 50),
    ("Brake actuators", "mechanical", 44),
    ("Rare-earth magnets", "metals", 90),
    ("Display modules", "electronics", 66),
    ("Tyres", "rubber", 35),
    ("Seat assemblies", "mechanical", 30),
]
NAMES = [
    "NipponCore Electronics","AtlasBattery Cells","PacRim Harness Co.","UralAlloy Metals",
    "RhineCast GmbH","BavariaPrecision","SinoMagnet Ltd","LumaDisplay","ApexTyre","ErgoSeat",
    "SilarTech","NordSteel","TataAlloy","VinFast Components","BajajWire","PowerCell US",
    "K-Volt","DeltaForge","MeridianChip","CieloModules",
]

def make_suppliers():
    rows = []
    regions = list(REGION_GEO.keys())
    for i, name in enumerate(NAMES):
        comp, cat, single_base = COMPONENTS[i % len(COMPONENTS)]
        region = regions[i % len(regions)]
        geo = REGION_GEO[region]
        # single-source dependency: some parts have qualified backups, some don't
        single = max(10, min(98, single_base + random.randint(-15, 10)))
        rows.append({
            "supplier_id": f"SUP{i+1:03d}",
            "name": name,
            "component": comp,
            "category": cat,
            "region": region,
            "geo_risk": geo,
            "single_source_score": single,
            # financial health risk 0-100 (higher worse); derived from a mock credit rating
            "financial_risk": max(8, min(80, int(random.gauss(35, 18)))),
            "avg_lead_days": random.randint(12, 45),
            "annual_spend_musd": round(random.uniform(2, 120), 1),
            "on_time_delivery_pct": round(random.uniform(78, 99), 1),
        })
    return rows

# ----- 2. Lead-time history (time series for the ML forecaster) -----
def make_lead_history(suppliers):
    """
    Generates lead-time series with REAL learnable structure:
      - AR(1) persistence (this week depends on last week)
      - a deterministic trend (some suppliers steadily worsening)
      - mild seasonality
      - modest noise (small relative to signal, so the model can learn)
    High-geo suppliers get an upward trend => the forecaster flags them.
    """
    rows = []
    start = date(2024, 1, 1)
    for s in suppliers:
        base = s["avg_lead_days"]
        # higher geo risk -> stronger upward trend (deteriorating reliability)
        trend = (s["geo_risk"] / 100) * 0.12 - 0.02     # -0.02 .. +0.10 days/week
        phi = 0.75                                       # AR(1) persistence
        noise_sd = base * 0.05                           # small noise => learnable
        prev = base
        for w in range(78):
            d = start + timedelta(weeks=w)
            level = base + trend * w
            seasonal = 2.0 * math.sin(2 * math.pi * w / 52)
            # AR(1): pull toward level, carry momentum from prev
            val = level + phi * (prev - level) + seasonal + random.gauss(0, noise_sd)
            val = max(5, val)
            rows.append({
                "supplier_id": s["supplier_id"],
                "week": d.isoformat(),
                "lead_days": round(val, 1),
            })
            prev = val
    return rows

# ----- 3. Commodity price index (drives commodity risk) -----
def make_commodity():
    cats = ["electronics", "energy", "metals", "mechanical", "rubber"]
    rows = []
    start = date(2024, 1, 1)
    for cat in cats:
        idx = 100.0
        drift = {"electronics": 0.3, "energy": 0.6, "metals": 0.5,
                 "mechanical": 0.1, "rubber": 0.15}[cat]
        for w in range(78):
            d = start + timedelta(weeks=w)
            idx += random.gauss(drift, 2.5)
            rows.append({"category": cat, "week": d.isoformat(),
                         "price_index": round(idx, 2)})
    return rows

# ----- 4. Alternate-source candidate map -----
def make_alternates():
    # maps (component) -> candidate alt suppliers.
    # ppap_status drives Time-To-Qualify (TTQ) under IATF 16949 / PPAP:
    #   APPROVED       -> already validated, can ship now (TTQ ~ lead time)
    #   PRE_QUALIFIED  -> partial PPAP on file, needs run-at-rate + sign-off (~6 wks)
    #   UNQUALIFIED    -> full PPAP: tooling, PSW, dimensional, material (~18 wks)
    base = [
        {"component":"Power semiconductors","alt_name":"SilarTech","region":"South Korea","lead_days":21,"cost_delta_pct":6,"ppap_status":"APPROVED"},
        {"component":"Power semiconductors","alt_name":"RhineSemi","region":"Germany","lead_days":28,"cost_delta_pct":11,"ppap_status":"PRE_QUALIFIED"},
        {"component":"Power semiconductors","alt_name":"MeridianChip","region":"USA","lead_days":30,"cost_delta_pct":13,"ppap_status":"UNQUALIFIED"},
        {"component":"Li-ion battery cells","alt_name":"PowerCell US","region":"USA","lead_days":30,"cost_delta_pct":14,"ppap_status":"PRE_QUALIFIED"},
        {"component":"Li-ion battery cells","alt_name":"K-Volt","region":"South Korea","lead_days":24,"cost_delta_pct":9,"ppap_status":"APPROVED"},
        {"component":"High-grade steel","alt_name":"NordSteel","region":"Sweden","lead_days":18,"cost_delta_pct":9,"ppap_status":"APPROVED"},
        {"component":"High-grade steel","alt_name":"TataAlloy","region":"India","lead_days":22,"cost_delta_pct":3,"ppap_status":"UNQUALIFIED"},
        {"component":"Wiring harnesses","alt_name":"VinFast Components","region":"Vietnam","lead_days":16,"cost_delta_pct":4,"ppap_status":"PRE_QUALIFIED"},
        {"component":"Wiring harnesses","alt_name":"BajajWire","region":"India","lead_days":19,"cost_delta_pct":2,"ppap_status":"APPROVED"},
        {"component":"Rare-earth magnets","alt_name":"NordSteel","region":"Sweden","lead_days":26,"cost_delta_pct":18,"ppap_status":"UNQUALIFIED"},
        {"component":"Rare-earth magnets","alt_name":"TataAlloy","region":"India","lead_days":24,"cost_delta_pct":12,"ppap_status":"PRE_QUALIFIED"},
        {"component":"Display modules","alt_name":"CieloModules","region":"Mexico","lead_days":20,"cost_delta_pct":7,"ppap_status":"APPROVED"},
        {"component":"Aluminium castings","alt_name":"RhineCast GmbH","region":"Germany","lead_days":17,"cost_delta_pct":8,"ppap_status":"APPROVED"},
    ]
    return base

# ----- 5. Production line measurements (for Cp/Cpk process capability) -----
# Each production line makes a part with a target dimension + spec tolerances.
PRODUCTION_LINES = [
    # line_id, part, target (mm), LSL, USL, process_mean_offset, process_sd
    ("LINE-A", "Brake actuator bore",   25.000, 24.900, 25.100,  0.005, 0.022),  # capable
    ("LINE-B", "Piston diameter",       50.000, 49.950, 50.050,  0.030, 0.030),  # shifted + wide -> poor
    ("LINE-C", "Gear tooth thickness",   8.000,  7.960,  8.040,  0.002, 0.011),  # very capable
    ("LINE-D", "Housing flatness",       0.000,  -0.050, 0.050,  0.000, 0.028),  # marginal
    ("LINE-E", "Shaft length",         120.000, 119.880,120.120, -0.040, 0.034), # shifted low
]

def make_production():
    rows = []
    start = date(2025, 1, 1)
    for lid, part, tgt, lsl, usl, off, sd in PRODUCTION_LINES:
        mean = tgt + off
        for i in range(200):  # 200 measured units per line
            val = random.gauss(mean, sd)
            rows.append({
                "line_id": lid,
                "part": part,
                "unit_idx": i + 1,
                "timestamp": (start + timedelta(hours=i)).isoformat(),
                "measurement": round(val, 4),
                "lsl": lsl, "usl": usl, "target": tgt,
            })
    # LINE-F: surface roughness Ra — genuinely LOG-NORMAL (skewed) data.
    # Demonstrates the normality-aware Box-Cox path: a naive normal Cpk would
    # raise a false alarm on this stable-but-skewed process.
    lsl_f, usl_f, tgt_f = 0.5, 4.5, 1.5
    for i in range(200):
        val = random.lognormvariate(0.3, 0.4)  # right-skewed
        rows.append({
            "line_id": "LINE-F", "part": "Surface roughness Ra",
            "unit_idx": i + 1,
            "timestamp": (start + timedelta(hours=i)).isoformat(),
            "measurement": round(val, 4),
            "lsl": lsl_f, "usl": usl_f, "target": tgt_f,
        })
    return rows

# ----- 6. Vision QC inspection log (defect detection simulation) -----
DEFECT_TYPES = ["surface_scratch", "weld_porosity", "dimensional_oob",
                "paint_run", "missing_fastener", "none"]

def make_vision_log():
    rows = []
    start = date(2025, 1, 1)
    line_ids = [pl[0] for pl in PRODUCTION_LINES] + ["LINE-F"]
    rate_map = {"LINE-A":0.03,"LINE-B":0.11,"LINE-C":0.015,
                "LINE-D":0.07,"LINE-E":0.09,"LINE-F":0.04}
    for lid in line_ids:
        base_rate = rate_map[lid]
        for i in range(200):
            is_defect = random.random() < base_rate
            dtype = random.choice(DEFECT_TYPES[:-1]) if is_defect else "none"
            # model "confidence" of the vision model
            conf = round(random.uniform(0.82, 0.99), 3) if is_defect else round(random.uniform(0.90, 0.999), 3)
            rows.append({
                "line_id": lid,
                "unit_idx": i + 1,
                "timestamp": (start + timedelta(hours=i)).isoformat(),
                "defect_detected": int(is_defect),
                "defect_type": dtype,
                "model_confidence": conf,
            })
    return rows


def write(name, rows):
    path = os.path.join(HERE, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"  {name}: {len(rows)} rows")

if __name__ == "__main__":
    print("Generating AEGIS mock datasets...")
    sup = make_suppliers()
    write("suppliers.csv", sup)
    write("lead_time_history.csv", make_lead_history(sup))
    write("commodity_prices.csv", make_commodity())
    write("alternate_sources.csv", make_alternates())
    write("production_measurements.csv", make_production())
    write("vision_inspection_log.csv", make_vision_log())
    print("Done.")
