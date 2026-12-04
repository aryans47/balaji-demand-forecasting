"""Master data for the synthetic dataset: territories, products and distributors.

Everything here is invented for a portfolio project. Product and distributor
names are generic/fictional and do not describe Balaji Wafers' real catalogue.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Territories (dim_territory)
# ---------------------------------------------------------------------------
# market_scale: relative size of the territory (1.0 = Rajkot)
# n_distributors: how many distributors serve the territory
TERRITORIES = [
    # id,      name,        state,            region,       plant, lead_days, scale, n_dist
    ("GJ-AHM", "Ahmedabad", "Gujarat",        "West",       "RJK", 2, 1.30, 4),
    ("GJ-SUR", "Surat",     "Gujarat",        "West",       "VLD", 2, 1.10, 3),
    ("GJ-RJK", "Rajkot",    "Gujarat",        "West",       "RJK", 2, 1.00, 3),
    ("GJ-VAD", "Vadodara",  "Gujarat",        "West",       "VLD", 2, 0.90, 3),
    ("MH-MUM", "Mumbai",    "Maharashtra",    "West",       "VLD", 3, 1.60, 4),
    ("MH-PUN", "Pune",      "Maharashtra",    "West",       "VLD", 3, 1.10, 3),
    ("MH-NSK", "Nashik",    "Maharashtra",    "West",       "VLD", 3, 0.60, 2),
    ("MH-NGP", "Nagpur",    "Maharashtra",    "West",       "VLD", 5, 0.70, 3),
    ("MP-IDR", "Indore",    "Madhya Pradesh", "Central",    "IDR", 2, 0.90, 3),
    ("MP-BPL", "Bhopal",    "Madhya Pradesh", "Central",    "IDR", 3, 0.60, 2),
    ("RJ-JAI", "Jaipur",    "Rajasthan",      "North-west", "IDR", 4, 0.80, 4),
    ("RJ-UDR", "Udaipur",   "Rajasthan",      "North-west", "IDR", 4, 0.50, 2),
]

# Annual demand growth by state (newer markets grow faster)
STATE_GROWTH = {"Gujarat": 0.06, "Maharashtra": 0.09, "Madhya Pradesh": 0.10, "Rajasthan": 0.15}

# Regional taste: demand multiplier by state x category
REGIONAL_TASTE = {
    "Gujarat":        {"Wafers": 1.10, "Namkeen": 1.30, "Western snacks": 0.80, "Noodles": 0.90, "Confectionery": 1.00},
    "Maharashtra":    {"Wafers": 1.00, "Namkeen": 0.90, "Western snacks": 1.30, "Noodles": 1.10, "Confectionery": 1.00},
    "Madhya Pradesh": {"Wafers": 1.00, "Namkeen": 1.20, "Western snacks": 0.90, "Noodles": 1.00, "Confectionery": 1.10},
    "Rajasthan":      {"Wafers": 0.90, "Namkeen": 1.10, "Western snacks": 0.80, "Noodles": 0.90, "Confectionery": 1.10},
}

# Distributors that start trading part-way through the history (new-distributor test)
LATE_DISTRIBUTORS = {"D-RJ-JAI-04": "2024-07-01", "D-MH-NGP-03": "2025-04-07"}

# ---------------------------------------------------------------------------
# Products (dim_product)
# ---------------------------------------------------------------------------
CATEGORY_CODE = {
    "Wafers": "WAF", "Namkeen": "NMK", "Western snacks": "WST",
    "Noodles": "NDL", "Confectionery": "CNF",
}
SHELF_LIFE_DAYS = {
    "Wafers": 120, "Namkeen": 150, "Western snacks": 120, "Noodles": 270, "Confectionery": 365,
}
# Weekly units per territory at market_scale 1.0, by consumer price point (MRP)
BASE_UNITS_BY_MRP = {5: 3000, 10: 1800, 12: 1500, 20: 800, 48: 300, 50: 250}
CASE_SIZE_BY_MRP = {5: 120, 10: 60, 12: 48, 20: 36, 48: 12, 50: 24}

# (category, product_family, flavour, code, pack_g, mrp, popularity)
PRODUCTS = [
    # Wafers: 14
    ("Wafers", "Potato wafers", "Simply Salted", "SS", 20, 5, 1.30),
    ("Wafers", "Potato wafers", "Simply Salted", "SS", 45, 10, 1.30),
    ("Wafers", "Potato wafers", "Simply Salted", "SS", 90, 20, 1.20),
    ("Wafers", "Potato wafers", "Simply Salted", "SS", 150, 50, 1.10),
    ("Wafers", "Potato wafers", "Masala", "MS", 20, 5, 1.40),
    ("Wafers", "Potato wafers", "Masala", "MS", 45, 10, 1.30),
    ("Wafers", "Potato wafers", "Masala", "MS", 90, 20, 1.10),
    ("Wafers", "Potato wafers", "Tomato", "TM", 20, 5, 1.00),
    ("Wafers", "Potato wafers", "Tomato", "TM", 45, 10, 0.90),
    ("Wafers", "Potato wafers", "Cream and Onion", "CO", 45, 10, 0.80),
    ("Wafers", "Potato wafers", "Cream and Onion", "CO", 90, 20, 0.70),
    ("Wafers", "Potato wafers", "Chaat", "CH", 20, 5, 0.90),
    ("Wafers", "Potato wafers", "Chaat", "CH", 45, 10, 0.80),
    ("Wafers", "Potato wafers", "Pudina", "PD", 45, 10, 0.70),          # launches 2025
    # Namkeen: 12
    ("Namkeen", "Sev", "Aloo Sev", "AS", 40, 10, 1.20),
    ("Namkeen", "Sev", "Aloo Sev", "AS", 80, 20, 1.00),
    ("Namkeen", "Sev", "Aloo Sev", "AS", 200, 50, 0.80),
    ("Namkeen", "Sev", "Ratlami Sev", "RS", 40, 10, 1.00),
    ("Namkeen", "Sev", "Ratlami Sev", "RS", 200, 50, 0.70),
    ("Namkeen", "Dal", "Moong Dal", "MD", 40, 10, 1.00),
    ("Namkeen", "Dal", "Moong Dal", "MD", 200, 50, 0.70),
    ("Namkeen", "Bhujia", "Sing Bhujia", "SB", 40, 10, 0.90),
    ("Namkeen", "Bhujia", "Sing Bhujia", "SB", 200, 50, 0.60),
    ("Namkeen", "Mixture", "Khatta Meetha", "KM", 40, 10, 0.90),
    ("Namkeen", "Mixture", "Khatta Meetha", "KM", 200, 50, 0.70),
    ("Namkeen", "Pulses", "Chana Jor", "CJ", 40, 10, 0.60),
    # Western snacks: 6
    ("Western snacks", "Extruded", "Wheels Classic", "WC", 25, 5, 1.10),
    ("Western snacks", "Extruded", "Wheels Classic", "WC", 55, 10, 0.90),
    ("Western snacks", "Extruded", "Crunchy Rings", "CR", 25, 5, 0.90),
    ("Western snacks", "Extruded", "Crunchy Rings", "CR", 55, 10, 0.70),
    ("Western snacks", "Puffs", "Cheese Puffs", "CP", 25, 5, 0.80),
    ("Western snacks", "Puffs", "Cheese Puffs", "CP", 60, 10, 0.60),   # launches 2025
    # Noodles: 4
    ("Noodles", "Instant noodles", "Masala Noodles", "MN", 70, 12, 1.00),
    ("Noodles", "Instant noodles", "Masala Noodles 4-pack", "M4", 280, 48, 0.60),
    ("Noodles", "Instant noodles", "Veg Noodles", "VN", 70, 12, 0.70),
    ("Noodles", "Instant noodles", "Veg Noodles 4-pack", "V4", 280, 48, 0.40),
    # Confectionery: 4
    ("Confectionery", "Candy", "Mango Candy", "MC", 100, 10, 1.00),
    ("Confectionery", "Candy", "Cola Candy", "CC", 100, 10, 0.80),
    ("Confectionery", "Jelly", "Fruit Jelly", "JL", 100, 10, 0.70),    # discontinued 2026
    ("Confectionery", "Toffee", "Milk Toffee", "MT", 100, 10, 0.90),
]

LAUNCHES = {"WAF-PD-045": "2025-03-03", "WST-CP-060": "2025-08-04"}
DISCONTINUED = {"CNF-JL-100": "2026-06-29"}


def build_territories() -> pd.DataFrame:
    df = pd.DataFrame(
        TERRITORIES,
        columns=["territory_id", "territory_name", "state", "region", "plant_id",
                 "lead_time_days", "market_scale", "n_distributors"],
    )
    df["city"] = df["territory_name"]
    return df


def build_products(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for cat, family, flavour, code, grams, mrp, popularity in PRODUCTS:
        sku_id = f"{CATEGORY_CODE[cat]}-{code}-{grams:03d}"
        rows.append({
            "sku_id": sku_id,
            "sku_name": f"{flavour} {grams} g",
            "category": cat,
            "product_family": family,
            "flavour": flavour,
            "pack_size_g": grams,
            "mrp_inr": float(mrp),
            "case_size": CASE_SIZE_BY_MRP[mrp],
            "shelf_life_days": SHELF_LIFE_DAYS[cat],
            # distributor sells to retailers at ~85% of MRP; standard cost ~55% of that
            "unit_cost_inr": round(mrp * 0.85 * rng.uniform(0.50, 0.60), 2),
            "launch_date": pd.Timestamp(LAUNCHES.get(sku_id, "2020-01-01")),
            "discontinue_date": pd.Timestamp(DISCONTINUED[sku_id]) if sku_id in DISCONTINUED else pd.NaT,
            "popularity": popularity,
            "base_units": BASE_UNITS_BY_MRP[mrp],
        })
    df = pd.DataFrame(rows)
    assert df["sku_id"].is_unique, "duplicate sku_id in PRODUCTS"
    return df


_NAME_PARTS_A = ["Shree", "Jay", "Om", "Navkar", "Sai", "Ganesh", "Mahalaxmi", "Krishna",
                 "Ambika", "Shiv", "Siddhi", "Riddhi", "Umiya", "Balaram", "Jalaram", "Vishal"]
_NAME_PARTS_B = ["Traders", "Distributors", "Enterprises", "Agencies", "Marketing", "Sales Corp"]


def build_distributors(territories: pd.DataFrame, start_week: pd.Timestamp,
                       rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for t in territories.itertuples():
        n = t.n_distributors
        # Uneven shares: first distributor tends to be the biggest
        shares = np.sort(rng.dirichlet(np.full(n, 3.0)))[::-1]
        for i in range(n):
            did = f"D-{t.territory_id}-{i + 1:02d}"
            onboard = pd.Timestamp(LATE_DISTRIBUTORS.get(did, start_week))
            name = f"{rng.choice(_NAME_PARTS_A)} {rng.choice(_NAME_PARTS_B)} ({t.territory_name})"
            rows.append({
                "distributor_id": did,
                "distributor_name": name,
                "territory_id": t.territory_id,
                "onboard_date": onboard,
                "base_share": float(shares[i]) if did not in LATE_DISTRIBUTORS else 0.18,
                "credit_days": int(rng.choice([7, 15, 21, 30])),
            })
    df = pd.DataFrame(rows)
    # Tier by share within territory
    df["tier"] = pd.cut(df["base_share"], bins=[0, 0.25, 0.40, 1.0], labels=["C", "B", "A"]).astype(str)
    return df
