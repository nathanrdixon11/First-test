#!/usr/bin/env python3
"""
Horse-race rating model

Usage examples:

  python model.py race1.csv --distance 1200 --class Low --pace Fast

  python model.py race1.xlsx --distance 1650 --class Mid --pace Normal \
      --json-out race1_results.json
"""

import argparse
import csv
import json
import os
from typing import List, Dict

# ----------------------------------------------------------------------
# MODEL CONFIG
# ----------------------------------------------------------------------

FACTORS = ["RF", "CL", "SP", "TD", "MP", "WT", "TJ"]
EXPONENT_DEFAULT = 1.3  # power used when converting ratings -> probabilities


# ----------------------------------------------------------------------
# WEIGHT LOGIC
# ----------------------------------------------------------------------

def base_weights_by_distance(distance: int) -> Dict[str, float]:
    """
    Distance templates:
      - Sprint: <=1200
      - Middle: 1300–1650 (default)
      - Staying: >=1800
    Returns raw (un-normalised) weights.
    """
    if distance <= 1200:
        # Sprints
        return {
            "RF": 20,
            "CL": 12,
            "SP": 27,
            "TD": 8,
            "MP": 23,
            "WT": 5,
            "TJ": 5,
        }
    elif distance >= 1800:
        # Staying trips
        return {
            "RF": 20,
            "CL": 20,
            "SP": 18,
            "TD": 15,
            "MP": 15,
            "WT": 7,
            "TJ": 5,
        }
    else:
        # Middle distances (default)
        return {
            "RF": 22,
            "CL": 15,
            "SP": 23,
            "TD": 10,
            "MP": 18,
            "WT": 5,
            "TJ": 7,
        }


def class_adjustments(class_band: str) -> Dict[str, float]:
    """
    class_band: 'Low', 'Mid', 'High'
    Adjusts raw weights for class.
    """
    class_band = class_band.capitalize()
    adj = {f: 0.0 for f in FACTORS}

    if class_band == "Low":
        # Low-grade handicaps – map & TJ a bit more important, class a bit less
        adj["CL"] -= 3
        adj["SP"] -= 1
        adj["MP"] += 2
        adj["WT"] += 1
        adj["TJ"] += 1
    elif class_band == "High":
        # Higher class / stakes – class & speed more important
        adj["CL"] += 3
        adj["SP"] += 2
        adj["MP"] -= 2
        adj["WT"] += 1
        adj["TJ"] -= 1

    return adj


def pace_adjustments(pace: str) -> Dict[str, float]:
    """
    pace: 'Slow', 'Normal', 'Fast'
    Adjusts raw weights for expected race shape.
    """
    pace = pace.capitalize()
    adj = {f: 0.0 for f in FACTORS}

    if pace == "Fast":
        # Fast run: late speed & map become critical, pure class slightly less
        adj["CL"] -= 1
        adj["SP"] += 2
        adj["MP"] += 3
    elif pace == "Slow":
        # Crawl / sit-sprint: map and class a touch more important, speed slightly less
        adj["CL"] += 1
        adj["SP"] -= 2
        adj["MP"] += 2

    return adj


def compute_final_weights(distance: int, class_band: str, pace: str) -> Dict[str, float]:
    """
    Combines distance template + class + pace adjustments and normalises
    so weights sum to 100.
    """
    base = base_weights_by_distance(distance)
    c_adj = class_adjustments(class_band)
    p_adj = pace_adjustments(pace)

    raw = {f: base[f] + c_adj[f] + p_adj[f] for f in FACTORS}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("Total raw weight is non-positive. Check adjustment rules.")

    final = {f: 100.0 * raw[f] / total for f in FACTORS}
    return final


# ----------------------------------------------------------------------
# NORMALISATION & RATINGS
# ----------------------------------------------------------------------

def min_max_normalise(values: List[float]) -> List[float]:
    """
    Rescales a list to 0–100. If all equal, returns 50 for all.
    """
    v_min = min(values)
    v_max = max(values)
    if v_max == v_min:
        return [50.0 for _ in values]
    return [100.0 * (v - v_min) / (v_max - v_min) for v in values]


def normalise_factors(horses: List[Dict]) -> None:
    """
    Adds <FACTOR>_norm keys (0–100) to each horse dict, in-place.
    """
    for factor in FACTORS:
        raw_values = [float(h[factor]) for h in horses]
        norm_values = min_max_normalise(raw_values)
        for h, nv in zip(horses, norm_values):
            h[f"{factor}_norm"] = nv


def compute_ratings(
    horses: List[Dict],
    weights: Dict[str, float],
    exponent: float = EXPONENT_DEFAULT,
) -> None:
    """
    Computes:
      - 'rating': weighted average of normalised factors
      - 'prob': win probability using power transform + normalisation
    Updates horse dicts in-place.
    """
    # Weighted rating
    for h in horses:
        score = 0.0
        for f in FACTORS:
            score += weights[f] * h[f"{f}_norm"]
        h["rating"] = score / 100.0  # keep on 0–100 scale

    # Transform and convert to probabilities
    adj_scores = [h["rating"] ** exponent for h in horses]
    total_adj = sum(adj_scores)
    for h, a in zip(horses, adj_scores):
        h["prob"] = a / total_adj if total_adj > 0 else 0.0


def run_race(
    horses: List[Dict],
    distance: int,
    class_band: str,
    pace: str,
    exponent: float = EXPONENT_DEFAULT,
) -> List[Dict]:
    """
    Main entry point:
      1) compute dynamic weights
      2) normalise factors
      3) compute ratings and probabilities
      4) return horses sorted best-to-worst by rating
    """
    weights = compute_final_weights(distance, class_band, pace)
    normalise_factors(horses)
    compute_ratings(horses, weights, exponent)

    # Sort descending by rating
    horses_sorted = sorted(horses, key=lambda h: h["rating"], reverse=True)

    # Attach rank and weights for reference
    for i, h in enumerate(horses_sorted, start=1):
        h["rank"] = i
    for f in FACTORS:
        horses_sorted[0].setdefault("weights", {})
        horses_sorted[0]["weights"][f] = weights[f]

    return horses_sorted


# ----------------------------------------------------------------------
# INPUT: CSV / EXCEL
# ----------------------------------------------------------------------

REQUIRED_COLUMNS = ["name"] + FACTORS


def _standardise_headers(headers: List[str]) -> Dict[str, str]:
    """
    Map lower-cased headers to canonical names.
    Expected columns (any case):
        name, RF, CL, SP, TD, MP, WT, TJ
    """
    mapping = {}
    lower_map = {h.lower(): h for h in headers}

    for col in REQUIRED_COLUMNS:
        lc = col.lower()
        if lc in lower_map:
            mapping[col] = lower_map[lc]
        else:
            raise ValueError(f"Missing required column '{col}' in input file.")
    return mapping


def load_horses_from_csv(path: str) -> List[Dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        if not headers:
            raise ValueError("CSV appears to have no header row.")
        header_map = _standardise_headers(headers)

        horses: List[Dict] = []
        for row in reader:
            if not row.get(header_map["name"]):
                continue  # skip blank lines
            h = {"name": row[header_map["name"]]}
            for fac in FACTORS:
                val_str = row.get(header_map[fac], "").strip()
                if val_str == "":
                    raise ValueError(f"Empty value for factor '{fac}' on horse '{h['name']}'")
                h[fac] = float(val_str)
            horses.append(h)

    if not horses:
        raise ValueError("No horse rows found in CSV.")
    return horses


def load_horses_from_excel(path: str) -> List[Dict]:
    """
    Requires pandas and an Excel engine (openpyxl/xlrd).
    If those aren't installed, raise a clear error.
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError(
            "Reading .xlsx requires pandas (and openpyxl/xlrd). "
            "Either install them or save your sheet as CSV."
        ) from e

    df = pd.read_excel(path)
    headers = list(df.columns)
    header_map = _standardise_headers(headers)

    horses: List[Dict] = []
    for _, row in df.iterrows():
        name = str(row[header_map["name"]]).strip()
        if not name:
            continue
        h = {"name": name}
        for fac in FACTORS:
            val = row[header_map[fac]]
            if pd.isna(val):
                raise ValueError(f"Empty value for factor '{fac}' on horse '{name}'")
            h[fac] = float(val)
        horses.append(h)

    if not horses:
        raise ValueError("No horse rows found in Excel file.")
    return horses


def load_horses(path: str) -> List[Dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return load_horses_from_csv(path)
    elif ext in (".xls", ".xlsx"):
        return load_horses_from_excel(path)
    else:
        raise ValueError("Unsupported file type. Use .csv or .xlsx")


# ----------------------------------------------------------------------
# CLI & OUTPUT
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Horse racing rating model")
    parser.add_argument("input_file", help="CSV or Excel file with horse factor scores")
    parser.add_argument("--distance", type=int, required=True,
                        help="Race distance in metres (e.g. 1200)")
    parser.add_argument("--class", dest="class_band", default="Mid",
                        choices=["Low", "Mid", "High"],
                        help="Class band: Low / Mid / High (default Mid)")
    parser.add_argument("--pace", dest="pace", default="Normal",
                        choices=["Slow", "Normal", "Fast"],
                        help="Expected pace: Slow / Normal / Fast (default Normal)")
    parser.add_argument("--exponent", type=float, default=EXPONENT_DEFAULT,
                        help="Exponent for rating->prob transform (default 1.3)")
    parser.add_argument("--json-out", help="Optional path to write JSON results")
    return parser.parse_args()


def print_results(horses: List[Dict]) -> None:
    print("=== Model rankings ===")
    print(f"{'Rank':>4}  {'Horse':<20} {'Rating':>8} {'Prob%':>7}")
    print("-" * 45)
    for h in horses:
        print(
            f"{h['rank']:>4}  {h['name']:<20} "
            f"{h['rating']:8.2f} {h['prob']*100:7.2f}"
        )


def main():
    args = parse_args()
    horses = load_horses(args.input_file)

    results = run_race(
        horses,
        distance=args.distance,
        class_band=args.class_band,
        pace=args.pace,
        exponent=args.exponent,
    )

    print_results(results)

    if args.json_out:
        # Strip out any non-serialisable items (everything here is fine)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nJSON results written to: {args.json_out}")


if __name__ == "__main__":
    main()
