#!/usr/bin/env python3
"""
build_european_grid_dataset.py
Generate a Hepsim-compatible dataset (European grid) using real ENTSO-E CSVs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


DATA_ROOT = Path(r"C:\Users\alega\OneDrive\Documents\heptapod_env")
GRID_INFO = DATA_ROOT / "Grid_Info"
TARGET_DIR = DATA_ROOT / "data" / "european_grid"
DEMO_DIR = DATA_ROOT / "data" / "supply_chain_demo"


@dataclass
class Schema:
    hubs: List[str]
    routes: List[str]
    shipments: List[str]
    exogenous: List[str]


def read_csv_auto(path: Path) -> pd.DataFrame:
    """Read CSV with delimiter detection (',' ';' or tab)."""
    with path.open("r", encoding="utf-8-sig") as f:
        first_nonempty = ""
        for line in f:
            if line.strip():
                first_nonempty = line
                break
    counts = {",": first_nonempty.count(","), ";": first_nonempty.count(";"), "\t": first_nonempty.count("\t")}
    sep = max(counts, key=counts.get)
    if counts[sep] == 0:
        sep = ","
    df = pd.read_csv(path, sep=sep)
    return df


def parse_datetime(series: pd.Series, formats: List[str] | None = None) -> pd.Series:
    """Try several datetime formats before falling back to pandas inference."""
    formats = formats or [
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
    ]
    sample = series.dropna().astype(str)
    if not sample.empty:
        test_value = sample.iloc[0].strip()
        for fmt in formats:
            try:
                parsed = pd.to_datetime(series, format=fmt, utc=True, errors="raise")
                return parsed
            except Exception:
                continue
    return pd.to_datetime(series, utc=True, errors="coerce")


def pick_column_name(columns: List[str], keywords: List[str], fallback: str | None = None, fallback_idx: int = 0) -> str:
    """Return the first column containing any keyword; otherwise fallback."""
    lower_columns = [col.lower() for col in columns]
    for keyword in keywords:
        for idx, col in enumerate(lower_columns):
            if keyword in col:
                return columns[idx]
    if fallback and fallback in columns:
        return fallback
    fallback_idx = min(fallback_idx, len(columns) - 1)
    return columns[fallback_idx]


def load_demo_schema(demo_dir: Path) -> Schema:
    """Read supply_chain_demo CSVs to capture column orders."""
    def cols(name: str) -> List[str]:
        df = read_csv_auto(demo_dir / name)
        return list(df.columns)

    return Schema(
        hubs=cols("hubs.csv"),
        routes=cols("routes.csv"),
        shipments=cols("shipments.csv"),
        exogenous=cols("exogenous.csv"),
    )


def build_hubs(schema: Schema) -> pd.DataFrame:
    """Aggregate inventory_of_transmission_2024.csv into hubs.csv structure."""
    inv_path = GRID_INFO / "inventory_of_transmission_2024.csv"
    inv = read_csv_auto(inv_path)

    country_col = next((c for c in inv.columns if "country" in c.lower()), "country_code")
    inv[country_col] = inv[country_col].str.upper()

    numeric_cols = {col.lower(): col for col in inv.columns if pd.api.types.is_numeric_dtype(inv[col])}

    ac_cols = [numeric_cols[c] for c in numeric_cols if "ac" in c and "length" in c]
    dc_cols = [numeric_cols[c] for c in numeric_cols if "dc" in c and "length" in c]
    substations_col = next((numeric_cols[c] for c in numeric_cols if "substation" in c), None)
    transformer_col = next((numeric_cols[c] for c in numeric_cols if "transform" in c), None)

    agg_map = {}
    if substations_col:
        agg_map[substations_col] = "sum"
    for col in ac_cols + dc_cols:
        agg_map[col] = "sum"
    if transformer_col:
        agg_map[transformer_col] = "sum"

    if agg_map:
        grouped = inv.groupby(country_col).agg(agg_map).reset_index()
    else:
        grouped = inv[[country_col]].drop_duplicates().copy()
    grouped["hub_id"] = grouped[country_col]
    grouped["ac_line_km"] = grouped[ac_cols].sum(axis=1) if ac_cols else np.nan
    grouped["dc_line_km"] = grouped[dc_cols].sum(axis=1) if dc_cols else np.nan
    grouped["substation_count"] = grouped[substations_col] if substations_col else np.nan
    grouped["transformer_capacity"] = grouped[transformer_col] if transformer_col else np.nan

    hubs_df = pd.DataFrame(columns=schema.hubs)
    for col in hubs_df.columns:
        lower = col.lower()
        if col in grouped.columns:
            hubs_df[col] = grouped[col]
        elif lower in {"hub", "hub_id", "country"}:
            hubs_df[col] = grouped["hub_id"]
        elif lower in {"city", "region"}:
            hubs_df[col] = grouped["hub_id"]
        elif lower in {"capacity"} and "transformer_capacity" in grouped:
            hubs_df[col] = grouped["transformer_capacity"]
        elif lower.startswith("ac"):
            hubs_df[col] = grouped["ac_line_km"]
        elif lower.startswith("dc"):
            hubs_df[col] = grouped["dc_line_km"]
        elif "substation" in lower:
            hubs_df[col] = grouped["substation_count"]
        else:
            hubs_df[col] = np.nan

    return hubs_df


def build_routes(schema: Schema) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Create routes.csv from physical_energy_power_flows_2024.csv."""
    flows_path = GRID_INFO / "physical_energy_power_flows_2024.csv"
    flows = read_csv_auto(flows_path)

    def pick_column(columns: List[str], keywords: List[str], fallback_idx: int) -> str:
        for keyword in keywords:
            for col in columns:
                if keyword in col.lower():
                    return col
        fallback_idx = min(fallback_idx, len(columns) - 1)
        return columns[fallback_idx]

    exporter_col = pick_column(list(flows.columns), ["export", "source", "from"], 0)
    importer_col = pick_column(list(flows.columns), ["import", "dest", "to"], 1 if len(flows.columns) > 1 else 0)
    value_col = next((c for c in flows.columns if "flow" in c.lower()), flows.columns[-1])

    flows[exporter_col] = flows[exporter_col].astype(str).str.upper()
    flows[importer_col] = flows[importer_col].astype(str).str.upper()
    flows[value_col] = pd.to_numeric(flows[value_col], errors="coerce")
    flows = flows.dropna(subset=[value_col])

    grouped = flows.groupby([exporter_col, importer_col]).agg(
        total_flow=(value_col, "sum"),
        avg_flow=(value_col, "mean"),
        max_flow=(value_col, "max"),
        samples=(value_col, "count"),
    ).reset_index()

    route_stats: Dict[str, Dict[str, float]] = {}
    grouped["route_id"] = grouped.apply(lambda r: f"{r[exporter_col]}->{r[importer_col]}", axis=1)
    for _, row in grouped.iterrows():
        route_stats[row["route_id"]] = {
            "total_flow": row["total_flow"],
            "avg_flow": row["avg_flow"],
            "max_flow": row["max_flow"],
        }

    routes_df = pd.DataFrame(columns=schema.routes)
    for col in routes_df.columns:
        lower = col.lower()
        if col in grouped.columns:
            routes_df[col] = grouped[col]
        elif lower == "route_id":
            routes_df[col] = grouped["route_id"]
        elif lower == "hubs":
            routes_df[col] = grouped[exporter_col] + ">" + grouped[importer_col]
        elif lower in {"mode"}:
            routes_df[col] = "grid"
        elif lower in {"legs"}:
            routes_df[col] = 1
        elif lower in {"distance_km"}:
            routes_df[col] = np.nan
        elif lower == "total_flow":
            routes_df[col] = grouped["total_flow"]
        elif lower == "avg_flow":
            routes_df[col] = grouped["avg_flow"]
        elif lower == "max_flow":
            routes_df[col] = grouped["max_flow"]
        else:
            routes_df[col] = np.nan

    return routes_df, route_stats


def build_shipments(schema: Schema) -> pd.DataFrame:
    """Construct shipments.csv from monthly_hourly_load_values_2024.csv."""
    load_path = GRID_INFO / "monthly_hourly_load_values_2024.csv"
    load_df = read_csv_auto(load_path)

    columns = list(load_df.columns)
    hub_col = pick_column_name(columns, ["country", "area", "hub", "region"], fallback="country_code")
    time_col = pick_column_name(columns, ["time", "timestamp", "hour", "date"], fallback_idx=0)
    value_col = pick_column_name(columns, ["load", "mw", "value", "quantity"], fallback_idx=len(columns) - 1)

    load_df[hub_col] = load_df[hub_col].astype(str).str.upper()
    load_df[time_col] = parse_datetime(load_df[time_col])
    load_df[value_col] = pd.to_numeric(load_df[value_col], errors="coerce")
    load_df = load_df.dropna(subset=[time_col, value_col])
    load_df = load_df.iloc[::3].reset_index(drop=True)
    hub_series = load_df[hub_col].astype(str)

    shipments_df = pd.DataFrame(columns=schema.shipments)
    for col in shipments_df.columns:
        lower = col.lower()
        if lower == "shipment_id":
            shipments_df[col] = [f"S{i:06d}" for i in range(len(load_df))]
        elif lower in {"hub_id", "hub"}:
            shipments_df[col] = hub_series
        elif lower in {"route_id"}:
            shipments_df[col] = hub_series + "->" + hub_series
        elif lower in {"origin", "destination"}:
            shipments_df[col] = hub_series
        elif "time" in lower:
            shipments_df[col] = load_df[time_col]
        elif "delay" in lower:
            shipments_df[col] = 0
        elif pd.api.types.is_numeric_dtype(shipments_df[col]):
            shipments_df[col] = load_df[value_col]
        else:
            shipments_df[col] = np.nan

    return shipments_df


def build_exogenous(schema: Schema, shipments_raw: pd.DataFrame, route_stats: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Detect shocks and create exogenous.csv."""
    domestic_path = GRID_INFO / "monthly_domestic_values_2024.csv"
    domestic = read_csv_auto(domestic_path)

    hub_col = next((c for c in shipments_raw.columns if "country" in c.lower()), "country_code")
    time_col = next((c for c in shipments_raw.columns if any(token in c.lower() for token in ("time", "timestamp", "hour"))), shipments_raw.columns[0])
    value_col = next((c for c in shipments_raw.columns if "load" in c.lower()), shipments_raw.columns[-1])

    shipments_raw[hub_col] = shipments_raw[hub_col].astype(str).str.upper()
    shipments_raw[time_col] = parse_datetime(shipments_raw[time_col])
    shipments_raw[value_col] = pd.to_numeric(shipments_raw[value_col], errors="coerce")
    shipments_raw = shipments_raw.dropna(subset=[time_col, value_col])

    records = []

    for hub, subset in shipments_raw.groupby(hub_col):
        thresh = subset[value_col].quantile(0.95)
        spikes = subset[subset[value_col] > thresh]
        for _, row in spikes.iterrows():
            z = (row[value_col] - subset[value_col].mean()) / (subset[value_col].std() or 1)
            records.append({
                "hub_id": hub,
                "event_type": "load_spike",
                "timestamp": row[time_col],
                "severity": max(0.0, min(1.0, abs(z) / 4)),
            })

    domestic_cols = list(domestic.columns)
    domestic_hub_col = pick_column_name(domestic_cols, ["country", "area", "hub", "region"], fallback="country_code")
    domestic_dom = domestic.copy()
    domestic_dom[domestic_hub_col] = domestic_dom[domestic_hub_col].astype(str).str.upper()
    month_col = next((c for c in domestic_dom.columns if "month" in c.lower()), None)
    year_col = next((c for c in domestic_dom.columns if "year" in c.lower()), None)
    if month_col and year_col:
        domestic_dom["__timestamp"] = pd.to_datetime(
            dict(
                year=pd.to_numeric(domestic_dom[year_col], errors="coerce"),
                month=pd.to_numeric(domestic_dom[month_col], errors="coerce"),
                day=1,
            ),
            utc=True,
            errors="coerce",
        )
        date_col = "__timestamp"
    else:
        date_col = pick_column_name(list(domestic_dom.columns), ["date", "time"], fallback_idx=0)
        domestic_dom[date_col] = parse_datetime(domestic_dom[date_col])
    value_like_cols = [c for c in domestic_dom.columns if "value" in c.lower()]
    for col in value_like_cols:
        domestic_dom[col] = pd.to_numeric(domestic_dom[col], errors="coerce")

    numeric_cols = [c for c in domestic_dom.columns if pd.api.types.is_numeric_dtype(domestic_dom[c])]

    for col in numeric_cols:
        series = domestic_dom.groupby(domestic_hub_col)[col].mean()
        rolling = series.rolling(3).mean()
        diff = series - rolling
        std = diff.std() or 1
        declines = diff[diff < -1.5 * std]
        for hub, val in declines.items():
            timestamp = domestic_dom[domestic_dom[domestic_hub_col] == hub][date_col].max()
            records.append({
                "hub_id": hub,
                "event_type": "renewables_drop",
                "timestamp": timestamp,
                "severity": max(0.0, min(1.0, abs(val) / (std * 3))),
            })

    export_map: Dict[str, List[float]] = {}
    for route_id, stats in route_stats.items():
        exporter, _ = route_id.split("->")
        export_map.setdefault(exporter, []).append(stats["max_flow"])

    for exporter, flows in export_map.items():
        if not flows:
            continue
        threshold = np.percentile(flows, 90)
        for route_id, stats in route_stats.items():
            if not route_id.startswith(f"{exporter}->"):
                continue
            if stats["max_flow"] >= threshold:
                records.append({
                    "hub_id": exporter,
                    "event_type": "export_surge",
                    "timestamp": datetime.utcnow(),
                    "severity": max(0.0, min(1.0, (stats["max_flow"] - threshold) / (threshold or 1))),
                })

    exogenous_df = pd.DataFrame(columns=schema.exogenous)
    if not records:
        return exogenous_df.fillna(np.nan)

    events_df = pd.DataFrame(records)
    events_df["timestamp"] = pd.to_datetime(events_df["timestamp"], utc=True, errors="coerce")

    for col in exogenous_df.columns:
        lower = col.lower()
        if col in events_df.columns:
            exogenous_df[col] = events_df[col]
        elif lower in {"hub", "hub_id"}:
            exogenous_df[col] = events_df["hub_id"]
        elif lower in {"event", "event_type"}:
            exogenous_df[col] = events_df["event_type"]
        elif lower in {"time", "timestamp", "date"}:
            exogenous_df[col] = events_df["timestamp"]
        elif lower == "severity":
            exogenous_df[col] = events_df["severity"]
        else:
            exogenous_df[col] = np.nan

    return exogenous_df


def compute_ground_truth(
    hubs: pd.DataFrame,
    shipments: pd.DataFrame,
    routes: pd.DataFrame,
    exogenous: pd.DataFrame,
) -> Dict[str, object]:
    """Calculate stress scores and derive root entities + impact ring."""
    load_col = next(
        (c for c in shipments.columns if c not in {"shipment_id", "hub_id", "route_id", "origin", "destination", "timestamp", "delay_min"} and pd.api.types.is_numeric_dtype(shipments[c])),
        None,
    )
    load_stats = shipments.groupby("hub_id")[load_col].agg(["max", "mean"]).rename(columns={"max": "max_load", "mean": "avg_load"}) if load_col else pd.DataFrame()

    route_neighbors: Dict[str, set] = {}
    if "hubs" in routes.columns:
        for hubs_chain in routes["hubs"].dropna():
            if ">" in hubs_chain:
                a, b = hubs_chain.split(">", 1)
                route_neighbors.setdefault(a, set()).add(b)
                route_neighbors.setdefault(b, set()).add(a)

    event_counts = exogenous.groupby("hub_id").size()
    flow_totals = routes.set_index("route_id")["total_flow"] if "total_flow" in routes.columns else pd.Series(dtype=float)

    stress_scores = {}
    for hub in shipments["hub_id"].unique():
        stress_scores[hub] = (
            0.4 * load_stats.get("max_load", pd.Series()).get(hub, 0)
            + 0.3 * load_stats.get("avg_load", pd.Series()).get(hub, 0)
            + 0.2 * sum(flow_totals.get(route, 0) for route in flow_totals.index if route.startswith(f"{hub}->"))
            + 0.1 * event_counts.get(hub, 0)
        )

    top_roots = sorted(stress_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    root_entities = [hub for hub, _ in top_roots]
    impact_ring = sorted({nbr for hub in root_entities for nbr in route_neighbors.get(hub, set()) if nbr not in root_entities})

    return {
        "root_entities": root_entities,
        "impact_ring": impact_ring,
        "stress_scores": stress_scores,
        "generated_at": datetime.utcnow().isoformat(),
    }


def write_readme(target: Path) -> None:
    """Document dataset derivation."""
    text = """European Grid Dataset (Hepsim-compatible)
Sources:
- inventory_of_transmission_2024.csv
- physical_energy_power_flows_2024.csv
- monthly_hourly_load_values_2024.csv
- monthly_domestic_values_2024.csv

Construction:
- hubs.csv: per-country infrastructure totals (substations, AC/DC lines, transformer capacity)
- routes.csv: directional flow stats (total/avg/max for exporter->importer pairs)
- shipments.csv: hourly load per hub (downsampled every 3rd hour for manageability)
- exogenous.csv: detected load spikes, renewables drops, export surges with severities
- ground_truth.json: stress ranking = weighted mix of max/avg load, flow totals, event counts; ring = neighbors
"""
    (target / "README.txt").write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    schema = load_demo_schema(DEMO_DIR)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    hubs = build_hubs(schema)
    routes, route_stats = build_routes(schema)
    shipments = build_shipments(schema)
    raw_loads = read_csv_auto(GRID_INFO / "monthly_hourly_load_values_2024.csv")

    exogenous = build_exogenous(schema, raw_loads, route_stats)

    hubs.to_csv(TARGET_DIR / "hubs.csv", index=False)
    routes.to_csv(TARGET_DIR / "routes.csv", index=False)
    shipments.to_csv(TARGET_DIR / "shipments.csv", index=False)
    exogenous.to_csv(TARGET_DIR / "exogenous.csv", index=False)

    ground_truth = compute_ground_truth(hubs, shipments, routes, exogenous)
    (TARGET_DIR / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    write_readme(TARGET_DIR)


if __name__ == "__main__":
    main()
