# run: streamlit run app.py
from __future__ import annotations

import json
import math
import random
import re
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import entropy

st.set_page_config(page_title="Heptapod Supply-Chain Inference", layout="wide")

SUPPLY_CHAIN_FILES = ["hubs.csv", "routes.csv", "exogenous.csv", "shipments.csv"]
FINANCE_FILES = ["entities.csv", "events.csv", "exposures.csv", "signals.csv"]
QUANTUM_FILES = ["qubits.csv", "couplings.csv", "circuits.csv", "signals.csv", "events.csv"]
GRID_FILES = [
    "inventory_of_transmission_2024.csv",
    "physical_energy_power_flows_2024.csv",
    "monthly_hourly_load_values_2024.csv",
    "monthly_domestic_values_2024.csv",
]
GROUND_TRUTH_DEFAULT = "H12"
DATA_BASE_DIR = "./data"


def _detect_dataset_type(path: Path) -> str | None:
    """Return dataset type based on files present in the folder."""
    if not path.exists() or not path.is_dir():
        return None
    if all((path / name).exists() for name in SUPPLY_CHAIN_FILES):
        return "supply_chain"
    if all((path / name).exists() for name in FINANCE_FILES):
        return "finance"
    if all((path / name).exists() for name in QUANTUM_FILES):
        return "quantum"
    if all((path / name).exists() for name in GRID_FILES):
        return "grid"
    return None


def detect_default_data_dir() -> Path | None:
    """Return the first directory containing a recognized dataset schema."""
    candidates = ["./heptapod_supplychain_demo", DATA_BASE_DIR]
    for candidate in candidates:
        path = Path(candidate).expanduser().resolve()
        dtype = _detect_dataset_type(path)
        if dtype:
            return path
        if path.is_dir():
            for subdir in sorted(path.iterdir()):
                dtype = _detect_dataset_type(subdir)
                if dtype:
                    return subdir
    return None


def _friendly_name_for_path(path: Path) -> str:
    """Generate a user-friendly label for dataset folders."""
    folder_name = path.name
    friendly = folder_name.replace("_", " ").replace("-", " ").strip()
    if friendly.lower().endswith("demo"):
        friendly = friendly[:-4].strip()
    if not friendly:
        friendly = folder_name
    return friendly.title()


def list_data_subfolders(base_dir: str = DATA_BASE_DIR) -> List[Tuple[str, str]]:
    """List available dataset folders with friendly names inside the data directory."""
    base = Path(base_dir).expanduser().resolve()
    if not base.exists():
        return []
    folders: List[Tuple[str, str]] = []
    for path in sorted(base.iterdir()):
        if path.is_dir() and _detect_dataset_type(path):
            folders.append((str(path), _friendly_name_for_path(path)))
    return folders


def _clone_features(features: Dict[str, object]) -> Dict[str, object]:
    """Deep-copy feature payloads so experiments do not mutate shared state."""
    clone: Dict[str, object] = {}
    for key, value in features.items():
        if isinstance(value, (pd.DataFrame, pd.Series)):
            clone[key] = value.copy()
        else:
            clone[key] = deepcopy(value)
    return clone


def _normalize_series(series: pd.Series) -> pd.Series:
    """Scale a series to [0,1] for scoring."""
    rng = series.max() - series.min()
    if float(rng) == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.min()) / rng


def _load_ground_truth_json(path: Path) -> Dict[str, object] | None:
    """Load optional ground truth metadata if present."""
    json_path = path / "ground_truth.json"
    if json_path.exists():
        try:
            return json.loads(json_path.read_text())
        except json.JSONDecodeError:
            return None
    return None


def _extract_entities_from_text(text: str | None) -> List[str]:
    """Parse entity identifiers (e.g., q2, q5) from a textual root description."""
    if not text:
        return []
    return re.findall(r"[A-Za-z]+\d+", text)


def _read_csv_auto(path: Path) -> pd.DataFrame:
    """Read CSV with delimiter detection (; , or tab)."""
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
    return pd.read_csv(path, sep=sep)


def _pick_column_name(columns: List[str], keywords: List[str], fallback: str | None = None, fallback_idx: int = 0) -> str:
    """Return a column that matches any keyword (case-insensitive)."""
    lower_cols = [col.lower() for col in columns]
    for keyword in keywords:
        for idx, col in enumerate(lower_cols):
            if keyword in col:
                return columns[idx]
    if fallback and fallback in columns:
        return fallback
    fallback_idx = min(fallback_idx, len(columns) - 1)
    return columns[fallback_idx]


def _parse_datetime_series(series: pd.Series, formats: List[str] | None = None, utc: bool = True) -> pd.Series:
    """Attempt several formats before falling back to pandas inference."""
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
        for fmt in formats:
            try:
                return pd.to_datetime(series, format=fmt, utc=utc, errors="raise")
            except Exception:
                continue
    return pd.to_datetime(series, utc=utc, errors="coerce")


@st.cache_data(show_spinner=False)
def load_data(data_dir: str) -> Dict[str, pd.DataFrame]:
    """Load CSV files from the provided directory."""
    dfs: Dict[str, pd.DataFrame] = {}
    base = Path(data_dir).expanduser().resolve()
    dataset_type = _detect_dataset_type(base)
    if not dataset_type:
        return dfs

    meta: Dict[str, object] = {
        "dataset_type": dataset_type,
        "source_folder": str(base),
        "ground_truth_root": GROUND_TRUTH_DEFAULT,
        "ground_truth_cluster": [],
        "ground_truth_entities": [],
    }

    if dataset_type == "grid":
        inventory = _read_csv_auto(base / "inventory_of_transmission_2024.csv")
        flows = _read_csv_auto(base / "physical_energy_power_flows_2024.csv")
        loads = _read_csv_auto(base / "monthly_hourly_load_values_2024.csv")
        domestic = _read_csv_auto(base / "monthly_domestic_values_2024.csv")
        dfs["inventory"] = inventory
        dfs["flows"] = flows
        dfs["loads"] = loads
        dfs["domestic"] = domestic
    else:
        if dataset_type == "supply_chain":
            files_to_load = SUPPLY_CHAIN_FILES
        elif dataset_type == "finance":
            files_to_load = FINANCE_FILES
        else:
            files_to_load = QUANTUM_FILES

        for file_name in files_to_load:
            path = base / file_name
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df.attrs["source"] = file_name
            dfs[path.stem] = df

    if dataset_type == "finance":
        gt = _load_ground_truth_json(base) or {}
        meta["ground_truth_root"] = gt.get("ignition")
        meta["ground_truth_cluster"] = gt.get("risk_cluster", [])
        meta["ground_truth_entities"] = ([meta["ground_truth_root"]] if meta.get("ground_truth_root") else []) + meta["ground_truth_cluster"]
    elif dataset_type == "quantum":
        gt = _load_ground_truth_json(base) or {}
        meta["ground_truth_root"] = gt.get("root_fault")
        impact_ring = gt.get("impact_ring", [])
        meta["ground_truth_cluster"] = impact_ring
        root_entities = gt.get("root_entities") or _extract_entities_from_text(gt.get("root_fault"))
        meta["ground_truth_entities"] = list(dict.fromkeys((root_entities or []) + impact_ring))
        meta["ground_truth_notes"] = gt
    elif dataset_type == "grid":
        meta["ground_truth_root"] = None
        meta["ground_truth_cluster"] = []
        meta["ground_truth_entities"] = []
    else:
        meta["ground_truth_entities"] = ([meta["ground_truth_root"]] if meta.get("ground_truth_root") else []) + meta["ground_truth_cluster"]

    dfs["__meta__"] = meta
    return dfs


def _compute_mutual_information(cat_series: pd.Series, values: pd.Series, bins: int = 5) -> float:
    """Estimate mutual information between categorical/weather-like data and delay values."""
    if cat_series.empty or values.empty:
        return 0.0
    if cat_series.nunique(dropna=True) < 2 or values.nunique(dropna=True) < 2:
        return 0.0
    usable_bins = max(2, min(bins, values.nunique()))
    disc = pd.qcut(values.rank(method="first"), q=usable_bins, duplicates="drop")
    joint = pd.crosstab(cat_series, disc, normalize=True)
    if joint.empty:
        return 0.0
    px = joint.sum(axis=1).values
    py = joint.sum(axis=0).values
    mi = 0.0
    for i in range(joint.shape[0]):
        for j in range(joint.shape[1]):
            pxy = joint.iat[i, j]
            if pxy > 0:
                mi += pxy * math.log(pxy / (px[i] * py[j]))
    return float(mi)


@st.cache_data(show_spinner=False)
def build_invariant_features(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Compute order-invariant features for whichever dataset is loaded."""
    meta = df_dict.get("__meta__", {})
    dataset_type = meta.get("dataset_type", "supply_chain")
    if dataset_type == "finance":
        return _build_finance_features(df_dict)
    if dataset_type == "quantum":
        return _build_quantum_features(df_dict)
    if dataset_type == "grid":
        return _build_grid_features(df_dict)
    return _build_supply_chain_features(df_dict)


def _build_supply_chain_features(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Feature builder for the supply-chain schema."""
    required_keys = {"hubs", "routes", "exogenous", "shipments"}
    if not required_keys.issubset(df_dict):
        return {}

    hubs_df = df_dict["hubs"].copy()
    routes_df = df_dict["routes"].copy()
    exo_df = df_dict["exogenous"].copy()
    ship_df = df_dict["shipments"].copy()

    if ship_df.empty or hubs_df.empty:
        return {}

    delay_stats = (
        ship_df.groupby("hub_id")["delay_min"]
        .agg(signal_mean="mean", signal_var="var", sample_count="count")
        .fillna(0.0)
    )

    util_z = (hubs_df.set_index("hub_id")["utilization"] - hubs_df["utilization"].mean()) / (
        hubs_df["utilization"].std() or 1
    )
    dwell_z = (hubs_df.set_index("hub_id")["dwell_min"] - hubs_df["dwell_min"].mean()) / (
        hubs_df["dwell_min"].std() or 1
    )

    route_map = {}
    route_counts = {hub: 0 for hub in delay_stats.index.union(hubs_df["hub_id"])}
    for _, row in routes_df.iterrows():
        hubs_on_route = [hub.strip() for hub in str(row.get("hubs", "")).split(">") if hub.strip()]
        route_map[row["route_id"]] = hubs_on_route
        for hub in hubs_on_route:
            route_counts[hub] = route_counts.get(hub, 0) + 1
    route_counts_series = pd.Series(route_counts, dtype=float)

    route_delay = ship_df.groupby("route_id")["delay_min"].mean()
    hub_list = sorted(route_counts_series.index.unique())
    route_hub_matrix = pd.DataFrame(index=route_delay.index, columns=hub_list, dtype=float)
    for route_id, hubs_on_route in route_map.items():
        if route_id not in route_delay.index:
            continue
        for hub in hubs_on_route:
            if hub in route_hub_matrix.columns:
                route_hub_matrix.at[route_id, hub] = route_delay.loc[route_id]
    route_hub_matrix = route_hub_matrix.apply(lambda col: col.fillna(col.mean()), axis=0).fillna(route_delay.mean())
    correlation_matrix = route_hub_matrix.corr().fillna(0.0)

    severity_map = {"clear": 0, "rain": 1, "wind": 1, "storm": 2}
    exo_df["severity"] = exo_df["weather_code"].map(severity_map).fillna(0)
    weather_severity = exo_df.groupby("hub_id")["severity"].max()
    outage_flags = hubs_df.set_index("hub_id")["outage_flag"]
    shipment_enriched = ship_df.assign(
        weather_severity=ship_df["hub_id"].map(weather_severity).fillna(0),
        outage_flag=ship_df["hub_id"].map(outage_flags).fillna(0),
    )
    mi_weather = _compute_mutual_information(
        shipment_enriched["weather_severity"].astype(int), shipment_enriched["delay_min"]
    )
    mi_outage = _compute_mutual_information(
        shipment_enriched["outage_flag"].astype(int), shipment_enriched["delay_min"]
    )

    entity_index = delay_stats.index.union(hubs_df["hub_id"]).sort_values()
    entity_metrics = pd.DataFrame(index=entity_index)
    entity_metrics["signal_mean"] = delay_stats["signal_mean"]
    entity_metrics["signal_var"] = delay_stats["signal_var"].fillna(0.0)
    entity_metrics["sample_count"] = delay_stats["sample_count"]
    entity_metrics["stress_a"] = util_z.abs()
    entity_metrics["stress_b"] = dwell_z.abs()
    entity_metrics["connectivity"] = route_counts_series
    entity_metrics["severity"] = weather_severity
    entity_metrics["flag_intensity"] = outage_flags
    entity_metrics = entity_metrics.fillna(0.0)

    edges: List[Tuple[str, str, float]] = []
    corr_threshold = 0.25
    for i, hub_i in enumerate(correlation_matrix.columns):
        for j, hub_j in enumerate(correlation_matrix.columns):
            if j <= i:
                continue
            weight = correlation_matrix.iloc[i, j]
            if abs(weight) >= corr_threshold:
                edges.append((hub_i, hub_j, weight))

    return {
        "dataset_type": "supply_chain",
        "entity_metrics": entity_metrics,
        "correlation_matrix": correlation_matrix,
        "graph_edges": edges,
        "mi": {"weather_delay": mi_weather, "outage_delay": mi_outage},
    }


def _build_finance_features(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Feature builder for the finance stress-test dataset."""
    required_keys = {"entities", "signals", "exposures", "events"}
    if not required_keys.issubset(df_dict):
        return {}

    entities = df_dict["entities"].copy()
    signals = df_dict["signals"].copy()
    exposures = df_dict["exposures"].copy()
    events = df_dict["events"].copy()

    if signals.empty or entities.empty:
        return {}

    signal_stats = (
        signals.groupby("entity")["cds_bps"]
        .agg(signal_mean="mean", signal_var="var", sample_count="count")
        .fillna(0.0)
    )

    entity_df = entities.set_index("entity")
    tier1_z = -((entity_df["tier1_cap_pct"] - entity_df["tier1_cap_pct"].mean()) / (entity_df["tier1_cap_pct"].std() or 1))
    leverage_z = (entity_df["leverage"] - entity_df["leverage"].mean()) / (entity_df["leverage"].std() or 1)
    var_z = (entity_df["VaR_pct"] - entity_df["VaR_pct"].mean()) / (entity_df["VaR_pct"].std() or 1)
    stress_b = (leverage_z + var_z) / 2

    source_total = exposures.groupby("source")["exposure_usd_k"].sum()
    target_total = exposures.groupby("target")["exposure_usd_k"].sum()
    connectivity = source_total.add(target_total, fill_value=0.0)

    severity_scale = {"mild": 1, "mod": 2, "moderate": 2, "severe": 3, "crit": 3}
    events["severity_val"] = events["magnitude"].map(severity_scale).fillna(1)
    event_severity = events.groupby("entity")["severity_val"].max()

    entity_metrics = pd.DataFrame(index=signal_stats.index.union(entity_df.index).sort_values())
    entity_metrics["signal_mean"] = signal_stats["signal_mean"]
    entity_metrics["signal_var"] = signal_stats["signal_var"].fillna(0.0)
    entity_metrics["sample_count"] = signal_stats["sample_count"]
    entity_metrics["stress_a"] = tier1_z
    entity_metrics["stress_b"] = stress_b
    entity_metrics["connectivity"] = connectivity
    entity_metrics["severity"] = event_severity
    entity_metrics["flag_intensity"] = entity_df["cds_spread_bps"]
    entity_metrics = entity_metrics.fillna(0.0)

    pivot = signals.pivot_table(index="date", columns="entity", values="cds_bps")
    correlation_matrix = pivot.corr().fillna(0.0)

    edges: Dict[Tuple[str, str], float] = {}
    max_exposure = exposures["exposure_usd_k"].max() or 1.0

    def _add_edge(a: str, b: str, weight: float) -> None:
        key = tuple(sorted((a, b)))
        current = edges.get(key, 0.0)
        edges[key] = current if abs(current) > abs(weight) else weight

    for _, row in exposures.iterrows():
        weight = float(row["exposure_usd_k"]) / max_exposure
        _add_edge(row["source"], row["target"], weight)

    for i, ent_i in enumerate(correlation_matrix.columns):
        for j, ent_j in enumerate(correlation_matrix.columns):
            if j <= i:
                continue
            weight = correlation_matrix.iloc[i, j]
            if abs(weight) >= 0.4:
                _add_edge(ent_i, ent_j, weight)

    edges_list = [(a, b, w) for (a, b), w in edges.items()]

    signals_enriched = signals.assign(
        severity=signals["entity"].map(event_severity).fillna(0),
        cds_spread=signals["entity"].map(entity_df["cds_spread_bps"]).fillna(0),
    )
    mi_event = _compute_mutual_information(signals_enriched["severity"].astype(int), signals_enriched["cds_bps"])
    mi_spread = _compute_mutual_information(
        pd.qcut(signals_enriched["cds_spread"].rank(method="first"), q=5, duplicates="drop"),
        signals_enriched["cds_bps"],
    )

    return {
        "dataset_type": "finance",
        "entity_metrics": entity_metrics,
        "correlation_matrix": correlation_matrix,
        "graph_edges": edges_list,
        "mi": {"event_signal": mi_event, "spread_signal": mi_spread},
    }


def _build_grid_features(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Feature builder for ENTSO-E grid datasets."""
    required_keys = {"inventory", "flows", "loads", "domestic"}
    if not required_keys.issubset(df_dict):
        return {}

    inventory = df_dict["inventory"].copy()
    flows = df_dict["flows"].copy()
    loads = df_dict["loads"].copy()
    domestic = df_dict["domestic"].copy()

    def _uppercase(series: pd.Series) -> pd.Series:
        return series.astype(str).str.strip().str.upper()

    # Inventory aggregation
    inv_country = _pick_column_name(list(inventory.columns), ["country"], fallback_idx=0)
    inv_lengths = {name.lower(): name for name in inventory.columns}
    inv_circuits = next((inv_lengths[c] for c in inv_lengths if "lengthofcircuits" in c), None)
    inv_routes = next((inv_lengths[c] for c in inv_lengths if "lengthofroutes" in c), None)
    inv_units = next((inv_lengths[c] for c in inv_lengths if "numberofunits" in c), None)
    inv_transform = next((inv_lengths[c] for c in inv_lengths if "providedvalue" in c), None)

    inventory[inv_country] = _uppercase(inventory[inv_country])
    inv_agg = {}
    if inv_circuits:
        inventory[inv_circuits] = pd.to_numeric(inventory[inv_circuits], errors="coerce")
        inv_agg[inv_circuits] = "sum"
    if inv_routes:
        inventory[inv_routes] = pd.to_numeric(inventory[inv_routes], errors="coerce")
        inv_agg[inv_routes] = "sum"
    if inv_units:
        inventory[inv_units] = pd.to_numeric(inventory[inv_units], errors="coerce")
        inv_agg[inv_units] = "sum"
    if inv_transform:
        inventory[inv_transform] = pd.to_numeric(inventory[inv_transform], errors="coerce")
        inv_agg[inv_transform] = "sum"

    inventory_stats = (
        inventory.groupby(inv_country).agg(inv_agg).rename(
            columns={
                inv_circuits: "infra_circuits",
                inv_routes: "infra_routes",
                inv_units: "unit_count",
                inv_transform: "transformer_capacity",
            }
        )
        if inv_agg
        else pd.DataFrame()
    )

    # Loads processing
    load_hub = _pick_column_name(list(loads.columns), ["countrycode", "area", "hub"], fallback="CountryCode")
    load_time = _pick_column_name(list(loads.columns), ["dateutc", "timestamp", "time"], fallback_idx=0)
    load_value = _pick_column_name(list(loads.columns), ["value", "load", "mw"], fallback_idx=len(loads.columns) - 1)

    loads[load_hub] = _uppercase(loads[load_hub])
    loads[load_time] = _parse_datetime_series(loads[load_time], formats=["%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M"])
    loads[load_value] = pd.to_numeric(loads[load_value], errors="coerce")
    loads = loads.dropna(subset=[load_time, load_value])
    loads = loads.iloc[::3].copy()

    load_stats = loads.groupby(load_hub)[load_value].agg(["max", "mean", "var", "count"]).rename(
        columns={"max": "max_load", "mean": "avg_load", "var": "load_var", "count": "load_samples"}
    )
    load_trend = (
        loads.sort_values(load_time)
        .groupby(load_hub)[load_value]
        .agg(lambda s: float(s.iloc[-1] - s.iloc[0]) if len(s) > 1 else 0.0)
        .rename("load_trend")
    )

    load_pivot = (
        loads.pivot_table(index=load_time, columns=load_hub, values=load_value)
        .ffill()
        .bfill()
    )
    correlation_matrix = load_pivot.corr().fillna(0.0) if not load_pivot.empty else pd.DataFrame()

    # Flow processing
    flow_export = _pick_column_name(list(flows.columns), ["fromareacode", "export", "from"], fallback_idx=0)
    flow_import = _pick_column_name(list(flows.columns), ["toareacode", "import", "to"], fallback_idx=1 if len(flows.columns) > 1 else 0)
    flow_value = _pick_column_name(list(flows.columns), ["providedvalue", "value", "avg_value"], fallback_idx=len(flows.columns) - 1)

    flows[flow_export] = _uppercase(flows[flow_export])
    flows[flow_import] = _uppercase(flows[flow_import])
    flows[flow_value] = pd.to_numeric(flows[flow_value], errors="coerce")
    flows = flows.dropna(subset=[flow_value])

    flow_grouped = flows.groupby([flow_export, flow_import])[flow_value].agg(["sum", "mean", "max"]).reset_index()
    flow_grouped = flow_grouped.rename(columns={"sum": "total_flow", "mean": "avg_flow", "max": "max_flow"})
    export_totals = flow_grouped.groupby(flow_export)["total_flow"].sum().rename("flow_export")
    import_totals = flow_grouped.groupby(flow_import)["total_flow"].sum().rename("flow_import")

    # Domestic stats
    dom_hub = _pick_column_name(list(domestic.columns), ["area", "country", "hub"], fallback_idx=0)
    dom_month = _pick_column_name(list(domestic.columns), ["month"], fallback_idx=0)
    dom_year = _pick_column_name(list(domestic.columns), ["year"], fallback_idx=0)
    dom_value = _pick_column_name(list(domestic.columns), ["value"], fallback_idx=len(domestic.columns) - 1)

    domestic[dom_hub] = _uppercase(domestic[dom_hub])
    domestic[dom_value] = pd.to_numeric(domestic[dom_value], errors="coerce")
    domestic["timestamp"] = pd.to_datetime(
        dict(
            year=pd.to_numeric(domestic[dom_year], errors="coerce"),
            month=pd.to_numeric(domestic[dom_month], errors="coerce"),
            day=1,
        ),
        utc=True,
        errors="coerce",
    )
    domestic_stats = domestic.groupby(dom_hub)[dom_value].agg(["mean", "std"]).rename(
        columns={"mean": "domestic_mean", "std": "domestic_std"}
    )

    # Event detection
    event_records: List[Dict[str, object]] = []
    for hub, subset in loads.groupby(load_hub):
        if subset.empty:
            continue
        threshold = subset[load_value].quantile(0.95)
        spikes = subset[subset[load_value] > threshold]
        for _, row in spikes.iterrows():
            z = (row[load_value] - subset[load_value].mean()) / (subset[load_value].std() or 1)
            event_records.append(
                {
                    "hub_id": hub,
                    "event_type": "load_spike",
                    "timestamp": row[load_time],
                    "severity": max(0.0, min(1.0, abs(z) / 4)),
                }
            )

    domestic_sorted = domestic.sort_values(["timestamp"])
    for hub, subset in domestic_sorted.groupby(dom_hub):
        values = subset[dom_value]
        diff = values.diff()
        std = diff.std() or 1
        drops = subset[diff < -1.5 * std]
        for _, row in drops.iterrows():
            event_records.append(
                {
                    "hub_id": hub,
                    "event_type": "renewables_drop",
                    "timestamp": row["timestamp"],
                    "severity": max(0.0, min(1.0, abs(row[dom_value]) / (values.std() or 1))),
                }
            )

    for exporter, group in flow_grouped.groupby(flow_export):
        threshold = group["max_flow"].quantile(0.9)
        surges = group[group["max_flow"] >= threshold]
        for _, row in surges.iterrows():
            event_records.append(
                {
                    "hub_id": exporter,
                    "event_type": "export_surge",
                    "timestamp": pd.Timestamp.utcnow(),
                    "severity": max(0.0, min(1.0, (row["max_flow"] - threshold) / (threshold or 1))),
                }
            )

    events_df = pd.DataFrame(event_records)
    event_counts = events_df.groupby("hub_id").size() if not events_df.empty else pd.Series(dtype=float)

    all_hubs = sorted(
        set(load_stats.index)
        | set(inventory_stats.index)
        | set(export_totals.index)
        | set(import_totals.index)
        | set(domestic_stats.index)
        | set(event_counts.index)
    )
    entity_metrics = pd.DataFrame(index=all_hubs)
    entity_metrics["signal_mean"] = load_stats.get("avg_load", pd.Series(dtype=float))
    entity_metrics["signal_var"] = load_stats.get("load_var", pd.Series(dtype=float))
    entity_metrics["max_load"] = load_stats.get("max_load", pd.Series(dtype=float))
    entity_metrics["load_trend"] = load_trend
    entity_metrics["infra_circuits"] = inventory_stats.get("infra_circuits", pd.Series(dtype=float))
    entity_metrics["infra_routes"] = inventory_stats.get("infra_routes", pd.Series(dtype=float))
    entity_metrics["unit_count"] = inventory_stats.get("unit_count", pd.Series(dtype=float))
    entity_metrics["transformer_capacity"] = inventory_stats.get("transformer_capacity", pd.Series(dtype=float))
    entity_metrics["flow_export"] = export_totals
    entity_metrics["flow_import"] = import_totals
    entity_metrics["domestic_mean"] = domestic_stats.get("domestic_mean", pd.Series(dtype=float))
    entity_metrics["domestic_std"] = domestic_stats.get("domestic_std", pd.Series(dtype=float))
    entity_metrics["event_count"] = event_counts
    entity_metrics = entity_metrics.fillna(0.0)

    graph_edges: List[Tuple[str, str, float]] = []
    if not flow_grouped.empty:
        max_flow_global = flow_grouped["max_flow"].max() or 1.0
        for _, row in flow_grouped.iterrows():
            weight = float(row["max_flow"] / max_flow_global)
            graph_edges.append((row[flow_export], row[flow_import], weight))

    mi_event = 0.0
    if not events_df.empty:
        mi_event = _compute_mutual_information(events_df["event_type"], events_df["severity"])

    return {
        "dataset_type": "grid",
        "entity_metrics": entity_metrics,
        "correlation_matrix": correlation_matrix,
        "graph_edges": graph_edges,
        "event_records": events_df,
        "mi": {"event_signal": mi_event},
    }


def _build_quantum_features(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Feature builder for the quantum cross-talk dataset."""
    required_keys = {"qubits", "signals", "couplings", "circuits", "events"}
    if not required_keys.issubset(df_dict):
        return {}

    qubits = df_dict["qubits"].copy()
    signals = df_dict["signals"].copy()
    couplings = df_dict["couplings"].copy()
    circuits = df_dict["circuits"].copy()
    events = df_dict["events"].copy()

    if signals.empty or qubits.empty:
        return {}

    circuits_flag = circuits.set_index("circuit_id")["uses_q2_q5"]
    signals = signals.merge(circuits_flag, on="circuit_id", how="left")
    signals["uses_q2_q5"] = signals["uses_q2_q5"].fillna(0)

    signal_stats = (
        signals.groupby("qubit")["one_qubit_error_pct"]
        .agg(signal_mean="mean", signal_var="var", sample_count="count")
        .fillna(0.0)
    )
    drift = (
        signals.sort_values("date")
        .groupby("qubit")["one_qubit_error_pct"]
        .apply(lambda s: float(s.iloc[-1] - s.iloc[0]) if len(s) > 1 else 0.0)
        .rename("drift")
    )
    signal_stats = signal_stats.join(drift, how="left").fillna({"drift": 0.0})

    qubits = qubits.set_index("qubit")
    readout_penalty = (1 - qubits["readout_fidelity"]).fillna(0.0)
    idle_penalty = qubits["idle_error_pct"].fillna(0.0)
    t1 = qubits["t1_us"].replace(0, np.nan)
    t2 = qubits["t2_us"].replace(0, np.nan)
    decoherence = (1.0 / t1.fillna(t1.mean())) + (1.0 / t2.fillna(t2.mean()))

    stress_a = readout_penalty + idle_penalty
    stress_b = decoherence
    stress_a_z = (stress_a - stress_a.mean()) / (stress_a.std() or 1)
    stress_b_z = (stress_b - stress_b.mean()) / (stress_b.std() or 1)

    connectivity: Dict[str, float] = {}
    for _, row in couplings.iterrows():
        src, dst, weight = row["source"], row["target"], float(row["cx_error_pct"])
        connectivity[src] = connectivity.get(src, 0.0) + weight
        connectivity[dst] = connectivity.get(dst, 0.0) + weight
    connectivity_series = pd.Series(connectivity, dtype=float)

    severity_scale = {"mild": 1, "mod": 2, "moderate": 2, "severe": 3, "crit": 3}
    events["severity_val"] = events["magnitude"].map(severity_scale).fillna(1)
    event_severity = events.groupby("entity")["severity_val"].max()

    flag_intensity = signals.groupby("qubit")["uses_q2_q5"].mean().fillna(0.0)

    entity_index = signal_stats.index.union(qubits.index).sort_values()
    entity_metrics = pd.DataFrame(index=entity_index)
    entity_metrics["signal_mean"] = signal_stats["signal_mean"]
    entity_metrics["signal_var"] = signal_stats["signal_var"].fillna(0.0)
    entity_metrics["sample_count"] = signal_stats["sample_count"]
    entity_metrics["drift"] = signal_stats["drift"]
    entity_metrics["stress_a"] = stress_a_z.reindex(entity_index).fillna(0.0)
    entity_metrics["stress_b"] = stress_b_z.reindex(entity_index).fillna(0.0)
    entity_metrics["connectivity"] = connectivity_series.reindex(entity_index).fillna(0.0)
    entity_metrics["severity"] = event_severity.reindex(entity_index).fillna(0.0)
    entity_metrics["flag_intensity"] = flag_intensity.reindex(entity_index).fillna(0.0)

    pivot = (
        signals.groupby(["date", "qubit"])["one_qubit_error_pct"]
        .mean()
        .unstack("qubit")
        .sort_index()
    )
    correlation_matrix = pivot.corr().fillna(0.0)

    edges = []
    for _, row in couplings.iterrows():
        edges.append((row["source"], row["target"], float(row["cx_error_pct"])))
    edges.extend(_build_edges_from_corr(correlation_matrix, threshold=0.35))

    signals_enriched = signals.assign(
        severity=signals["qubit"].map(event_severity).fillna(0),
    )
    mi_event = _compute_mutual_information(
        signals_enriched["severity"].astype(int),
        signals_enriched["one_qubit_error_pct"],
    )
    mi_pair = _compute_mutual_information(
        signals_enriched["uses_q2_q5"].astype(int),
        signals_enriched["one_qubit_error_pct"],
    )

    return {
        "dataset_type": "quantum",
        "entity_metrics": entity_metrics,
        "correlation_matrix": correlation_matrix,
        "graph_edges": edges,
        "mi": {"event_error": mi_event, "pair_usage_error": mi_pair},
    }


def _build_edges_from_corr(corr_matrix: pd.DataFrame, threshold: float = 0.25) -> List[Tuple[str, str, float]]:
    """Utility to rebuild graph edges from a correlation matrix."""
    edges: List[Tuple[str, str, float]] = []
    if corr_matrix.empty:
        return edges
    for i, name_i in enumerate(corr_matrix.columns):
        for j, name_j in enumerate(corr_matrix.columns):
            if j <= i:
                continue
            weight = corr_matrix.iloc[i, j]
            if abs(weight) >= threshold:
                edges.append((name_i, name_j, float(weight)))
    return edges


def generate_synthetic_supply_chain(
    num_hubs: int = 6,
    root_hub: str = "H12",
    ring_size: int = 3,
    samples: int = 300,
    seed: int = 7,
) -> Dict[str, pd.DataFrame]:
    """Create a controllable synthetic supply-chain dataset with a planted root/ring."""
    rng = np.random.default_rng(seed)
    num_hubs = max(4, num_hubs)
    hub_ids = [f"H{i:02d}" for i in range(1, num_hubs + 1)]
    if root_hub not in hub_ids:
        hub_ids[0] = root_hub
    ring_candidates = [hub for hub in hub_ids if hub != root_hub]
    ring_size = min(len(ring_candidates), max(1, ring_size))
    ring = ring_candidates[:ring_size]

    utilization = rng.uniform(0.6, 0.85, size=len(hub_ids))
    dwell = rng.normal(40, 6, size=len(hub_ids))
    outage_flag = np.zeros(len(hub_ids))

    root_idx = hub_ids.index(root_hub)
    utilization[root_idx] = min(0.98, utilization[root_idx] + 0.12)
    dwell[root_idx] += 20
    outage_flag[root_idx] = 1

    for ring_id in ring:
        idx = hub_ids.index(ring_id)
        utilization[idx] = min(0.95, utilization[idx] + 0.08)
        dwell[idx] += 12

    hubs_df = pd.DataFrame(
        {
            "hub_id": hub_ids,
            "city": [f"City-{hid}" for hid in hub_ids],
            "capacity": rng.integers(600, 1400, size=len(hub_ids)),
            "utilization": utilization.round(2),
            "dwell_min": dwell.round(1),
            "outage_flag": outage_flag.astype(int),
        }
    )

    routes = []
    for idx, hub in enumerate(hub_ids):
        if hub == root_hub:
            continue
        hubs_chain = f"{hub}>{root_hub}"
        routes.append(
            {
                "route_id": f"R{idx+1:02d}",
                "legs": 2,
                "distance_km": int(rng.integers(80, 200)),
                "mode": "van",
                "hubs": hubs_chain,
            }
        )
    routes_df = pd.DataFrame(routes)

    weather_codes = ["clear", "rain", "wind", "storm"]
    exo_rows = []
    for hub in hub_ids:
        for day in range(3):
            severity = "storm" if hub == root_hub and day == 1 else rng.choice(weather_codes)
            exo_rows.append(
                {
                    "hub_id": hub,
                    "date": f"2025-01-0{day+4}",
                    "weather_code": severity,
                    "precip_mm": float(rng.uniform(0, 25)),
                    "wind_kph": int(rng.uniform(5, 40)),
                }
            )
    exogenous_df = pd.DataFrame(exo_rows)

    route_ids = routes_df["route_id"].tolist() or [f"R{idx+1:02d}" for idx in range(len(hub_ids))]
    others = [hub for hub in hub_ids if hub not in ring and hub != root_hub]
    base_other_prob = 0.3 / len(others) if others else 0.0
    ring_prob_each = 0.25 / len(ring) if ring else 0.0
    probabilities = []
    for hub in hub_ids:
        if hub == root_hub:
            probabilities.append(0.45)
        elif hub in ring:
            probabilities.append(ring_prob_each)
        else:
            probabilities.append(base_other_prob)
    probabilities = np.array(probabilities)
    if probabilities.sum() == 0:
        probabilities = np.ones_like(probabilities) / len(probabilities)
    else:
        probabilities = probabilities / probabilities.sum()

    shipment_rows = []
    for i in range(samples):
        hub = rng.choice(hub_ids, p=probabilities)
        route = rng.choice(route_ids)
        base_delay = rng.normal(8, 2)
        if hub == root_hub:
            delay = base_delay + rng.normal(25, 5)
        elif hub in ring:
            delay = base_delay + rng.normal(15, 4)
        else:
            delay = base_delay + rng.normal(5, 2)
        shipment_rows.append(
            {
                "shipment_id": f"S{i+1:04d}",
                "hub_id": hub,
                "route_id": route,
                "carrier": "SynthCarrier",
                "customer": "DemoCo",
                "scan_type": rng.choice(["ARRIVE", "DEPART", "SORT"]),
                "weight_kg": round(float(rng.uniform(100, 400)), 1),
                "volume_m3": round(float(rng.uniform(0.5, 3.0)), 2),
                "delay_min": round(float(max(0, delay)), 2),
            }
        )
    shipments_df = pd.DataFrame(shipment_rows)

    meta = {
        "dataset_type": "supply_chain",
        "source_folder": f"synth://{root_hub}",
        "ground_truth_root": root_hub,
        "ground_truth_cluster": [root_hub] + ring,
        "synthetic": True,
    }

    return {
        "hubs": hubs_df,
        "routes": routes_df,
        "exogenous": exogenous_df,
        "shipments": shipments_df,
        "__meta__": meta,
    }


def run_counterfactual_test(
    features: Dict[str, object],
    base_result: Dict[str, object],
    action: str,
    target: str,
    top_m: int,
    k_perm: int,
    seed: int,
) -> Dict[str, object]:
    """Apply counterfactual perturbations and measure influence deltas."""
    if not features or not base_result:
        return {}
    correlation_matrix: pd.DataFrame = features.get("correlation_matrix", pd.DataFrame())
    if correlation_matrix.empty or target not in correlation_matrix.index:
        return {}

    influence_before = float(correlation_matrix.abs().values.sum() / 2.0)
    ring_before = len(base_result.get("impact_ring", []))
    modified = _clone_features(features)

    if action == "remove_node":
        for key in ("entity_metrics",):
            if isinstance(modified.get(key), pd.DataFrame):
                modified[key] = modified[key].drop(index=target, errors="ignore")
        if isinstance(modified.get("correlation_matrix"), pd.DataFrame):
            corr = modified["correlation_matrix"].drop(index=target, columns=target, errors="ignore")
            modified["correlation_matrix"] = corr
        if isinstance(modified.get("graph_edges"), list):
            modified["graph_edges"] = [
                edge for edge in modified["graph_edges"] if all(node != target for node in edge[:2])
            ]
    elif action == "sever_edges":
        corr = modified.get("correlation_matrix")
        if isinstance(corr, pd.DataFrame) and target in corr.index:
            target_series = corr.loc[target].drop(target).abs().sort_values(ascending=False)
            neighbors = target_series.head(top_m).index
            for neighbor in neighbors:
                corr.loc[target, neighbor] = 0.0
                corr.loc[neighbor, target] = 0.0
            modified["correlation_matrix"] = corr
            modified["graph_edges"] = [
                edge
                for edge in modified.get("graph_edges", [])
                if not (target in edge[:2] and (edge[0] in neighbors or edge[1] in neighbors))
            ]

    new_result = heptapod_permutation_ensemble(modified, k_perm, seed)
    influence_after = float(modified["correlation_matrix"].abs().values.sum() / 2.0)
    ring_after = len(new_result.get("impact_ring", [])) if new_result else 0

    delta_influence = influence_before - influence_after
    delta_influence_pct = delta_influence / influence_before if influence_before else 0.0
    delta_ring_pct = ((ring_before - ring_after) / ring_before) if ring_before else 0.0

    return {
        "action": action,
        "target": target,
        "influence_before": influence_before,
        "influence_after": influence_after,
        "delta_influence_pct": delta_influence_pct,
        "ring_before": ring_before,
        "ring_after": ring_after,
        "delta_ring_pct": delta_ring_pct,
        "new_result": new_result,
    }


def run_placebo_test(
    features: Dict[str, object],
    test_type: str,
    k_perm: int,
    seed: int,
) -> Dict[str, object]:
    """Execute permutation or scrambling tests to ensure robustness."""
    if not features:
        return {}
    rng = np.random.default_rng(seed)
    modified = _clone_features(features)
    metrics: pd.DataFrame = modified.get("entity_metrics", pd.DataFrame())
    corr: pd.DataFrame = modified.get("correlation_matrix", pd.DataFrame())
    if metrics.empty or corr.empty:
        return {}

    if test_type == "label":

        shuffled_metrics = metrics.sample(frac=1.0, random_state=seed)
        shuffled_metrics.index = metrics.index
        modified["entity_metrics"] = shuffled_metrics

        order = list(range(len(corr)))
        rng.shuffle(order)
        permuted = corr.iloc[order, order]
        permuted.index = corr.index
        permuted.columns = corr.columns
        modified["correlation_matrix"] = permuted
        modified["graph_edges"] = _build_edges_from_corr(permuted, threshold=0.35)
    elif test_type == "signal":
        scrambled = metrics.copy()
        for col in scrambled.columns:
            scrambled[col] = scrambled[col].sample(frac=1.0, random_state=rng.integers(1, 1_000_000)).values
        modified["entity_metrics"] = scrambled
        noise = rng.normal(0, 0.4, size=corr.shape)
        noise_matrix = (noise + noise.T) / 2.0
        np.fill_diagonal(noise_matrix, 1.0)
        noise_matrix = np.clip(noise_matrix, -1.0, 1.0)
        noisy = pd.DataFrame(noise_matrix, index=corr.index, columns=corr.columns)
        modified["correlation_matrix"] = noisy
        modified["graph_edges"] = _build_edges_from_corr(noisy, threshold=0.45)
    else:
        return {}

    result = heptapod_permutation_ensemble(modified, k_perm, seed)
    return {
        "test_type": test_type,
        "seed": seed,
        "result": result,
    }


def run_seed_k_sweep(features: Dict[str, object], seeds: List[int], ks: List[int]) -> Dict[str, object]:
    """Run a grid of seeds and permutation counts to compute vote shares."""
    if not features:
        return {}
    combos: List[Dict[str, object]] = []
    vote_counts: Dict[str, int] = {}
    stability_records: List[float] = []
    for seed in seeds:
        for k in ks:
            result = heptapod_permutation_ensemble(features, int(k), int(seed))
            if not result:
                continue
            root = result["root_hub"]
            vote_counts[root] = vote_counts.get(root, 0) + 1
            stability_records.append(result["stability"])
            combos.append(
                {
                    "seed": seed,
                    "k": k,
                    "root": root,
                    "stability": result["stability"],
                }
            )
    total_runs = sum(vote_counts.values()) or 1
    vote_share = {root: count / total_runs for root, count in vote_counts.items()}
    consensus = sorted(vote_share.items(), key=lambda x: x[1], reverse=True)
    combo_df = pd.DataFrame(combos) if combos else pd.DataFrame(columns=["seed", "k", "root", "stability"])
    return {
        "vote_share": vote_share,
        "consensus": consensus,
        "combo_df": combo_df,
        "avg_stability": float(np.mean(stability_records)) if stability_records else np.nan,
        "total_runs": total_runs,
    }


def run_noise_stability_curve(
    features: Dict[str, object],
    noise_levels: List[float],
    k_perm: int,
    seed: int,
) -> Dict[str, object]:
    """Inject progressively higher noise and track stability decay."""
    if not features:
        return {}
    metrics: pd.DataFrame = features.get("entity_metrics", pd.DataFrame())
    corr: pd.DataFrame = features.get("correlation_matrix", pd.DataFrame())
    if metrics.empty or corr.empty:
        return {}

    rng = np.random.default_rng(seed)
    results: List[Dict[str, object]] = []
    for level in noise_levels:
        level = float(max(0.0, level))
        modified = _clone_features(features)

        if isinstance(modified.get("entity_metrics"), pd.DataFrame):
            base_metrics: pd.DataFrame = modified["entity_metrics"]
            stdev = base_metrics.std().replace(0, 1.0)
            noise = pd.DataFrame(
                rng.normal(0, 1, size=base_metrics.shape),
                index=base_metrics.index,
                columns=base_metrics.columns,
            )
            modified["entity_metrics"] = base_metrics + noise * level * stdev

        if isinstance(modified.get("correlation_matrix"), pd.DataFrame):
            base_corr: pd.DataFrame = modified["correlation_matrix"]
            random_matrix = rng.normal(0, 0.5, size=base_corr.shape)
            random_matrix = (random_matrix + random_matrix.T) / 2.0
            np.fill_diagonal(random_matrix, 1.0)
            noisy_corr = (1 - min(level, 1.0)) * base_corr + min(level, 1.0) * random_matrix
            noisy_corr = np.clip(noisy_corr, -1.0, 1.0)
            modified["correlation_matrix"] = pd.DataFrame(noisy_corr, index=base_corr.index, columns=base_corr.columns)
            modified["graph_edges"] = _build_edges_from_corr(modified["correlation_matrix"], threshold=0.35 + level * 0.2)

        result = heptapod_permutation_ensemble(modified, k_perm, seed)
        if not result:
            continue
        results.append(
            {
                "noise_level": level,
                "stability": result["stability"],
                "root": result["root_hub"],
            }
        )

    if not results:
        return {}
    df = pd.DataFrame(results)
    return {
        "curve": df,
        "root_modes": df["root"].value_counts(normalize=True).to_dict(),
    }


def heptapod_permutation_ensemble(features: Dict[str, object], k_perm: int, seed: int) -> Dict[str, object]:
    """Run an order-invariant permutation ensemble and derive decision card."""
    if not features:
        return {}

    metrics: pd.DataFrame | None = features.get("entity_metrics")  # type: ignore[assignment]
    if metrics is None or metrics.empty:
        return {}

    dataset_type = features.get("dataset_type", "supply_chain")
    available_columns = metrics.columns

    weight_plan: List[Tuple[str, float]] = [
        ("signal_mean", 0.35),
        ("signal_var", 0.2),
        ("stress_a", 0.15),
        ("stress_b", 0.1),
        ("connectivity", 0.1),
        ("severity", 0.05),
        ("flag_intensity", 0.05),
    ]

    base_scores = pd.Series(0.0, index=metrics.index, dtype=float)
    for column, weight in weight_plan:
        if column in available_columns:
            base_scores += weight * _normalize_series(metrics[column].fillna(0.0))

    rng = random.Random(seed)
    score_history: List[pd.Series] = []
    for _ in range(max(1, k_perm)):
        jitter = pd.Series(
            [rng.uniform(-0.05, 0.05) for _ in range(len(base_scores))], index=base_scores.index
        )
        permuted = base_scores.sample(frac=1.0, random_state=rng.randint(0, 10_000))
        score_history.append((permuted + jitter).sort_index())
    stacked = pd.DataFrame(score_history)
    aggregate_scores = stacked.median(axis=0)
    std_scores = stacked.std(axis=0).fillna(0.0)
    root_hub = aggregate_scores.idxmax()

    correlation_matrix: pd.DataFrame = features.get("correlation_matrix", pd.DataFrame())
    impact_ring: List[str] = []
    if not correlation_matrix.empty and root_hub in correlation_matrix.index:
        root_corr = correlation_matrix.loc[root_hub].drop(root_hub)
        impact_ring = root_corr[abs(root_corr) >= 0.3].sort_values(ascending=False).index.tolist()

    stability = float(np.exp(-std_scores.loc[root_hub]))
    if dataset_type == "finance":
        recommended_action = (
            f"Ring-fence exposures and trim leverage around {root_hub}; hedge impact ring links."
        )
    elif dataset_type == "quantum":
        recommended_action = (
            f"Recalibrate cross-resonance for {root_hub}, reroute CX layers, and apply dynamical decoupling."
        )
    elif dataset_type == "grid":
        recommended_action = (
            f"Redispatch flows around {root_hub}, reinforce interconnectors, and adjust cross-border schedules."
        )
    else:
        recommended_action = "Reroute R33/R60 off H12 for 24h or add temp capacity"

    decision_card = {
        "root_hub": root_hub,
        "impact_ring": impact_ring,
        "recommended_action": recommended_action,
        "stability": round(stability, 2),
    }

    return {
        "dataset_type": dataset_type,
        "scores_history": stacked,
        "aggregate_scores": aggregate_scores,
        "decision_card": decision_card,
        "correlation_matrix": correlation_matrix,
        "graph_edges": features.get("graph_edges", []),
        "root_hub": root_hub,
        "impact_ring": impact_ring,
        "stability": stability,
    }


def baseline_analysis(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Simple baseline that relies on time-ordered averages."""
    meta = df_dict.get("__meta__", {})
    dataset_type = meta.get("dataset_type", "supply_chain")
    if dataset_type == "finance":
        return _baseline_finance(df_dict)
    if dataset_type == "quantum":
        return _baseline_quantum(df_dict)
    if dataset_type == "grid":
        return _baseline_grid(df_dict)
    return _baseline_supply_chain(df_dict)


def _baseline_supply_chain(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    shipments = df_dict.get("shipments")
    if shipments is None or shipments.empty:
        return {}
    ordered = shipments.sort_values("shipment_id")
    baseline_scores = ordered.groupby("hub_id")["delay_min"].mean()
    root_hub = baseline_scores.idxmax()
    variability = ordered.groupby("hub_id")["delay_min"].std().fillna(0.0)
    stability = float(np.exp(-variability.get(root_hub, 0.0) / 10))
    pivot = ordered.pivot_table(index="shipment_id", columns="hub_id", values="delay_min")
    corr_matrix = pivot.corr().fillna(0.0)
    edges: List[Tuple[str, str, float]] = []
    for i, hub_i in enumerate(corr_matrix.columns):
        for j, hub_j in enumerate(corr_matrix.columns):
            if j <= i:
                continue
            weight = corr_matrix.iloc[i, j]
            if abs(weight) >= 0.25:
                edges.append((hub_i, hub_j, weight))
    return {
        "dataset_type": "supply_chain",
        "scores": baseline_scores,
        "root_hub": root_hub,
        "stability": stability,
        "correlation_matrix": corr_matrix,
        "graph_edges": edges,
    }


def _baseline_finance(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    signals = df_dict.get("signals")
    exposures = df_dict.get("exposures")
    if signals is None or signals.empty:
        return {}
    ordered = signals.sort_values("date")
    baseline_scores = ordered.groupby("entity")["cds_bps"].mean()
    root_hub = baseline_scores.idxmax()
    variability = ordered.groupby("entity")["cds_bps"].std().fillna(0.0)
    stability = float(np.exp(-variability.get(root_hub, 0.0) / 50))

    pivot = ordered.pivot_table(index="date", columns="entity", values="cds_bps")
    corr_matrix = pivot.corr().fillna(0.0)
    edges: List[Tuple[str, str, float]] = []
    if exposures is not None and not exposures.empty:
        max_exp = exposures["exposure_usd_k"].max() or 1.0
        for _, row in exposures.iterrows():
            weight = float(row["exposure_usd_k"]) / max_exp
            edges.append((row["source"], row["target"], weight))
    for i, ent_i in enumerate(corr_matrix.columns):
        for j, ent_j in enumerate(corr_matrix.columns):
            if j <= i:
                continue
            weight = corr_matrix.iloc[i, j]
            if abs(weight) >= 0.3:
                edges.append((ent_i, ent_j, weight))

    return {
        "dataset_type": "finance",
        "scores": baseline_scores,
        "root_hub": root_hub,
        "stability": stability,
        "correlation_matrix": corr_matrix,
        "graph_edges": edges,
    }


def _baseline_quantum(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    signals = df_dict.get("signals")
    couplings = df_dict.get("couplings")
    if signals is None or signals.empty:
        return {}
    ordered = signals.sort_values("date")
    baseline_scores = ordered.groupby("qubit")["one_qubit_error_pct"].mean()
    root_hub = baseline_scores.idxmax()
    variability = ordered.groupby("qubit")["one_qubit_error_pct"].std().fillna(0.0)
    stability = float(np.exp(-variability.get(root_hub, 0.0) / 5))

    pivot = ordered.groupby(["date", "qubit"])["one_qubit_error_pct"].mean().unstack("qubit")
    corr_matrix = pivot.corr().fillna(0.0)

    edges: List[Tuple[str, str, float]] = []
    if couplings is not None and not couplings.empty:
        for _, row in couplings.iterrows():
            edges.append((row["source"], row["target"], float(row["cx_error_pct"])))
    edges.extend(_build_edges_from_corr(corr_matrix, threshold=0.35))

    return {
        "dataset_type": "quantum",
        "scores": baseline_scores,
        "root_hub": root_hub,
        "stability": stability,
        "correlation_matrix": corr_matrix,
        "graph_edges": edges,
    }


def _baseline_grid(df_dict: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    loads = df_dict.get("loads")
    flows = df_dict.get("flows")
    if loads is None or loads.empty:
        return {}

    hub_col = _pick_column_name(list(loads.columns), ["countrycode", "area", "hub"], fallback="CountryCode")
    time_col = _pick_column_name(list(loads.columns), ["dateutc", "timestamp", "time"], fallback_idx=0)
    value_col = _pick_column_name(list(loads.columns), ["value", "load", "mw"], fallback_idx=len(loads.columns) - 1)
    loads = loads.copy()
    loads[hub_col] = loads[hub_col].astype(str).str.upper()
    loads[time_col] = _parse_datetime_series(loads[time_col])
    loads[value_col] = pd.to_numeric(loads[value_col], errors="coerce")
    loads = loads.dropna(subset=[time_col, value_col])
    baseline_scores = loads.groupby(hub_col)[value_col].mean()
    root_hub = baseline_scores.idxmax()
    variability = loads.groupby(hub_col)[value_col].std().fillna(0.0)
    stability = float(np.exp(-variability.get(root_hub, 0.0) / 50))

    pivot = loads.pivot_table(index=time_col, columns=hub_col, values=value_col)
    corr_matrix = pivot.corr().fillna(0.0) if not pivot.empty else pd.DataFrame()

    edges: List[Tuple[str, str, float]] = []
    if flows is not None and not flows.empty:
        exporter_col = _pick_column_name(list(flows.columns), ["fromareacode", "export", "from"], fallback_idx=0)
        importer_col = _pick_column_name(list(flows.columns), ["toareacode", "import", "to"], fallback_idx=1 if len(flows.columns) > 1 else 0)
        value_col_flow = _pick_column_name(list(flows.columns), ["providedvalue", "value", "avg_value"], fallback_idx=len(flows.columns) - 1)
        flows = flows.copy()
        flows[exporter_col] = flows[exporter_col].astype(str).str.upper()
        flows[importer_col] = flows[importer_col].astype(str).str.upper()
        flows[value_col_flow] = pd.to_numeric(flows[value_col_flow], errors="coerce")
        flows = flows.dropna(subset=[value_col_flow])
        grouped = flows.groupby([exporter_col, importer_col])[value_col_flow].max().reset_index()
        max_flow = grouped[value_col_flow].max() or 1.0
        for _, row in grouped.iterrows():
            edges.append((row[exporter_col], row[importer_col], float(row[value_col_flow] / max_flow)))

    return {
        "dataset_type": "grid",
        "scores": baseline_scores,
        "root_hub": root_hub,
        "stability": stability,
        "correlation_matrix": corr_matrix,
        "graph_edges": edges,
    }


def plot_heatmap(matrix: pd.DataFrame | np.ndarray) -> plt.Figure:
    """Create a matplotlib heatmap for the correlation matrix."""
    if isinstance(matrix, np.ndarray):
        labels = range(matrix.shape[0])
        data = matrix
    else:
        labels = matrix.columns
        data = matrix.values
    if data.size == 0:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "No correlations available", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        return fig
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cax = ax.imshow(data, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title("Hub-Hub Delay Correlations")
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04, label="Correlation")
    fig.tight_layout()
    return fig


def plot_graph(edges: List[Tuple[str, str, float]]) -> plt.Figure:
    """Render a simple hub network graph using NetworkX."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    if not edges:
        ax.text(0.5, 0.5, "No strong links detected", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        return fig
    graph = nx.Graph()
    for src, dst, weight in edges:
        graph.add_edge(src, dst, weight=weight)
    pos = nx.spring_layout(graph, seed=42, k=0.6)
    weights = [abs(data["weight"]) * 4 for _, _, data in graph.edges(data=True)]
    colors = ["#d73027" if data["weight"] >= 0 else "#4575b4" for _, _, data in graph.edges(data=True)]
    nx.draw_networkx_nodes(graph, pos, node_size=700, node_color="#fef0d9", ax=ax, edgecolors="#636363")
    nx.draw_networkx_edges(graph, pos, width=weights, edge_color=colors, ax=ax, alpha=0.8)
    nx.draw_networkx_labels(graph, pos, font_weight="bold", ax=ax)
    ax.set_title("Strongest Hub Links")
    ax.axis("off")
    fig.tight_layout()
    return fig


def save_artifacts(
    summary: Dict[str, object],
    inference: Dict[str, object],
    validation: Dict[str, object] | None = None,
    outdir: str = "./out",
) -> Path:
    """Persist summaries, inference JSON, validation payloads, and supporting PNGs with sequential names."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_meta = inference.get("run_params") or {}
    dataset_name = Path(summary.get("dataset", {}).get("source_folder", "dataset")).name
    run_id = run_meta.get("run_id") or 1
    prefix = f"{dataset_name}_run{run_id:03d}"

    summary_path = output_dir / f"{prefix}_summary.json"
    inference_path = output_dir / f"{prefix}_inference.json"
    validation_path = output_dir / f"{prefix}_validation.json"
    heatmap_path = output_dir / f"{prefix}_heatmap.png"
    graph_path = output_dir / f"{prefix}_graph.png"

    summary_path.write_text(json.dumps(summary, indent=2))
    inference_path.write_text(json.dumps(inference, indent=2))
    if validation:
        validation_path.write_text(json.dumps(validation, indent=2))

    heatmap_matrix = inference.get("heatmap_matrix")
    if heatmap_matrix is not None:
        fig = plot_heatmap(pd.DataFrame(heatmap_matrix))
        fig.savefig(heatmap_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    edges = inference.get("graph_edges", [])
    fig = plot_graph(edges)
    fig.savefig(graph_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_dir


def serialize_counterfactual_result(cf_result: Dict[str, object] | None) -> Dict[str, object] | None:
    """Extract a JSON-friendly view of the counterfactual sandbox output."""
    if not cf_result:
        return None
    serialized: Dict[str, object] = {
        "action": cf_result.get("action"),
        "target": cf_result.get("target"),
        "delta_influence_pct": cf_result.get("delta_influence_pct"),
        "delta_ring_pct": cf_result.get("delta_ring_pct"),
        "influence_before": cf_result.get("influence_before"),
        "influence_after": cf_result.get("influence_after"),
        "ring_before": cf_result.get("ring_before"),
        "ring_after": cf_result.get("ring_after"),
    }
    new_result = cf_result.get("new_result") or {}
    if new_result:
        serialized["new_root"] = new_result.get("root_hub")
        serialized["new_stability"] = new_result.get("stability")
        serialized["new_impact_ring"] = new_result.get("impact_ring")
        serialized["new_decision_card"] = new_result.get("decision_card")
    return serialized


def serialize_placebo_result(placebo_result: Dict[str, object] | None) -> Dict[str, object] | None:
    """Serialize placebo/permutation results."""
    if not placebo_result:
        return None
    payload: Dict[str, object] = {
        "test_type": placebo_result.get("test_type"),
        "seed": placebo_result.get("seed"),
    }
    result = placebo_result.get("result") or {}
    if result:
        payload["root_hub"] = result.get("root_hub")
        payload["stability"] = result.get("stability")
        payload["impact_ring"] = result.get("impact_ring")
    return payload


def serialize_sweep_result(sweep_result: Dict[str, object] | None) -> Dict[str, object] | None:
    """Serialize seed×K sweep vote shares and combo grid."""
    if not sweep_result:
        return None
    combo_df = sweep_result.get("combo_df")
    if isinstance(combo_df, pd.DataFrame):
        combo_records = combo_df.to_dict(orient="records")
    else:
        combo_records = []
    return {
        "vote_share": sweep_result.get("vote_share"),
        "consensus": sweep_result.get("consensus"),
        "avg_stability": sweep_result.get("avg_stability"),
        "total_runs": sweep_result.get("total_runs"),
        "runs": combo_records,
    }


def serialize_noise_curve(noise_result: Dict[str, object] | None) -> Dict[str, object] | None:
    """Serialize noise stability curve results."""
    if not noise_result:
        return None
    curve = noise_result.get("curve")
    if isinstance(curve, pd.DataFrame):
        curve_records = curve.to_dict(orient="records")
    else:
        curve_records = []
    return {
        "root_modes": noise_result.get("root_modes"),
        "curve": curve_records,
    }


def build_validation_payload_from_state() -> Dict[str, object]:
    """Aggregate all validation artifacts currently in session state."""
    payload = {
        "synthetic_config": st.session_state.get("synthetic_config"),
        "counterfactual": serialize_counterfactual_result(st.session_state.get("counterfactual_result")),
        "placebo": serialize_placebo_result(st.session_state.get("placebo_result")),
        "seed_k_sweep": serialize_sweep_result(st.session_state.get("sweep_result")),
        "noise_curve": serialize_noise_curve(st.session_state.get("noise_curve_result")),
    }
    return {key: value for key, value in payload.items() if value}


def initialize_state() -> None:
    """Ensure Streamlit state contains required keys."""
    default_dir = detect_default_data_dir()
    if "data_dir" not in st.session_state:
        st.session_state["data_dir"] = str(default_dir) if default_dir else ""
    st.session_state.setdefault("custom_data_dir", st.session_state["data_dir"])
    st.session_state.setdefault("selected_dataset_option", "(select folder)")
    st.session_state.setdefault("ground_truth_root", GROUND_TRUTH_DEFAULT)
    st.session_state.setdefault("ground_truth_cluster", [])
    st.session_state.setdefault("ground_truth_entities", [])
    st.session_state.setdefault("dataset_type", "supply_chain")
    st.session_state.setdefault("placebo_result", {})
    st.session_state.setdefault("counterfactual_result", {})
    st.session_state.setdefault("sweep_result", {})
    st.session_state.setdefault("noise_curve_result", {})
    st.session_state.setdefault("synthetic_config", {})
    if "data_dict" not in st.session_state:
        if st.session_state["data_dir"]:
            st.session_state["data_dict"] = load_data(st.session_state["data_dir"])
        else:
            st.session_state["data_dict"] = {}
        _apply_dataset_metadata(st.session_state["data_dict"])
    st.session_state.setdefault("features", {})
    st.session_state.setdefault("heptapod_result", {})
    st.session_state.setdefault("baseline_result", {})
    st.session_state.setdefault("status_message", "")
    st.session_state.setdefault("run_counter", 0)
    st.session_state.setdefault("shuffle_runs", 0)
    st.session_state.setdefault("heptapod_params", {})


def _apply_dataset_metadata(data_dict: Dict[str, pd.DataFrame]) -> None:
    """Update session state with metadata derived from the loaded dataset."""
    if not data_dict:
        st.session_state["dataset_type"] = "unknown"
        st.session_state["ground_truth_root"] = GROUND_TRUTH_DEFAULT
        st.session_state["ground_truth_cluster"] = []
        st.session_state["ground_truth_entities"] = []
        return
    meta = data_dict.get("__meta__", {})
    st.session_state["dataset_type"] = meta.get("dataset_type", "supply_chain")
    st.session_state["ground_truth_root"] = meta.get("ground_truth_root") or GROUND_TRUTH_DEFAULT
    st.session_state["ground_truth_cluster"] = meta.get("ground_truth_cluster", [])
    st.session_state["ground_truth_entities"] = meta.get("ground_truth_entities", [])


def _reset_run_state(message: str = "Run state cleared.") -> None:
    """Clear cached analysis results and counters."""
    st.session_state["heptapod_result"] = {}
    st.session_state["baseline_result"] = {}
    st.session_state["placebo_result"] = {}
    st.session_state["counterfactual_result"] = {}
    st.session_state["sweep_result"] = {}
    st.session_state["noise_curve_result"] = {}
    st.session_state["status_message"] = message
    st.session_state["run_counter"] = 0
    st.session_state["shuffle_runs"] = 0
    st.session_state["heptapod_params"] = {}


def _root_matches_ground_truth(root: str) -> bool:
    """Check whether a predicted root matches any known ground-truth identifiers."""
    truth_set = set()
    gt_root = st.session_state.get("ground_truth_root")
    gt_entities = st.session_state.get("ground_truth_entities") or []
    gt_cluster = st.session_state.get("ground_truth_cluster") or []
    if gt_root:
        truth_set.add(gt_root)
    truth_set.update([item for item in gt_entities if item])
    truth_set.update([item for item in gt_cluster if item])
    if not truth_set:
        return False
    return root in truth_set


def main() -> None:
    initialize_state()

    st.title("Heptapod Supply-Chain Inference")
    st.caption("Order-invariant semantic reconstruction for realistic hub disruptions.")

    dataset_pairs = list_data_subfolders()
    friendly_options = ["(select folder)"] + [label for _, label in dataset_pairs]
    path_by_label = {label: path for path, label in dataset_pairs}
    current_dir = st.session_state.get("data_dir", "")
    current_label = next((label for path, label in dataset_pairs if path == current_dir), "(select folder)")
    dataset_choice = st.sidebar.selectbox(
        "Dataset folders inside ./data",
        options=friendly_options,
        index=friendly_options.index(current_label) if current_label in friendly_options else 0,
    )
    custom_dir = st.sidebar.text_input(
        "Or enter custom data folder",
        value=st.session_state.get("custom_data_dir", ""),
    ).strip()
    st.session_state["custom_data_dir"] = custom_dir
    if dataset_choice != "(select folder)":
        sidebar_dir = path_by_label.get(dataset_choice, current_dir)
    else:
        sidebar_dir = custom_dir or current_dir
    ensemble_k = st.sidebar.number_input("Ensemble K", min_value=1, max_value=20, value=5, step=1)
    seed_value = st.sidebar.number_input("Seed", min_value=0, max_value=10_000, value=42, step=1)

    selection_changed = dataset_choice != st.session_state.get("selected_dataset_option")
    if selection_changed:
        st.session_state["selected_dataset_option"] = dataset_choice
        if dataset_choice != "(select folder)":
            selected_dir = path_by_label.get(dataset_choice)
            if selected_dir:
                st.session_state["data_dir"] = selected_dir
                st.session_state["data_dict"] = load_data(selected_dir)
            _apply_dataset_metadata(st.session_state["data_dict"])
            if st.session_state["data_dict"]:
                st.session_state["features"] = build_invariant_features(st.session_state["data_dict"])
                _reset_run_state(f"Loaded data from {dataset_choice}.")
            else:
                st.session_state["features"] = {}
                _reset_run_state(f"No valid data in {dataset_choice}.")

    load_pressed = st.sidebar.button("Load Data")
    analyze_pressed = st.sidebar.button("Analyze (Heptapod Mode)")
    baseline_pressed = st.sidebar.button("Run Baseline")
    shuffle_pressed = st.sidebar.button("Shuffle Again")
    reset_pressed = st.sidebar.button("Reset Runs")
    export_pressed = st.sidebar.button("Export Results")

    def perform_heptapod_run(k_value: int, seed_used: int, mode_label: str) -> None:
        """Helper to execute Heptapod analysis with bookkeeping."""
        result = heptapod_permutation_ensemble(st.session_state["features"], k_value, seed_used)
        if not result:
            st.warning("Unable to compute Heptapod inference with the current dataset.")
            return
        run_id = st.session_state.get("run_counter", 0) + 1
        st.session_state["run_counter"] = run_id
        params = {
            "k": k_value,
            "seed": seed_used,
            "mode": mode_label,
            "run_id": run_id,
            "dataset": st.session_state.get("data_dir"),
        }
        result["run_id"] = run_id
        result["params"] = params
        st.session_state["heptapod_result"] = result
        st.session_state["heptapod_params"] = params
        st.session_state["status_message"] = f"Heptapod {mode_label} run #{run_id} (seed={seed_used}, K={k_value})."

    if load_pressed:
        target_dir = sidebar_dir.strip()
        if not target_dir:
            st.warning("Please select or enter a data folder before loading.")
        else:
            st.session_state["data_dir"] = target_dir
            known_paths = [path for path, _ in dataset_pairs]
            if target_dir not in known_paths:
                st.session_state["custom_data_dir"] = target_dir
            st.session_state["data_dict"] = load_data(st.session_state["data_dir"])
            _apply_dataset_metadata(st.session_state["data_dict"])
            if st.session_state["data_dict"]:
                st.session_state["features"] = build_invariant_features(st.session_state["data_dict"])
                _reset_run_state(f"Loaded data from {st.session_state['data_dir']}.")
            else:
                st.session_state["features"] = {}
                _reset_run_state("No data found. Please verify the folder path.")

    if analyze_pressed:
        if not st.session_state.get("features"):
            st.warning("Load data before running Heptapod analysis.")
        else:
            st.session_state["shuffle_runs"] = 0
            perform_heptapod_run(int(ensemble_k), int(seed_value), "analyze")

    if shuffle_pressed:
        if not st.session_state.get("features"):
            st.warning("Load data before shuffling.")
        else:
            st.session_state["shuffle_runs"] = st.session_state.get("shuffle_runs", 0) + 1
            perform_heptapod_run(
                int(ensemble_k),
                int(seed_value),
                f"shuffle #{st.session_state['shuffle_runs']}",
            )

    if baseline_pressed:
        if not st.session_state.get("data_dict"):
            st.warning("Load data before running the baseline.")
        else:
            st.session_state["baseline_result"] = baseline_analysis(st.session_state["data_dict"])
            st.session_state["status_message"] = "Baseline analysis complete."

    if reset_pressed:
        _reset_run_state("Run state cleared. Adjust K/Seed and analyze again.")

    if export_pressed:
        hept = st.session_state.get("heptapod_result")
        base = st.session_state.get("baseline_result")
        if not hept or not base:
            st.warning("Run both analyses before exporting.")
        else:
            summary = {
                "dataset": {
                    "type": st.session_state.get("dataset_type"),
                    "ground_truth_root": st.session_state.get("ground_truth_root"),
                    "ground_truth_cluster": st.session_state.get("ground_truth_cluster"),
                    "source_folder": st.session_state.get("data_dir"),
                },
                "heptapod": {
                    "root_hub": hept["root_hub"],
                    "stability": hept["stability"],
                    "decision_card": hept["decision_card"],
                    "run_params": st.session_state.get("heptapod_params"),
                },
                "baseline": {
                    "root_hub": base["root_hub"],
                    "stability": base["stability"],
                },
            }
            inference_payload = {
                "dataset_type": hept.get("dataset_type"),
                "decision_card": hept["decision_card"],
                "scores": hept["aggregate_scores"].to_dict(),
                "heatmap_matrix": hept["correlation_matrix"].to_dict(),
                "graph_edges": hept["graph_edges"],
                "run_params": hept.get("params"),
            }
            validation_payload = build_validation_payload_from_state()
            output_dir = save_artifacts(summary, inference_payload, validation_payload or None)
            st.success(
                f"Artifacts saved to {output_dir.resolve()} "
                f"(summary/inference{'/validation' if validation_payload else ''} + PNGs)."
            )

    if st.session_state.get("status_message"):
        st.info(st.session_state["status_message"])

    tabs = st.tabs(["Data", "Heptapod Inference", "Baseline", "Results", "Validation"])
    data_dict = st.session_state.get("data_dict", {})

    with tabs[0]:
        st.header("Data Preview")
        base_path = st.session_state.get("data_dir", "")
        st.write(f"Current data folder: `{base_path or 'not set'}`")
        if not data_dict:
            st.info("No dataset loaded. Select a folder and click Load Data to preview.")
        else:
            meta = data_dict.get("__meta__", {})
            dataset_label = meta.get("dataset_type", "unknown")
            st.write(f"Detected dataset type: `{dataset_label}`")
            data_keys = [key for key in data_dict.keys() if key != "__meta__"]
            if not data_keys:
                st.warning("No tabular files detected.")
            for key in sorted(data_keys):
                df = data_dict[key]
                source_name = df.attrs.get("source", f"{key}.csv")
                st.subheader(source_name)
                st.dataframe(df.head(10))

    with tabs[1]:
        st.header("Heptapod Inference")
        hept = st.session_state.get("heptapod_result")
        if hept:
            params = hept.get("params", {})
            run_label = (
                f"Run #{params.get('run_id', hept.get('run_id', '?'))} | Mode: {params.get('mode', 'analyze')} | "
                f"K={params.get('k', '?')} | Seed={params.get('seed', '?')}"
            )
            st.caption(run_label)
            st.subheader("Decision Card")
            st.json(hept["decision_card"])
            st.subheader("Aggregate Scores")
            score_df = hept["aggregate_scores"].sort_values(ascending=False).to_frame("score")
            st.dataframe(score_df)
            heatmap_fig = plot_heatmap(hept["correlation_matrix"])
            st.pyplot(heatmap_fig)
            plt.close(heatmap_fig)
            graph_fig = plot_graph(hept["graph_edges"])
            st.pyplot(graph_fig)
            plt.close(graph_fig)
        else:
            st.info("Run Analyze (Heptapod Mode) to view results.")

    with tabs[2]:
        st.header("Baseline Analysis")
        base = st.session_state.get("baseline_result")
        if base:
            st.metric("Baseline Root Hub", base["root_hub"])
            st.metric("Baseline Stability", f"{base['stability']:.2f}")
            st.subheader("Delay Means")
            st.dataframe(base["scores"].sort_values(ascending=False).to_frame("delay_mean"))
            baseline_heatmap = plot_heatmap(base["correlation_matrix"])
            st.pyplot(baseline_heatmap)
            plt.close(baseline_heatmap)
            base_graph = plot_graph(base["graph_edges"])
            st.pyplot(base_graph)
            plt.close(base_graph)
        else:
            st.info("Run Baseline to view comparison metrics.")

    with tabs[3]:
        st.header("Results Comparison")
        hept = st.session_state.get("heptapod_result")
        base = st.session_state.get("baseline_result")
        if hept and base:
            ground_truth_root = st.session_state.get("ground_truth_root")
            truth_available = bool(ground_truth_root or st.session_state.get("ground_truth_entities"))
            if truth_available:
                accuracy_hept = 1.0 if _root_matches_ground_truth(hept["root_hub"]) else 0.0
                accuracy_base = 1.0 if _root_matches_ground_truth(base["root_hub"]) else 0.0
            else:
                accuracy_hept = np.nan
                accuracy_base = np.nan
            comparison_df = pd.DataFrame(
                {
                    "Heptapod": [accuracy_hept, hept["stability"]],
                    "Baseline": [accuracy_base, base["stability"]],
                },
                index=["Accuracy", "Stability"],
            )
            st.dataframe(comparison_df.style.format("{:.2f}"))
            summary_text = (
                f"Heptapod flags **{hept['root_hub']}** with stability {hept['stability']:.2f}, "
                f"while the baseline points to **{base['root_hub']}**."
            )
            if ground_truth_root:
                summary_text += f" Ground truth focus: `{ground_truth_root}`."
            st.write(summary_text)
            hept_json = json.dumps(hept["decision_card"], indent=2)
            base_json = json.dumps({"root_hub": base["root_hub"], "stability": base["stability"]}, indent=2)
            st.download_button("Download Heptapod Decision", hept_json, file_name="heptapod_decision.json")
            st.download_button("Download Baseline Summary", base_json, file_name="baseline_summary.json")
        else:
            st.info("Run both analyses to compare results and download artifacts.")

    with tabs[4]:
        st.header("Validation & Experiments")

        st.subheader("1. Synthetic Ground-Truth Generator")
        synth_cols = st.columns(3)
        with synth_cols[0]:
            synth_hubs = st.number_input("Hubs", min_value=4, max_value=12, value=6, step=1)
            synth_root = st.text_input("Planted root ID", value="H12")
        with synth_cols[1]:
            synth_ring = st.number_input("Ring size", min_value=1, max_value=6, value=3, step=1)
            synth_samples = st.number_input("Shipments", min_value=120, max_value=800, value=320, step=20)
        with synth_cols[2]:
            synth_seed = st.number_input("Synthetic seed", min_value=0, max_value=10_000, value=11, step=1)
        if st.button("Generate Synthetic Dataset"):
            synthetic_data = generate_synthetic_supply_chain(
                num_hubs=int(synth_hubs),
                root_hub=synth_root.strip() or "H12",
                ring_size=int(synth_ring),
                samples=int(synth_samples),
                seed=int(synth_seed),
            )
            st.session_state["data_dir"] = synthetic_data["__meta__"]["source_folder"]
            st.session_state["selected_dataset_option"] = "(select folder)"
            st.session_state["data_dict"] = synthetic_data
            _apply_dataset_metadata(synthetic_data)
            st.session_state["features"] = build_invariant_features(synthetic_data)
            st.session_state["synthetic_config"] = {
                "hubs": synth_hubs,
                "ring": synth_ring,
                "samples": synth_samples,
                "seed": synth_seed,
                "root": synth_root,
            }
            _reset_run_state("Synthetic dataset generated and loaded.")
            if st.session_state.get("features"):
                perform_heptapod_run(int(ensemble_k), int(seed_value), "synthetic auto")

        st.subheader("2. Counterfactual Sandbox")
        base_hept = st.session_state.get("heptapod_result")
        feature_entities = (
            st.session_state.get("features", {}).get("entity_metrics", pd.DataFrame()).index.tolist()
            if st.session_state.get("features")
            else []
        )
        if not feature_entities:
            st.info("Run Analyze first to enable counterfactuals.")
        elif not base_hept:
            st.warning("Run Heptapod analysis before launching counterfactual tests.")
        else:
            target_entity = st.selectbox("Target entity", options=feature_entities)
            top_m = st.slider("Edges to sever", min_value=1, max_value=10, value=5)
            cf_cols = st.columns(2)
            if cf_cols[0].button("Remove Node"):
                cf_result = run_counterfactual_test(
                    st.session_state["features"],
                    base_hept,
                    "remove_node",
                    target_entity,
                    top_m,
                    int(ensemble_k),
                    int(seed_value),
                )
                st.session_state["counterfactual_result"] = cf_result
            if cf_cols[1].button("Sever Top Edges"):
                cf_result = run_counterfactual_test(
                    st.session_state["features"],
                    base_hept,
                    "sever_edges",
                    target_entity,
                    top_m,
                    int(ensemble_k),
                    int(seed_value),
                )
                st.session_state["counterfactual_result"] = cf_result

            cf_result = st.session_state.get("counterfactual_result")
            if cf_result:
                st.write(
                    f"ΔInfluence: {cf_result['delta_influence_pct']*100:.1f}% | "
                    f"ΔRing size: {cf_result['delta_ring_pct']*100:.1f}%"
                )
                if cf_result.get("new_result"):
                    st.write(
                        f"New root: {cf_result['new_result']['root_hub']} "
                        f"(prev {base_hept.get('root_hub') if base_hept else 'n/a'})"
                    )

        st.subheader("3. Placebo & Permutation Tests")
        placebo_type = st.selectbox("Placebo type", options=["label", "signal"])
        if st.button("Run Placebo Test"):
            placebo_result = run_placebo_test(
                st.session_state.get("features", {}),
                placebo_type,
                int(ensemble_k),
                int(seed_value),
            )
            st.session_state["placebo_result"] = placebo_result
        placebo_result = st.session_state.get("placebo_result")
        if placebo_result:
            res = placebo_result.get("result")
            if res:
                st.write(
                    f"Placebo root: {res['root_hub']} | Stability: {res['stability']:.2f} "
                    f"(expect low if test passes)"
                )
            else:
                st.warning("Placebo run did not return a valid result.")

        st.subheader("4. Seed × K Sweep & Consensus")
        seeds_text = st.text_input("Seeds (comma-separated)", value="21,34,55,89")
        ks_text = st.text_input("K values (comma-separated)", value="3,5,8,12")
        if st.button("Run Seed×K Sweep"):
            try:
                seeds_list = [int(item.strip()) for item in seeds_text.split(",") if item.strip()]
                ks_list = [int(item.strip()) for item in ks_text.split(",") if item.strip()]
            except ValueError:
                st.warning("Please provide valid integers for seeds and K values.")
                seeds_list, ks_list = [], []
            if seeds_list and ks_list:
                sweep_result = run_seed_k_sweep(st.session_state.get("features", {}), seeds_list, ks_list)
                st.session_state["sweep_result"] = sweep_result
        sweep_result = st.session_state.get("sweep_result")
        if sweep_result:
            vote_share = sweep_result["vote_share"]
            if vote_share:
                vote_df = pd.DataFrame(
                    {"root": list(vote_share.keys()), "vote_share": list(vote_share.values())}
                ).set_index("root")
                st.bar_chart(vote_df)
                consensus_text = ", ".join(
                    f"{root} ({share*100:.1f}%)" for root, share in sweep_result["consensus"]
                )
                st.write(f"Consensus roots: {consensus_text}")
            combo_df = sweep_result.get("combo_df")
            if combo_df is not None and not combo_df.empty:
                st.dataframe(combo_df)

        st.subheader("5. Counter-Noise Stability Curve")
        noise_levels_text = st.text_input("Noise levels (0-1, comma-separated)", value="0,0.25,0.5,0.75,1.0")
        if st.button("Run Noise Stability Curve"):
            try:
                noise_levels = [float(item.strip()) for item in noise_levels_text.split(",") if item.strip()]
            except ValueError:
                noise_levels = []
            if not noise_levels:
                st.warning("Provide at least one numeric noise level.")
            else:
                noise_result = run_noise_stability_curve(st.session_state.get("features", {}), noise_levels, int(ensemble_k), int(seed_value))
                st.session_state["noise_curve_result"] = noise_result
        noise_result = st.session_state.get("noise_curve_result")
        if noise_result:
            curve_df = noise_result.get("curve")
            if isinstance(curve_df, pd.DataFrame) and not curve_df.empty:
                display_df = curve_df.set_index("noise_level")["stability"]
                st.line_chart(display_df)
                st.dataframe(curve_df)
            root_modes = noise_result.get("root_modes")
            if root_modes:
                summary = ", ".join(f"{root}: {share*100:.1f}%" for root, share in root_modes.items())
                st.write(f"Root selections vs noise: {summary}")

        validation_payload = build_validation_payload_from_state()
        if validation_payload:
            validation_json = json.dumps(validation_payload, indent=2)
            st.download_button(
                "Download Validation Results",
                validation_json,
                file_name="validation_results.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
