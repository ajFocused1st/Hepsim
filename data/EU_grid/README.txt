European Grid Stress Scenario (2024)

This folder contains a real-data scenario built from ENTSO-E 2024 statistics.

Data sources (ENTSO-E Statistical Factsheet 2024 and related CSVs):
- inventory_of_transmission_2024.csv: transmission line circuits per country by voltage level
- physical_energy_power_flows_2024.csv: monthly cross-border energy exchanges between countries
- monthly_hourly_load_values_2024.csv: hourly system load per country in MW
- monthly_domestic_values_2024.csv: monthly generation and consumption by fuel type

Files in this folder:
- nodes.csv   : one row per country (node_id), with aggregated AC/DC circuit lengths and approximate counts of units
- edges.csv   : directed cross-border connections (src -> dst) with total, average, and maximum monthly energy flows (GWh)
- signals.csv : downsampled hourly load signals (every 3rd hour) for each node_id, with load_MW and timestamp
- events.csv  : detected exogenous events (demand_spike, renewables_drop) per hub_id, month timestamp, and severity in [0,1]
- ground_truth.json : high-level description of "root_entities" (most stressed hubs) and "impact_ring" neighbors for 2024

Construction rules (high level):
- nodes.csv: aggregated from 2024 rows in inventory_of_transmission_2024; AC categories (ACC_*, ACL_*) are summed into ac_circuit_km, DC categories (DCC_*) into dc_circuit_km.
- edges.csv: flows re-oriented so that src is always the exporting area and dst is the importing area; monthly values are summed for total_flow_GWh and summarized for averages and maxima.
- signals.csv: hourly load values are sorted by CountryCode and timestamp, then downsampled by taking every 3rd hour.
- events.csv: for each Area, we compute monthly total_consumption (sum of "Consumption of ..." categories) and total_renewables (sum of biomass, wind, solar, hydro, etc.).
  - demand_spike: months where total_consumption z-score > 1.5.
  - renewables_drop: months where the month-to-month change in total_renewables is significantly negative (z-score < -1.5 among negative changes).
- ground_truth.json: stress_score per node is a weighted combination of normalized max_load, avg_load, total_flow_GWh, and events_count. The top three nodes are DE, FR, IT; the impact_ring is all neighbors directly connected to them in edges.csv.

You can treat this folder as a "grid_stress_2024" scenario for Hepsim/Q-NLIM, where nodes, edges, signals, and events reflect real physical behavior of the European transmission system.
