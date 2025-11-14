European Grid Dataset (Hepsim-compatible)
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
