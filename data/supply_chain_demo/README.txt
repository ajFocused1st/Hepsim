Heptapod Supply-Chain Demo Dataset
Files:
- hubs.csv          : Hub capacities & current status (H12 seeded as bottleneck)
- routes.csv        : Simplified route-to-hub mapping
- exogenous.csv     : Weather/incident signals (storm on H12 2025-01-05)
- shipments.csv     : 120 shuffled shipment records with per-hub delays (higher for H12)

Suggested tests in your app:
1) Load all four files (order doesn't matter).
2) Build order-invariant features: per-hub mean delay, dwell/utilization z-scores, pairwise hub delay correlation, route-hub counts, MI between weather/outage and delays.
3) Run Heptapod inference (K=5 permutations). Expected root cause: Hub H12; impact ring likely H07/H03/H19 analogs (here: H01/H02/H19 due to routes via H12).
4) Compare with a time-ordered baseline; verify Heptapod remains stable when re-shuffled.
