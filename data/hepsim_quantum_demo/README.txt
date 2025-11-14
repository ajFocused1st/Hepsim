Hepsim Quantum Demo Dataset
Purpose: Test order-invariant inference on simulated quantum errors with a planted cross-talk fault.

Files
- qubits.csv      : Per-qubit properties (T1, T2, readout fidelity, idle error %%).
- couplings.csv   : Undirected coupling edges with CX error estimates (%%).
- circuits.csv    : 20 circuits (depth, shots, uses_q2_q5 flag).
- signals.csv     : Time series of 1Q error %% per (circuit, qubit) over 30 days.
- events.csv      : Unordered fragments (cal shifts, frequency drifts, planted cx_asymmetry_alert on q2 & q5).
- ground_truth.json : {root_fault: crosstalk_q2_q5, impact_ring: [q1,q3,q4,q6]}.

Planted scenario
- When circuits include the pair (q2,q5), 1Q error rates on q2/q5 rise with time; neighbors (q1,q3,q4,q6) show milder co-movement.
- Intended Hepsim outcome: root hub ~ {q2,q5} or the edge (q2,q5); impact ring should include neighbors.
- Recommended action: avoid CX(2,5) routing (use alternative path), recalibrate cross-resonance, or apply dynamical decoupling.
