#!/usr/bin/env python3
"""
Heptapod (Quantum Non-Linear Semantic Inference Model) concept demo.
The script entangles a small register, scrambles observed data, and shows
that global semantic structure (Z-expectations and correlations) can be
reconstructed non-locally—mirroring Heptapod reasoning.
"""

# Example:
# python heptapod_concept_sim.py --qubits 3 --shots 4096 --seed 42

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_histogram
from qiskit_aer import AerSimulator


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments so researchers can tweak register size and fidelity."""
    parser = argparse.ArgumentParser(
        description="Simulate Heptapod non-linear semantic reconstruction on a small quantum register."
    )
    parser.add_argument("--qubits", type=int, default=3, help="Number of qubits (3 or 4).")
    parser.add_argument("--shots", type=int, default=4096, help="Number of measurement shots.")
    parser.add_argument("--seed", type=int, default=None, help="Seed for simulator and scrambling.")
    return parser.parse_args()


def build_heptapod_circuit(num_qubits: int) -> QuantumCircuit:
    """Create an entangled circuit that encodes shared context across all qubits."""
    circuit = QuantumCircuit(num_qubits, num_qubits)
    for idx in range(num_qubits):
        theta = (idx + 1) * np.pi / (num_qubits + 1)
        circuit.ry(theta, idx)
    for control in range(num_qubits - 1):
        circuit.cx(control, control + 1)
    if num_qubits > 2:
        circuit.cx(num_qubits - 1, 0)
    circuit.barrier()
    for idx in range(num_qubits):
        circuit.measure(idx, idx)
    return circuit


def simulate_counts(circuit: QuantumCircuit, shots: int, seed: int | None) -> Dict[str, int]:
    """Run the circuit on AerSimulator to obtain raw counts."""
    simulator = AerSimulator(seed_simulator=seed, shots=shots)
    compiled = transpile(circuit, simulator)
    result = simulator.run(compiled, shots=shots).result()
    return result.get_counts()


def compute_statevector(circuit: QuantumCircuit) -> Statevector:
    """Recover the coherent statevector before measurement."""
    logical_circuit = circuit.remove_final_measurements(inplace=False)
    return Statevector.from_instruction(logical_circuit)


def _little_endian_bits(bitstring: str, num_qubits: int) -> str:
    """Convert measurement bitstring into little-endian order aligned to qubit indices."""
    return bitstring.zfill(num_qubits)[::-1]


def normalize_counts(counts: Dict[str, int]) -> Dict[str, float]:
    """Normalize raw counts into probabilities."""
    total = sum(counts.values()) or 1
    return {state: value / total for state, value in counts.items()}


def compute_z_expectations(probabilities: Dict[str, float], num_qubits: int) -> List[float]:
    """Compute ⟨Z_i⟩ for every qubit from probability data."""
    expectations: List[float] = []
    for qubit in range(num_qubits):
        value = 0.0
        for bitstring, prob in probabilities.items():
            bits = _little_endian_bits(bitstring, num_qubits)
            z = 1.0 if bits[qubit] == "0" else -1.0
            value += z * prob
        expectations.append(value)
    return expectations


def compute_pairwise_correlations(
    probabilities: Dict[str, float],
    num_qubits: int,
    z_expectations: List[float],
) -> Dict[Tuple[int, int], float]:
    """Compute C_ij = ⟨Z_i Z_j⟩ − ⟨Z_i⟩⟨Z_j⟩ for all pairs."""
    correlations: Dict[Tuple[int, int], float] = {}
    for i in range(num_qubits):
        for j in range(i + 1, num_qubits):
            zz_value = 0.0
            for bitstring, prob in probabilities.items():
                bits = _little_endian_bits(bitstring, num_qubits)
                zi = 1.0 if bits[i] == "0" else -1.0
                zj = 1.0 if bits[j] == "0" else -1.0
                zz_value += zi * zj * prob
            correlations[(i, j)] = zz_value - z_expectations[i] * z_expectations[j]
    return correlations


def build_correlation_matrix(num_qubits: int, correlations: Dict[Tuple[int, int], float]) -> np.ndarray:
    """Convert pairwise correlations into a symmetric matrix for visualization."""
    matrix = np.eye(num_qubits)
    for (i, j), value in correlations.items():
        matrix[i, j] = value
        matrix[j, i] = value
    return matrix


def scramble_probability_data(
    probabilities: Dict[str, float], seed: int | None
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]], Dict[str, float]]:
    """Shuffle observation order to mimic Heptapod-style non-sequential perception."""
    ordered = sorted(probabilities.items())
    scrambled = ordered.copy()
    rng = random.Random(seed)
    rng.shuffle(scrambled)
    reconstructed = {state: prob for state, prob in scrambled}
    return ordered, scrambled, reconstructed


def report_probability_streams(
    ordered: List[Tuple[str, float]],
    scrambled: List[Tuple[str, float]],
) -> None:
    """Print ordered versus scrambled observation streams."""
    print("Ordered observation stream (human baseline):")
    for bitstring, prob in ordered:
        print(f"  {bitstring}: {prob:.4f}")
    print("\nScrambled observation stream (Heptapod timeline):")
    for bitstring, prob in scrambled:
        print(f"  {bitstring}: {prob:.4f}")


def print_reconstruction_quality(original: Dict[str, float], reconstructed: Dict[str, float]) -> None:
    """Show that re-aggregation of scrambled data perfectly rebuilds the distribution."""
    keys = set(original) | set(reconstructed)
    max_delta = max(abs(original.get(key, 0.0) - reconstructed.get(key, 0.0)) for key in keys)
    print(f"\nMax reconstruction deviation after scrambling: {max_delta:.4e}")


def report_expectations(label: str, values: List[float]) -> None:
    """Print Z-expectations with clear labeling."""
    print(f"\n{label}:")
    for idx, value in enumerate(values):
        print(f"  Z{idx}: {value:+.4f}")


def report_correlations(label: str, correlations: Dict[Tuple[int, int], float]) -> None:
    """Print ZZ correlations sorted by qubit index."""
    print(f"\n{label}:")
    for (i, j), value in sorted(correlations.items()):
        print(f"  C_{i}{j}: {value:+.4f}")


def report_statevector(statevector: Statevector, num_qubits: int, top_k: int = 6) -> None:
    """Highlight dominant coherent amplitudes to link measurements back to the full state."""
    amplitudes = statevector.data
    components: List[Tuple[float, str, complex]] = []
    for idx, amplitude in enumerate(amplitudes):
        prob = abs(amplitude) ** 2
        if prob < 1e-6:
            continue
        bitstring = format(idx, f"0{num_qubits}b")
        components.append((prob, bitstring, amplitude))
    components.sort(reverse=True, key=lambda item: item[0])
    print("\nDominant coherent amplitudes (statevector view):")
    if not components:
        print("  (no significant amplitudes)")
        return
    for prob, bitstring, amplitude in components[:top_k]:
        print(
            f"  |{bitstring}>: amp={amplitude.real:+.4f}{amplitude.imag:+.4f}i  "
            f"prob={prob:.4f}  phase={np.angle(amplitude):+.3f} rad"
        )


def plot_circuit_diagram(circuit: QuantumCircuit, output_dir: Path) -> plt.Figure:
    """Draw and save the circuit diagram."""
    fig = circuit.draw(output="mpl")
    path = output_dir / "heptapod_circuit.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved circuit diagram to {path}")
    return fig


def plot_probability_histogram(
    probabilities: Dict[str, float],
    output_dir: Path,
    shots: int,
) -> plt.Figure:
    """Plot normalized measurement probabilities."""
    fig = plot_histogram(probabilities, title=f"Measurement probabilities ({shots} shots)", figsize=(6, 4))
    path = output_dir / "heptapod_histogram.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved histogram to {path}")
    return fig


def plot_correlation_heatmap(matrix: np.ndarray, output_dir: Path) -> plt.Figure:
    """Visualize pairwise correlations as a heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_title("Pairwise ZZ correlation matrix")
    ax.set_xlabel("Qubit index")
    ax.set_ylabel("Qubit index")
    ax.set_xticks(range(matrix.shape[0]))
    ax.set_yticks(range(matrix.shape[0]))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="C_ij")
    path = output_dir / "heptapod_correlations.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved correlation heatmap to {path}")
    return fig


def show_and_close_figures(figures: List[plt.Figure]) -> None:
    """Display interactive figures and close them afterward."""
    if not figures:
        return
    plt.show()
    for fig in figures:
        plt.close(fig)


def main() -> None:
    """Entrypoint that wires the entire Heptapod-inspired workflow together."""
    args = parse_args()
    num_qubits = args.qubits
    if not 3 <= num_qubits <= 4:
        raise SystemExit("For clarity, please choose 3 or 4 qubits.")
    if args.shots <= 0:
        raise SystemExit("Number of shots must be positive.")

    output_dir = Path("heptapod_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    circuit = build_heptapod_circuit(num_qubits)
    counts = simulate_counts(circuit, args.shots, args.seed)
    probabilities = normalize_counts(counts)

    ordered_data, scrambled_data, reconstructed_probs = scramble_probability_data(probabilities, args.seed)
    z_expectations = compute_z_expectations(probabilities, num_qubits)
    correlations = compute_pairwise_correlations(probabilities, num_qubits, z_expectations)

    z_expectations_recon = compute_z_expectations(reconstructed_probs, num_qubits)
    correlations_recon = compute_pairwise_correlations(reconstructed_probs, num_qubits, z_expectations_recon)
    correlation_matrix = build_correlation_matrix(num_qubits, correlations)
    statevector = compute_statevector(circuit)

    report_probability_streams(ordered_data, scrambled_data)
    print_reconstruction_quality(probabilities, reconstructed_probs)
    report_expectations("Direct Z expectations", z_expectations)
    report_expectations("Reconstructed Z expectations", z_expectations_recon)
    report_correlations("Pairwise ZZ correlations", correlations)
    report_correlations("Reconstructed pairwise ZZ correlations", correlations_recon)
    report_statevector(statevector, num_qubits)

    figures: List[plt.Figure] = []
    figures.append(plot_circuit_diagram(circuit, output_dir))
    figures.append(plot_probability_histogram(probabilities, output_dir, args.shots))
    figures.append(plot_correlation_heatmap(correlation_matrix, output_dir))

    show_and_close_figures(figures)


if __name__ == "__main__":
    main()
