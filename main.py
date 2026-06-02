from src.QuEC.utils.RepetitionCode import *
import numpy as np

from qiskit import QuantumCircuit


# ============================================================
# Cell 2: Hands-on implementation / showcase
# ============================================================

if __name__ == "__main__":

    print(50*"=")
    print("Demo 1: Create a single-qubit logical input state")
    print(50*"=")

    alpha = 1 / np.sqrt(2)
    beta = 1 / np.sqrt(2)

    logical_state = create_single_qubit_state(alpha, beta)
    print_statevector(logical_state, label="Logical input |psi> = |+>")


    print(50*"=")
    print("Demo 2: 3-qubit bit-flip encoding")
    print(50*"=")

    prep_3 = prepare_logical_input_circuit(alpha, beta, num_qubits=3)
    encoder_3 = build_3qubit_bitflip_encoder()

    bitflip_encoded_circuit = QuantumCircuit(3)
    bitflip_encoded_circuit.compose(prep_3, inplace=True)
    bitflip_encoded_circuit.compose(encoder_3, inplace=True)

    encoded_state = simulate_statevector(bitflip_encoded_circuit)

    draw_circuit_text(
        bitflip_encoded_circuit,
        title="3-qubit bit-flip encoding circuit",
    )

    print_statevector(
        encoded_state,
        label="Encoded state alpha|000> + beta|111>",
    )


    print(50*"=")
    print("Demo 3: 3-qubit bit-flip error + manual correction")
    print(50*"=")

    error_qubit = 1

    correction_circuit = QuantumCircuit(3)
    correction_circuit.compose(
        prepare_logical_input_circuit(alpha, beta, num_qubits=3),
        inplace=True,
    )
    correction_circuit.compose(
        build_3qubit_bitflip_corrector(error_qubit=error_qubit),
        inplace=True,
    )

    corrected_state = simulate_statevector(correction_circuit)

    draw_circuit_text(
        correction_circuit,
        title=f"3-qubit bit-flip correction circuit with X error on q{error_qubit}",
    )

    print_statevector(
        corrected_state,
        label=f"Final state after X error on q{error_qubit} and correction",
    )


    print(50*"=")
    print("Demo 4: 3-qubit bit-flip syndrome table")
    print(50*"=")

    syndromes = ["00", "10", "11", "01"]

    for syndrome in syndromes:
        correction = bitflip_correction_from_syndrome(syndrome)

        if correction is None:
            print(f"Syndrome {syndrome} -> no correction needed")
        else:
            print(f"Syndrome {syndrome} -> apply X correction on q{correction}")


    print(50*"=")
    print("Demo 5: Draw syndrome extraction circuits")
    print(50*"=")

    for error in [None, 0, 1, 2]:
        syndrome_circuit = build_3qubit_bitflip_syndrome_circuit(
            error_qubit=error,
        )

        if error is None:
            title = "Syndrome circuit with no X error"
        else:
            title = f"Syndrome circuit with X error on q{error}"

        draw_circuit_text(
            syndrome_circuit,
            title=title,
        )


    print(50*"=")
    print("Demo 6: 3-qubit phase-flip correction")
    print(50*"=")

    phase_error_qubit = 2

    phase_correction_circuit = QuantumCircuit(3)
    phase_correction_circuit.compose(
        prepare_logical_input_circuit(alpha, beta, num_qubits=3),
        inplace=True,
    )
    phase_correction_circuit.compose(
        build_3qubit_phaseflip_corrector(error_qubit=phase_error_qubit),
        inplace=True,
    )

    phase_corrected_state = simulate_statevector(phase_correction_circuit)

    draw_circuit_text(
        phase_correction_circuit,
        title=f"3-qubit phase-flip correction circuit with Z error on q{phase_error_qubit}",
    )

    print_statevector(
        phase_corrected_state,
        label=f"Final state after Z error on q{phase_error_qubit} and correction",
    )


    print(50*"=")
    print("Demo 7: Pauli decomposition of a single-qubit unitary")
    print(50*"=")

    # Example: Hadamard gate
    H = np.array(
        [
            [1, 1],
            [1, -1],
        ],
        dtype=complex,
    ) / np.sqrt(2)

    coefficients = decompose_single_qubit_operator_in_pauli_basis(H)

    print("\nHadamard decomposition in Pauli basis:")
    for pauli_label, coefficient in coefficients.items():
        print(f"{pauli_label}: {np.round(coefficient, 4)}")


    print(50*"=")
    print("Demo 8: 9-qubit Shor encoding")
    print(50*"=")

    shor_prep = build_full_shor_state_preparation(alpha, beta)
    shor_encoded_state = simulate_statevector(shor_prep)

    draw_circuit_text(
        shor_prep,
        title="9-qubit Shor state preparation circuit",
    )

    print_statevector(
        shor_encoded_state,
        label="Encoded 9-qubit Shor state for logical |+>",
        show_only_nonzero=True,
    )


    print(50*"=")
    print("Demo 9: Simple Shor circuit with inserted Pauli error")
    print(50*"=")

    shor_error_qubit = 4
    shor_pauli_error = "Z"

    shor_demo = QuantumCircuit(9)
    shor_demo.compose(
        prepare_logical_input_circuit(alpha, beta, num_qubits=9),
        inplace=True,
    )
    shor_demo.compose(
        build_shor_demo_circuit(
            error_qubit=shor_error_qubit,
            pauli_error=shor_pauli_error,
            decode=True,
        ),
        inplace=True,
    )

    final_shor_state = simulate_statevector(shor_demo)

    draw_circuit_text(
        shor_demo,
        title=f"Shor encode + {shor_pauli_error} error on q{shor_error_qubit} + decode",
    )

    print_statevector(
        final_shor_state,
        label=f"Final state after Shor encode + {shor_pauli_error} error on q{shor_error_qubit} + decode",
        show_only_nonzero=True,
    )


    print(50*"=")
    print("Demo 10: Shor success probability")
    print(50*"=")

    error_probabilities = [0.001, 0.005, 0.01, 0.02, 0.03, 0.04]

    print("\np       unencoded       Shor encoded       Shor helps?")
    print("--------------------------------------------------------")

    for p in error_probabilities:
        p_unencoded = unencoded_success_probability(p)
        p_shor = shor_success_probability_single_qubit_pauli_noise(p)
        helps = does_shor_code_help(p)

        print(
            f"{p:<7} {p_unencoded:<15.6f} {p_shor:<18.6f} {helps}"
        )


    print(50*"=")
    print("Demo 11: Visualize and save circuits for README.md")
    print(50*"=")

    figures_dir = "figures"

    readme_lines = []
    readme_lines.append("## Circuit visualizations\n")


    # ------------------------------------------------------------
    # Circuit 1: 3-qubit bit-flip encoder
    # ------------------------------------------------------------
    bitflip_encoder = build_3qubit_bitflip_encoder()

    bitflip_encoder_path = save_and_display_circuit_png(
        circuit=bitflip_encoder,
        filename="01_3qubit_bitflip_encoder.png",
        output_dir=figures_dir,
        title="3-qubit bit-flip encoder",
        fold=-1,
        scale=0.9,
    )

    readme_lines.append("### 3-qubit bit-flip encoder\n")
    readme_lines.append(
        generate_readme_image_markdown(
            bitflip_encoder_path,
            "3-qubit bit-flip encoder",
        )
    )
    readme_lines.append("\n")


    # ------------------------------------------------------------
    # Circuit 2: 3-qubit bit-flip syndrome circuit
    # ------------------------------------------------------------
    bitflip_syndrome = build_3qubit_bitflip_syndrome_circuit(
        error_qubit=1,
    )

    bitflip_syndrome_path = save_and_display_circuit_png(
        circuit=bitflip_syndrome,
        filename="02_3qubit_bitflip_syndrome_error_q1.png",
        output_dir=figures_dir,
        title="3-qubit bit-flip syndrome circuit with X error on q1",
        fold=-1,
        scale=0.8,
    )

    readme_lines.append("### 3-qubit bit-flip syndrome circuit\n")
    readme_lines.append(
        generate_readme_image_markdown(
            bitflip_syndrome_path,
            "3-qubit bit-flip syndrome circuit",
        )
    )
    readme_lines.append("\n")


    # ------------------------------------------------------------
    # Circuit 3: 3-qubit bit-flip correction demo
    # ------------------------------------------------------------
    bitflip_corrector = build_3qubit_bitflip_corrector(
        error_qubit=1,
    )

    bitflip_corrector_path = save_and_display_circuit_png(
        circuit=bitflip_corrector,
        filename="03_3qubit_bitflip_correction.png",
        output_dir=figures_dir,
        title="3-qubit bit-flip correction circuit",
        fold=-1,
        scale=0.8,
    )

    readme_lines.append("### 3-qubit bit-flip correction\n")
    readme_lines.append(
        generate_readme_image_markdown(
            bitflip_corrector_path,
            "3-qubit bit-flip correction circuit",
        )
    )
    readme_lines.append("\n")


    # ------------------------------------------------------------
    # Circuit 4: 3-qubit phase-flip encoder
    # ------------------------------------------------------------
    phaseflip_encoder = build_3qubit_phaseflip_encoder()

    phaseflip_encoder_path = save_and_display_circuit_png(
        circuit=phaseflip_encoder,
        filename="04_3qubit_phaseflip_encoder.png",
        output_dir=figures_dir,
        title="3-qubit phase-flip encoder",
        fold=-1,
        scale=0.9,
    )

    readme_lines.append("### 3-qubit phase-flip encoder\n")
    readme_lines.append(
        generate_readme_image_markdown(
            phaseflip_encoder_path,
            "3-qubit phase-flip encoder",
        )
    )
    readme_lines.append("\n")


    # ------------------------------------------------------------
    # Circuit 5: 3-qubit phase-flip correction demo
    # ------------------------------------------------------------
    phaseflip_corrector = build_3qubit_phaseflip_corrector(
        error_qubit=2,
    )

    phaseflip_corrector_path = save_and_display_circuit_png(
        circuit=phaseflip_corrector,
        filename="05_3qubit_phaseflip_correction.png",
        output_dir=figures_dir,
        title="3-qubit phase-flip correction circuit",
        fold=-1,
        scale=0.8,
    )

    readme_lines.append("### 3-qubit phase-flip correction\n")
    readme_lines.append(
        generate_readme_image_markdown(
            phaseflip_corrector_path,
            "3-qubit phase-flip correction circuit",
        )
    )
    readme_lines.append("\n")


    # ------------------------------------------------------------
    # Circuit 6: 9-qubit Shor encoder
    # ------------------------------------------------------------
    shor_encoder = build_shor_9qubit_encoder()

    shor_encoder_path = save_and_display_circuit_png(
        circuit=shor_encoder,
        filename="06_shor_9qubit_encoder.png",
        output_dir=figures_dir,
        title="9-qubit Shor encoder",
        fold=-1,
        scale=0.65,
    )

    readme_lines.append("### 9-qubit Shor encoder\n")
    readme_lines.append(
        generate_readme_image_markdown(
            shor_encoder_path,
            "9-qubit Shor encoder",
        )
    )
    readme_lines.append("\n")


    # ------------------------------------------------------------
    # Circuit 7: Shor demo with one Pauli error
    # ------------------------------------------------------------
    shor_demo_visual = build_shor_demo_circuit(
        error_qubit=4,
        pauli_error="Z",
        decode=True,
    )

    shor_demo_path = save_and_display_circuit_png(
        circuit=shor_demo_visual,
        filename="07_shor_demo_z_error_q4_decode.png",
        output_dir=figures_dir,
        title="Shor code demo with Z error on q4 and decoding",
        fold=-1,
        scale=0.55,
    )

    readme_lines.append("### Shor code demo with Pauli error\n")
    readme_lines.append(
        generate_readme_image_markdown(
            shor_demo_path,
            "Shor code demo with Z error on q4",
        )
    )
    readme_lines.append("\n")


    print(50*"=")
    print("README.md image block")
    print(50*"=")

    readme_block = "\n".join(readme_lines)
    print(readme_block)

    print("\nAll README-ready circuit images were saved in the figures/ folder.")
