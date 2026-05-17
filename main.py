from src.QuEC.utils.RepetitionCode import *
import numpy as np



if __name__ == "__main__":
    print(50*"=")
    print("section-1: create single qubit input state")
    print(50*"=")

    alpha = 1/np.sqrt(2)
    beta = 1/np.sqrt(2)
    logical_state = create_single_qubit_state(alpha, beta)
    print_statevector(logical_state, label="logical input |psi> = |+>")

    print(50*"=")
    print("section-2: create single qubit input state")
    print(50*"=")
    print("*"*50, "function-1: BIT FLIP", "*"*50)
    print(build_3qubit_bitflip_encoder())
    print("*"*50, "function-2", "*"*50)
    print(build_3qubit_bitflip_decoder())
    print("*"*50, "function-3", "*"*50)
    print(build_3qubit_bitflip_syndrome_circuit())
    print("*"*50, "function-4", "*"*50)
    print(bitflip_correction_from_syndrome("10"))
    print("*"*50, "function-5", "*"*50)
    print(build_3qubit_bitflip_corrector(0))
    print("*"*50, "function-6 : PHASE FLIP", "*"*50)
    print(build_3qubit_phaseflip_encoder())
    print("*"*50, "function-7", "*"*50)
    print(build_3qubit_phaseflip_decoder())
    print("*"*50, "function-8", "*"*50)
    print(build_3qubit_phaseflip_corrector(0))
    print("*"*50, "function-9 : PAULI Utilities", "*"*50)
    print(apply_pauli_error(
        build_3qubit_bitflip_encoder(),
        "X",
        1
    ))
    print("*"*50, "function-10", "*"*50)
    print(decompose_single_qubit_operator_in_pauli_basis(np.array([[0, -1j], [1j, 0]], dtype=complex)))
    print("*"*50, "function-11 : SHOR 9-qubit code", "*"*50)
    print(build_shor_9qubit_encoder())
    print("*"*50, "function-12", "*"*50)
    print(build_shor_9qubit_decoder())
    print("*"*50, "function-14", "*"*50)
    print(build_shor_demo_circuit())