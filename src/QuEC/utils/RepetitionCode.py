from __future__ import annotations
from typing import Dict, Optional, Tuple, Union
import numpy as np

from pathlib import Path
from IPython.display import display, Image

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import (Statevector, DensityMatrix, Operator, state_fidelity,)
np.set_printoptions(precision=3, suppress=True)


# ================= SECTION-1: Basic Utilities ================

def normalize_amplitudes(alpha: complex, beta: complex) -> Tuple[complex, complex]:
    """
    Normalize two amplitudes alpha and beta
    A single qubit pure state is written as |psi> = alpha |psi> + beta |psi>
    the normaLIzation condition is, |alpha|^2 + |beta|^2 = 1

    :param alpha: amplitude of |0>
    :param beta: amplitude of |1>
    :return: normalized amplitude (alpha, beta)
    ValueError: if both alpha and beta are 0
    """
    norm = np.sqrt(abs(alpha) ** 2 + abs(beta) ** 2)
    if np.isclose(norm, 0):
        raise ValueError("Both amplitude cannot be 0")
    return alpha / norm, beta / norm

def create_single_qubit_state(alpha: complex, beta: complex) -> Statevector:
    """
    create a normalized single-qubit statevector
    :param alpha: Amplitude of |0>
    :param beta: amplitude of |1>
    :return: statevector representing alpha |0> + beta |1>
    """
    alpha, beta = normalize_amplitudes(alpha, beta)
    return Statevector([alpha, beta])

def print_statevector(state: Statevector, label: str="State", decimals: int=4, show_only_nonzero: bool=True, tolerance:float=1e-10)->None:
    """
    Print a statevector in a readable computational-basis form
    :param state: Qiskit statevector object
    :param label: name shown before printing
    :param decimals: number of decimal places
    :param show_only_nonzero: it true, print only amplitudes whose magnitude is larger than tolerance
    :param tolerance: numerical constraint
    :return: just print statevector
    """
    num_qubits = int(np.log2(len(state.data)))
    print(f"\n{label}:")
    for index, amplitude in enumerate(state.data):
        if show_only_nonzero and np.isclose(amplitude, 0, atol=tolerance):
            continue

        basis = format(index, f"0{num_qubits}b")
        amp = np.round(amplitude, decimals)
        print(f"|{basis}> : {amp}")

def fidelity_between_states(state_a: Union[Statevector, DensityMatrix], state_b: Union[Statevector, DensityMatrix])->float:
    """
    compute fidelity between two quantum states
    :param state_a: first quantum ste/density matrix
    :param state_b: second quantum ste/density matrix
    :return: fidelity value between 0 and 1
    """
    return float(state_fidelity(state_a, state_b))

# ================= SECTION-2: 3 qubit bit-flip repetition code ================

def build_3qubit_bitflip_encoder()->QuantumCircuit:
    """
    build encoder circuit for the 3 qubit bit flip repetition code
    :return: 3 qubit encoder circuit
    NOTE: encoding: alpha|0> + beta|1> --> alpha |000> + beta |111>
          qubit convention: q[0] : original data qubit
                            q[1] : first encoding qubit
                            q[2] : second encoding qubit
    """
    qc = QuantumCircuit(3, name="3-qubit bit flip encoder")
    qc.cx(0, 1)
    qc.cx(0, 2)
    return qc

def build_3qubit_bitflip_decoder()->QuantumCircuit:
    """
    build decoder circuit for the 3 qubit bit flip repetition code
    since the CNOT gate is its own incerse, this decoder reverses the encoder
    :return: 3 qubit decoder circuit
    """
    qc = QuantumCircuit(3, name="3 qubit bit flip decoder")
    qc.cx(0, 2)
    qc.cx(0, 1)
    return qc

def build_3qubit_bitflip_syndrome_circuit(error_qubit: Optional[int]=None)->QuantumCircuit:
    """
    build 3 qubit syndrome extraction circuit
    :param error_qubit: physical qubit where X error is applied; allowed values 0,1,2 or None
    :return: circuit with 5 qubits and 2 classical bits
    NOTE: The circuit:
          1. encodes q[0] into three physical qubits
          2. optionally applies an X error
          3. uses two syndrome ancillas to detect the error location
          Convention:
          we measure: s0 = q0 XOR q1
                      s1 = q1 XOR q2
          therefore, syndrome 00 -> no error
                     syndrome 10 -> X error on q0
                     syndrome 11 -> X error on q1
                     syndrome 01 -> X error on q2
    """
    if error_qubit is not None and error_qubit not in [0, 1, 2]:
        raise ValueError("error_qubit must be 0,1,2 or None")
    data = QuantumRegister(3, "data")
    anc = QuantumRegister(2, "syn")
    classical = ClassicalRegister(2, "c")
    qc = QuantumCircuit(data, anc, classical)

    # Encode alpha |0> + beta |1> into alpha |000> + beta |111>
    qc.cx(data[0], data[1])
    qc.cx(data[0], data[2])
    qc.barrier()

    # Optional X error
    if error_qubit is not None:
        qc.x(data[error_qubit])
    qc.barrier()

    # syndrome bit s0 = q0 XOR q1
    qc.cx(data[0], anc[0])
    qc.cx(data[1], anc[0])

    # syndrome bit s1 = q1 XOR q2
    qc.cx(data[1], anc[1])
    qc.cx(data[2], anc[1])

    qc.barrier()

    # this ordering makes the displayed classical bitstring look like s0s1
    qc.measure(anc[0], classical[1])
    qc.measure(anc[1], classical[0])

    return qc

def bitflip_correction_from_syndrome(syndrome: str) -> Optional[int]:
    """
    return which qubit should be corrected for a 3 bit bit flip code
    :param syndrome: string "00", "01", "10", "11
    :return: int/None; qubit index to correct with X, None means no correction is needed
    ValueError: if syndrome is not recognized
    """
    syndrome_table: Dict[str, Optional[int]] = {
        "00": "None",
        "01": "2",
        "10": "0",
        "11": "1",
    }
    if syndrome not in syndrome_table:
        raise ValueError("Invalid syndromw: use either of the 00,01,10 or 11")
    return syndrome_table[syndrome]

def build_3qubit_bitflip_corrector(error_qubit: Optional[int] = None,)-> QuantumCircuit:
    """
    build a complete 3 qubit bit flip corrrection demo circuit
    :param error_qubit: int/None; qubit where X erroe is inserted, if None, no error is applied
    :return: quantum circuit; circuit that encodes, applies error, corrects, and decodes
    ValueError: if error_qubit is not recognized
    NOTE: this circuit is useful for statevector demonstration because it applied the correction manually based on the known inserted error
    """
    if error_qubit is not None and error_qubit not in [0, 1, 2]:
        raise ValueError("error_qubit must be 0,1,2 or None")
    qc = QuantumCircuit(3, name="3-qubit bit flip correction demo")

    # Encode
    qc.compose(build_3qubit_bitflip_encoder(), inplace=True)
    qc.barrier()

    # Insert X error
    if error_qubit is not None:
        qc.x(error_qubit)
    qc.barrier()

    # Manually correct known X error
    if error_qubit is not None:
        qc.x(error_qubit)
    qc.barrier()

    qc.compose(build_3qubit_bitflip_decoder(), inplace=True)

    return qc

# =============== SECTION-3: 3 qubit phase flip code ===========================

def build_3qubit_phaseflip_encoder()->QuantumCircuit:
    """
    Build encoder circuit for the 3qubit phase flip code
    :return: 3 qubit phase flip encoder circuit
    NOTE: the bit flip code protects against X errors.
          to protect against Z errors, we need in the Hadamard basis
          |0> -> |+++>
          |1> -> |--->
    therefore: alpha |0> + beta |1> --> alpha |+++> + beta |--->
    """
    qc = QuantumCircuit(3, name="3-qubit phase flip encoder demo")
    # first create repetition code structure
    qc.cx(0, 1)
    qc.cx(0, 2)

    # move from computational basis to hadamard basis
    qc.h(0)
    qc.h(1)
    qc.h(2)
    return qc

def build_3qubit_phaseflip_decoder()->QuantumCircuit:
    """
    build decoder circuit for the 3qubit phase flip code
    :return: 3 qubit phase flip decoder circuit
    """
    qc = QuantumCircuit(3, name="3-qubit phase flip decoder")
    # undo hadamard basis encoding
    qc.h(0)
    qc.h(1)
    qc.h(2)

    # undo repetition encoding
    qc.cx(0, 2)
    qc.cx(0, 1)

    return qc

def build_3qubit_phaseflip_corrector(error_qubit: Optional[int]=None, )->QuantumCircuit:
    """
    build a complete 3qubit phqse flip correction demo circuit
    :param error_qubit: int/None; qubit where Z error inserted, If None, no error is applied
    :return: Circuit that encodes, applies Z error, and corrects and decodes
    ValueError: if error_qubit is not recognized
    """
    if error_qubit is not None and error_qubit not in [0, 1, 2]:
        raise ValueError("error_qubit must be 0,1,2 or None")
    qc = QuantumCircuit(3, name="3 qubit phase flip correction demo")

    # encode
    qc.compose(build_3qubit_phaseflip_encoder(), inplace=True)
    qc.barrier()

    # insert Z error
    if error_qubit is not None:
        qc.z(error_qubit)
    qc.barrier()

    # Manually correct known Z error
    if error_qubit is not None:
        qc.z(error_qubit)
    qc.barrier()

    # decode
    qc.compose(build_3qubit_phaseflip_decoder(), inplace=True)
    return qc

# =============== SECTION-4: pauli error utilities ===========================

def apply_pauli_error(qc: QuantumCircuit, pauli: str, qubit: int,)->QuantumCircuit:
    """
    apply pauli error to a given qubit
    :param qc: input quantum circuit
    :param pauli: one of the "I", "X", "Y", "Z
    :param qubit: qubit index where error is applied
    :return: same circuit object with the pauli error applied
    ValueError: if pauli is not one of the "I", "X", "Y", "Z
    """
    pauli = pauli.upper()
    if pauli == "I":
        pass
    elif pauli == "X":
        qc.x(qubit)
    elif pauli == "Y":
        qc.y(qubit)
    elif pauli == "Z":
        qc.z(qubit)
    else:
        raise ValueError("pauli must be one of the 'I', 'X', 'Y', 'Z'")
    return qc

def decompose_single_qubit_operator_in_pauli_basis(matrix: np.ndarray)->Dict[str, complex]:
    """
    decompose a 2x2 single qubit operator into the pauli basis

    :param matrix: 2X2 complex matrix
    :return: dictionary with keys "I", "X", "Y", "Z
    ValueError: if matrix is not a 2x2 matrix
    NOTE: any 2X2 matrix U can be written as:
          U = alpha I + beta X + gamma Y + delta Z
          the coefficient_p = Tr(P U) / 2
    """
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.shape != (2, 2):
        raise ValueError("matrix must be a 2x2 matrix")
    I = np.array([[1, 0], [0, 1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = {
        "I": I,
        "X": X,
        "Y": Y,
        "Z": Z,
    }
    return {
        label: np.trace(P @ matrix) / 2
        for label, P in paulis.items()
    }

# =============== SECTION-5: 9-qubit shor code ===========================

def build_shor_9qubit_encoder()->QuantumCircuit:
    """
    build the 9 qubit shor code encoder
    :return: 9-qubit Shor encoder circuit
    NOTE: Shor code maps one logical qubit into 9 physical qubits
          logical |0>:
          |0_L> = (1 / sqrt(8)) (X) (|000> + |111>) (X) (|001> + |111>) (X) (|000> + |111>)
          logical |1>:
          |1_L> = (1 / sqrt(8) (X) (|000> - |111>) (X) (|000> - |111>) (X) (|000> - |111>))
          qubit blocks:
          block 0: q0, q1, q2
          block 1: q3, q4, q5
          block 3: q6, a7, q8
    """
    qc = QuantumCircuit(9, name= "shor 9 qubit encoder")
    # Outer phase flip repetition encoding
    qc.cx(0, 3)
    qc.cx(0, 6)

    qc.h(0)
    qc.h(3)
    qc.h(6)

    # inner bit flip repetition encoding for block 0
    qc.cx(0, 1)
    qc.cx(0, 2)
    # inner bit flip repetition encoding for block 1
    qc.cx(3, 4)
    qc.cx(3, 5)
    # inner bit flip repetition encoding for block 2
    qc.cx(6, 7)
    qc.cx(6, 8)

    return qc

def build_shor_9qubit_decoder()->QuantumCircuit:
    """
    build the inverse of the 9 qubit shor encoder
    :return: 9 qubit shor encoder circuit
    """
    encoder = build_shor_9qubit_encoder()
    decoder = encoder.inverse()
    decoder.name = "shor 9 qubit decoder"
    return decoder

def build_shor_demo_circuit(error_qubit: Optional[int]=None, pauli_error: str="I", decode:bool=True)->QuantumCircuit:
    """
    build a simple shor code demonstration circuit

    :param error_qubit: physical qubit index where the error is applied, allowed values 0 to 8 or None
    :param pauli_error: one of "I", "X", "Y", "Z
    :param decode: if True, apply inverse encoder after the error
    :return: QuantumCircuit, shor code circuit
    ValueError: if error_qubit is not recognized

    NOTE: The circuit:
        1. encodes one logical qubit into 9 physical qubits
        2. optionally applies one pauli error
        3. optionally decodes back
        This circuit does not yet perform full syndrome-based shor correction. it is mainly useful for visualizing encoding, error insertion and decoding
    """
    if error_qubit is not None and error_qubit not in range(9):
        raise ValueError("error_qubit must be 0 to 8 or None")
    qc = QuantumCircuit(9, name= "shor 9 qubit code demo")

    # encode
    qc.compose(build_shor_9qubit_encoder(), inplace=True)
    qc.barrier()
    # insert error
    if error_qubit is not None:
        apply_pauli_error(qc, pauli_error, error_qubit)
    qc.barrier()
    # decode
    if decode:
        qc.compose(build_shor_9qubit_decoder(), inplace=True)
    return qc


# =============== SECTION-6: success probability formulas ===========================

def shor_success_probability_single_qubit_pauli_noise(p: float)->float:
    """
    compute success probability of the 9qubit shor code under simple Pauli noise
    :param p: error probability per physical qubit
    :return: success probability
    ValueError: if p is not between 0 and 1

    NOTE: each of the 9 physical qubits independently suffers a pauli error with probability p.
          the shor code corrects any single-qubit pauli error.
          the case should be, no error OR exactly one error
    Formula: p_success = (1-p)^9 + 9p(1-p)^8
    """
    if not 0<=p<=1:
        raise ValueError("p must be between 0 and 1")
    return float((1-p)**9 + 9*p*(1-p)**8)

def unencoded_success_probability(p: float)->float:
    """
    compute success probability of an unencoded single qubit.  if a qubit suffers an error with probability p, then it is unaffected with probability, 1-p.
    :param p: error probability
    :return: success probability without error correction
    """
    if not 0<=p<=1:
        raise ValueError("p must be between 0 and 1")
    return float(1-p)

def does_shor_code_help(p:float)->float:
    """
    check whether the shor code helps under the simple independent pauli noise model
    :param p: error probability per physical qubit
    :return: bool, true if encoded success probabiliy is greater than unencoded succes probability
    """
    return shor_success_probability_single_qubit_pauli_noise(p) > unencoded_success_probability(p)

# =============== SECTION-7: simulation helpers ===========================

def simulate_statevector(circuit:QuantumCircuit, initial_state: Optional[Statevector] = None)->Statevector:
    """
    Simulate a circuit using statevector evolution
    :param circuit: Quantum Circuit to simulate
    :param initial_State: Statevector or None, if None then use |000....0>
    :return: final statevector
    """
    if initial_state is None:
        initial_state = Statevector.from_label("0"*circuit.num_qubits)
    return initial_state.evolve(circuit)

def prepare_logical_input_circuit(alpha:complex, beta:complex, num_qubits:int)->QuantumCircuit:
    """
     create a circuit that prepares alpha|0> + beta|1> on qubit 0, other qubits remain in |0>
    :param alpha: amplitude of |0>
    :param beta: amplitude of |1>
    :param num_qubits: total number of qubits in teh circuit
    :return: state-preparation circuit
    """
    alpha, beta = normalize_amplitudes(alpha, beta)
    qc = QuantumCircuit(num_qubits, name= "logical input")
    qc.initialize([alpha, beta], 0)
    return qc

def build_full_shor_state_preparation(alpha:complex, beta:complex)->QuantumCircuit:
    """
    prepare alpha|0_L> + beta|1_L> using the 9 qubit shor encoder
    :param alpha: Logical |0> amplitude
    :param beta: Logical |1> amplitude
    :return: ciccuit that prepares the encoded shor code
    """
    qc = QuantumCircuit(9, name="prepare encoded shor state")
    alpha, beta = normalize_amplitudes(alpha, beta)
    qc.initialize([alpha, beta], 0)
    qc.compose(build_shor_9qubit_encoder(), inplace=True)
    return qc

# =============== SECTION-8: circuit visualization helpers ===========================

def draw_circuit_text(circuit:QuantumCircuit, title:Optional[str]=None)->None:
    """
    print a qunatum circuit using qiskit's text drawer. This is usefuk when working in terminals or when you want a quick lightweight visualization
    :param circuit: circuit to draw
    :param title: optional title
    :return: none
    """
    if title is not None:
        print(f"\n{title}")
        print("-"*len(title))
    print(circuit.draw(output="text"))

def draw_circuit_mpl(circuit:QuantumCircuit, title:Optional[str]=None, fold: int=-1, scale:float=0.8):
    """
    draw a qunatum circuit using qiskit's matplotlib drawer. This is useful inside jupyter notebooks because it creates a clean visual circuit diagramn
    :param circuit: circuit to visualize
    :param title: optional title printed above the circuit
    :param fold: controls circuit line wrapping, use -1 to avoid folding
    :param scale: scale factor for the circuit drawign
    :return: matplotlib figure object
    """
    if title is not None:
        print(f"\n{title}")
        print("-" * len(title))
    fig = circuit.draw(output="mpl", fold=fold, scale=scale)
    display(fig)
    return fig

def save_circuit_png(circuit:QuantumCircuit, filename:str, output_dir: str="figures", fold=-1, scale:float=0.8)->Path:
    """
    save a quantum circuit as png, helpfulc especially for github readme.md files
    :param circuit:
    :param filename:
    :param output_dir:
    :param fold:
    :param scale:
    :return:
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if not filename.endswith(".png"):
        filename += ".png"
    file_path = output_path / filename
    circuit.draw(output="mpl", filename=str(file_path), fold=fold, scale=scale)

    print(f"Saved circuit image to: {file_path}")

    return file_path

def save_and_display_circuit_png(circuit: QuantumCircuit,filename: str,output_dir: str = "figures",title: Optional[str] = None,fold: int = -1,scale: float = 0.8) -> Path:
    if title is not None:
        print(f"\n{title}")
        print("-" * len(title))
    file_path = save_circuit_png(circuit=circuit,filename=filename,output_dir=output_dir,fold=fold,scale=scale)
    display(Image(filename=str(file_path)))
    return file_path

def generate_readme_image_markdown(image_path: Union[str, Path],alt_text: str) -> str:
    image_path = Path(image_path).as_posix()
    return f"![{alt_text}]({image_path})"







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