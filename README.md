# QEC

This project is a small hands-on Quantum Error Correction project built with Qiskit.

The goal is to keep the code easy to read while showing the basic ideas behind repetition codes, phase-flip protection, Pauli errors, and the 9-qubit Shor code.


## What this project contains

- Create and print single-qubit logical input states
- Build 3-qubit bit-flip encoder and decoder circuits
- Build syndrome extraction circuits for the 3-qubit bit-flip code
- Demonstrate manual bit-flip and phase-flip correction
- Decompose a single-qubit operator in the Pauli basis
- Build and simulate a 9-qubit Shor code encoder
- Save circuit diagrams as PNG images for documentation


## Project architecture

```text
QEC/
+-- main.py
+-- requirements.txt
+-- README.md
+-- figures/
|   +-- 01_3qubit_bitflip_encoder.png
|   +-- 02_3qubit_bitflip_syndrome_error_q1.png
|   +-- 03_3qubit_bitflip_correction.png
|   +-- 04_3qubit_phaseflip_encoder.png
|   +-- 05_3qubit_phaseflip_correction.png
|   +-- 06_shor_9qubit_encoder.png
|   +-- 07_shor_demo_z_error_q4_decode.png
+-- research/
|   +-- RepetitionCode.ipynb
+-- src/
    +-- QuEC/
        +-- utils/
            +-- RepetitionCode.py
            +-- qec_plots.py
```


## Main modules

`src/QuEC/utils/RepetitionCode.py`

This is the main QEC utility file. It contains the state utilities, repetition code circuits, phase-flip circuits, Pauli utilities, Shor code helpers, probability formulas, and simulation helpers.

`src/QuEC/utils/qec_plots.py`

This file contains plotting and image helpers. It keeps the visualization code separate from the core QEC logic.

`main.py`

This is the hands-on showcase script. It creates states, builds circuits, simulates them, prints circuit diagrams, saves images, and prints README-ready Markdown image blocks.


## How to run

Install the dependencies first:

```bash
pip install -r requirements.txt
```

Then run the demo:

```bash
python main.py
```

The script prints the circuit demos in the terminal and saves circuit images inside the `figures/` folder.


## Small code demo

```python
import numpy as np
from qiskit import QuantumCircuit

from src.QuEC.utils.RepetitionCode import (
    create_single_qubit_state,
    print_statevector,
    prepare_logical_input_circuit,
    build_3qubit_bitflip_encoder,
    simulate_statevector,
    draw_circuit_text,
)

alpha = 1 / np.sqrt(2)
beta = 1 / np.sqrt(2)

logical_state = create_single_qubit_state(alpha, beta)
print_statevector(logical_state, label="Logical input |psi> = |+>")

prep = prepare_logical_input_circuit(alpha, beta, num_qubits=3)
encoder = build_3qubit_bitflip_encoder()

circuit = QuantumCircuit(3)
circuit.compose(prep, inplace=True)
circuit.compose(encoder, inplace=True)

encoded_state = simulate_statevector(circuit)

draw_circuit_text(circuit, title="3-qubit bit-flip encoding circuit")
print_statevector(encoded_state, label="Encoded state alpha|000> + beta|111>")
```


## Circuit visualizations

### 3-qubit bit-flip encoder

![3-qubit bit-flip encoder](figures/01_3qubit_bitflip_encoder.png)


### 3-qubit bit-flip syndrome circuit

This circuit shows an inserted X error on `q1` and extracts the syndrome using two ancilla qubits.

![3-qubit bit-flip syndrome circuit](figures/02_3qubit_bitflip_syndrome_error_q1.png)


### 3-qubit bit-flip correction

This demo applies an X error and then manually applies the correction before decoding.

![3-qubit bit-flip correction circuit](figures/03_3qubit_bitflip_correction.png)


### 3-qubit phase-flip encoder

The phase-flip code uses the repetition idea in the Hadamard basis.

![3-qubit phase-flip encoder](figures/04_3qubit_phaseflip_encoder.png)


### 3-qubit phase-flip correction

This demo applies a Z error and then manually applies the correction before decoding.

![3-qubit phase-flip correction circuit](figures/05_3qubit_phaseflip_correction.png)


### 9-qubit Shor encoder

The Shor encoder combines phase-flip style repetition with bit-flip repetition blocks.

![9-qubit Shor encoder](figures/06_shor_9qubit_encoder.png)


### Shor code demo with Pauli error

This circuit inserts a Z error on `q4` and then decodes the Shor circuit.

![Shor code demo with Z error on q4](figures/07_shor_demo_z_error_q4_decode.png)


## Notes

This project is written as a learning project. The functions are intentionally explicit and step-by-step, so each QEC idea is visible in the circuit construction.

Some demos use manual correction based on the known inserted error. Full syndrome-driven correction for every code is a natural next step.
