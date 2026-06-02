from __future__ import annotations
from typing import Optional, Union

from pathlib import Path
from IPython.display import display, Image

from qiskit import QuantumCircuit


# =============== SECTION-1: circuit visualization helpers ===========================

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
