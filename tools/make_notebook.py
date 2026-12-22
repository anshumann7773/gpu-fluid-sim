"""Generates notebooks/colab.ipynb, so the notebook can be reviewed as plain text."""
import json
from pathlib import Path

REPO = "https://github.com/anshumann7773/gpu-fluid-sim"

CELLS = [
    ("markdown", f"""# GPU fluid simulation: run it on a free GPU

1. Menu **Runtime > Change runtime type**, choose **T4 GPU**, save.
2. Menu **Runtime > Run all**.

Everything runs top to bottom without input, and stops with an error if a check fails.
Code and explanations: {REPO}"""),
    ("markdown", "## 1. Get the code and build it"),
    ("code", f"""%%bash
set -e
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || {{ echo "No GPU: choose a T4 GPU runtime first"; exit 1; }}
cd /content
rm -rf gpu-fluid-sim
git clone -q --depth 1 {REPO}
cd gpu-fluid-sim
git log -1 --format='version %h, %cd'
nvcc --version | tail -2
make cpu cuda"""),
    ("markdown", """## 2. Check and time every version

Each version is first compared with the NumPy reference solver, then timed on three grid
sizes. MLUPS means million cell updates per second. Takes a few minutes."""),
    ("code", """%%bash
set -e
cd /content/gpu-fluid-sim
python benchmark.py"""),
    ("markdown", """## 3. Look at a flow

A larger grid than the CPU version is practical for, computed by the two-step kernel."""),
    ("code", """%%bash
set -e
cd /content/gpu-fluid-sim
build/lbm_cuda_twostep --nx 1600 --ny 400 --steps 120000 --out results/flow.bin
python src/plot.py results/flow.bin results/vorticity_cuda.png"""),
    ("code", """from IPython.display import Image
Image("/content/gpu-fluid-sim/results/vorticity_cuda.png")"""),
    ("markdown", """## 4. Try the neural surrogate

The C++ solver simulates the flow around new random obstacles. The trained network, which
has never seen them, predicts the same flows. Prints its error and both speeds."""),
    ("code", """%%bash
set -e
cd /content/gpu-fluid-sim
make build/make_dataset
python surrogate/evaluate.py --quick"""),
]


def main():
    cells = []
    for number, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{number}", "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = Path(__file__).resolve().parent.parent / "notebooks/colab.ipynb"
    target.write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
