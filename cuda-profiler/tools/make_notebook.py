"""Generates notebooks/colab.ipynb, so the notebook can be reviewed as plain text."""
import json
from pathlib import Path

REPO = "https://github.com/anshumann7773/cuda-profiler"

CELLS = [
    ("markdown", f"""# CUDA profiler: try it on a free GPU

1. Menu **Runtime > Change runtime type**, choose **T4 GPU**, save.
2. Menu **Runtime > Run all**.

Everything runs top to bottom without input.
Code and explanations: {REPO}"""),
    ("markdown", "## 1. Get the code and build it"),
    ("code", f"""%%bash
set -e
nvidia-smi --query-gpu=name,driver_version --format=csv || {{ echo "No GPU: choose a T4 GPU runtime first"; exit 1; }}
cd /content
rm -rf cuda-profiler
git clone -q --depth 1 {REPO}
cd cuda-profiler
git log -1 --format='version %h, %cd'
pip install -q --no-deps nvidia-cuda-cupti==13.0.85
make
python -m pytest -q"""),
    ("markdown", """## 2. Profile kernels that are slow for a known reason

`examples/slow.cu` has 12 of them. The profiler is not told the reasons."""),
    ("code", """%%bash
set -e
cd /content/cuda-profiler
python -m profiler run --out profile_slow -- build/slow"""),
    ("markdown", "## 3. The same as a page. Click on a kernel to see more"),
    ("code", """from pathlib import Path
from IPython.display import HTML, display
display(HTML(Path("/content/cuda-profiler/profile_slow/report.html").read_text()))"""),
    ("markdown", """## 4. Follow the advice and measure again

`examples/fixed.cu` does the same work after following the advice."""),
    ("code", """%%bash
set -e
cd /content/cuda-profiler
python -m profiler run --out profile_fixed -- build/fixed > /dev/null
python -m profiler compare profile_slow profile_fixed"""),
    ("markdown", "## 5. Compare the counters with NVIDIA's own tool"),
    ("code", """%%bash
set -e
cd /content/cuda-profiler
python tools/compare_ncu.py profile_slow | tail -n 25"""),
]


def main():
    cells = []
    for number, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{number}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
    path = Path(__file__).resolve().parent.parent / "notebooks/colab.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
