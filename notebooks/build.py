"""Build the Kaggle notebook from src/ and notebooks/md/."""
from pathlib import Path

import nbformat as nbf

here = Path(__file__).parent
src = here.parent / "src"
order = ["md/1_intro.md", "data.py", "md/2_data.md", "stats.py", "md/2b_stability.md", "stability.py", "md/3_figures.md", "figs.py", "md/4_limits.md"]
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
for i, name in enumerate(order):
    if name.endswith(".md"):
        cell = nbf.v4.new_markdown_cell((here / name).read_text().strip())
    else:
        cell = nbf.v4.new_code_cell((src / name).read_text().strip())
    cell["id"] = f"cell-{i}"
    nb.cells.append(cell)
nbf.write(nb, here / "fast_until_touched.ipynb")
