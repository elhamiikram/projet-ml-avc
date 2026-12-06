"""Convertit notebook_src.py (cellules séparées par '# %%') en notebook Jupyter."""
import re
import sys
from pathlib import Path

import nbformat

src = Path(sys.argv[1]).read_text(encoding="utf-8")
out = Path(sys.argv[2])
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = block.partition("\n")
    if header.strip().startswith("[markdown]"):
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip("\n")))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbformat.write(nb, out)
print(f"{len(cells)} cellules -> {out}")
