"""Convert '# %%' percent-format scripts into .ipynb notebooks."""

import sys
from pathlib import Path

import nbformat as nbf


def convert(src: Path, dst: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    chunks = src.read_text().split("\n# %%")
    for i, ch in enumerate(chunks):
        if i == 0 and not ch.startswith("# %%"):
            ch = ch.removeprefix("# %%")
        md = ch.startswith(" [markdown]")
        body = ch.split("\n", 1)[1] if "\n" in ch else ""
        body = body.strip("\n")
        if not body:
            continue
        if md:
            body = "\n".join(l.removeprefix("# ").removeprefix("#") for l in body.splitlines())
            nb.cells.append(nbf.v4.new_markdown_cell(body))
        else:
            nb.cells.append(nbf.v4.new_code_cell(body))
    nbf.write(nb, dst)


for s in sys.argv[2:]:
    p = Path(s)
    convert(p, Path(sys.argv[1]) / (p.stem + ".ipynb"))
