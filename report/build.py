"""Compile report/report.typ to report/report.pdf (pip install typst)."""

from pathlib import Path

import typst

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # Typst root: figures are referenced as /reports/... and /docs/img/...

if __name__ == "__main__":
    typst.compile(str(HERE / "report.typ"), output=str(HERE / "report.pdf"), root=str(ROOT))
    print(HERE / "report.pdf")
