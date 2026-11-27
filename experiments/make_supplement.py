"""Build the anonymous supplementary archive for double-blind review.

    python experiments/make_supplement.py      # writes _local/supplement_anonymous.zip

The archive holds the code, the per-run CSVs and the generated tables, with a neutral README
and no git history, licence holder, author names, repository links or file-system metadata.
It refuses to finish if any identifying string survives.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_local" / "supplement_anonymous.zip"
INCLUDE = ["experiments/common.py", "experiments/run_experiments.py", "experiments/analysis.py",
           "experiments/audit_tables.py", "experiments/make_figures.py", "experiments/linear_example.py", "requirements.txt"]
INCLUDE += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "results").glob("*.csv"))
INCLUDE += ["results/run_metadata.json", "results/linear_example.json"]
INCLUDE += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "paper" / "tables").glob("*.tex"))
INCLUDE += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "paper" / "sections").glob("*.tex"))
FORBIDDEN = ["treny", "aleetreny", "alejandro", "ucl.ac.uk", "university college", "github.com/aleetreny"]

README = """Supplementary material (anonymous)

experiments/run_experiments.py  re-runs every experiment (CPU, about 15 minutes with 16 workers)
experiments/audit_tables.py     regenerates every table from results/*.csv and checks the numbers
                                quoted in paper/sections/*.tex, without retraining
experiments/make_figures.py     regenerates the figures
results/                        one CSV row per training run

pip install -r requirements.txt
python experiments/audit_tables.py
"""


def main():
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in INCLUDE:
            data = (ROOT / rel).read_bytes()
            low = data.decode("utf-8", errors="ignore").lower()
            hits = [w for w in FORBIDDEN if w in low]
            if hits:
                raise SystemExit(f"identifying string {hits} in {rel}")
            info = zipfile.ZipInfo(f"supplement/{rel}", date_time=(2027, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
        info = zipfile.ZipInfo("supplement/README.txt", date_time=(2027, 1, 1, 0, 0, 0))
        z.writestr(info, README)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(INCLUDE) + 1} files)")


if __name__ == "__main__":
    main()
