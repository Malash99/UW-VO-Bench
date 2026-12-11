"""Self-contained LaTeX source of the Scientific Reports manuscript, zipped for the submission system
(which compiles the .zip into the PDF for peer review).

Every \\input is expanded in place, the figures are copied next to the .tex under their Figure_k names, and the
class file, the bibliography database and the compiled reference list are included, so the folder compiles
with pdflatex alone. The script test-compiles the folder before zipping it.

Usage:  python paper_assets/srep/make_submission_zip.py
"""
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OE = HERE.parent / "oe"
OUT = HERE / "submission"
SRC = OUT / "latex_source"

if SRC.exists():
    shutil.rmtree(SRC)
SRC.mkdir(parents=True)
src = (HERE / "uwvo_srep.tex").read_text(encoding="utf8")


def expand(text, base, depth=0):
    def rep(m):
        f = (base / m.group(1)); f = f if f.suffix == ".tex" else f.with_name(f.name + ".tex")
        return expand(f.read_text(encoding="utf8").rstrip("\n"), f.parent, depth + 1)
    return re.sub(r"\\input\{([^}]+)\}", rep, text) if depth < 4 else text


src = expand(src, HERE)
assert "\\input{" not in src
src = src.replace("\\graphicspath{{../oe/figures/}}\n", "")
k = [0]


def fig(m):
    k[0] += 1
    shutil.copyfile(OE / "figures" / f"{m.group(2)}.pdf", SRC / f"Figure_{k[0]}.pdf")
    return f"\\includegraphics{m.group(1) or ''}{{Figure_{k[0]}}}"


src = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]+)\}", fig, src)
(SRC / "uwvo_srep.tex").write_text(src, encoding="utf8")
for f in ["sn-jnl.cls", "uwvo_srep.bib", "uwvo_srep.bbl"]:
    shutil.copyfile(HERE / f, SRC / f)

# test-compile a copy (the .bbl is shipped, so no bibtex run is needed)
test = OUT / "_test"
if test.exists():
    shutil.rmtree(test)
shutil.copytree(SRC, test)
for _ in range(3):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "uwvo_srep"], cwd=test, capture_output=True)
log = (test / "uwvo_srep.log").read_text(encoding="latin1")
errors = len(re.findall(r"^!", log, re.M)); undef = log.count("undefined")
pages = re.findall(r"Output written on uwvo_srep.pdf \((\d+) pages", log)
print(f"figures: {k[0]} | test compile: errors {errors}, undefined {undef}, pages {pages}")
assert errors == 0 and undef == 0 and pages, "the flat source does not compile cleanly"
shutil.rmtree(test)

zip_path = shutil.make_archive(str(OUT / "uwvo_srep_latex"), "zip", SRC)
shutil.copyfile(HERE / "uwvo_srep_supplement.pdf", OUT / "Supplementary_Information.pdf")
shutil.copyfile(HERE / "uwvo_srep.pdf", OUT / "manuscript_for_reference.pdf")
shutil.copyfile(HERE / "cover_letter_scientific_reports.docx", OUT / "cover_letter.docx")
print("written", zip_path, "|", sorted(p.name for p in SRC.iterdir()))
