"""Build the Ocean Engineering submission folder (paper_assets/oe/submission/).

Writes: the highlights as an editable Word file, the cover letter as an editable Word file, and every figure as a
separate file named in order of appearance (Figure_1.pdf ...; Figure_S1.pdf for the supplement).
Figure order and the highlight bullets are read from the LaTeX sources, so the folder cannot drift from the paper.

Usage:  python paper_assets/oe/make_submission_package.py
"""
import re
import shutil
from pathlib import Path

from docx import Document
from docx.shared import Pt

OE = Path(__file__).resolve().parent
OUT = OE / "submission"
TITLE = "Scale Observability in Underwater Monocular-Inertial Odometry: A Benchmark"


def tex_plain(s):
    return s.replace("\\%", "%").replace("--", "\u2013").strip()


def figures():
    n = []
    for tex, prefix in [("uwvo_oe.tex", "Figure_"), ("uwvo_oe_supplement.tex", "Figure_S")]:
        src = (OE / tex).read_text(encoding="utf8")
        for k, m in enumerate(re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", src), 1):
            dst = OUT / f"{prefix}{k}.pdf"
            shutil.copyfile(OE / "figures" / f"{m.group(1)}.pdf", dst)
            n.append((dst.name, m.group(1)))
    (OUT / "figure_files.txt").write_text("\n".join(f"{a}\t{b}.pdf" for a, b in n) + "\n", encoding="utf8")
    return n


def highlights():
    src = (OE / "uwvo_oe_highlights.tex").read_text(encoding="utf8")
    items = [tex_plain(m.group(1)) for m in re.finditer(r"\\item\s+(.*)", src)]
    assert 3 <= len(items) <= 5 and all(len(i) <= 85 for i in items), [(len(i), i) for i in items]
    d = Document()
    d.add_heading("Highlights", level=1)
    for i in items:
        d.add_paragraph(i, style="List Bullet")
    d.save(OUT / "highlights.docx")
    return items


def cover_letter():
    d = Document()
    d.styles["Normal"].font.size = Pt(11)
    paras = [
        __import__("datetime").date.today().strftime("%d %B %Y").lstrip("0"),
        "To the Editors-in-Chief, Ocean Engineering",
        "Dear Editors,",
        f"We submit the manuscript \u201c{TITLE}\u201d for consideration as an original research paper in Ocean Engineering.",
        "The paper falls under the journal\u2019s Underwater Technology topic (sensing systems for AUVs and ROVs) and its stated "
        "interest in image enhancement techniques related to marine automation. Small underwater vehicles increasingly rely on a "
        "single camera, with or without an inertial sensor, for navigation, yet published monocular odometry systems are rarely "
        "measured under water with a common protocol, and their failures are seldom reported.",
        "We benchmark five unmodified open-source systems (TartanVO, DPVO, DROID-SLAM, ORB-SLAM3 and VINS-Fusion) on two real "
        "sequences from a depth-keeping underwater vehicle, each on raw images and on six enhanced image streams (70 cells). Every "
        "cell is reported, including the failures, with trajectory error before and after scale alignment, the alignment scale, and "
        "explicit pass/fail gates. The main findings are:",
    ]
    for p in paras:
        d.add_paragraph(p)
    for b in [
        "Learned monocular visual odometry recovers the shape of the trajectory but not its metric scale, and no image "
        "enhancement makes it fail.",
        "The two monocular-inertial systems fail on many enhanced image streams. A resample-only control, repeated five times, "
        "shows that the low working resolution of learned restoration pipelines can cause such a failure without any network.",
        "Contrast-limited adaptive histogram equalisation lowers the error of VINS-Fusion repeatably over five runs, whereas the "
        "outcome of ORB-SLAM3 changes between runs of the same cell.",
        "The nearly planar, low-acceleration motion of the vehicle is consistent with weak observability of monocular-inertial "
        "scale; this is stated as an interpretation, not as a formal result.",
        "Seven sequences with motion-capture ground truth, two of them on the benchmark vehicle, support these findings "
        "independently of the reference used for the main grid.",
    ]:
        d.add_paragraph(b, style="List Bullet")
    for p in [
        "We have tried to be explicit about the limits of the study. The reference trajectory of the two main sequences is the "
        "output of a visual-inertial estimator, which we call pseudo-ground truth throughout; most cells are single runs; and the "
        "data come from one vehicle in one basin. These points are discussed in a dedicated limitations section.",
        "The code, the result files and the container build files behind every table and figure are public, and the estimated "
        "trajectories are available on request. Every number in the text is generated from the result files. The datasets belong "
        "to their authors and are cited.",
        "The manuscript has not been published previously and is not under consideration elsewhere. All authors have approved the "
        "submission. The authors have no competing interests to declare, and the work received no funding. The use of AI-assisted "
        "tools during preparation is declared in the manuscript, as the journal requires. The manuscript has 40 pages including "
        "tables and figures, and is accompanied by supplementary material, highlights and the figures as separate files.",
        "Thank you for considering our work.",
        "Yours sincerely,",
        "Ahmed Malash (corresponding author), on behalf of all authors\nFaculty of Engineering, Ain Shams University, Cairo, Egypt\n"
        "ahmed.malash@eng.asu.edu.eg",
    ]:
        d.add_paragraph(p)
    d.save(OUT / "cover_letter.docx")


def latex_source(stem, prefix):
    """Self-contained, flat LaTeX source for the submission system (it accepts no sub-folders):
    every \\input is expanded in place and the figures are referenced by their Figure_k file names."""
    dst = OUT / "manuscript_latex"
    dst.mkdir(exist_ok=True)
    src = (OE / f"{stem}.tex").read_text(encoding="utf8")

    def expand(text, depth=0):
        def rep(m):
            f = OE / (m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex")
            return expand(f.read_text(encoding="utf8").rstrip("\n"), depth + 1)
        return re.sub(r"\\input\{([^}]+)\}", rep, text) if depth < 4 else text

    src = expand(src)
    assert "\\input{" not in src
    k = [0]

    def fig(m):
        k[0] += 1
        shutil.copyfile(OE / "figures" / f"{m.group(2)}.pdf", dst / f"{prefix}{k[0]}.pdf")
        return f"\\includegraphics{m.group(1) or ''}{{{prefix}{k[0]}}}"
    src = re.sub(r"\\includegraphics(\[[^\]]*\])?\{figures/([^}]+)\}", fig, src)
    # The submission system refuses a .bbl that shares the .tex file's name, so the formatted reference list
    # is embedded in the .tex itself; the .bib is shipped under another name for the typesetter.
    bbl = (OE / f"{stem}.bbl").read_text(encoding="utf8")
    m = re.search(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", src)
    assert m, "bibliography commands not found"
    src = src[:m.start()] + bbl.rstrip("\n") + src[m.end():]
    (dst / f"{stem}.tex").write_text(src, encoding="utf8")
    for old in (dst / "uwvo_oe.bib", dst / f"{stem}.bbl"):
        if old.exists():
            old.unlink()
    shutil.copyfile(OE / "uwvo_oe.bib", dst / "references.bib")
    return dst


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    latex_source("uwvo_oe", "Figure_")
    shutil.copyfile(OE / "uwvo_oe.pdf", OUT / "manuscript.pdf")
    shutil.copyfile(OE / "uwvo_oe_supplement.pdf", OUT / "supplementary_material.pdf")
    for a, b in figures():
        print(a, "<-", b)
    for i in highlights():
        print(len(i), i)
    cover_letter()
    print("written to", OUT)
