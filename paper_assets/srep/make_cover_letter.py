"""Cover letter draft for Scientific Reports (editable Word file). Items only the authors can supply are
marked [AUTHORS: ...] and must be replaced before sending.

Usage:  python paper_assets/srep/make_cover_letter.py
"""
from pathlib import Path

from docx import Document
from docx.shared import Pt

HERE = Path(__file__).resolve().parent
TITLE = "Scale Observability in Underwater Monocular-Inertial Odometry: A Benchmark"

d = Document()
d.styles["Normal"].font.size = Pt(11)
for p in [
    "[AUTHORS: date]",
    "To the Editor, Scientific Reports",
    "Dear Editor,",
    f"We submit the manuscript “{TITLE}” for consideration as an Article in Scientific Reports.",
    "Small underwater vehicles increasingly navigate with a single camera, with or without an inertial sensor, yet the "
    "published software for this task is rarely measured under water with a common protocol, and its failures are seldom "
    "reported. We benchmark five unmodified open-source systems on two real sequences from a depth-keeping underwater vehicle, "
    "each on raw images and on six enhanced image streams (70 runs), and report every run, including the failures.",
    "We believe the work is appropriate for Scientific Reports because its contribution is a technically sound, fully "
    "reproducible measurement rather than a new method: every number in the text is generated from released result files, "
    "failures are reported as failures, the limits of the reference data are stated, and the main findings are checked against "
    "motion-capture ground truth on seven further sequences. The findings are that learned monocular odometry recovers the shape "
    "of the trajectory but not its metric scale; that the two monocular-inertial systems fail on many enhanced image streams; "
    "that one of them is repeatable over five runs while the other is not; and that the vehicle's nearly planar, low-acceleration "
    "motion is consistent with weak observability of scale, which we state as an interpretation, not as a formal result.",
    "The manuscript has not been published previously and is not under consideration elsewhere. A version with the same results "
    "was submitted to Ocean Engineering and returned before review as outside that journal's scope. All authors have approved "
    "the submission and declare no competing interests. The work received no funding. We have had no prior discussions with a "
    "Scientific Reports editor about this work.",
    "Suggested reviewers: [AUTHORS: names, affiliations and e-mail addresses of suitable reviewers, or delete this line]",
    "Reviewers to exclude: [AUTHORS: names, or write “none”]",
    "Corresponding author: Ahmed Malash, Faculty of Engineering, Ain Shams University, Cairo, Egypt; ahmed.malash@eng.asu.edu.eg",
    "Yours sincerely,",
    "Ahmed Malash, on behalf of all authors",
]:
    d.add_paragraph(p)
d.save(HERE / "cover_letter_srep.docx")
print("written", HERE / "cover_letter_srep.docx")
