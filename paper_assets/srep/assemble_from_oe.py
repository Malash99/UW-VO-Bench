"""One-off: restructure the Ocean Engineering manuscript (paper_assets/oe/uwvo_oe.tex at tag paper-v1.9)
into the Scientific Reports layout (Introduction, Results, Discussion, Methods).

Text is MOVED, not retyped: every paragraph is taken verbatim from the OE source by line number and only the
cross-references to the supplement, the equation references and a few lead-in sentences are changed.
After this script the file paper_assets/srep/uwvo_srep.tex is edited by hand; do not re-run it over those edits.

Usage:  python paper_assets/srep/assemble_from_oe.py
"""
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OE = HERE.parent / "oe"
import sys
if (HERE / "uwvo_srep.tex").exists() and "--force" not in sys.argv:
    sys.exit("uwvo_srep.tex exists and has been edited by hand; pass --force to overwrite it")
src = (OE / "uwvo_oe.tex").read_text(encoding="utf8")
L = [""] + src.split("\n")          # 1-based


def ln(a, b=None):
    return "\n".join(L[a:(b or a) + 1])


def strip_par(t):
    """Drop a leading \\paragraph{...} heading (and its \\label)."""
    return re.sub(r"^\\paragraph\{[^}]*\}(\\label\{[^}]*\})?\s*", "", t)


def fix(t):
    t = t.replace(" of the supplementary material", "")
    t = re.sub(r"Sect\.~S1\b", "the Supplementary Note on the HAUD validation", t)
    t = re.sub(r"Sect\.~S2\b", "the Supplementary Note on the software configuration", t)
    t = re.sub(r"Sect\.~S3\b", "the Supplementary Note on runtime", t)
    t = re.sub(r"Sect\.~S4\b", "the Supplementary Note on the relative pose error", t)
    t = re.sub(r"Sect\.~S5\b", "the Supplementary Note on the motion statistics", t)
    t = re.sub(r"(?<!Supplementary )(Tables?|Figs?\.|Figure)~S", r"Supplementary \1~S", t)
    t = re.sub(r"Eq\.~\\ref\{([^}]*)\}", r"equation~(\\ref{\1})", t)
    t = t.replace("{figures/", "{").replace("\\input{tables/", "\\input{../oe/tables/")
    # sn-jnl's tabular does not survive \resizebox; set the table in a smaller size instead
    t = t.replace("\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\linewidth}{!}{\\input{../oe/tables/t_raw_merged}}",
                  "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n\\input{../oe/tables/t_raw_merged}")
    t = t.replace("Table~\\ref{tab:motion}", "Supplementary Table~S14")
    t = t.replace("Fig.~\\ref{fig:pipeline}", "Supplementary Fig.~S3")
    return t


assert L[77].startswith("Underwater vehicles cannot rely") and L[93].startswith("\\paragraph{Underwater datasets")
assert L[197].startswith("Figure~\\ref{fig:enhmatrix}") and L[299].startswith("VINS-Fusion is the only system")
assert L[314].startswith("We benchmarked five") and L[332].startswith("The canonical result files")

a = src.index("\\begin{abstract}") + len("\\begin{abstract}"); b = src.index("\\end{abstract}")
abstract = src[a:b].strip()

fig_streams = ln(153, 157).replace("width=0.94\\linewidth", "width=\\linewidth")
limits = []
for i in range(303, 311):
    m = re.match(r"\\item \\textbf\{(.*?)\.?\} (.*)$", L[i]); assert m, L[i][:60]
    limits.append("\\textit{" + m.group(1).rstrip(".") + ".} " + m.group(2))

preamble = r"""%% Scientific Reports version. Every result number is a macro from the generated files in ../oe/
%% (results/canonical/*.csv -> scripts -> numbers*.tex). Do not type result numbers by hand.
%% Build: pdflatex uwvo_srep && bibtex uwvo_srep && pdflatex uwvo_srep && pdflatex uwvo_srep
\documentclass[pdflatex,default]{sn-jnl}

\usepackage{graphicx}
\usepackage{placeins}
\usepackage{multirow}
\usepackage{manyfoot}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{url}
\usepackage{lineno}
\graphicspath{{../oe/figures/}}
\input{../oe/numbers}
\input{../oe/numbers_repeats}
\input{../oe/numbers_control}
\input{../oe/numbers_mocap}
\input{../oe/numbers_metrics}
\input{../oe/numbers_dynamics}
\input{../oe/numbers_r3}

\newcommand{\pgt}{pseudo-ground-truth}
\newcommand{\Pgt}{Pseudo-ground-truth}
\newcommand{\ie}{i.e.}
\newcommand{\eg}{e.g.}
\newcommand{\tabnote}[1]{\par\vspace{4pt}\begin{minipage}{\linewidth}\footnotesize\raggedright #1\end{minipage}}
\setcitestyle{square,numbers,comma,sort&compress}
\raggedbottom

\begin{document}

\title[Underwater monocular and monocular-inertial odometry benchmark]{Scale Observability in Underwater Monocular-Inertial Odometry: A Benchmark}

\author*[1]{\fnm{Ahmed} \sur{Malash}}\email{ahmed.malash@eng.asu.edu.eg}
\author[2]{\fnm{Mohamed Medhat} \sur{Gaber}}
\author[1]{\fnm{Mohammed Ibrahim} \sur{Awad}}
\author[1]{\fnm{Nancy E.} \sur{ElHady}}
\affil[1]{\orgdiv{Faculty of Engineering}, \orgname{Ain Shams University}, \orgaddress{\city{Cairo}, \country{Egypt}}}
\affil[2]{\orgdiv{Centre for Accident Research and Road Safety -- Queensland (CARRS-Q)}, \orgname{Queensland University of Technology}, \orgaddress{\city{Brisbane}, \country{Australia}}}

"""

parts = [preamble,
         "\\abstract{" + abstract + "}\n",
         "\\keywords{underwater robotics, visual odometry, visual--inertial odometry, benchmark, image enhancement, scale observability}\n",
         "\\maketitle\n\\linenumbers\n",
         # ------------------------------------------------------------------ Introduction
         "\\section{Introduction}\\label{sec:intro}\n",
         ln(77), "",
         ln(79).replace("on the raw images and on six enhanced image streams:", "on the raw images and on six enhanced image streams (Fig.~\\ref{fig:streams}):"), "",
         fig_streams, "",
         strip_par(ln(93)), "",
         strip_par(ln(95)) + " " + strip_par(ln(97)) + " " + strip_par(ln(99)), "",
         "The paper contributes an evaluation protocol that reports failures as failures (Methods); a \\nGridCells-cell grid of results on a real depth-keeping underwater vehicle, with a resample-only control and five repeated runs of the inertial systems; a validation of the main findings against motion-capture ground truth on seven further sequences; and an interpretation of monocular-inertial scale behaviour in terms of the measured inertial excitation, stated as a hypothesis.", "",
         ln(89), "",
         # ------------------------------------------------------------------ Results
         "\\section{Results}\\label{sec:results}\n",
         "\\subsection{Gate outcomes}", ln(197), ln(198, 208), "",
         ln(211), ln(212), "", ln(214, 217),
         "\\end{figure}", "", L[218].replace("\\end{figure} ", "", 1), "", ln(220), "", ln(223), "", ln(226, 231), "",
         ln(234), ln(235), "", ln(239), "", ln(241), "", ln(244), "",
         ln(247), ln(248), "", ln(250, 254), "",
         ln(257), ln(258), "", ln(260, 264), "", ln(267), "", ln(269), "", ln(271), "", ln(273), "", ln(275), "",
         ln(285), ln(286), "", ln(288), "", ln(290, 294), "", ln(296), "",
         # ------------------------------------------------------------------ Discussion
         "\\section{Discussion}\\label{sec:discussion}\n",
         ln(299), "",
         "\\label{sec:limitations}The study has limitations. " + " ".join(limits), "",
         ln(314), "",
         # ------------------------------------------------------------------ Methods
         "\\section{Methods}\\label{sec:methods}\n",
         "\\subsection{Dataset and sensors}\\label{sec:data}", ln(105), "",
         "\\paragraph{Calibration}", ln(130), "",
         "\\paragraph{Reference trajectory}\\label{sec:pgt}", ln(133), "",
         "\\subsection{Systems and image streams}\\label{sec:systems}", ln(138), "", ln(140), ln(141, 147), ln(148), "",
         "\\paragraph{Image streams}", ln(151), "",
         "\\subsection{Evaluation protocol}\\label{sec:protocol}", ln(161), "", ln(170), "", ln(172), "", ln(175), "",
         ln(179), ln(180, 189), ln(190), "",
         ln(278), "",
         "\\subsection{Use of AI-assisted tools}",
         "\\textbf{[AUTHOR-AI-STATEMENT: the authors insert their statement on the use of AI-assisted tools here; Scientific Reports requires it in the Methods section.]}", "",
         # ------------------------------------------------------------------ back matter
         "\\backmatter\n",
         "\\bmhead{Data availability}", ln(332), "",
         "\\bmhead{Acknowledgements}", ln(335), "",
         "\\bmhead{Funding}", ln(329), "",
         "\\bmhead{Author contributions}",
         "A.M.: conceptualization, methodology, software, validation, formal analysis, investigation, data curation, visualization, writing -- original draft. "
         "M.M.G.: supervision, writing -- review and editing. "
         "M.I.A.: supervision, conceptualization, project administration, resources, writing -- review and editing. "
         "N.E.E.: supervision, methodology, writing -- review and editing. All authors reviewed the manuscript.", "",
         "\\bmhead{Competing interests}", "The authors declare no competing interests.", "",
         "\\bibliographystyle{naturemag}", "\\bibliography{uwvo_srep}", "",
         "\\end{document}", ""]
out = fix("\n".join(parts))
(HERE / "uwvo_srep.tex").write_text(out, encoding="utf8")

bib = (OE / "uwvo_oe.bib").read_text(encoding="utf8").replace(" [dataset]}", "}")
assert "[dataset]" not in bib
(HERE / "uwvo_srep.bib").write_text(bib, encoding="utf8")
for f in ["sn-jnl.cls", "sn-nature.bst"]:
    shutil.copyfile(HERE.parent / "jirs" / f, HERE / f)
print("written", HERE / "uwvo_srep.tex")
