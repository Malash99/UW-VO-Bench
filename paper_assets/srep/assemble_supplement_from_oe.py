"""One-off: build the Scientific Reports Supplementary Information from the OE supplement and the two display
items that moved out of the main text (motion-statistics table, pipeline figure). Text is moved, not retyped.

Usage:  python paper_assets/srep/assemble_supplement_from_oe.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OE = HERE.parent / "oe"
import sys
if (HERE / "uwvo_srep_supplement.tex").exists() and "--force" not in sys.argv:
    sys.exit("uwvo_srep_supplement.tex exists and has been edited by hand; pass --force to overwrite it")
u = (OE / "uwvo_oe_supplement.tex").read_text(encoding="utf8")
main = (OE / "uwvo_oe.tex").read_text(encoding="utf8").split("\n")


def sub(old, new, n=1):
    global u
    assert u.count(old) == n, (old[:70], u.count(old))
    u = u.replace(old, new)


# paths and names
u = u.replace("\\input{numbers", "\\input{../oe/numbers").replace("\\input{tables/", "\\input{../oe/tables/").replace("{figures/", "{")
sub("\\usepackage{caption}", "\\usepackage{caption}\n\\usepackage{url}\n\\graphicspath{{../oe/figures/}}\n\\providecommand{\\Pgt}{Pseudo-ground-truth}\n\\renewcommand{\\tablename}{Supplementary Table}\n\\renewcommand{\\figurename}{Supplementary Fig.}")
sub("%% Supplementary material for the Ocean Engineering manuscript uwvo_oe.tex.", "%% Supplementary Information for the Scientific Reports manuscript uwvo_srep.tex.")
sub("%% Build: pdflatex uwvo_oe_supplement (twice)", "%% Build: pdflatex uwvo_srep_supplement (twice)")
sub("{\\large\\bfseries Supplementary material}", "{\\large\\bfseries Supplementary Information}")
sub("\\newcommand{\\DOIprefix}{}\n\\newcommand{\\doi}[1]{\\url{https://doi.org/#1}}\n", "")

# overview paragraph
i = u.index("\\noindent Tables S1--S5 give"); j = u.index("\n", i)
u = u[:i] + ("\\noindent Supplementary Tables S1--S5 give the full enhancement matrix of each system on the benchmark grid (single runs; the Sim(3) values are those shown in the outcome figure of the main article). "
             "Supplementary Table S6 gives the per-sequence results of the validation against motion-capture ground truth on the HAUD dataset, Supplementary Table S7 the five repeated runs of the inertial cells, "
             "and Supplementary Tables S8 and S9 the validation on the Dumbbell and MoCap-1/2 sequences. Supplementary Tables S10 and S13 give the resample-only control, S11 the sensitivity of the gate outcomes to the thresholds, "
             "S12 the configuration of the systems and S14 the motion statistics of the two benchmark sequences. Supplementary Fig. S1 shows the sequence asymmetry of the inertial failures, S2 the paired raw and CLAHE results of VINS-Fusion and S3 the evaluation pipeline. "
             "The Supplementary Notes hold the HAUD protocol detail, the software configuration, the runtime figures, the detail of the relative pose error and the definitions of the motion statistics. "
             "All values are generated from the canonical results file with the same scoring script as the main article.") + u[j:]

# notes are unnumbered in this journal
for old, new in [("\\section*{S1 HAUD validation in detail}", "\\section*{Supplementary Note: HAUD validation in detail}"),
                 ("\\section*{S2 Software configuration}", "\\section*{Supplementary Note: software configuration}"),
                 ("\\section*{S3 Runtime}", "\\section*{Supplementary Note: runtime}"),
                 ("\\section*{S4 Relative pose error at a fixed horizon}", "\\section*{Supplementary Note: relative pose error at a fixed horizon}"),
                 ("\\section*{S5 Definitions of the motion statistics (Table 1 of the main paper)}", "\\section*{Supplementary Note: definitions of the motion statistics (Supplementary Table S14)}"),
                 ("\\section*{Tables S7--S13 and Figs. S1--S2}", "\\section*{Supplementary Tables S7--S14 and Supplementary Figs. S1--S3}"),
                 ("(Eq.~7 of the main paper)", "(equation (7) of the main article)"),
                 ("\\paragraph{Dumbbell sequence (Table~S8)}", "\\paragraph{Dumbbell sequence (Supplementary Table~S8)}")]:
    sub(old, new)
u = u.replace("Sect.~5 of the main paper", "Methods of the main article")
u = u.replace("Sect.~6.4 of the main paper", "the section on run-to-run variance of the main article")
u = u.replace("of the main paper", "of the main article")
u = re.sub(r"(?<!Supplementary )(Tables?)~S", r"Supplementary \1~S", u)
u = re.sub(r"Sect\.~S\d of the supplementary material", "this Supplementary Information", u)
assert "main paper" not in u, re.findall(r".{40}main paper.{20}", u)
print("left-over section refs:", re.findall(r"Sect\.~S?\d[^ ]*", u))

# the two display items that left the main text
assert main[106].startswith("\\begin{table}") and main[126].startswith("\\end{table}"), (main[106], main[126])
motion = "\n".join(main[106:127]).replace("[!tb]", "[!ht]\n\\centering").replace("Sect.~S5 of the supplementary material", "the Supplementary Note above")
motion = re.sub(r"\\label\{tab:motion\}", "", motion)
assert main[162].startswith("\\begin{figure}") and main[166].startswith("\\end{figure}"), (main[162], main[166])
pipe = "\n".join(main[162:167]).replace("[!tb]", "[!ht]").replace("{figures/", "{").replace("width=0.74\\linewidth", "width=0.8\\linewidth")
pipe = re.sub(r"\\label\{fig:pipeline\}", "", pipe)
k = u.rindex("\\end{document}")
u = u[:k] + motion + "\n\n" + pipe + "\n\n" + u[k:]
(HERE / "uwvo_srep_supplement.tex").write_text(u, encoding="utf8")
print("written")
