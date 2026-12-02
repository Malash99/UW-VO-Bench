"""Checks for the Scientific Reports version.

1. Claim preservation: the set of generated number macros used in (main + supplement) must be the same as in
   the Ocean Engineering version at tag paper-v1.9; nothing may vanish or appear.
2. Journal guidelines: main-text words, abstract words, display items, legend length, references, keywords.
3. Open author items: the AI-statement marker must be reported until the authors replace it.

Usage:  python paper_assets/srep/check_srep.py
"""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OE = HERE.parent / "oe"
defined = set()
for f in OE.glob("numbers*.tex"):
    defined |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", f.read_text(encoding="utf8")))


def used(*files):
    out = set()
    for f in files:
        out |= set(re.findall(r"\\([A-Za-z]+)", f.read_text(encoding="utf8"))) & defined
    return out


oe = used(OE / "uwvo_oe.tex", OE / "uwvo_oe_supplement.tex")
sr = used(HERE / "uwvo_srep.tex", HERE / "uwvo_srep_supplement.tex")
print(f"number macros used: OE {len(oe)}, SREP {len(sr)}")
print("  vanished:", sorted(oe - sr))
print("  appeared:", sorted(sr - oe))

s = (HERE / "uwvo_srep.tex").read_text(encoding="utf8")
print(subprocess.run(["python", str(HERE / "count_words.py")], capture_output=True, text=True).stdout.strip())
kw = re.search(r"\\keywords\{(.*?)\}", s).group(1)
print("keywords:", len(kw.split(",")), "(limit 6)")
title = re.search(r"\\title\[[^\]]*\]\{(.*?)\}", s).group(1)
print("title words:", len(title.split()), "(limit 20) ->", title)
bbl = (HERE / "uwvo_srep.bbl").read_text(encoding="utf8")
print("references:", bbl.count("\\bibitem"), "(guideline 60)")
print("footnotes:", s.count("\\footnote{"), "| 'significant':", len(re.findall(r"significan", s)), "| Eq. style left:", len(re.findall(r"Eq\.~", s)))
print("bare supplement refs (should be 0):", len(re.findall(r"(?<!Supplementary )(?:Tables?|Figs?\.)~S\d", s)), "| 'Sect.~S':", len(re.findall(r"Sect\.~S", s)))
print("AUTHOR ITEM OPEN - AI statement marker present:", "AUTHOR-AI-STATEMENT" in s)
for f in ["uwvo_srep", "uwvo_srep_supplement"]:
    log = (HERE / f"{f}.log").read_text(encoding="latin1")
    print(f, "| errors", len(re.findall(r"^!", log, re.M)), "| warnings", len(re.findall(r"Warning", log)), "| overfull", log.count("Overfull"),
          "|", re.findall(r"Output written.*", log))
