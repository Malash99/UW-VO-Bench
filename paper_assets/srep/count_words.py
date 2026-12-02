"""Word count of the Scientific Reports manuscript, section by section.

The journal's 4,500-word guideline covers the main text (Introduction, Results, Discussion) and excludes the
abstract, Methods, references and figure legends. Number macros are counted as one word each, which texcount
does not do.

Usage:  python paper_assets/srep/count_words.py
"""
import re
from pathlib import Path

s = (Path(__file__).resolve().parent / "uwvo_srep.tex").read_text(encoding="utf8")


def words(t):
    t = re.sub(r"\\begin\{(figure|table|sidewaystable|align|equation|itemize|enumerate)\*?\}.*?\\end\{\1\*?\}",
               lambda m: m.group(0) if m.group(1) in ("itemize", "enumerate") else " ", t, flags=re.S)
    t = re.sub(r"\\(label|ref|citep|citet|cite|input|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\(sub)*section\*?|\\paragraph|\\textbf|\\textit|\\emph|\\texttt|\\item|\\begin\{[a-z]*\}|\\end\{[a-z]*\}", " ", t)
    t = re.sub(r"\\[,;%&_ ]", "", t)
    t = re.sub(r"\\[A-Za-z]+(\{\})?", " N ", t)      # remaining macros are generated numbers or names
    t = re.sub(r"[{}~]", " ", t)
    return len([w for w in t.split() if re.search(r"[A-Za-z0-9]", w)])


def cut(a, b):
    i = s.index(a); j = s.index(b, i)
    return s[i:j]


parts = {
    "Introduction": cut("\\section{Introduction}", "\\section{Results}"),
    "Results": cut("\\section{Results}", "\\section{Discussion}"),
    "Discussion": cut("\\section{Discussion}", "\\section{Methods}"),
    "Methods": cut("\\section{Methods}", "\\backmatter"),
}
ab = re.search(r"\\abstract\{(.*?)\}\n", s, re.S).group(1)
n = {k: words(v) for k, v in parts.items()}
for k, v in n.items():
    print(f"{k:13s} {v:5d}")
main = n["Introduction"] + n["Results"] + n["Discussion"]
print(f"{'MAIN TEXT':13s} {main:5d}   (guideline: 4,500)")
print(f"{'Abstract':13s} {words(ab):5d}   (guideline: 200)")
caps = re.findall(r"\\caption\{(.*?)\}\\label", s, re.S)
print("legend words:", [words(c) for c in caps], "(guideline: 350 each)")
print("display items:", len(re.findall(r"\\begin\{(?:figure|table|sidewaystable)\}", s)), "(guideline: 8)")
