"""RETIRED since v1.6: uwvo_oe.tex is now hand-maintained (shortened, supplementary tables split out to follow the
Ocean Engineering guide). Running this script would overwrite those edits with the JIRS body. Kept for reference only.

Original purpose: regenerate paper_assets/oe/uwvo_oe.tex (Elsevier elsarticle, Ocean Engineering) from the JIRS master.

The OE file's front matter (documentclass ... \section{Introduction}) and tail (\section*{CRediT ...} ... \end{document})
are hand-maintained and preserved verbatim; only the body between them is replaced by the JIRS body with the
table/figure paths rewritten. Abstract, highlights and keywords in the OE front matter are refreshed from the JIRS file.
"""
import re
root = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/"
src = open(root + "paper_assets/jirs/uwvo_jirs.tex", encoding="utf-8").read()
oe_path = root + "paper_assets/oe/uwvo_oe.tex"
oe = open(oe_path, encoding="utf-8").read()

body = src[src.index("\\section{Introduction}"):src.index("\\backmatter")]
body = body.replace("\\input{tables/", "\\input{../jirs/tables/").replace("{figures/", "{../jirs/figures/")
# the HAUD table is a sidewaystable in sn-jnl (which rejects tabular inside \resizebox); elsarticle gets a scaled upright table
body = (body.replace("\\begin{sidewaystable}", "\\begin{table}[t]").replace("\\end{sidewaystable}", "\\end{table}")
            .replace("\\scriptsize\\setlength{\\tabcolsep}{3pt}\\input{../jirs/tables/t_mocap_haud}",
                     "\\scriptsize\\setlength{\\tabcolsep}{3pt}\\resizebox{\\textwidth}{!}{\\input{../jirs/tables/t_mocap_haud}}"))
# elsarticle appends its own period after \paragraph titles; sn-jnl does not
body = re.sub(r"(\\paragraph\{[^}]*?)\.\}", r"\1}", body)
abstract = src[src.index("\\abstract{") + len("\\abstract{"):src.index("}\n\n\\keywords")]

head = oe[:oe.index("\\section{Introduction}")]
tail = oe[oe.index("\\section*{CRediT authorship contribution statement}"):]
# refresh abstract
a0 = head.index("\\begin{abstract}\n") + len("\\begin{abstract}\n"); a1 = head.index("\n\\end{abstract}")
head = head[:a0] + abstract + head[a1:]
# acknowledgements / data availability in the tail come from the JIRS backmatter
bm = src[src.index("\\backmatter"):]
def bmhead(name):
    m = re.search(r"\\bmhead\{" + re.escape(name) + r"\}\n(.*?)\n\n", bm, flags=re.S)
    return m.group(1) if m else None
for sec, name in (("Data availability", "Data and code availability"), ("Acknowledgements", "Acknowledgements")):
    txt = bmhead(name)
    if txt is None:
        continue
    m = re.search(r"(\\section\*\{" + sec + r"\}\n)(.*?)(\n\n)", tail, flags=re.S)
    if m:
        tail = tail[:m.start(2)] + txt + tail[m.end(2):]
open(oe_path, "w", encoding="utf-8").write(head + body + tail)
print("written", oe_path, "body chars", len(body))
