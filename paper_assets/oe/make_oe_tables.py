"""Build paper_assets/oe/tables/t_status_oe.tex: the gate-outcome table of the JIRS master (jirs/tables/t_status.tex,
generated from the canonical results) transposed to streams-as-rows so that it fits the text width at a readable size.
No value is typed by hand; the cells are copied from the generated table.

    python paper_assets/oe/make_oe_tables.py
"""
from pathlib import Path

BS = chr(92)  # backslash
HERE = Path(__file__).resolve().parent
src = (HERE.parent / "jirs" / "tables" / "t_status.tex").read_text(encoding="utf-8")
body = src.split(BS + "midrule")[1].split(BS + "bottomrule")[0]
rows = [[c.strip() for c in ln.strip().rstrip(BS).split("&")] for ln in body.strip().split("\n")]
streams = ["raw", "CLAHE", "HE+Denoise", "CLAHE+Sharpen", "FUnIE-GAN", "U-Shape", "Semi-UIR"]
assert len(rows) == 5 and all(len(r) == 15 for r in rows), rows
# the column order of the source table must be the stream order used here
for s in streams:
    assert s in src.split(BS + "midrule")[0], s
names = [r[0].replace(" (MI)", "") for r in rows]
EOL = " " + BS + BS
out = [BS + "begin{tabular}{@{}l" + "cc" * len(rows) + "@{}}", BS + "toprule",
       "Image stream & " + " & ".join(BS + "multicolumn{2}{c}{%s}" % n for n in names) + EOL,
       " & " + " & ".join(["MC-1 & MC-2"] * len(rows)) + EOL, BS + "midrule"]
for j, s in enumerate(streams):
    out.append(s + " & " + " & ".join(r[1 + 2 * j] + " & " + r[2 + 2 * j] for r in rows) + EOL)
out += [BS + "bottomrule", BS + "end{tabular}"]
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "tables" / "t_status_oe.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))

# ---- raw-baseline table with the RPE given as RMS / median (the medians are the generated macros of numbers.tex)
TAG = {"TartanVO": "TartanVO", "DPVO": "DPVO", "DROID-SLAM": "DROIDSLAM", "ORB-SLAM3 (MI)": "ORBSLAM",
       "VINS-Fusion (MI)": "VINSFusion"}
SEQ = {"MC-1": "One", "MC-2": "Two"}
numbers = (HERE / "numbers.tex").read_text(encoding="utf-8")
raw = (HERE / "tables" / "t_raw.tex").read_text(encoding="utf-8").split("\n")
out = []
for ln in raw:
    c = [x.strip() for x in ln.rstrip(BS).rstrip().split("&")]
    if len(c) == 9 and c[0] in TAG:
        for col, kind in ((6, "T"), (7, "R")):
            macro = "%sRaw%sRpe%sMed" % (TAG[c[0]], SEQ[c[1]], kind)
            assert (BS + "newcommand{" + BS + macro + "}") in numbers, macro
            c[col] = c[col] + r"\,/\," + BS + macro
        ln = " & ".join(c) + EOL
    out.append(ln)
(HERE / "tables" / "t_raw_oe.tex").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
