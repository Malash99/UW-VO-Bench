# Manuscript version log — `uwvo_jirs.tex` (JIRS)

Each version = a git tag `paper-vX.Y` + a frozen copy in `versions/vX.Y/` (PDF, .tex, canonical CSV).
Create a new version with `python scripts/paper_snapshot.py --version X.Y --note "..."`.
The working draft is always `paper_assets/jirs/uwvo_jirs.tex`; frozen copies are never edited.

| Version | Date | Git tag / commit | What changed | Status |
|---|---|---|---|---|
| **v1.0** | 2026-08-27 | `paper-v1.0` / `bcfc0d9` | First complete, number-verified draft. 88 cells from `benchmark_rescored.csv` (60 OK, 16 scale-flagged, 8 collapse, 2 yield, 2 crash). Five systems × 7 image streams × 2 sequences; corrected gravity-aligned depth anchoring (exp_197–199); internal referee pass applied. Figures: Sim(3)-vs-SE(3) scatter, enhancement heat-map. | internal draft — not submission-ready (corresponding e-mail + Declarations placeholders) |
| v1.1 | (in progress) | — | Add qualitative figures: image-stream panel (raw + 6 enhancements), top-down trajectory overlays (raw baselines; best cells; a scale-collapse failure), pGT-provenance statement strengthened with the bag-topic audit (no motion-capture topic exists). | — |

## Reference (pseudo-ground-truth) provenance — answered 2026-08-30
The MC-Lab bags contain **no motion-capture topic** (`/tf` and all topics listed in the audit). The only reference is
`mclab_<n>_baseline.tum`, the output of ReAqROVIO (refractive VIO) run by the dataset authors. All errors in every
version of this paper are therefore measured against a VIO estimate, not against mocap.
| v1.1 | 2026-08-30 | `paper-v1.1` / `448acce` | Qualitative figures added (image-stream panel, Sim(3)-aligned trajectory overlays for raw and best cells, inertial failure asymmetry); pGT provenance statement backed by a bag-topic audit (no motion-capture topic exists); versioning system (paper_snapshot.py, CHANGELOG) | internal draft |
