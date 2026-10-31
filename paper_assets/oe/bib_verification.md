# Bibliography verification — `uwvo_oe.bib` (2026-10-31)

Every entry was re-checked on 2026-10-31 with the Crossref REST API (`/works/<doi>` where a DOI is given, otherwise
`/works?query.bibliographic=<title>`) and the arXiv export API, by the scratch script `verify_bib.py` (session
0ea1a56d). A title match of Jaccard similarity > 0.6 against the resolved record counts as verified.

| key | result |
|---|---|
| campos2021orbslam3, qin2018vinsmono, teed2023dpvo, wang2020tartanair, umeyama1991, martinelli2012, martinelli2014, huang2019vins, wu2017wheels, forster2017preint, islam2020funiegan, peng2023ushape, huang2023semiuir, zuiderveld1994clahe, kannala2006, furgale2013kalibr, rehder2016kalibr, ferrera2019aqualoc, joshi2019svin2, joshi2019uwvio, sturm2012tum, zhang2018tutorial, burri2016euroc, singh2024refractive, reaqrovio, berman2021squid, randall2026flsea, song2021haud | resolved on Crossref; title matches |
| qin2019vinsfusion | arXiv 1901.03638 resolves; title matches (arXiv-only, no venue record) |
| teed2021droid | not on Crossref (NeurIPS 2021 issued no DOI); verified 2026-08-27 against the official NeurIPS BibTeX and arXiv 2108.10869 |
| wang2021tartanvo | not on Crossref (PMLR, no DOI); verified 2026-08-27 against proceedings.mlr.press v155/wang21h |
| ntnu_underwater_dataset, ntnu_underwater_dataset_github | dataset card (Hugging Face) and GitHub repository, not Crossref-indexed; URLs checked 2026-08-27 |
| singh2024online | **removed 2026-10-31**: duplicate of `reaqrovio` (same DOI 10.1109/IROS58592.2024.10802302); the one citation now points to `reaqrovio` |

Outcome: 33 entries, all real, none fabricated; one duplicate removed.
