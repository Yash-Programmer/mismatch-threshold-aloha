# Mismatch-Threshold ALOHA reproducibility artifact

This artifact supports the results in *Mismatch-Threshold ALOHA: Bifurcations,
Finite-Population Analysis, and Heterogeneous Estimation* (manuscript PEVA-D-26-00291).
It contains the implementation, tests, experiment configurations, seed-level data, derived
summaries, figure generators, figures, and manuscript source used for the reported results.

## Contents

- `artifact/src/mta_revision/`: analytical and simulation implementation.
- `artifact/tests/`: timing, fixed-point, finite-population, estimator, feedback, and event tests.
- `artifact/configs/`: experiment configurations.
- `artifact/experiments/`: validation, simulation, aggregation, and figure scripts.
- `artifact/results/raw/`: seed-level evaluation records.
- `artifact/results/summary/`: reported aggregates and validation records.
- `artifact/figures/`: figures generated from the included records.
- `manuscript/`: LaTeX source and the figures used in the article.
- `RESULT_MANIFEST.sha256`: SHA-256 digest for every payload file.

## Environment

The reference environment uses Python 3.10. Install the pinned dependencies from the artifact root:

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r .\artifact\requirements.txt
```

## Fast verification

```powershell
$env:PYTHONPATH = (Resolve-Path .\artifact\src).Path
python -m pytest .\artifact\tests -q
python .\artifact\experiments\phase4_validate.py
```

The test suite contains 53 unit, property, and regression tests. The aggregate validator reconstructs
9,936 reported statistics from 3,020 raw evaluation rows, verifies seed separation, count identities,
configuration hashes, and implementation hashes, and requires zero raw-to-summary discrepancy.

## Figure regeneration

The following commands regenerate the seven result figures from included summaries and raw records:

```powershell
python .\artifact\experiments\phase2_make_figures.py
python .\artifact\experiments\phase3_make_figures.py
python .\artifact\experiments\phase4_make_figures.py
```

The scripts write matching copies to `artifact/figures/` and `manuscript/`.

## Optional Monte Carlo reruns

The validation and policy scripts in `artifact/experiments/` can regenerate the included records.
The complete policy-search matrix is computationally expensive; auditing the included seed-level rows
is the recommended reviewer workflow. Each experiment script records its configuration and seed
family in the corresponding result files.

## Manuscript build

From `manuscript/`, build the clean article with:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main_clean.tex
bibtex main_clean
pdflatex -interaction=nonstopmode -halt-on-error main_clean.tex
pdflatex -interaction=nonstopmode -halt-on-error main_clean.tex
```

Use `main.tex` instead of `main_clean.tex` for the blue-marked revision.

## Integrity, license, and citation

Verify every manifest row by computing SHA-256 over the named relative path. Software is supplied
under the MIT License. Citation metadata are in `CITATION.cff`; the manuscript text remains subject
to the authors' and journal's publication terms.
