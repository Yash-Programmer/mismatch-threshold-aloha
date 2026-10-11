# Research code and data

The implementation follows the `PRE_COST_POST_RESET_V1` slot convention: source transition,
pre-access mismatch-age charge and access, collision outcome, post-access reset, and feedback
evolution.

From the enclosing artifact root:

```powershell
python -m pip install -r .\artifact\requirements.txt
$env:PYTHONPATH = (Resolve-Path .\artifact\src).Path
python -m pytest .\artifact\tests -q
python .\artifact\experiments\phase4_validate.py
```

Seed-level rows are retained so every reported statistic can be audited without rerunning the full
Monte Carlo policy search.
