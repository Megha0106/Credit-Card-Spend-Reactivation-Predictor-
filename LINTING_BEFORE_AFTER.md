# Linting — before/after (Task 4)

The module `reactivation_ml/core/metrics.py` is shipped un-formatted so you can
demonstrate the linting tools cleaning a real project file *in place*. Capture the
two screenshots below.

## BEFORE — show the lint errors
```
flake8 reactivation_ml/core/metrics.py --max-line-length=100
```
Reports 11 errors (missing whitespace, blank lines, an unused import).

## Apply the tools (fix in place)
```
# 1) remove the unused "from typing import Dict" line (black cannot delete unused code)
# 2) sort imports and auto-format:
isort --profile black reactivation_ml/core/metrics.py
black  --line-length 100 reactivation_ml/core/metrics.py
```

## AFTER — show it is clean
```
flake8 reactivation_ml/core/metrics.py --max-line-length=100
```
Reports 0 errors (no output).

That before -> after on the same real file is the evidence Task 4 asks for.
Afterwards you can also lint the whole package to show it is all clean:
```
flake8 reactivation_ml --max-line-length=100
```
