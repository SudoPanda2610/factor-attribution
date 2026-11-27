![Factor Attribution banner](assets/banner.svg)

# Factor Attribution

A rolling factor exposure and performance-attribution study using the Fama-French five-factor model plus momentum.

## Method

The pipeline downloads the official Ken French five-factor, momentum, and size-portfolio archives when absent and reuses local copies in `data/`. It does not hash or verify the archives. Returns are aligned by date, and the low-30% size portfolio's excess return is regressed on six factors plus an intercept.

The first 70% of aligned observations precedes evaluation. For each of up to 1,000 subsequent observations, the regression uses only the preceding `--window` observations (252 by default). The report:

- Reports `exposure_mean`, the mean rolling regression coefficient for each of the six factors (not factor-return contributions).
- Reports `contribution_mean`, the mean coefficient-times-current-factor-return contribution for each factor, in decimal-return units; the intercept is excluded.
- Reconciles realized excess returns with the six contributions, fitted intercept (`const`), and explicit unexplained `residual`.
- Summarizes mean absolute residual and maximum reconciliation error over the evaluated period, with the first three attribution rows included as examples.

It does not perform a separate exposure-stability test or report a full coefficient history.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
python -m unittest -v
```

Downloaded archives and generated reports remain outside version control.

The unittest uses deterministic synthetic returns and patched data loaders; it requires no downloads.

## Interpretation

Regression attribution explains covariance with observed factors. It does not establish causality, and a positive residual should not automatically be described as skill or alpha.
