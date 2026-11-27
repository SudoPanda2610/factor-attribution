import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from run import run


class Tests(unittest.TestCase):
 def test_report_reconciles(self):
  factors = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']
  dates = pd.bdate_range('2020-01-01', periods=240)
  rng = np.random.default_rng(42)
  returns = rng.normal(0.0005, 0.01, (len(dates), len(factors)))
  coefficients = np.array([1.2, -0.4, 0.7, 0.3, -0.6, 0.9])
  intercept = 0.0002
  risk_free = np.linspace(0.00001, 0.0001, len(dates))
  split = int(len(dates) * 0.7)
  window = 60
  for end in range(split, len(dates)):
   self.assertEqual(np.linalg.matrix_rank(np.column_stack((np.ones(window), returns[end-window:end]))), 7)
  # Loader factor inputs are percentages; portfolio inputs are decimal returns.
  frame = pd.DataFrame(returns * 100, index=dates, columns=factors)
  frame['RF'] = risk_free * 100
  expected_contributions = returns[split:].mean(axis=0) * coefficients
  for shock in (0.0, 0.003):
   with self.subTest(final_return_shock=shock):
    portfolio = pd.Series(risk_free + intercept + returns @ coefficients, index=dates, name='portfolio')
    # The final shock is never in a training window, leaving a known nonzero residual.
    portfolio.iloc[-1] += shock
    with patch('run.french', return_value=frame.drop(columns='Mom')), \
         patch('run.momentum', return_value=frame['Mom']), \
         patch('run.size_portfolio', return_value=portfolio):
     report = run(window)
    self.assertEqual(report['n'], len(dates))
    self.assertEqual(report['train'], split)
    self.assertEqual(report['holdout'], len(dates) - split)
    self.assertEqual(set(report['exposure_mean']), set(factors))
    self.assertEqual(set(report['contribution_mean']), set(factors))
    np.testing.assert_allclose([report['exposure_mean'][k] for k in factors], coefficients, rtol=0, atol=1e-12)
    np.testing.assert_allclose([report['contribution_mean'][k] for k in factors], expected_contributions, rtol=0, atol=1e-12)
    self.assertLess(report['reconciliation_max_error'], 1e-12)
    self.assertAlmostEqual(report['mean_abs_residual'], shock / report['holdout'], places=12)
    for offset, row in enumerate(report['rows']):
     index = split + offset
     self.assertEqual(row['date'], str(dates[index].date()))
     self.assertAlmostEqual(row['const'], intercept, places=12)
     np.testing.assert_allclose([row[k] for k in factors], returns[index] * coefficients, rtol=0, atol=1e-12)
     self.assertAlmostEqual(row['realized'], portfolio.iloc[index] - risk_free[index], places=12)
     self.assertAlmostEqual(row['const'] + sum(row[k] for k in factors) + row['residual'], row['realized'], places=12)


if __name__ == '__main__':
 unittest.main()
