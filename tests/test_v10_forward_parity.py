"""V10 parity audit invariants using synthetic daily-price panels."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from research.v10_forward_parity import reference_training


class ParityReferenceTests(unittest.TestCase):
    def test_reference_labels_only_mature_by_asof(self):
        # Use the original V10 features and reference implementation on a
        # deterministic synthetic panel with one ticker per sector for unit
        # checks; the full 107-name parity run is performed offline.
        import sys
        from pathlib import Path
        # Research scripts use local-only backtest_v82; CI doesn't ship it.
        # Unit-test the date/label selection with minimal dependency doubles.
        from types import SimpleNamespace
        days=pd.bdate_range("2020-01-01",periods=360)
        prices=pd.DataFrame({"SPY":np.linspace(100,120,len(days)),
                             "AAA":np.linspace(50,80,len(days))},index=days)
        monthends=prices.index.to_series().groupby(prices.index.to_period("M")).last().tolist()
        when=monthends[-2]
        feature=pd.DataFrame({"AAA":np.ones(len(days))},index=days)
        fields={"recovery":feature}
        bt=SimpleNamespace(month_end_signal_dates=lambda i:monthends)
        v10=SimpleNamespace(WARMUP=10,H=21,bt=bt,
            MODELS={"recovery":["recovery"]},BASELINES={})
        mature,x,y=reference_training(prices,fields,{"AAA":"Technology"},when,v10)
        self.assertTrue(all(row[1]<=when for row in mature))
        self.assertTrue(all(row[0]<=when-pd.Timedelta(days=0) for row in mature))
        self.assertEqual(x.shape[1],1)
        self.assertEqual(len(x),len(y))


if __name__=="__main__":
    unittest.main()
