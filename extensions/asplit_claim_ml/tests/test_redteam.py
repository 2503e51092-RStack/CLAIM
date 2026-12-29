import unittest

import numpy as np
import pandas as pd

from asplit_claim import ml_claim_runner as R
from asplit_claim import ml_pair as MP


def part(start, n=200, t=0):
    y = np.arange(n) % 2
    return pd.DataFrame({"id": np.arange(start, start + n), "y": y, "base": 1 - y, "H": y,
                         "time": t, "entity": np.arange(start, start + n)})


def run(cal, test, ledger, ood=None, **kw):
    splits = {"cal": cal, "test": test, **({"ood": ood} if ood is not None else {})}
    return R.run_ml_claim_audit(splits, {"H1": "H"}, "id", "y", "base", ledger, **kw)


class RedTeam(unittest.TestCase):
    def test_trimmed_replay_and_ood_reuse_are_blocked(self):
        ledger = R.SplitLedger()
        test, ood = part(1000), part(2000)
        run(part(0), test, ledger, ood)
        for cal, again in ((part(0), test.iloc[1:]), (part(3000), ood)):
            with self.assertRaisesRegex(ValueError, "LEDGER_VIOLATION"):
                run(cal, again, ledger)

    def test_missing_values_rejected_without_using_the_shot(self):
        ledger = R.SplitLedger()
        cal, test = part(0), part(1000)
        for col in ("base", "H", "y", "entity"):
            bad = test.astype({col: float})
            bad.loc[0, col] = np.nan
            with self.assertRaisesRegex(ValueError, "missing"):
                run(cal, bad, ledger, entity_col="entity")
        run(cal, test, ledger, entity_col="entity")

    def test_conjunctive_needs_entity_ids(self):
        _, receipt = run(part(0, t=0), part(1000, t=1), R.SplitLedger(), time_col="time",
                         requested_mode="conjunctive")
        self.assertEqual(receipt["mode_allowed"], "strict_v262")
        self.assertFalse(MP.check_split_independence(set(), set(), domain_separated=True)[0])


if __name__ == "__main__":
    unittest.main()
