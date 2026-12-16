import unittest
from unittest.mock import patch
from budget import reservation, SLOT, STARTUP, SHUTDOWN


class BudgetTest(unittest.TestCase):
    def test_no_credit_no_launch(self):
        for n in (0, float("nan"), 1, -1):
            with self.assertRaises(ValueError):
                reservation(n, [])

    def test_one_retry_even_if_run_ids_change(self):
        first = reservation(20, [])
        second = reservation(20, [first])
        self.assertLessEqual(first["reserved_s"] + second["reserved_s"], 2700)
        self.assertLessEqual(second["cumulative_estimate_usd"], 15)
        with self.assertRaises(ValueError):
            reservation(20, [first, second])

    def test_shorten_when_credits_low(self):
        small = reservation(3, [])
        self.assertLess(small["reserved_s"], SLOT)
        self.assertEqual(small["deadline_s"] + 60 + STARTUP + SHUTDOWN, small["reserved_s"])
        with self.assertRaises(ValueError):
            reservation(3, [small])

    def test_preflight_stays_cpu_only_even_after_both_launches(self):
        import modal_pilot as launcher

        with (patch.object(launcher, "configuration", return_value={}),
              patch.object(launcher, "cpu_preflight") as cpu,
              patch.object(launcher, "measure") as gpu,
              patch.object(launcher, "ledger") as ledger):
            launcher.main("check", credits=19, preflight=True)
            cpu.assert_called_once_with({})
            for flags in (dict(credits=0), dict(credits=19, smoke=True),
                          dict(credits=19, retry_fix="example")):
                with self.assertRaises(ValueError):
                    launcher.main("check", preflight=True, **flags)
            ledger.get.assert_not_called()
            ledger.get.return_value = {"run_id": "old", "reserved_s": SLOT}
            with self.assertRaisesRegex(ValueError, "Both launches"):
                launcher.main("new", credits=19, retry_fix="example")
            cpu.assert_called_once()
            ledger.put.assert_not_called()
            gpu.spawn.assert_not_called()
