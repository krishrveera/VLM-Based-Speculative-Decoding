import unittest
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
