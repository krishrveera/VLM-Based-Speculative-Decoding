import unittest

from custom_schedule import admit, commit_tokens


class Scheduler(unittest.TestCase):
    def test_transition(self):
        self.assertEqual([admit("D", n) for n in (0, 1, 2, 3, 1)], [True, True, False, False, True])
        self.assertTrue(all(admit("C", n) for n in (0, 1, 3, 0)))
        self.assertFalse(admit("greedy", 0))

    def test_verify(self):
        proposal = ("a", 2, 7, 1)
        self.assertEqual(commit_tokens([7, 2], proposal, {9}, 2), ([7, 2], True))
        self.assertEqual(commit_tokens([1, 2], proposal, {9}, 2), ([1], False))
        self.assertEqual(commit_tokens([7, 2], proposal, {7}, 2), ([7], True))
        self.assertEqual(commit_tokens([7, 2], proposal, {9}, 1), ([7], True))
        self.assertEqual(commit_tokens([8], None, {9}, 2), ([8], False))
