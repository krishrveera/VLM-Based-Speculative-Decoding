import unittest

from policy import Policy


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.p = Policy()
        for key in "abcde":
            self.p.acknowledge(self.p.begin(key, 17))

    def test_free_probe_once_per_bucket_even_on_failure(self):
        p = self.p
        self.assertFalse(p.admit(["a"], encoding=True))
        self.assertFalse(p.admit(["a"], waiting=2))
        for size, admitted in [(1, True), (1, False), (2, True), (4, False), (5, True)]:
            self.assertEqual(p.admit(list("abcde"[:size])), admitted)
        self.assertEqual(p.reasons, dict(encoding=1, queued=1, probe=3, missing_cost=2))

    def test_strict_margin_and_commits_per_sequence(self):
        p = self.p
        p.observe(2, 5.5)
        p.observe(4, 10, committed=8)
        self.assertFalse(p.admit(["a", "b"]))  # 2 * 5.5 == 1.10 * 10
        p.observe(2, 10, committed=6)
        self.assertTrue(p.admit(["a", "b", "c"]))
        self.assertEqual(p.reasons, dict(cost=1, remote=1))

    def test_skips_stale_work_eos_and_id_reuse(self):
        p = self.p
        p.observe(1, 8)
        p.observe(1, 10, committed=3)
        tag = p.current["a"]
        self.assertTrue(p.admit(["a"]))
        self.assertTrue(p.can_verify("a", tag))
        self.assertFalse(p.can_verify("b", tag))
        post_draft = p.commit("a", 2)
        p.acknowledge(post_draft)
        self.assertFalse(p.admit(["a"], waiting=1))
        post_skip = p.commit("a", 1)
        self.assertFalse(p.acknowledge(post_draft))
        self.assertFalse(p.can_verify("a", post_draft))
        self.assertFalse(p.admit(["a"]))
        self.assertTrue(p.acknowledge(post_skip))
        self.assertTrue(p.admit(["a"]))
        p.finish("a")
        self.assertFalse(p.can_verify("a", post_skip))
        p.acknowledge(p.begin("a", tag.length))
        self.assertFalse(p.can_verify("a", tag))
        self.assertEqual(p.stale, 4)
        self.assertEqual(p.reasons, dict(remote=2, queued=1, invalid_state=1))
