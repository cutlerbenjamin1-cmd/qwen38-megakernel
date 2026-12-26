"""The delta-net state of a batched launch's lanes, written back only when it must be (qwen38_mk.cu: dnb_commits, dn_lanes,
lane_main_control), without a GPU: the rule itself, cut out of the source, over every row count and every number of accepted
drafts. A launch at position n with the state at dn_c replays the np = n - dn_c events between them from the kvgb ring."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def const(name, text):
    m = re.search(rf"\b{name} = ([^,;]+)[,;]", text)
    assert m, name
    return m.group(1)


class LaneState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mk, sh = (Path(ROOT, f).read_text(encoding="utf-8") for f in ("qwen38_mk.cu", "mk_shared.cuh"))
        env = {"MAXT": int(const("MAXT", sh)), "MK_MAXD": 8}
        for k in ("MAXD", "CONV_RING", "KV_RING", "H_RING"):
            env[k] = eval(const(k, sh), {}, env)
        cls.env = env
        rule = re.search(r"bool dnb_commits\(int np, int T\) \{ return (.*?); \}", mk).group(1)
        cls.commits = staticmethod(lambda np, T: eval(rule, {}, {**env, "np": np, "T": T}))
        slot = re.search(r"int lane_slot\(int T\) \{ return (.*?); \}", sh).group(1)
        assert slot == "T <= 5 ? T : MAXT", slot
        cls.slot = staticmethod(lambda T: T if T <= 5 else env["MAXT"])

    def reached(self, rows):
        """every np that launches of the given row counts can meet, a lane's launches in any order"""
        seen, todo = {0}, [0]
        while todo:
            np = todo.pop()
            for T in rows:
                for a in range(T):  # accepted drafts: the launch emits a + 1 tokens
                    nxt = a if self.commits(np, self.slot(T)) else np + a + 1
                    if nxt not in seen:
                        seen.add(nxt)
                        todo.append(nxt)
        return seen

    def test_the_replay_holds(self):
        """dn_core and dn_core_b take MAXD - 1 replayed events beside T new ones, the kvgb ring keeps them all until the replay"""
        e = self.env
        for np in self.reached(range(1, e["MAXT"] + 1)):
            self.assertLessEqual(np, e["MAXD"] - 1)
            for T in range(1, e["MAXT"] + 1):
                self.assertLessEqual(np + self.slot(T), e["KV_RING"])

    def test_a_rewind_to_the_state_finds_its_rows(self):
        """a truncate or a checkpoint at dn_c reads the conv rows dn_c - 3 .. dn_c - 1 and the h row dn_c - 1: no launch that left the
        state behind has written over them"""
        e = self.env
        for np in self.reached(range(1, e["MAXT"] + 1)):
            for T in range(1, e["MAXT"] + 1):
                if not self.commits(np, self.slot(T)):  # rows n .. n + T - 1 written, the state still at n - np
                    self.assertGreater(-np - 3, self.slot(T) - 1 - e["CONV_RING"])
                    self.assertGreater(-np - 1, self.slot(T) - 1 - e["H_RING"])

    def test_every_second_launch_writes(self):
        """four rows a lane: never two launches in a row without a write once drafts are accepted, never two with one at full acceptance"""
        np, writes = 0, []
        for _ in range(40):
            c = self.commits(np, 4)
            writes.append(c)
            np = 3 if c else np + 4
        self.assertEqual(writes[:4], [False, True, False, True])
        self.assertEqual(sum(writes), 20)

    def test_the_host_agrees_with_the_kernel(self):
        """dn_c stays exactly when dn_lanes did not write: both ask the same rule with the same numbers"""
        mk = Path(ROOT, "qwen38_mk.cu").read_text(encoding="utf-8")
        self.assertIn("!lazy || dnb_commits(n - d, T)};", mk)
        self.assertIn("switch (lane_slot(P.ln[it / NVH].T)) {", mk)
        self.assertIn("!dnb_commits(np, lane_slot(T))) c->dn_c = d;", mk)


if __name__ == "__main__":
    unittest.main()
