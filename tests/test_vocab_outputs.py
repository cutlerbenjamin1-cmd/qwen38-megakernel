"""tools/vocab_outputs.py, the draft vocabulary's model-output extension, on small spec logs: the base list is kept as is,
then the ids the logs emit outside it, those of at least --min-prompts distinct prompts first, each family's share of
its own emitted tokens summed (every family weighs the same), ties by count, then id; an even count of them."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "vocab_outputs.py"


def spec_log(path, reqs):
    """a spec log of requests [(prompt ids, [emitted ids per cycle])], in slog_prompt / slog_cycle's line forms"""
    with open(path, "w", encoding="utf-8") as f:
        for prompt, cycles in reqs:
            f.write(json.dumps({"prompt": len(prompt), "n0": 0, "ids": prompt}, separators=(",", ":")) + "\n")
            for i, o in enumerate(cycles):
                f.write('{"n":%d,"T":1,"a":0,"nd":0,"cp":0,"d":[],"tg":[%d],"o":[%s],"q":[[1,2,3,4]]}\n'
                        % (len(prompt) + i, o[0], ",".join(map(str, o))))


class VocabOutputs(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="mk-vocabout-")
        self.base = list(range(10))
        with open(os.path.join(self.dir, "base.bin"), "wb") as f:
            f.write(struct.pack("<10i", *self.base))
        # family a: 6 emitted tokens over 2 prompts; family b: 5 over 1 prompt (5 is a base id: counted, never added)
        spec_log(os.path.join(self.dir, "a.jsonl"), [([1, 2, 3], [[20, 21], [20, 22]]), ([4, 5], [[20, 23]])])
        spec_log(os.path.join(self.dir, "b.jsonl"), [([7], [[21, 21], [24, 24, 24]])])

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_tool(self, k, *extra):
        out = os.path.join(self.dir, "out.bin")
        r = subprocess.run([sys.executable, "-I", str(TOOL), os.path.join(self.dir, "base.bin"), out, str(k),
                            "a=" + os.path.join(self.dir, "a.jsonl"), "b=" + os.path.join(self.dir, "b.jsonl"), *extra],
                           capture_output=True, text=True, timeout=60)
        if r.returncode:
            return r.returncode, r.stderr
        raw = open(out, "rb").read()
        ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
        self.assertEqual(ids[:10], self.base)
        return 0, ids[10:]

    def test_rank(self):
        # scores: 21 = 1/6 + 2/5, 20 = 3/6 (2 prompts each); 24 = 3/5, 22 = 23 = 1/6 (one prompt each)
        self.assertEqual(self.run_tool(4), (0, [21, 20, 24, 22]))
        self.assertEqual(self.run_tool(2), (0, [21, 20]))
        self.assertEqual(self.run_tool(4, "--min-prompts", "1"), (0, [24, 21, 20, 22]))

    def test_even_counts(self):
        self.assertEqual(self.run_tool(6), (0, [21, 20, 24, 22]))  # (5 candidates: 4 of them)
        self.assertEqual(self.run_tool(0), (0, []))
        rc, err = self.run_tool(3)
        self.assertNotEqual(rc, 0)
        self.assertIn("even", err)


if __name__ == "__main__":
    unittest.main()
