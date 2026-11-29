"""Tests of the benchmark scripts (bench/*.py, bench/suite/*.py) without a GPU, a model or a server of the engine: the
request parameters they send and the numbers they derive, on canned engine output and stub servers."""
import importlib.util
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(rel, name):
    """a bench script as a module (its main() not run)"""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel.split("/")))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(spec.origin))  # (the suite's clients import common from their directory)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(os.path.dirname(spec.origin))
    return mod


def stub(d, name, src):
    """an executable #! Python script in d"""
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(f"#!{sys.executable}\n{src}")
    os.chmod(p, 0o755)
    return p


# qwen38_mk's decode line for a run of 1023 tokens after the first in 7 s (seed 1000), 511 in 4 s (seed 1001): the rates
# as the CLI rounds them
STUB_THINK_CLI = r'''
import sys
seed = sys.argv[sys.argv.index("--seed") + 1]
n, s = (1023, 7.0) if seed == "1000" else (511, 4.0)
sys.stderr.write("[mk] prompt 40 tok in 0.050 s (800.0 tok/s)\n[mk] decode %d tok in %.3f s = %.2f tok/s | cycles 300, "
                 "accepted 600/900 drafts (66.7%%), 3.41 tok/cycle\n" % (n, s, n / s))
'''


@unittest.skipIf(os.name == "nt", "the stub engines run as #! scripts")
class ThinkBenchTests(unittest.TestCase):
    def test_the_token_weighted_rate_takes_the_measured_decode_time(self) -> None:
        tb = load("bench/think_bench.py", "think_bench")
        with tempfile.TemporaryDirectory() as d:
            tb.MK, tb.TMP = stub(d, "qwen38_mk", STUB_THINK_CLI), d
            res = tb.run_mk(["a prompt"], 2, 1024, 4)
        # a run's tokens count the first one, as llama-server's predicted_n does (1024 and 512); its time is the CLI's
        # decode time (7 s and 4 s), not (decoded + 1) / rate
        self.assertEqual([res[(0, s)]["n"] for s in (0, 1)], [1024, 512])
        self.assertAlmostEqual(tb.tok_weighted(res), 1536 / 11.0, delta=0.005)
        self.assertAlmostEqual(tb.tok_weighted({(0, 0): {"n": 300, "tps": 150.0, "sec": 2.0}}), 150.0)


class SuiteQuestionTests(unittest.TestCase):
    def test_each_set_asks_for_its_answer_length(self) -> None:
        C = load("bench/suite/common.py", "suite_common")
        item = {"question": "q", "category": "law", "options": ["a", "b", "c"], "labels": ["A", "B"], "texts": ["x", "y"],
                "problem": "p", "prompt": "def f():\n", "context": "c", "choice_A": "1", "choice_B": "2", "choice_C": "3",
                "choice_D": "4"}
        got = {name: fn(item)[1:] for name, fn in C.QA_SETS}
        # (max_tokens, thinking): MMLU-Pro 4,096, so that a reply gets to its choice (1,024 cuts about a third of them)
        self.assertEqual(got, {"gsm8k": (768, False), "mmlu_pro": (4096, False), "arc_c": (8, False), "math500": (1536, False),
                               "humaneval": (768, False), "niah": (64, False), "longbench_v2": (128, False),
                               "math500_think": (8192, True)})


if __name__ == "__main__":
    unittest.main()
