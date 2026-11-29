"""Tests of the benchmark scripts (bench/*.py, bench/suite/*.py) without a GPU, a model or a server of the engine: the
request parameters they send and the numbers they derive, on canned engine output and stub servers."""
import importlib.util
import os
import sys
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
