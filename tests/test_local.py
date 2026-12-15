"""CPU unit tests for the parser, prompt, worked-solution targets, curriculum and shipped artifacts.

Run from the repository root:  python -m unittest discover -s tests -v
Tests that need the course CSVs (data/) or safetensors are skipped when those are missing.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.curriculum import LR_PHASES, lr_multiplier, plan_hash, planned_rows  # noqa: E402
from src.data import DATA_DIR, read_rows, training_rows  # noqa: E402
from src.prompt import messages  # noqa: E402
from src.reward import INVALID, arithmetic_reward, parse_answer  # noqa: E402

CHECKPOINTS = ROOT / "checkpoints"
SFT_RUN = CHECKPOINTS / "r14_sft_v9_reasoning"
FINAL_RUN = CHECKPOINTS / "r14_v11_seed123_grpo"
HAVE_DATA = (DATA_DIR / "train.csv").exists()


def run_config(run):
    return json.loads((run / "run_config.json").read_text())


class TestParserAndReward(unittest.TestCase):
    def test_course_parser(self):
        self.assertEqual(parse_answer("Working: 5 + 2 = 7\nFINAL: 7"), 7)
        self.assertEqual(parse_answer("FINAL: -12"), -12)
        for text in ("7", "FINAL: 7\nFINAL: 8", "FINAL: 7.0", "FINAL: 7\nextra", ""):
            self.assertEqual(parse_answer(text), INVALID)

    def test_course_reward(self):
        self.assertEqual(arithmetic_reward(["FINAL: 7", "FINAL: 8", "7"], [7, 7, 7]), [1.0, 0.1, 0.0])


class TestPrompt(unittest.TestCase):
    def test_prompt_is_fixed_and_matches_the_runs(self):
        a, b = messages("12 + 3"), messages("(43 - 17) * 6")
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]["role"], "user")
        self.assertEqual(a[0]["content"].replace("12 + 3", "X"), b[0]["content"].replace("(43 - 17) * 6", "X"))
        for run in (SFT_RUN, FINAL_RUN):
            self.assertEqual(run_config(run)["prompt"], messages("EXPRESSION")[0]["content"])


class TestSchedule(unittest.TestCase):
    def test_restart_boundaries(self):
        for steps in (1200, 600):
            vals = [lr_multiplier(i, steps) for i in range(steps + 1)]
            self.assertEqual(vals[0], 0)
            self.assertEqual(vals[int(0.05 * steps)], 1)
            for lo, _, peak in LR_PHASES[1:]:
                self.assertAlmostEqual(vals[int(lo * steps)], peak)
            self.assertAlmostEqual(vals[-1], 0.05)


@unittest.skipUnless(HAVE_DATA, "course CSVs not in data/")
class TestTrainingData(unittest.TestCase):
    def test_worked_solutions_match_labels(self):
        from src.traces import reasoning_target, trace_hash

        rows = training_rows()
        self.assertEqual(len(rows), 1800)
        for r in rows:
            self.assertEqual(parse_answer(reasoning_target(r)), int(r["answer"]))
        self.assertEqual(trace_hash(rows), run_config(SFT_RUN)["training_trace_sha256"])
        with self.assertRaises(ValueError):
            reasoning_target(dict(rows[0], id="test_0000"))

    def test_curriculum_plans_reproduce(self):
        rows = training_rows()
        for run in (SFT_RUN, FINAL_RUN):
            c = run_config(run)
            plan = planned_rows(rows, c["steps"], c["rows_per_optimizer_step"], c["seed"], c["schedule"],
                                c["start_progress"])
            self.assertEqual(plan_hash(plan), c["plan_sha256"], run.name)


class TestShippedArtifacts(unittest.TestCase):
    def test_configs_match_runs(self):
        keys = {"steps": "steps", "lr": "learning_rate", "schedule": "schedule", "start_progress": "start_progress",
                "lr_policy": "lr_scheduler_type", "seed": "seed", "group": "group", "temperature": "temperature",
                "beta": "beta", "save_every": "save_every"}
        for run, name in ((SFT_RUN, "sft_v9.json"), (FINAL_RUN, "grpo_v11.json")):
            recipe, c = json.loads((ROOT / "configs" / name).read_text()), run_config(run)
            self.assertEqual(recipe["stage"], c["stage"])
            for k, v in recipe["args"].items():
                if k != "init_adapter":
                    self.assertEqual(c[keys[k]], v, (name, k))

    def test_adapter_within_parameter_cap(self):
        try:
            from src.verify import count_adapter_parameters
            n = count_adapter_parameters(FINAL_RUN / "adapter")
        except ImportError:
            self.skipTest("safetensors not installed")
        self.assertEqual(n, 946_176)
        self.assertLessEqual(n, 1_000_000)
        cfg = json.loads((FINAL_RUN / "adapter" / "adapter_config.json").read_text())
        self.assertEqual((cfg["r"], cfg["lora_alpha"], sorted(cfg["target_modules"])), (14, 28, ["q_proj", "v_proj"]))

    def test_submission_is_parsed_model_output(self):
        sub = read_rows(ROOT / "submissions" / "submission_v11_seed123.csv")
        with open(ROOT / "submissions" / "submission_v11_seed123.jsonl") as f:
            traces = [json.loads(line) for line in f]
        self.assertEqual(len(sub), 600)
        self.assertEqual(list(sub[0]), ["id", "answer"])
        for s, t in zip(sub, traces):
            self.assertEqual(s["id"], t["id"])
            self.assertEqual(int(s["answer"]), parse_answer(t["completion"]))
        if (DATA_DIR / "test.csv").exists():
            self.assertEqual([s["id"] for s in sub], [r["id"] for r in read_rows(DATA_DIR / "test.csv")])


if __name__ == "__main__":
    unittest.main()
