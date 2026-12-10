"""Preserve training exceptions when simulator close terminates the process."""

import ast
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TrainEntrypointTest(unittest.TestCase):
    def run_entrypoint(self, training_body, script_name="train.py"):
        tree = ast.parse((ROOT / "legged_lab/scripts" / script_name).read_text(encoding="utf-8"))
        guard = next(
            node
            for node in tree.body
            if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
        )
        # Reproduce Kit fast shutdown without importing Isaac Sim or terminating the test process.
        script = (
            "import os\n"
            "class App:\n"
            "    def close(self):\n"
            "        print('SIMULATOR_CLOSED', flush=True)\n"
            "        os._exit(0)\n"
            "simulation_app = App()\n"
            "from types import SimpleNamespace\n"
            "launcher = SimpleNamespace(app=simulation_app)\n"
            "def train():\n"
            f"    {training_body}\n"
            "main = train\n"
            + ast.unparse(guard)
        )
        return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=15)

    def test_initialization_error_remains_visible_and_nonzero(self):
        result = self.run_entrypoint("raise RuntimeError('INITIALIZATION_FAILED')")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError: INITIALIZATION_FAILED", result.stderr)
        self.assertNotIn("SIMULATOR_CLOSED", result.stdout)

    def test_explicit_nonzero_exit_is_not_overwritten(self):
        result = self.run_entrypoint("raise SystemExit(7)")
        self.assertEqual(result.returncode, 7)
        self.assertNotIn("SIMULATOR_CLOSED", result.stdout)

    def test_completed_training_still_closes_the_simulator(self):
        result = self.run_entrypoint("print('TRAINING_COMPLETED', flush=True)")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.splitlines(), ["TRAINING_COMPLETED", "SIMULATOR_CLOSED"])

    def test_smoke_failure_is_not_hidden_by_simulator_close(self):
        result = self.run_entrypoint("raise RuntimeError('INVALID_CONTACT_DATA')", script_name="smoke_soccer.py")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError: INVALID_CONTACT_DATA", result.stderr)


if __name__ == "__main__":
    unittest.main()
