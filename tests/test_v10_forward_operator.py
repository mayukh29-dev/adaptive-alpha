"""Verify operator-runner never records without explicit request and green gate."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from research.v10_forward_operator import run_pair


class OperatorRunnerTests(unittest.TestCase):
    @patch("research.v10_forward_operator.subprocess.run")
    def test_default_never_records(self,runner):
        runner.return_value=SimpleNamespace(returncode=0)
        result=run_pair("python","preflight.py","forward.py","history","master","ledger")
        self.assertEqual(result,"PREFLIGHT_PASSED_NO_SNAPSHOT")
        self.assertEqual(runner.call_count,1)

    @patch("research.v10_forward_operator.subprocess.run")
    def test_block_never_records(self,runner):
        runner.return_value=SimpleNamespace(returncode=2)
        with self.assertRaisesRegex(RuntimeError,"blocked"):
            run_pair("python","preflight.py","forward.py","history","master","ledger",True)
        self.assertEqual(runner.call_count,1)

    @patch("research.v10_forward_operator.subprocess.run")
    def test_explicit_record_only_after_pass(self,runner):
        runner.side_effect=[SimpleNamespace(returncode=0),SimpleNamespace(returncode=0)]
        result=run_pair("python","preflight.py","forward.py","history","master","ledger",True)
        self.assertEqual(result,"SNAPSHOT_COMMAND_COMPLETED")
        self.assertEqual(runner.call_count,2)
        self.assertIn("snapshot",runner.call_args_list[1].args[0])


if __name__=="__main__":
    unittest.main()
