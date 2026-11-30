"""Report import and research-readiness safety tests."""
import io
import json
import unittest

import research_report


def fixture():
    data = {"status":"UNVALIDATED - historical research and model selection",
            "needs_recovery_attribution":True,
            "validation_2021_2022":[],
            "previously_consulted_2023_onward":[]}
    for split in research_report.REQUIRED_SPLITS:
        data[split]=[
            {"window":w,"strategy":s,"months":20,
             "portfolio_cagr_pct":12.5,"spy_cagr_pct":10.0,
             "max_drawdown_pct":-15.0,"mean_rank_ic":0.01}
            for w in research_report.WINDOWS for s in research_report.STRATEGIES
        ]
    return data


class ResearchReportTests(unittest.TestCase):
    def test_valid_review_is_still_unvalidated(self):
        doc=research_report.load_review_json(io.BytesIO(json.dumps(fixture()).encode()))
        self.assertEqual(len(research_report.split_table(doc,"validation_2021_2022")),9)
        flags=research_report.research_readiness(doc)
        self.assertTrue(any(row["Status"]=="Outstanding" for row in flags))
        self.assertEqual(flags[-1]["Status"],"Outstanding")

    def test_invalid_report_rejected(self):
        with self.assertRaises(ValueError):
            research_report.load_review_json(io.BytesIO(b"not a json report"))
        doc=fixture()
        doc["validation_2021_2022"][0]["portfolio_cagr_pct"]=float("nan")
        with self.assertRaises(ValueError):
            research_report.load_review_json(io.BytesIO(json.dumps(doc).encode()))
        doc=fixture()
        doc["validation_2021_2022"].pop()
        with self.assertRaises(ValueError):
            research_report.load_review_json(io.BytesIO(json.dumps(doc).encode()))

    def test_unrecognized_split_fails(self):
        with self.assertRaises(ValueError):
            research_report.split_table(fixture(),"train")


if __name__=="__main__":
    unittest.main()
