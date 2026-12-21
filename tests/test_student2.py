import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from phishguard.config import ARTIFACTS,RESULTS
from phishguard.evaluate import metrics,threshold_search
from app import app,load_bundle

class EvaluationAndAppTests(unittest.TestCase):
    def test_cost_and_threshold(self):
        y=np.array([0,0,1,1]); score=np.array([.05,.2,.28,.9])
        m=metrics(y,score,.5)
        self.assertEqual(m["fn"],1)
        self.assertEqual(m["cost"],5)
        t,_=threshold_search(y,score)
        self.assertLess(metrics(y,score,t)["cost"],m["cost"])

    def test_false_alarm_limit(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([.05, .30, .28, .9])
        cutoff, trials = threshold_search(y, scores)
        self.assertGreater(cutoff, .30)
        self.assertTrue(trials.loc[trials.threshold == cutoff, "eligible"].all())

    def test_final_results(self):
        results=pd.read_csv(RESULTS/"test_metrics.csv")
        self.assertEqual(len(results),6)
        self.assertTrue(((results.tn+results.fp+results.fn+results.tp)==results.n).all())
        self.assertTrue((results.roc_auc.between(0,1)).all())
        bundle=load_bundle()
        self.assertIn(bundle["model_name"],results.model.tolist())

    def test_equivalent_inputs(self):
        import re
        client = app.test_client()
        for host in ["example.com", "www.example.org", "docs.example.net"]:
            scores = []
            for suffix in ["", "/", "/about", "/?page=2"]:
                response = client.post("/", data={"url": "https://" + host + suffix})
                self.assertEqual(response.status_code, 200)
                scores.append(re.search(rb"<strong>([0-9.]+)</strong>", response.data).group(1))
            self.assertEqual(len(set(scores)), 1)

    def test_app(self):
        self.assertTrue((ARTIFACTS/"model.joblib").is_file())
        client=app.test_client()
        self.assertEqual(client.get("/").status_code,200)
        response=client.post("/",data={"url":"https://example.com/"})
        self.assertEqual(response.status_code,200)
        self.assertIn(b"MODEL ASSESSMENT",response.data)
        self.assertIn(b"not a reliable probability",response.data)
        response=client.post("/",data={"url":"this is not a URL"})
        self.assertIn(b"Include http:// or https://",response.data)

if __name__=="__main__":
    unittest.main()
