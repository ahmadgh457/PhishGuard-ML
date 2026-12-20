import unittest
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from phishguard.config import DATA
from phishguard.features import extract_features, group_host, FEATURES
from phishguard.knn_scratch import ScratchKNN

class DataAndScratchTests(unittest.TestCase):
    def test_extraction(self):
        features=extract_features("https://example.com/a/b?x=1")
        self.assertEqual(list(features),FEATURES)
        self.assertEqual(features["host_length"], 11)
        self.assertEqual(features["host_dots"], 1)
        self.assertEqual(features["suffix_length"], 3)
        self.assertEqual(features["max_alpha_run"], 7)
        self.assertNotEqual(features, extract_features("https://news.example.com/"))
        self.assertEqual(group_host("https://www.example.com/"),"example.com")

    def test_hostname_consistency(self):
        for host in ["example.com", "sample.test", "news.example.org"]:
            expected = extract_features("https://" + host)
            for suffix in ["/", "/about", "/?q=1", "/docs/page#part"]:
                self.assertEqual(expected, extract_features("https://www." + host + suffix))

    def test_expanded_features(self):
        row = extract_features("https://support.example42.org/about")
        self.assertEqual(row["stem_digits"], 2)
        self.assertEqual(row["suffix_org"], 1)
        self.assertEqual(row["suffix_com"], 0)
        self.assertEqual(row["has_service_term"], 1)
        self.assertEqual(row["has_account_term"], 0)
        self.assertEqual(row["stem_length"], 9)
        self.assertEqual(row, extract_features("https://support.example42.org/verify"))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            extract_features("not-a-url")
        self.assertTrue(all(np.isnan(v) for v in extract_features(None,allow_missing=True).values()))

    def test_scratch_library(self):
        X=np.array([[0.,0.],[1.,0.],[3.,4.],[5.,4.]])
        y=np.array([0,0,1,1]); query=np.array([[.1,0.],[4.5,4.]])
        np.testing.assert_array_equal(ScratchKNN(k=1).fit(X,y).predict(query),
              KNeighborsClassifier(n_neighbors=1).fit(X,y).predict(query))

    def test_data_partitions(self):
        d=pd.read_csv(DATA/"features.csv.gz")
        self.assertGreaterEqual(len(d),2000)
        self.assertGreaterEqual(len(FEATURES),10)
        self.assertEqual(set(d.label.unique()),{0,1})
        self.assertEqual(d.sample_id.nunique(),len(d))
        self.assertEqual(d.groupby("group").split.nunique().max(),1)
        self.assertEqual(set(d.split),{"train","validation","test"})

if __name__=="__main__":
    unittest.main()
