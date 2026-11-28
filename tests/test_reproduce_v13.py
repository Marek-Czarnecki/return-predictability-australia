import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import reproduce_v13 as r

class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = r.load_evidence(Path(__file__).resolve().parents[1] / 'data/v13')
    def test_identities_and_sample_sizes(self):
        v = r.verify(self.e).set_index('sample')
        self.assertEqual(v['n'].to_dict(), {'original_seven':7, 'july_full':22, 'march_full':23})
        np.testing.assert_allclose(v.loc['original_seven',['T','U','P']].astype(float), [0.153051485153,0.151701286408,0.001350198745], atol=1e-11)
    def test_tampered_decomposition_fails(self):
        e = dict(self.e); e['folds'] = e['folds'].copy(); e['folds'].loc[0,'U'] += .01
        with self.assertRaises(AssertionError): r.verify(e)
    def test_figure_three_inputs(self):
        nav = self.e['nav'].set_index(['sample','method'])
        self.assertAlmostEqual(nav.loc[('original_seven','chronological'),'top_10']*100,25.17,places=2)
        self.assertEqual(len(r.original_table(self.e)),8)

if __name__ == '__main__': unittest.main()

class PackageIntegrationTest(unittest.TestCase):
    def test_hash_failure_and_output_separation(self):
        import shutil, tempfile
        source = Path(__file__).resolve().parents[1] / 'data/v13'
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp)/'evidence'
            shutil.copytree(source,evidence)
            with self.assertRaises(ValueError): r.reproduce(evidence,evidence/'generated')
            p=evidence/'publication_fro_r1_trend_2x2_decomposition.csv'
            p.write_bytes(p.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'hash mismatch'): r.load_evidence(evidence)
    def test_manuscript_table_rows(self):
        e=r.load_evidence(Path(__file__).resolve().parents[1]/'data/v13')
        self.assertEqual(len(r.inference_table(e)),15)
        table=r.robustness_table(e)
        self.assertEqual(len(table),11)
        self.assertEqual(table.iloc[-1]['n'],'407 events')
