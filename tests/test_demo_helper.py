import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from lanthia.demo import _labels, _project, COARSE_GROUPS, evaluate
from lanthia.knowledge import MarkerKnowledge

class DemoHelperTests(unittest.TestCase):
    def test_prompt(self):
        self.assertEqual(_labels("Assign the cells into these categories: 'Bcells', 'Tcells'"), ['Bcells','Tcells'])
        self.assertEqual(_labels('Categories: TCD4+, Epithelial Cell'), ['TCD4+','Epithelial Cell'])
        self.assertIsNone(_labels('Completely blind, explore and identify the cell types.'))
        for p in ['Categories: B,B', 'Categories: Unknown,B', 'Completely blind\nCategories: B,T']:
            with self.assertRaises(ValueError): _labels(p)
    def test_projection(self):
        root=Path(__file__).resolve().parents[1]
        kb=MarkerKnowledge.load(root/'knowledge/starter_markers.tsv')
        labels=list(COARSE_GROUPS)
        original=kb.sha256
        projected=_project(kb,labels,COARSE_GROUPS)
        self.assertEqual(kb.sha256,original)
        self.assertEqual(set(kb.table.gene),set(projected.table.gene))
        programs,_=projected.programs('human',labels,kb.table.gene,'colorectal tissue')
        self.assertEqual({k:len(v) for k,v in programs.items()}, {'Epithelial cells':25,'Stromal cells':37,'Myeloid cells':42,'Bcells':18,'Tcells':25})
    def test_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d); (path/'frozen').mkdir()
            idx=pd.Index(['a','b','c','d','e'])
            obs=pd.DataFrame({'truth':['B','T','T','Unknown',None]},index=idx)
            pred=pd.DataFrame({'cell_only':['B','T','Unassigned_QC','B','T']},index=idx)
            clusters=pd.Series(['0','1','1'],index=idx[:3])
            r=SimpleNamespace(adata=SimpleNamespace(obs=obs),predictions={'frozen':pred},output_dir=path,initial=clusters,clusters=clusters)
            metrics,partition=evaluate(r,'truth')
            self.assertAlmostEqual(metrics.accuracy.iloc[0],2/3)
            self.assertAlmostEqual(metrics.assigned_accuracy.iloc[0],1)
            self.assertAlmostEqual(partition.oracle_ceiling_all.iloc[0],1)
            metrics,_=evaluate(r,'truth',reference_mode='groups')
            self.assertAlmostEqual(metrics.matched_accuracy.iloc[0],2/3)
