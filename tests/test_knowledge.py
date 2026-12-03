import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from lanthia.knowledge import MarkerKnowledge,KnowledgeConfig,rank_observed,choose_rank,retrieve_context,score_cells
from lanthia.knowledge_benchmark import investigate,annotate_with_prior
from lanthia.schemas import AnalysisPlan

class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.cfg=KnowledgeConfig()
        self.kb=MarkerKnowledge(pd.DataFrame([dict(gene=g,cell_type=l,species=s,tissue=t,lineage='',source='fixture',evidence='fixture') for g,l,s,t in [('A','one','human','general'),('B','one','human','general'),('C','one','human','general'),('D','one','human','general'),('E','two','human','general'),('F','two','human','general'),('A','two','mouse','general'),('Z','two','human','brain')]]))
        self.programs,self.rows=self.kb.programs('human',['one','two'],list('ABCDEFZ'),'blood')
        self.markers=[{'gene':g,'p_adj':.001,'log2fc':2.,'pct_in':.8,'pct_out':.1} for g in 'AB']
    def test_species_tissue_filter(self):
        self.assertEqual(self.programs,{'one':list('ABCD'),'two':list('EF')})
        self.assertEqual(self.kb.programs('mouse',['one','two'],['A'])[0],{'one':[],'two':['A']})
    def test_context_budget_and_score(self):
        c,r=retrieve_context(self.markers,self.programs,self.rows,KnowledgeConfig(max_prior_cell_types=1,max_markers_per_type=2))
        self.assertEqual(len(c),1);self.assertEqual(c[0]['associated_genes'],['A','B']);self.assertEqual(choose_rank(r,self.cfg),'one')
        self.assertNotIn('score',c[0]);self.assertEqual(choose_rank(rank_observed([],self.programs,self.cfg),self.cfg),'Unassigned')
    def test_unobserved_support_rejected(self):
        class Backend:
            def respond(self,role,instruction,payload):
                self.payload=payload
                return {'annotations':[{'cluster_id':'target','label':'one','supporting_genes':['C'],'confidence':'high'}]}
        b=Backend();p=AnalysisPlan(species='human',allowed_labels=['one','two'])
        a,_=annotate_with_prior({'cluster_id':'0','markers':self.markers},p,b,[{'cell_type':'one','associated_genes':['C']}],20)
        self.assertEqual(a.label,'Unassigned');self.assertIn('biological_handbook',b.payload)
    def test_investigation_requires_new_measurement(self):
        r=rank_observed(self.markers,self.programs,self.cfg)
        class Inv:
            def __init__(self,status):self.status=status
            def measure(self,c,g):return {'status':'measured' if self.status else 'not_measured','direction':'enriched' if g in 'CD' else 'inconclusive','batch_conflict':False}
        self.assertEqual(investigate('0',self.markers,self.programs,r,'two',Inv(False),self.cfg)[0],'two')
        self.assertEqual(investigate('0',self.markers,self.programs,r,'two',Inv(True),self.cfg)[0],'one')
    def test_cell_scores_mixed_cluster(self):
        ad=SimpleNamespace(obs=pd.DataFrame(index=range(4)),var_names=list('ABCDEF'),layers={'lanthia_counts':sparse.csr_matrix([[9,9,8,8,0,0],[8,8,9,9,0,0],[0,0,0,0,9,9],[0,0,0,0,8,8]])})
        pred,mat,l=score_cells(ad,self.programs,self.cfg);self.assertEqual(pred.tolist(),['one','one','two','two']);self.assertEqual(mat.shape,(4,2))
    def test_starter_valid(self):
        kb=MarkerKnowledge.load(Path(__file__).parents[1]/'knowledge'/'starter_markers.tsv');self.assertGreater(kb.table.cell_type.nunique(),50)
