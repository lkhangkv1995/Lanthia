from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from lanthia.blind_programs import (BlindProgramConfig, validate_program, generate_programs,
                                   score_clusters, score_cells, simple_marker_cells)
from lanthia.hypotheses import ExpressionInvestigator, HypothesisConfig
from lanthia import simulate_kit


def test_paired_rich_panel_preserves_original_measurements():
    a,b=simulate_kit('medium',42),simulate_kit('medium_rich',42)
    assert a.cell_ids==b.cell_ids
    assert a.genes==b.genes[:500]
    assert np.array_equal(a.counts,b.counts[:,:500])
    assert np.array_equal(a.truth,b.truth) and np.array_equal(a.batches,b.batches)
    assert len(set(b.genes))==1000
    assert all(g in b.genes for g in ('CD19','CXCR5','IRF4','FPR1','FAP'))
    assert np.array_equal(b.counts,simulate_kit('medium_rich',42).counts)


def test_blind_context_and_novel_checks():
    calls=[];commits=[]
    class TestBackend:
        demo_mode=False
        def respond(self,role,prompt,payload):
            assert role=='blind_program'
            assert set(payload)=={'species','tissue','disease','candidate','available_genes'}
            assert payload['available_genes']==['A','B','C','D','E']
            calls.append(deepcopy(payload))
            if payload['candidate']=='type A':return {'core':['A','B','A','invented'],'checks':['C','D'],'against':['E']}
            return {'core':['C','E'],'checks':['D','A'],'against':['B']}
    p=generate_programs(TestBackend(),{'species':'human','truth':'not exposed'},['type B','type A'],['E','D','C','B','A'],BlindProgramConfig(),lambda p:commits.append(p))
    assert len(calls)==2 and len(commits)==2
    assert p['type A']['core']==['A','B'] and p['type A']['novel_checks']==[]
    assert p['type B']['novel_checks']==[] # D is shared, A/C already baseline
    assert len(p['type A']['issues'])==2
    assert not p['type A']['technical_failure']


def fixture_programs():
    return {'A':{'core':['A1','A2'],'checks':['A3'],'novel_checks':['A3'],'against':['B1','B2'],'technical_failure':False},
            'B':{'core':['B1','B2'],'checks':['B3'],'novel_checks':['B3'],'against':['A1','A2'],'technical_failure':False}}


def fixture_data(matrix):
    # Each expression program occurs inside BOTH clusters (with opposite majorities).
    a=np.array([12,11,10,0,0,0,5]);b=np.array([0,0,0,12,11,10,5]);x=np.array([a]*18+[b]*2+[b]*18+[a]*2)
    return SimpleNamespace(obs=pd.DataFrame({'cluster':['0']*20+['1']*20}),var_names=['A1','A2','A3','B1','B2','B3','HOUSE'],layers={'lanthia_counts':matrix(x)})


@pytest.mark.parametrize('matrix',[np.asarray,sparse.csr_matrix])
def test_measured_rank_hybrid_and_individual_cell_rescue(matrix):
    data=fixture_data(matrix);p=fixture_programs();cfg=BlindProgramConfig()
    query=ExpressionInvestigator(data,'cluster',HypothesisConfig())
    maps,audit=score_clusters(query,['0','1'],p,{'0':'B','1':'B'},cfg)
    assert maps['blind_core']==maps['blind_investigated']=={'0':'A','1':'B'}
    assert maps['hybrid']=={'0':'A','1':'B'}
    assert audit[0]['hybrid_reason']=='measured_contradiction_and_novel_support'
    predicted,scores,margin,labels=score_cells(data,p,cfg)
    assert predicted.tolist()==['A']*18+['B']*20+['A']*2
    assert simple_marker_cells(data,p,cfg).tolist()==predicted.tolist()
    assert scores.shape==(40,2) and (margin>=0).all()
    # No successful competition when a candidate failed technically.
    p['B']['technical_failure']=True
    maps,audit=score_clusters(query,['0','1'],p,{'0':'B','1':'B'},cfg)
    assert set(maps['blind_core'].values())=={'Unassigned'}
    assert maps['hybrid']=={'0':'B','1':'B'}
    assert set(score_cells(data,p,cfg)[0])=={'Unassigned'}


def test_no_novel_evidence_means_no_hybrid_override():
    data=fixture_data(np.asarray);p=fixture_programs()
    p['A']['novel_checks']=['not_measured']
    maps,_=score_clusters(ExpressionInvestigator(data,'cluster',HypothesisConfig()),['0'],p,{'0':'B'},BlindProgramConfig())
    assert maps['blind_core']['0']==maps['blind_investigated']['0']=='A'
    assert maps['hybrid']['0']=='B'


def test_tied_programs_abstain_even_with_zero_margin():
    data=fixture_data(np.asarray);p=fixture_programs();p['B']=deepcopy(p['A'])
    cfg=BlindProgramConfig(cluster_margin=0,cell_margin=0)
    maps,_=score_clusters(ExpressionInvestigator(data,'cluster',HypothesisConfig()),['0'],p,{},cfg)
    assert maps['blind_core']['0']=='Unassigned'
    assert set(score_cells(data,p,cfg)[0])=={'Unassigned'}


def test_invalid_program_structure_and_missing_symbols_are_distinct():
    assert validate_program({'core':[]},['A'])['technical_failure']
    p=validate_program({'core':['missing'],'checks':[],'against':[]},['A'])
    assert p['core']==[] and not p['technical_failure'] and p['issues']


def test_benchmark_orchestration_and_audit_exports(tmp_path,monkeypatch):
    """Exercise full report writer with tiny scripted fixtures (not real LLM)."""
    import json
    import lanthia.blind_programs as bp
    data=fixture_data(np.asarray);data.obs.index=[f'c{i}' for i in range(40)]
    data.obs_names=data.obs.index;data.obsm={};data.uns={}
    data.write_h5ad=lambda path: path.write_text('fixture only')
    data.obs['lanthia_cluster']=data.obs['cluster']
    truth=np.array(['A']*18+['B']*20+['A']*2)
    kit=SimpleNamespace(spec=SimpleNamespace(name='fixture',n_genes=7,n_batches=1),seed=42,
        cell_ids=list(data.obs.index),truth=truth,allowed_labels=['A','B'],input_adata=lambda:data,note=lambda constrained:'fixture')
    receiver=SimpleNamespace(adata=data,clusters=[{'cluster_id':'0'},{'cluster_id':'1'}])
    class Receiver:
        def __init__(self,*args):pass
        def interpret(self,*args):return SimpleNamespace(species='human',tissue='fixture',disease='',batch_key=None)
    class Direct:
        def __init__(self,*args,**kwargs):self.audit=[]
        def annotate(self,*args):return [SimpleNamespace(cluster_id='0',label='B'),SimpleNamespace(cluster_id='1',label='B')],[]
    class Backend:
        demo_mode=False;calls=[];failures=[]
        def respond(self,role,prompt,payload):
            assert role=='blind_program'
            label=payload['candidate'];return {f:fixture_programs()[label][f] for f in ('core','checks','against')}
    monkeypatch.setattr(bp,'ReceiverAgent',Receiver);monkeypatch.setattr(bp,'AnnotatorAgent',Direct)
    monkeypatch.setattr(bp,'prepare_fixed_partition',lambda *args:(receiver,data.obs['cluster'].copy(),[]))
    report=bp.run_blind_program_benchmark(kit,Backend(),tmp_path)
    scores=pd.read_csv(tmp_path/'hypothesis_summary.csv').set_index('branch')
    assert report['candidate_calls']==2
    assert scores.loc['blind_cell','accuracy']==scores.loc['marker_mean','accuracy']==1.
    assert scores.loc['direct','accuracy']==.5
    assert (tmp_path/'cell_hypothesis_scores.csv').exists()
    assert json.loads((tmp_path/'committed_programs.json').read_text())['A']['payload']['available_genes']==sorted(data.var_names)
    assert 'truth' not in data.obs
    assert data.obsm['lanthia_hypothesis_scores'].shape==(40,2)
