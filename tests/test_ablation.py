import numpy as np
import pandas as pd
from types import SimpleNamespace
from lanthia.ablation import fixed_partition_predictions, prepare_fixed_partition
from lanthia.agents import AnnotatorAgent
from lanthia.schemas import AnalysisConfig, AnalysisPlan

class MockModel:
    demo_mode = False
    def __init__(self): self.calls = []
    def respond(self, role, instructions, payload):
        self.calls.append((role, payload))
        assert len(payload['clusters']) == 1
        assert payload['clusters'][0]['cluster_id'] == 'target'
        gene = payload['clusters'][0]['markers'][0]['gene']
        label = 'T cell' if gene == 'CD3D' else 'CAF'
        if role == 'annotator' and gene == 'DCN': label = 'T cell'
        # Deliberately wrong returned ID: host must not use it.
        return {'annotations':[{'cluster_id':'wrong','label':label,'lineage':'immune' if label=='T cell' else 'stromal','supporting_genes':[gene], 'confidence':'high'}]}

def fixture():
    counts = np.array([[10,0],[11,0],[0,11],[0,10]])
    adata = SimpleNamespace(obs=pd.DataFrame({'lanthia_cluster':['0_a','0_a','1_b','1_b']}),
        var_names=pd.Index(['CD3D','DCN']), layers={'lanthia_counts':counts}, X=counts,
        n_obs=4, obsp={}, obsm={})
    return SimpleNamespace(adata=adata,clusters=[{'cluster_id':'0_a','n_cells':2,'markers':[{'gene':'CD3D','pct_in':1.,'pct_out':0.}]},
        {'cluster_id':'1_b','n_cells':2,'markers':[{'gene':'DCN','pct_in':1.,'pct_out':0.}]}])

def test_one_cluster_and_shared_predictions():
    model=MockModel(); r=fixture()
    result=fixed_partition_predictions(r, AnalysisPlan(allowed_labels=['T cell','CAF']), AnalysisConfig(), model)
    assert [x.cluster_id for x in result['initial']]==['0_a','1_b']
    assert [x.label for x in result['initial']]==['T cell','T cell']
    assert [x.label for x in result['reviewed']]==['T cell','CAF']
    assert [role for role,p in model.calls]==['annotator','annotator','evaluator_blind','evaluator_blind','adjudicator']
    assert all('candidate_labels' not in p for role,p in model.calls if role=='evaluator_blind')
    assert result['branches']['A'].labels.tolist()==['T cell']*4
    assert result['branches']['B'].labels.tolist()==['T cell','T cell','CAF','CAF']
    assert np.array_equal(result['branches']['A'].seed_labels,result['branches']['C'].seed_labels)
    assert np.array_equal(result['branches']['B'].seed_labels,result['branches']['D'].seed_labels)
    assert result['audit']['adjudication'][0]['accepted']

def test_wrong_support_and_duplicate_response_are_rejected():
    class Bad:
        def __init__(self, duplicate): self.duplicate=duplicate
        def respond(self,*args):
            a={'cluster_id':'target','label':'CAF','supporting_genes':['NOT_MEASURED']}
            return {'annotations':[a,a] if self.duplicate else [a]}
    for duplicate in (False,True):
        anns, issues=AnnotatorAgent(Bad(duplicate)).annotate(fixture().clusters[:1],AnalysisPlan())
        assert anns[0].label=='Unassigned' and issues

def test_no_biological_override_from_enrichment_alone():
    class KeepOriginal(MockModel):
        def respond(self,role,instructions,payload):
            response=super().respond(role,instructions,payload)
            if role=='adjudicator': response['annotations'][0]['label']='T cell'
            return response
    r=fixed_partition_predictions(fixture(),AnalysisPlan(),AnalysisConfig(),KeepOriginal())
    assert r['reviewed'][1].label=='T cell'
    assert not r['audit']['adjudication'][0]['accepted']


def test_benchmark_scores_and_writes_artifacts(tmp_path, monkeypatch):
    from lanthia.ablation import run_agent_ablation
    from lanthia.receiver import ReceiverAgent
    from pathlib import Path
    import json
    r=fixture()
    r.adata.obs.index=['c1','c2','c3','c4']
    r.adata.obs_names=r.adata.obs.index
    r.adata.write_h5ad=lambda p: Path(p).write_text('mock h5ad')
    plan=AnalysisPlan(allowed_labels=['T cell','CAF'])
    monkeypatch.setattr(ReceiverAgent,'interpret',lambda *a: plan)
    monkeypatch.setattr(ReceiverAgent,'process',lambda *a: r)
    kit=SimpleNamespace(spec=SimpleNamespace(name='mock',n_genes=2,n_batches=1),
        seed=42, allowed_labels=['T cell','CAF'], cell_ids=['c1','c2','c3','c4'],
        truth=['T cell','T cell','CAF','CAF'], input_adata=lambda: r.adata,
        note=lambda constrained: 'test')
    report=run_agent_ablation(kit,MockModel(),tmp_path)
    scores={x['branch']:x['accuracy'] for x in report['metrics']}
    assert scores=={'A':.5,'B':1.,'C':.5,'D':1.}
    assert report['comparisons'][0]['errors_fixed']==2
    assert (tmp_path/'predictions_vs_truth.csv').exists()
    audit=json.loads((tmp_path/'annotation_audit.json').read_text())
    assert len(audit['annotator'])==2
    assert audit['adjudication'][0]['accepted']


def test_filter_nonsignificant_background_and_bind():
    from lanthia.agents import informative_markers, bind_single_response
    cluster = {"cluster_id":"7", "markers":[
        {"gene":"DCN","p_adj":1e-8,"log2fc":3.,"pct_in":.9,"pct_out":.1},
        {"gene":"GENE_0001","p_adj":.79,"log2fc":.9,"pct_in":.6,"pct_out":.4},
        {"gene":"LUM","p_adj":1e-7,"log2fc":2.,"pct_in":.8,"pct_out":.2}]}
    assert [m['gene'] for m in informative_markers(cluster,20)] == ['DCN','LUM']
    raw={'annotations':[{'label':'CAF','supporting_genes':['GENE_0001'] }]}
    anns, issues = bind_single_response(raw,cluster,AnalysisPlan(),20)
    assert anns[0].label == 'Unassigned' and issues

def test_adjudicator_can_choose_third_label():
    class Third(MockModel):
        def respond(self, role, instructions, payload):
            reply=super().respond(role,instructions,payload)
            if role=='adjudicator':
                assert 'candidate_labels' not in payload
                assert set(payload['prior_hypotheses'])=={'CAF','T cell'}
                reply['annotations'][0]['label']='Fibroblast'
            return reply
    result=fixed_partition_predictions(fixture(),AnalysisPlan(allowed_labels=['T cell','CAF','Fibroblast']),AnalysisConfig(),Third())
    assert result['reviewed'][1].label=='Fibroblast'
    assert result['audit']['adjudication'][0]['accepted']
