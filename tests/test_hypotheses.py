from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lanthia.hypotheses import (HypothesisConfig, ExpressionInvestigator,
    validate_hypothesis, adjudicate_candidates, competitive_predictions)
from lanthia.schemas import AnalysisConfig, AnalysisPlan


def evidence(gene):
    return {'gene': gene, 'p_adj': .001, 'log2fc': 3, 'pct_in': .8, 'pct_out': .1}


def record(candidate, verdict='partial', support=('G1',), tests=(), measurements=()):
    return {'candidate':candidate, 'verdict':verdict, 'supporting_genes':list(support),
            'conflicting_genes':[], 'tests':list(tests), 'measurements':list(measurements)}


def test_missing_or_conflicting_genes_do_not_create_evidence():
    raw = {'verdict':'strong', 'supporting_genes':['G1','missing'], 'conflicting_genes':['G1'],
           'tests':[{'gene':'G1','direction':'enriched'}, {'gene':'NEW','direction':'enriched'},
                    {'gene':'NEW','direction':'depleted'}], 'rationale':'x'}
    result = validate_hypothesis(raw, [evidence('G1')], HypothesisConfig())
    assert result['verdict'] == 'weak'
    assert result['supporting_genes'] == []
    assert result['tests'] == [{'gene':'NEW','direction':'enriched'}]


def test_ordinal_tie_and_new_evidence():
    a = record('A', tests=[{'gene':'NEW','direction':'enriched'}],
               measurements=[{'gene':'NEW','expected':'enriched','direction':'enriched','status':'measured'}])
    b = record('B')
    assert adjudicate_candidates([a,b], False)['label'] == 'Unassigned'
    assert adjudicate_candidates([a,b], True)['label'] == 'A'
    for status in ('not_measured','filtered_by_qc','undetected','insufficient_cells'):
        c = deepcopy(a); c['measurements'][0]['status'] = status
        assert adjudicate_candidates([c,b], True)['label'] == 'Unassigned'
    c = deepcopy(a); c['measurements'][0]['batch_conflict'] = True
    assert adjudicate_candidates([c,b], True)['label'] == 'Unassigned'


def test_shared_query_neutral_and_opposite_direction_penalized():
    a = record('A', tests=[{'gene':'NEW','direction':'enriched'}],
               measurements=[{'gene':'NEW','expected':'enriched','direction':'enriched','status':'measured'}])
    b = deepcopy(a); b['candidate']='B'
    assert adjudicate_candidates([a,b], True)['label'] == 'Unassigned'
    b['tests']=[]; b['measurements']=[]
    a['measurements'][0]['direction']='depleted'
    assert adjudicate_candidates([a,b], True)['label'] == 'B'


def test_no_positive_identity_from_depletion_alone():
    a = record('A','weak',(),[{'gene':'NEW','direction':'depleted'}],
               [{'gene':'NEW','expected':'depleted','direction':'depleted','status':'measured'}])
    assert adjudicate_candidates([a], True)['label'] == 'Unassigned'


def fake_adata(matrix=sparse.csr_matrix):
    counts=np.array([[10,0,0,5]]*20 + [[0,10,0,5]]*20)
    return SimpleNamespace(obs=pd.DataFrame({'cluster':['0']*20+['1']*20,'batch':['a']*10+['b']*10+['a']*10+['b']*10}),
                           var_names=['G1','G2','ZERO','HOUSE'], layers={'lanthia_counts':matrix(counts)})


@pytest.mark.parametrize('matrix', [np.asarray,sparse.csr_matrix])
def test_measured_expression_distinguishes_missing_filtered_undetected(matrix):
    query=ExpressionInvestigator(fake_adata(matrix), 'cluster', HypothesisConfig(), 'batch', ['G1','G2','ZERO','HOUSE','FILTERED'])
    assert query.measure('0','G1')['direction']=='enriched'
    assert query.measure('0','G2')['direction']=='depleted'
    assert query.measure('0','HOUSE')['direction']=='inconclusive'
    assert query.measure('0','ZERO')['status']=='undetected'
    assert query.measure('0','FILTERED')['status']=='filtered_by_qc'
    assert query.measure('0','MISSING')['status']=='not_measured'
    assert len(query.measure('0','G1')['batch_details'])==2
    assert query.measure('absent','G1')['status']=='insufficient_cells'


def test_all_predictions_committed_before_measurements_and_shared_inference():
    adata = fake_adata()
    receiver = SimpleNamespace(adata=adata, clusters=[{'cluster_id':'0','n_cells':20,'markers':[evidence('G1')]}])
    config=AnalysisConfig(cluster_key='cluster')
    plan=AnalysisPlan(allowed_labels=['A','B'],batch_key='batch')
    snapshots=[]
    class ScriptedTestBackend:
        demo_mode=False  # test fixture only; not a biological benchmark
        calls=[]
        def respond(self,role,instructions,payload):
            self.calls.append((role,deepcopy(payload)))
            if role=='annotator':
                return {'annotations':[{'cluster_id':'target','label':'A','supporting_genes':['G1'],'confidence':'high','rationale':'fixture'}]}
            assert role=='hypothesis'
            assert 'allowed_labels' not in payload and 'truth' not in payload
            assert 'measurements' not in payload
            return {'verdict':'partial','supporting_genes':['G1'],'conflicting_genes':[],
                    'tests':[{'gene':'G2','direction':'enriched' if payload['candidate']=='A' else 'depleted'}], 'rationale':'fixture'}
    backend=ScriptedTestBackend()
    maps,audit=competitive_predictions(receiver,plan,config,backend,audit_callback=lambda a:snapshots.append(deepcopy(a)))
    assert [r for r,p in backend.calls]==['annotator','hypothesis','hypothesis']
    assert maps['direct']['0']=='A'
    assert maps['competitive']['0']=='Unassigned'
    assert maps['investigated']['0']=='B'
    committed=[x for x in snapshots if 'competitive' in x['clusters'][0] and 'investigated' not in x['clusters'][0]][0]
    assert len(committed['clusters'][0]['candidates'])==2
    assert all('measurements' not in r for r in committed['clusters'][0]['candidates'])
    assert len(audit['clusters'][0]['candidates'])==2


def test_explicit_vocabulary_required():
    with pytest.raises(ValueError, match='finite candidate vocabulary'):
        competitive_predictions(None,AnalysisPlan(),AnalysisConfig(),SimpleNamespace(demo_mode=False))
