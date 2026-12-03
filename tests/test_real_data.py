from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from lanthia import AnalysisConfig, MarkerKnowledge, KnowledgeConfig
from lanthia.real_data import prepare_plan, _mapped_knowledge, _validate_source, _open_predictions, annotate_adata
from lanthia.schemas import AnalysisPlan


class Backend:
    demo_mode = False
    model = 'test-fixture'
    def __init__(self): self.calls=[]; self.failures=[]
    def respond(self, role, instructions, payload):
        self.calls.append({'role':role,'payload':payload})
        if role=='receiver':
            return {'species':'mouse','tissue':'','disease':'','batch_key':None,'batch_mode':'none','allowed_labels':['invented']}
        return {'annotations':[{'cluster_id':'wrong','label':'Novel population','supporting_genes':['A'], 'rationale':'fixture','confidence':'medium'}]}


def kb_fixture():
    return MarkerKnowledge(pd.DataFrame([{'gene':g,'cell_type':l,'species':'human','tissue':'general','lineage':'test','source':'fixture','evidence':'test'}
        for l,gs in [('CD4 T cell',['A','B']),('B cell',['C','D'])] for g in gs]))


def test_exact_prompt_vocabulary_and_batch():
    ad=SimpleNamespace(obs=pd.DataFrame({'batch':['x']}));b=Backend()
    p=prepare_plan(ad,'Species: human\nHere are cell types you need to assign: TCD4+, Epithelial Cell\nConsider batch effects in adata.obs.batch.',b)
    assert p.allowed_labels==['TCD4+','Epithelial Cell']
    assert p.species=='human' and p.batch_key=='batch' and p.batch_mode=='review'


def test_blind_overrides_hallucinated_constraints():
    ad=SimpleNamespace(obs=pd.DataFrame(index=['x']))
    p=prepare_plan(ad,'Completely blind, explore and identify the cell types',Backend())
    assert p.allowed_labels is None
    with pytest.raises(ValueError,match='conflicts'):
        prepare_plan(ad,'Completely blind',Backend(),mode='blind',allowed_labels=['B cell'])


def test_alias_display_preserved_and_no_mutation():
    k=kb_fixture();before=k.sha256;v=_mapped_knowledge(k,['TCD4+','B cell'],None)
    p,_=v.programs('human',['TCD4+','B cell'],list('ABCD'))
    assert p=={'TCD4+':['A','B'],'B cell':['C','D']}
    assert k.sha256==before and 'TCD4+' not in set(k.table.cell_type)
    with pytest.raises(ValueError,match='same biological category'):
        _mapped_knowledge(k,['TCD4+','CD4 T cell'],None)


def test_validate_all_counts_and_select_raw_layer():
    x=np.ones((11000,1));x[-1,0]=.2
    ad=SimpleNamespace(X=x,obs_names=pd.Index(range(len(x))),var_names=pd.Index(['A']),layers={})
    with pytest.raises(ValueError,match='integer counts'):_validate_source(ad,AnalysisConfig())
    ad.layers['counts']=sparse.csr_matrix(np.ones_like(x))
    assert _validate_source(ad,AnalysisConfig())=='counts'


def test_open_mode_never_forces_llm_into_prior_categories():
    ad=SimpleNamespace(obs=pd.DataFrame({'lanthia_cluster':['0']*12+['1']*12}),var_names=list('ABCD'),layers={'lanthia_counts':sparse.csr_matrix([[8,8,0,0]]*12+[[0,0,8,8]]*12)})
    def mk(g):return {'gene':g,'p_adj':.001,'log2fc':3.,'pct_in':1.,'pct_out':0.}
    r=SimpleNamespace(adata=ad,clusters=[{'cluster_id':'0','n_cells':12,'markers':[mk('A'),mk('B')]},{'cluster_id':'1','n_cells':12,'markers':[mk('C'),mk('D')]}])
    b=Backend();out=_open_predictions(r,AnalysisPlan(species='human',tissue='general'),AnalysisConfig(),b,kb_fixture(),KnowledgeConfig())
    assert all(c['payload']['allowed_labels'] is None for c in b.calls)
    assert out['maps']['context']['0']=='Novel population'
    assert 'Novel population' not in out['score_labels']
    assert out['cell_only'].tolist()==['CD4 T cell']*12+['B cell']*12


def test_real_data_wrapper_preserves_original_and_qc(tmp_path):
    ad=pytest.importorskip('anndata')
    src=ad.AnnData(sparse.csr_matrix([[9,8,0,0],[0,0,9,8],[0,0,0,0]]),obs=pd.DataFrame({'existing_truth':['x','y','z']},index=['a','b','c']),var=pd.DataFrame(index=list('ABCD')))
    proc=src[:2].copy();proc.obs['lanthia_cluster']=['0','1'];proc.layers['lanthia_counts']=proc.X.copy()
    receiver=SimpleNamespace(adata=proc,clusters=[{'cluster_id':'0','n_cells':1},{'cluster_id':'1','n_cells':1}],markers=pd.DataFrame({'names':['A']}),qc={'n_cells':2},batch_corrected=False)
    def part(agent,source,plan,analysis):
        assert 'existing_truth' not in source.obs
        return receiver,proc.obs['lanthia_cluster'].copy(),[]
    prediction={'maps':{'marker_only':{'0':'TCD4+','1':'B cell'},'context':{'0':'TCD4+','1':'B cell'},'investigated':{'0':'TCD4+','1':'B cell'}},'cell_only':np.array(['TCD4+','B cell']),'calibrated':np.array(['TCD4+','B cell']),'scores':np.eye(2),'score_labels':['TCD4+','B cell'],'programs':{'TCD4+':['A','B'],'B cell':['C','D']},'rows':pd.DataFrame(),'audit':[],'measurements':[]}
    with patch('lanthia.real_data.prepare_fixed_partition',side_effect=part),patch('lanthia.real_data.predict_fixed',return_value=prediction):
        result=annotate_adata(src,'',Backend(),knowledge=kb_fixture(),plan=AnalysisPlan(species='human',allowed_labels=['TCD4+','B cell']),output_dir=tmp_path/'run',save_scores=True)
    assert list(result.adata.obs_names)==['a','b','c']
    assert list(result.adata.obs.lanthia_celltype)==['TCD4+','B cell','Unassigned_QC']
    assert 'lanthia_celltype' not in src.obs
    assert np.array_equal(result.adata.X.toarray(),src.X.toarray())
    assert (tmp_path/'run'/'annotated.h5ad').exists()
