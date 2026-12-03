"""Paired fixed-partition knowledge ablation. All truth is read after inference."""
from __future__ import annotations
from ._version import __version__
from dataclasses import replace,asdict
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .ablation import prepare_fixed_partition
from .agents import AnnotatorAgent, isolated_payload, bind_single_response, informative_markers
from .benchmark import annotation_metrics, benchmark_config, cluster_metrics
from .hypotheses import ExpressionInvestigator,HypothesisConfig
from .receiver import ReceiverAgent
from .knowledge import KnowledgeConfig,rank_observed,choose_rank,retrieve_context,score_cells

from .prompts import ANNOTATOR

CONTEXT_PROMPT=ANNOTATOR.replace(
    'No reference atlas, classifier, label transfer, or predetermined marker table.',
    'No reference atlas, classifier or label transfer. An advisory marker handbook is available.'
) + """
Use the biological_handbook only as prior knowledge. Associations are context dependent, not measured evidence or ground truth. Do not choose a label because it appears first or has more markers. A valid label need not appear in the handbook. Only cite observed DEGs as supporting evidence. Fibroblast expression alone does not establish cancer association in real samples."""


def annotate_with_prior(cluster,plan,backend,context,n_markers):
    payload=isolated_payload(cluster,plan,n_markers)
    # Synthetic note prohibits signatures for baseline; remove this specific instruction only in the prior arm.
    payload['additional_notes']=str(payload.get('additional_notes') or '').replace('predefined gene signatures, ','')
    payload['biological_handbook']=context
    raw=backend.respond('annotator',CONTEXT_PROMPT,payload)
    anns,issues=bind_single_response(raw,cluster,plan,n_markers)
    return anns[0],{'payload':payload,'response':raw,'issues':issues}

def investigate(cid,markers,programs,ranks,context_label,investigator,cfg):
    """Precommit held-out genes for all candidates; query, then apply conservative update.
    No second LLM verdict. Only positive measured evidence, never absence as exclusion.
    A switch requires a unique prior-supported alternative, >=2 novel confirmations,
    and zero confirmed new genes for the old label. No score update by missing data.
    """
    observed={m['gene'] for m in markers};freq={g:sum(g in gs for gs in programs.values()) for g in set().union(*map(set,programs.values()))}
    requests={l:[g for g in gs if g not in observed and freq[g]==1][:cfg.max_query_genes] for l,gs in programs.items()}
    measurements=[];confirmed={l:[] for l in programs}
    for l,gs in requests.items():
        for g in gs:
            m=investigator.measure(cid,g);measurements.append({'cluster':str(cid),'candidate':l,'gene':g,**m})
            if m.get('status')=='measured' and m.get('direction')=='enriched' and not m.get('batch_conflict'):
                confirmed[l].append(g)
    base=choose_rank(ranks,cfg);decision=context_label;reason='retain_context'
    # Require agreement of initial DEG-based and genuinely new evidence. This is conservative,
    # and cannot rescue a type without at least two marker hits in the initial list.
    if base!='Unassigned' and base!=context_label and len(confirmed[base])>=2 and not confirmed.get(context_label):
        decision=base;reason='novel_unique_support_and_deg_agreement'
    return decision,{'cluster':str(cid),'context_label':context_label,'decision':decision,'reason':reason,'committed_queries':requests,'confirmed':confirmed,'measurements':measurements}

def predict_fixed(receiver,plan,analysis,backend,kb,cfg,output_dir=None):
    """Reusable for real AnnData Receiver result with a supplied category vocabulary."""
    labels=list(plan.allowed_labels or [])
    if not labels:raise ValueError('This experimental benchmark requires explicit allowed labels')
    ad=receiver.adata
    programs,rows=kb.programs(plan.species,labels,ad.var_names,plan.tissue)
    direct_agent=AnnotatorAgent(backend,n_prompt_markers=analysis.n_prompt_markers)
    anns,issues=direct_agent.annotate(receiver.clusters,plan)
    direct={a.cluster_id:a.label for a in anns};maps={'direct':direct,'marker_only':{},'context':{},'investigated':{}}
    inv=ExpressionInvestigator(ad,analysis.cluster_key,HypothesisConfig(),plan.batch_key)
    audit=[];measurements=[]
    def save_partial():
        if output_dir is not None:
            p=Path(output_dir)/'knowledge_audit.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps({'direct':direct_agent.audit,'direct_issues':issues,'programs':programs,'clusters':audit},indent=2,allow_nan=False));tmp.replace(p)
    save_partial()
    for c in receiver.clusters:
        cid=str(c['cluster_id']);markers=informative_markers(c,analysis.n_prompt_markers)
        context,ranks=retrieve_context(markers,programs,rows,cfg)
        maps['marker_only'][cid]=choose_rank(ranks,cfg)
        ann,record=annotate_with_prior(c,plan,backend,context,analysis.n_prompt_markers)
        maps['context'][cid]=ann.label
        decision,review=investigate(cid,markers,programs,ranks,ann.label,inv,cfg)
        maps['investigated'][cid]=decision;measurements.extend(review['measurements'])
        audit.append({'cluster':cid,'ranks':ranks,'context_call':record,'review':review});save_partial()
    # Cell-only control, then conservative calibrated branch. No rigid cluster requirement.
    cp,mat,ordered=score_cells(ad,programs,cfg)
    groups=ad.obs[analysis.cluster_key].astype(str)
    cluster_pred=groups.map(maps['investigated']).fillna('Unassigned').to_numpy(dtype=object)
    refined=cluster_pred.copy()
    # Use individual evidence only if the cell's program wins by the specified margin;
    # score_cells has already checked minimum positive hits. Unknown remains cluster result.
    valid=cp!='Unassigned';refined[valid]=cp[valid]
    return {'maps':maps,'cell_only':cp,'calibrated':refined,'scores':mat,'score_labels':ordered,'programs':programs,'rows':rows,'audit':audit,'measurements':measurements}

def run_knowledge_benchmark(kit,backend,kb,output_dir,n_prompt_markers=20,max_local_splits=2,knowledge_config=None):
    if backend.demo_mode:raise ValueError('Real LLM backend required')
    cfg=knowledge_config or KnowledgeConfig();path=Path(output_dir);path.mkdir(parents=True,exist_ok=True)
    analysis=replace(benchmark_config(kit,max_rounds=2,constrained=True,n_prompt_markers=n_prompt_markers),max_local_splits=max_local_splits)
    source=kit.input_adata();agent=ReceiverAgent(backend,analysis);plan=agent.interpret(source,kit.note(True))
    receiver,before,splits=prepare_fixed_partition(agent,source,plan,analysis)
    try:r=predict_fixed(receiver,plan,analysis,backend,kb,cfg,path)
    finally:
        for filename,attr in [('llm_calls.json','calls'),('llm_transport_failures.json','failures')]:
            (path/filename).write_text(json.dumps(getattr(backend,attr,[]),indent=2))
    ad=receiver.adata;groups=ad.obs[analysis.cluster_key].astype(str)
    for k,v in r['maps'].items():ad.obs['lanthia_'+k]=groups.map(v).fillna('Unassigned').astype(str)
    for k in ['cell_only','calibrated']:ad.obs['lanthia_'+k]=r[k].astype(str)
    ad.obsm['lanthia_knowledge_scores']=r['scores'];ad.uns['lanthia_knowledge_labels']=r['score_labels']
    pd.DataFrame(r['scores'],index=ad.obs_names,columns=r['score_labels']).to_csv(path/'cell_scores.csv',index_label='cell_id')
    r['rows'].to_csv(path/'matched_knowledge.tsv',sep='\t',index=False)
    pd.DataFrame(r['measurements'],columns=None if r['measurements'] else ['cluster','candidate','gene','status']).to_csv(path/'targeted_measurements.csv',index=False)
    pd.DataFrame([{'cell_type':l,'n_measured_markers':len(gs),'genes':', '.join(gs)} for l,gs in r['programs'].items()]).to_csv(path/'program_summary.csv',index=False)
    # Truth accessed for evaluation only, after freezing predictions.
    ids=pd.Index(kit.cell_ids);g=groups.reindex(ids).fillna('QC_filtered');b=before.reindex(ids).fillna('QC_filtered')
    cells=pd.DataFrame({'cell_id':ids,'truth':np.asarray(kit.truth).astype(str),'cluster':g.to_numpy(),'initial_cluster':b.to_numpy()})
    branches=[*r['maps'],'cell_only','calibrated'];metrics=[];per_type=[];effects=[]
    from sklearn.metrics import classification_report
    for name in branches:
        cells[name]=ad.obs['lanthia_'+name].reindex(ids).fillna('Unassigned_QC').to_numpy()
        m=annotation_metrics(cells.truth,cells[name],g);metrics.append({'branch':name,'accuracy':m['annotation_accuracy_all_cells'],'macro_f1':m['annotation_macro_f1'],'coverage':m['annotation_coverage'],'assigned_accuracy':m['annotation_accuracy_assigned_cells']})
        rep=classification_report(cells.truth,cells[name],labels=sorted(set(cells.truth)),output_dict=True,zero_division=0)
        per_type.extend({'branch':name,'cell_type':l,'f1':rep[l]['f1-score']} for l in sorted(set(cells.truth)))
    for a,bname in [('direct','context'),('marker_only','context'),('context','investigated'),('investigated','calibrated'),('cell_only','calibrated')]:
        fix=int(((cells[a]!=cells.truth)&(cells[bname]==cells.truth)).sum());harm=int(((cells[a]==cells.truth)&(cells[bname]!=cells.truth)).sum())
        effects.append({'comparison':a+' -> '+bname,'changed_cells':int((cells[a]!=cells[bname]).sum()),'errors_fixed':fix,'errors_introduced':harm,'delta_pp':100*(fix-harm)/len(cells)})
    clusters=[]
    for cid,sub in cells.groupby('cluster'):
        vc=sub.truth.value_counts();clusters.append({'cluster':cid,'n_cells':len(sub),'oracle_majority':vc.index[0],'oracle_purity':float(vc.iloc[0]/len(sub)),**{k:v.get(cid,'Unassigned_QC') for k,v in r['maps'].items()}})
    for name,table in [('knowledge_summary',metrics),('knowledge_effects',effects),('per_type_f1',per_type),('cluster_comparison',clusters)]:pd.DataFrame(table).to_csv(path/(name+'.csv'),index=False)
    cells.to_csv(path/'predictions_vs_truth.csv',index=False);ad.write_h5ad(path/'fixed_partition.h5ad')
    report={'version':__version__,'kit':kit.spec.name,'seed':kit.seed,'config':asdict(cfg),'knowledge_sha256':kb.sha256,'knowledge_rows':len(kb.table),'knowledge_sources':sorted(set(kb.table.source)),'clustering_before':cluster_metrics(cells.truth,cells.initial_cluster),'clustering_after':cluster_metrics(cells.truth,g),'splits':splits,'metrics':metrics,'comparisons':effects,'warnings':['Knowledge-assisted mode uses predefined marker knowledge; not signature-free.','Starter handbook is provisional and shares conventional marker biology with simulator; no independent validation.','Scores are heuristics, not probabilities.','Cell scoring is not batch corrected.','Fixed partition ablation, not the full adaptive workflow.']}
    (path/'knowledge_report.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report
