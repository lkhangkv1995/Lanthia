"""Expression-blind, context-specific gene programs and deterministic testing.

These are dynamically generated signatures, not signature-free annotation.
No cluster, expression, DEG, truth, or simulator program is sent to the prior model.
The fixed-panel benchmark is experimental; scores are not probabilities.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from .ablation import prepare_fixed_partition
from .agents import AnnotatorAgent
from .benchmark import annotation_metrics, benchmark_config, cluster_metrics
from .hypotheses import ExpressionInvestigator, HypothesisConfig
from .receiver import ReceiverAgent

PROGRAM_PROMPT = '''Predict biological expression for ONE named cell type in the given tissue/species context.
You have only the alphabetically sorted available gene names, NOT any expression data.
Return a JSON object with core, checks, against: three arrays of exact supplied gene symbols.
core: up to six specific positive lineage/identity genes expected to be enriched in this identity.
checks: up to four different positive genes that could independently distinguish this identity.
against: up to four genes characteristic of competing/incompatible identities, whose strong expression would oppose this identity.
Do not use ubiquitous housekeeping genes, invent symbols, assume absence, or repeat a gene across arrays.
Prefer discriminatory biology. Return fewer genes or empty lists if the panel lacks appropriate genes.
Do not provide a verdict, expression claims, or rationale. Stop after the JSON object.'''

@dataclass(frozen=True)
class BlindProgramConfig:
    min_core_hits: int = 2
    min_core_score: float = .20
    cluster_margin: float = .15
    check_weight: float = .35
    contradiction_weight: float = .50
    cell_margin: float = .08
    cell_min_score: float = .15
    cell_z_hit: float = .5
    hybrid_margin: float = .30
    max_candidates: int = 25
    require_complete_pool: bool = True
    def __post_init__(self):
        if not 1 <= self.min_core_hits <= 6 or not 1 <= self.max_candidates <= 100:
            raise ValueError('Invalid candidate budget or hit threshold')
        for name in ('min_core_score','cluster_margin','check_weight','contradiction_weight','cell_margin','cell_min_score','hybrid_margin'):
            if not 0 <= getattr(self,name) <= 1: raise ValueError(f'Invalid {name}')
        if self.cell_z_hit <= 0: raise ValueError('cell_z_hit must be positive')


def validate_program(raw, vocabulary):
    vocab = set(vocabulary)
    if not isinstance(raw,dict) or raw.get('technical_failure') or any(not isinstance(raw.get(f),list) for f in ('core','checks','against')):
        return {'core':[],'checks':[],'against':[],'technical_failure':True,'issues':['Invalid or failed program response']}
    issues=[]; out={}; seen=set()
    for field,limit in [('core',6),('checks',4),('against',4)]:
        out[field]=[]
        for gene in raw[field]:
            if not isinstance(gene,str) or gene not in vocab or gene in seen or len(out[field])>=limit:
                issues.append(f'Dropped invalid/repeated/excess {field} gene: {str(gene)[:80]}'); continue
            out[field].append(gene);seen.add(gene)
    return {**out,'technical_failure':False,'issues':issues}


def generate_programs(backend, context, labels, vocabulary, cfg, callback=None):
    """One call per label. No expression object accepted by this interface."""
    if backend.demo_mode: raise ValueError('Real LLM backend required')
    labels=sorted(set(labels),key=str.casefold)
    if not labels or len(labels)>cfg.max_candidates: raise ValueError('Provide a finite candidate vocabulary')
    vocab=sorted(set(map(str,vocabulary)))
    programs={}
    for label in labels:
        payload={**{k:str(context.get(k) or '') for k in ('species','tissue','disease')},
                 'candidate':label,'available_genes':vocab}
        raw=backend.respond('blind_program',PROGRAM_PROMPT,payload)
        programs[label]={'payload':deepcopy(payload),'raw_response':raw,**validate_program(raw,vocab)}
        if callback: callback(deepcopy(programs))
    # A positive check must be new relative to all baseline evidence and
    # uniquely predicted positive by one candidate. Shared checks cannot tip a tie.
    baseline=set(g for p in programs.values() for f in ('core','against') for g in p[f])
    check_freq=Counter(g for p in programs.values() for g in p['checks'])
    for p in programs.values():
        p['novel_checks']=[g for g in p['checks'] if g not in baseline and check_freq[g]==1]
    return programs


def _weights(programs,field):
    freq=Counter(g for p in programs.values() for g in p[field])
    return {g:1./n for g,n in freq.items()}


def _weighted_mean(values,genes,weights):
    # Unavailable evidence never counts negatively. It reduces achievable support
    # through the fixed denominator so a single detected gene cannot dominate.
    den=sum(weights[g] for g in genes)
    return sum(weights[g]*values.get(g,0.) for g in genes)/den if den else 0.


def _select(rows,score,margin,min_score,complete):
    if not complete: return 'Unassigned','incomplete_candidate_pool'
    ranked=sorted(rows,key=lambda r:-r[score])
    if not ranked: return 'Unassigned','no_candidates'
    best=ranked[0]
    # Compare to ALL competitors, even those that fail minimum support.
    if not best['eligible'] or best[score]<min_score: return 'Unassigned','insufficient_positive_support'
    if len(ranked)>1 and best[score]-ranked[1][score]<max(margin,1e-12): return 'Unassigned','ambiguous_margin'
    return best['candidate'],'unique_supported_candidate'


def score_clusters(investigator, clusters, programs, direct, cfg):
    core_w=_weights(programs,'core'); check_w=_weights(programs,'novel_checks'); anti_w=_weights(programs,'against')
    complete=not cfg.require_complete_pool or not any(p['technical_failure'] for p in programs.values())
    maps={k:{} for k in ('blind_core','blind_investigated','hybrid')}; audit=[]
    for cid in map(str,clusters):
        rows=[]
        for label,p in programs.items():
            allgenes=list(dict.fromkeys(p['core']+p['novel_checks']+p['against']))
            measurements={g:investigator.measure(cid,g) for g in allgenes}
            direction={g:m.get('direction') if m.get('status')=='measured' and not m.get('batch_conflict') else None for g,m in measurements.items()}
            pos={g:float(d=='enriched') for g,d in direction.items()}
            neg={g:float(d=='depleted') for g,d in direction.items()}
            hits=sum(pos[g]>0 for g in p['core']); check_hits=sum(pos[g]>0 for g in p['novel_checks'])
            core_score=_weighted_mean(pos,p['core'],core_w)-cfg.contradiction_weight*_weighted_mean(neg,p['core'],core_w)
            anti=_weighted_mean(pos,p['against'],anti_w)
            # Positive expression of incompatible genes is a penalty; absence is not positive evidence.
            core_score-=cfg.contradiction_weight*anti
            update=cfg.check_weight*(_weighted_mean(pos,p['novel_checks'],check_w)-_weighted_mean(neg,p['novel_checks'],check_w))
            rows.append({'candidate':label,'core_score':float(core_score),'investigated_score':float(core_score+update),
                         'core_hits':int(hits),'check_hits':int(check_hits),'core_depleted':int(sum(neg[g]>0 for g in p['core'])),
                         'against_hits':int(sum(pos[g]>0 for g in p['against'])),
                         'eligible':not p['technical_failure'] and hits>=cfg.min_core_hits,
                         'measurements':measurements})
        a,ar=_select(rows,'core_score',cfg.cluster_margin,cfg.min_core_score,complete)
        b,br=_select(rows,'investigated_score',cfg.cluster_margin,cfg.min_core_score,complete)
        prev=direct.get(cid,'Unassigned'); hybrid=prev; reason='retain_direct'
        current=next((r for r in rows if r['candidate']==prev),None)
        winner=next((r for r in rows if r['candidate']==b),None)
        # New positive check evidence AND measured opposition to direct label required.
        if b!='Unassigned' and b!=prev and winner and winner['check_hits']>=1:
            if prev=='Unassigned': hybrid=b; reason='rescue_direct_abstention'
            elif current and (current['core_depleted']>=2 or current['against_hits']>=2) and winner['investigated_score']-current['investigated_score']>=cfg.hybrid_margin:
                hybrid=b;reason='measured_contradiction_and_novel_support'
        maps['blind_core'][cid]=a;maps['blind_investigated'][cid]=b;maps['hybrid'][cid]=hybrid
        audit.append({'cluster':cid,'direct':prev,'blind_core':a,'core_reason':ar,'blind_investigated':b,'investigated_reason':br,'hybrid':hybrid,'hybrid_reason':reason,'candidates':rows})
    return maps,audit


def score_cells(adata,programs,cfg):
    """Cluster-independent scoring on measured raw counts, no transferred seeds.

    Per-gene standardized logCP10k excess; no positive evidence from zero counts.
    Global standardization is exploratory and not batch correction.
    """
    labels=list(programs); n=len(adata.obs); genes={str(g):i for i,g in enumerate(adata.var_names)}
    counts=adata.layers['lanthia_counts']; lib=np.maximum(1,np.asarray(counts.sum(1)).ravel())
    cache={}
    for g in set(g for p in programs.values() for f in ('core','novel_checks','against') for g in p[f]):
        if g not in genes: continue
        col=counts[:,genes[g]]; col=col.toarray().ravel() if sparse.issparse(col) else np.asarray(col).ravel()
        x=np.log1p(col*1e4/lib); sd=x.std()
        z=np.maximum(0,(x-x.mean())/sd) if sd>1e-8 else np.zeros(n)
        z[col<=0]=0;cache[g]=np.minimum(z,3.)
    weights={f:_weights(programs,f) for f in ('core','novel_checks','against')}
    def mean(genes_,field):
        if not genes_:return np.zeros(n)
        w=weights[field];return sum((w[g]*cache.get(g,np.zeros(n))/3. for g in genes_),np.zeros(n))/sum(w[g] for g in genes_)
    scores=[];hits=[]
    for p in programs.values():
        scores.append(mean(p['core'],'core')+cfg.check_weight*mean(p['novel_checks'],'novel_checks')-cfg.contradiction_weight*mean(p['against'],'against'))
        hits.append(sum((cache.get(g,np.zeros(n))>=cfg.cell_z_hit for g in p['core']),np.zeros(n,dtype=int)))
    matrix=np.column_stack(scores);hitmat=np.column_stack(hits);order=np.argsort(-matrix,axis=1,kind='stable'); ix=np.arange(n);best=order[:,0]
    margin=matrix[ix,best]-matrix[ix,order[:,1]] if len(labels)>1 else np.ones(n)
    valid=(hitmat[ix,best]>=cfg.min_core_hits)&(matrix[ix,best]>=cfg.cell_min_score)&(margin>=max(cfg.cell_margin,1e-12))
    if cfg.require_complete_pool and any(p['technical_failure'] for p in programs.values()): valid[:]=False
    valid &= ~np.array([programs[l]['technical_failure'] for l in labels])[best]
    predicted=np.full(n,'Unassigned',dtype=object);predicted[valid]=np.asarray(labels,dtype=object)[best[valid]]
    return predicted,matrix,margin,labels


def simple_marker_cells(adata,programs,cfg):
    """Positive-only mean logCP10k baseline on the same generated core genes.

    No gene standardization, negative evidence, uniqueness weights, new checks,
    or cluster assignment. Exact ties and <2 detected core genes abstain.
    """
    labels=list(programs); n=len(adata.obs)
    genes={str(g):i for i,g in enumerate(adata.var_names)}
    counts=adata.layers['lanthia_counts'];lib=np.maximum(1,np.asarray(counts.sum(1)).ravel())
    cache={}
    for g in set(g for p in programs.values() for g in p['core']):
        if g not in genes: continue
        col=counts[:,genes[g]];col=col.toarray().ravel() if sparse.issparse(col) else np.asarray(col).ravel()
        cache[g]=np.log1p(col*1e4/lib)
    scores=[]; hits=[]
    for p in programs.values():
        scores.append(sum((cache.get(g,np.zeros(n)) for g in p['core']),np.zeros(n))/max(1,len(p['core'])))
        hits.append(sum((cache.get(g,np.zeros(n))>0 for g in p['core']),np.zeros(n,dtype=int)))
    matrix=np.column_stack(scores);hitmat=np.column_stack(hits);order=np.argsort(-matrix,axis=1,kind='stable');ix=np.arange(n);best=order[:,0]
    margin=matrix[ix,best]-matrix[ix,order[:,1]] if len(labels)>1 else matrix[ix,best]
    valid=(hitmat[ix,best]>=cfg.min_core_hits)&(margin>1e-12)
    if cfg.require_complete_pool and any(p['technical_failure'] for p in programs.values()):valid[:]=False
    valid &= ~np.array([programs[l]['technical_failure'] for l in labels])[best]
    pred=np.full(n,'Unassigned',dtype=object);pred[valid]=np.asarray(labels,dtype=object)[best[valid]]
    return pred


def run_blind_program_benchmark(kit,backend,output_dir,n_prompt_markers=20,max_local_splits=2,program_config=None):
    """One fixed Receiver partition; shared biological priors across all branches."""
    if backend.demo_mode:raise ValueError('Real LLM backend required')
    cfg=program_config or BlindProgramConfig();path=Path(output_dir);path.mkdir(parents=True,exist_ok=True)
    def write(name,obj):
        tmp=path/(name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path/name)
    analysis=replace(benchmark_config(kit,max_rounds=2,constrained=True,n_prompt_markers=n_prompt_markers),max_local_splits=max_local_splits)
    source=kit.input_adata();agent=ReceiverAgent(backend,analysis);plan=agent.interpret(source,kit.note(True))
    receiver,before,splits=prepare_fixed_partition(agent,source,plan,analysis)
    try:
        direct_agent=AnnotatorAgent(backend,n_prompt_markers=n_prompt_markers);annotations,issues=direct_agent.annotate(receiver.clusters,plan)
        direct={a.cluster_id:a.label for a in annotations};write('direct_audit.json',{'responses':direct_agent.audit,'issues':issues})
        # Use the original supplied vocabulary, not QC-retained genes (which reveal detection).
        labels=[l for l in kit.allowed_labels if l.casefold() not in {'unknown','unassigned','uncertain','other'}]
        context={k:getattr(plan,k) for k in ('species','tissue','disease')}
        programs=generate_programs(backend,context,labels,source.var_names,cfg,lambda p:write('committed_programs.json',p))
        write('committed_programs.json',programs) # frozen before ANY program measurement
        investigator=ExpressionInvestigator(receiver.adata,analysis.cluster_key,HypothesisConfig(),plan.batch_key,source.var_names)
        maps,audit=score_clusters(investigator,[c['cluster_id'] for c in receiver.clusters],programs,direct,cfg)
        write('cluster_evidence.json',audit)
        cellpred,matrix,margin,ordered=score_cells(receiver.adata,programs,cfg)
        naivepred=simple_marker_cells(receiver.adata,programs,cfg)
    finally:
        write('llm_calls.json',getattr(backend,'calls',[]));write('llm_transport_failures.json',getattr(backend,'failures',[]))
    maps={'direct':direct,**maps};ad=receiver.adata;groups=ad.obs[analysis.cluster_key].astype(str)
    for name,mapping in maps.items():ad.obs['lanthia_'+name]=groups.map(mapping).fillna('Unassigned').astype(str)
    ad.obs['lanthia_blind_cell']=cellpred.astype(str)
    ad.obs['lanthia_marker_mean']=naivepred.astype(str)
    ad.obsm['lanthia_hypothesis_scores']=matrix;ad.uns['lanthia_hypothesis_labels']=ordered;ad.obs['lanthia_hypothesis_margin']=margin
    pd.DataFrame(matrix,index=ad.obs_names,columns=ordered).to_csv(path/'cell_hypothesis_scores.csv',index_label='cell_id')
    # No truth is accessed until all predictions are frozen.
    ids=pd.Index(kit.cell_ids);g=groups.reindex(ids).fillna('QC_filtered');b=before.reindex(ids).fillna('QC_filtered')
    cells=pd.DataFrame({'cell_id':ids,'truth':np.asarray(kit.truth).astype(str),'cluster':g.to_numpy(),'initial_cluster':b.to_numpy()})
    branches=[*maps,'marker_mean','blind_cell'];rows=[];per_type=[];effects=[]
    from sklearn.metrics import classification_report
    for name in branches:
        cells[name]=ad.obs['lanthia_'+name].reindex(ids).fillna('Unassigned_QC').to_numpy()
        m=annotation_metrics(cells.truth,cells[name],g);rows.append({'branch':name,'accuracy':m['annotation_accuracy_all_cells'],'macro_f1':m['annotation_macro_f1'],'coverage':m['annotation_coverage'],'assigned_accuracy':m['annotation_accuracy_assigned_cells']})
        r=classification_report(cells.truth,cells[name],labels=sorted(set(cells.truth)),output_dict=True,zero_division=0)
        per_type.extend({'branch':name,'cell_type':l,'f1':r[l]['f1-score']} for l in sorted(set(cells.truth)))
    for a,bname in [('direct','blind_core'),('blind_core','blind_investigated'),('blind_investigated','blind_cell'),('marker_mean','blind_cell'),('direct','hybrid')]:
        fixed=int(((cells[a]!=cells.truth)&(cells[bname]==cells.truth)).sum());harm=int(((cells[a]==cells.truth)&(cells[bname]!=cells.truth)).sum())
        effects.append({'comparison':a+' -> '+bname,'changed_cells':int((cells[a]!=cells[bname]).sum()),'errors_fixed':fixed,'errors_introduced':harm,'delta_pp':100*(fixed-harm)/len(cells)})
    cluster_rows=[]
    for cid,sub in cells.groupby('cluster'):
        vc=sub.truth.value_counts();cluster_rows.append({'cluster':cid,'n_cells':len(sub),'oracle_majority':vc.index[0],'oracle_purity':vc.iloc[0]/len(sub),**{k:v.get(cid,'Unassigned_QC') for k,v in maps.items()}})
    candidate_rows=[];measurements=[]
    for e in audit:
        for r in e['candidates']:
            candidate_rows.append({'cluster':e['cluster'],**{k:v for k,v in r.items() if k!='measurements'}})
            measurements.extend({'cluster':e['cluster'],'candidate':r['candidate'],'gene':g,**{k:v for k,v in m.items() if k!='batch_details'}} for g,m in r['measurements'].items())
    program_rows=[{'candidate':l,**{f:', '.join(p[f]) for f in ('core','checks','novel_checks','against')},'technical_failure':p['technical_failure'],'issues':'; '.join(p['issues'])} for l,p in programs.items()]
    for name,table in [('program_summary',program_rows),('hypothesis_summary',rows),('hypothesis_effects',effects),('per_type_f1',per_type),('cluster_comparison',cluster_rows),('candidate_scores',candidate_rows),('targeted_measurements',measurements)]:
        pd.DataFrame(table,columns=['cluster','candidate','gene','status'] if name=='targeted_measurements' and not table else None).to_csv(path/(name+'.csv'),index=False)
    cells.to_csv(path/'predictions_vs_truth.csv',index=False);ad.write_h5ad(path/'fixed_partition.h5ad')
    report={'version':'0.3.12','kit':kit.spec.name,'seed':kit.seed,'config':asdict(cfg),'clustering_before':cluster_metrics(cells.truth,cells.initial_cluster),'clustering_after':cluster_metrics(cells.truth,g),'splits':splits,'metrics':rows,'comparisons':effects,'candidate_calls':len(programs),'candidate_technical_failures':sum(p['technical_failure'] for p in programs.values()),'query_status_counts':dict(Counter(m['status'] for m in measurements)),'n_novel_checks':sum(len(p['novel_checks']) for p in programs.values()),'n_distinct_prior_genes':len(set(g for p in programs.values() for f in ('core','novel_checks','against') for g in p[f])),'warnings':['Dynamic signatures, not signature-free.','All scores are exploratory heuristics; no calibrated probabilities.','Fixed partition experiment, not full adaptive workflow.','Cell scoring is not batch corrected.','Synthetic generator shares conventional marker biology with LLM priors; test independently.']}
    write('hypothesis_report.json',report);return report
