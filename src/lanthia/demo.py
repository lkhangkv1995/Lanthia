"""Small real-data convenience API for the frozen v0.4.0 inference functions.

No reference column is accepted by annotate(). Evaluation is a separate step.
The optional coarse projection is a named prior transformation, not a learned
mapping from reference labels. Normalized-only input is intentionally unsupported.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from . import __version__
from .schemas import AnalysisConfig, AnalysisPlan, parse_note, finalize_plan
from .knowledge import MarkerKnowledge, KnowledgeConfig, label_key, species_key
from .real_data import RESERVED, _mapped_knowledge, _validate_source, _explicit_labels, _open_predictions
from .receiver import ReceiverAgent
from .ablation import prepare_fixed_partition
from .knowledge_benchmark import predict_fixed
from .ollama import OllamaBackend
from .agents import AnnotatorAgent

ALIASES = {
    'Bcells': 'B cell', 'Tcells': 'T cell', 'CAFs': 'CAF',
    'CD4 Tcells': 'CD4 T cell', 'CD8 Tcells': 'CD8 T cell',
    'gdTcells': 'Gamma delta T cell', 'VSMCs': 'Smooth muscle cell',
    'pDCs': 'Plasmacytoid dendritic cell', 'NK cells': 'NK cell',
    'Epithelial cells': 'Epithelial cell',
}
COARSE_GROUPS = {
    'Epithelial cells': ['Epithelial cell', 'Enterocyte', 'Goblet cell', 'Paneth cell', 'Intestinal stem cell'],
    'Stromal cells': ['Fibroblast', 'CAF', 'Pericyte', 'Smooth muscle cell', 'Endothelial cell', 'Lymphatic endothelial cell'],
    'Myeloid cells': ['Monocyte', 'Macrophage', 'Neutrophil', 'Dendritic cell', 'Conventional dendritic cell 1', 'Plasmacytoid dendritic cell', 'Mast cell'],
    'Bcells': ['B cell', 'Memory B cell', 'Plasma cell'],
    'Tcells': ['T cell', 'CD4 T cell', 'CD8 T cell', 'Regulatory T cell', 'Gamma delta T cell'],
}
ABSTAIN = {'Unassigned', 'Unassigned_QC'}


def _json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def _labels(prompt, allowed_labels=None):
    labels = allowed_labels if allowed_labels is not None else _explicit_labels(prompt)
    if labels is None:
        match = re.search(r'(?im)^\s*(?:assign (?:the )?cells (?:into|to) (?:these|the following) (?:categories|cell types|labels)|assign (?:these|the following) categories)\s*:\s*([^\n]+)', prompt)
        if match:
            labels = [v.strip().strip('"\'') for v in re.split(r'[,;|]', match.group(1)) if v.strip()]
    blind = bool(re.search(r'(?i)\b(?:completely blind|blind annotation|no predefined (?:cell types|labels|categories))\b', prompt))
    if blind and labels is not None:
        raise ValueError('Prompt requests both blind annotation and explicit categories.')
    if labels is None:
        if re.search(r'(?im)^\s*(?:assign.*(?:categories|cell types)|allowed_labels|categories)\s*:', prompt):
            raise ValueError('Could not parse categories. Supply allowed_labels or a single Categories: line.')
        return None
    if isinstance(labels, str):
        raise TypeError('allowed_labels must be a list of names, not a string')
    labels = [str(x).strip() for x in labels]
    keys = [x.casefold() for x in labels]
    if not labels or any(not x for x in labels) or len(set(keys)) != len(keys):
        raise ValueError('Provide nonempty, distinct category names.')
    if set(keys) & {x.casefold() for x in RESERVED}:
        raise ValueError('Requested labels must not be reserved abstention names.')
    return labels


def _raw_source(adata, source, layer, gene_symbol_column, analysis):
    import anndata as ad
    if not adata.obs_names.is_unique:
        raise ValueError('Cell IDs must be unique.')
    if source not in {'auto', 'raw', 'X', 'layer'}:
        raise ValueError('counts_source must be auto, raw, X or layer')
    if source == 'auto' and layer is not None:
        source = 'layer'
    options = [('layer', 'counts'), ('raw', None), ('X', None)] if source == 'auto' else [(source, layer)]
    errors = []
    for kind, name in options:
        try:
            if kind == 'raw':
                if adata.raw is None: raise ValueError('No .raw matrix')
                matrix, var = adata.raw.X, adata.raw.var
            elif kind == 'layer':
                if name is None or name not in adata.layers: raise ValueError(f'No layer {name!r}')
                matrix, var = adata.layers[name], adata.var
            else:
                matrix, var = adata.X, adata.var
            if matrix is None or matrix.shape != (adata.n_obs, len(var)) or not var.index.is_unique:
                raise ValueError('Invalid matrix shape or duplicate gene IDs')
            if gene_symbol_column is None:
                sym = pd.Series(var.index, dtype='string')
            elif gene_symbol_column in var:
                sym = var[gene_symbol_column].astype('string')
            elif gene_symbol_column in adata.var and adata.var.index.is_unique and var.index.isin(adata.var.index).all():
                sym = adata.var[gene_symbol_column].reindex(var.index).astype('string')
            else:
                raise ValueError(f'Gene-symbol column {gene_symbol_column!r} not aligned to selected matrix')
            sym = sym.str.strip()
            if sym.isna().any() or sym.eq('').any() or sym.duplicated().any():
                raise ValueError('Gene symbols must be nonempty and unique; resolve upstream')
            obs = pd.DataFrame(index=adata.obs_names.copy())
            if analysis.batch_key:
                obs[analysis.batch_key] = adata.obs[analysis.batch_key].copy()
            lean = ad.AnnData(X=matrix.copy(), obs=obs, var=pd.DataFrame(index=pd.Index(sym.astype(str).tolist())))
            _validate_source(lean, analysis)
            return lean, kind if kind != 'layer' else f'layer:{name}'
        except (ValueError, KeyError) as exc:
            errors.append(f'{kind} {name or ""}: {exc}')
    raise ValueError('No usable raw-count source. ' + '; '.join(errors))


def _project(kb, labels, groups):
    additions = []
    frame = kb.table.copy()
    for label, parents in groups.items():
        if label not in labels: continue
        if isinstance(parents, str): raise TypeError('Each coarse group must contain a list of subtype names')
        rows = frame[frame.cell_type.map(label_key).isin({label_key(x) for x in parents})].copy()
        rows['cell_type'] = label
        rows['source'] = rows['source'] + ' | coarse projection'
        additions.append(rows)
    return MarkerKnowledge(pd.concat([frame, *additions], ignore_index=True)) if additions else kb


@dataclass
class DemoResult:
    adata: object
    processed: object
    predictions: dict
    summary: pd.DataFrame
    marker_coverage: pd.DataFrame
    output_dir: Path
    selected_variant: str
    final_method: str
    plan: AnalysisPlan
    initial: pd.Series
    clusters: pd.Series


def annotate(adata, prompt, *, knowledge_files=None, use_prior=True, allowed_labels=None,
             species=None, tissue=None, disease=None, counts_source='auto', counts_layer=None,
             gene_symbol_column=None, batch_key=None, batch_mode=None, model='qwen2.5:3b',
             ollama_url='http://127.0.0.1:11434', prior_mode='auto', compare_priors=False,
             coarse_groups=None, label_aliases=None, final_method='calibrated',
             analysis=None, knowledge_config=None, output_dir=None, save_h5ad=True,
             save_scores=False, backend=None):
    """Annotate one AnnData using the frozen Receiver and scoring functions.

    Categories: a single line in the prompt (or allowed_labels). Without a
    restricted list the run is open-ended; prior-mode auto projects only the
    explicitly recognized broad category names in COARSE_GROUPS. No reference
    metadata are passed to inference. Results are saved in a new run directory.
    """
    if getattr(adata, 'isbacked', False): raise ValueError('Load AnnData into memory first')
    labels = _labels(prompt, allowed_labels)
    parsed = parse_note(prompt)
    cfg = analysis or AnalysisConfig()
    batch_key = batch_key if batch_key is not None else (cfg.batch_key or parsed.batch_key)
    batch_mode = batch_mode if batch_mode is not None else (cfg.batch_mode or parsed.batch_mode)
    if batch_key and batch_mode == 'none' and cfg.batch_mode is None and parsed.batch_mode == 'none': batch_mode = 'review'
    if batch_key and batch_key not in adata.obs: raise KeyError(f'Missing batch column {batch_key!r}')
    if batch_mode == 'harmony' and (not batch_key or adata.obs[batch_key].nunique() < 2):
        raise ValueError('Harmony needs at least two observed batches; use review mode.')
    cfg = replace(cfg, counts_layer=None, allowed_labels=None, batch_key=batch_key, batch_mode=batch_mode)
    kcfg = knowledge_config or KnowledgeConfig()
    plan = AnalysisPlan(note='Shared expression-only Receiver partition', species=species or (parsed.species if parsed.species != 'unspecified' else 'human'),
        tissue=tissue or parsed.tissue, disease=disease or parsed.disease, batch_key=batch_key, batch_mode=batch_mode, allowed_labels=None)
    plan = finalize_plan(plan, cfg, list(adata.obs.columns))
    source, selected_counts = _raw_source(adata, counts_source, counts_layer, gene_symbol_column, cfg)
    if prior_mode not in {'auto','frozen','projected'}: raise ValueError('prior_mode must be auto, frozen or projected')
    groupspec = dict(COARSE_GROUPS if coarse_groups is None else coarse_groups)
    aliases = dict(ALIASES); aliases.update(label_aliases or {})
    applicable = bool(labels and set(labels) & set(groupspec))
    if not use_prior:
        variants, chosen = ['no_prior'], 'no_prior'
        final_method = 'direct'
    else:
        if knowledge_files is None:
            local_handbook = Path.cwd() / 'knowledge/starter_markers.tsv'
            knowledge_files = local_handbook if local_handbook.is_file() else Path(__file__).parent / 'resources/starter_markers.tsv'
        kb = MarkerKnowledge.load(knowledge_files)
        if species_key(plan.species) not in set(kb.table.species): raise ValueError('No marker prior for selected species; supply a suitable handbook or set use_prior=False.')
        if prior_mode == 'projected' and not applicable: raise ValueError('No requested categories match the coarse group mapping')
        chosen = 'coarse_projected' if prior_mode == 'projected' or (prior_mode == 'auto' and applicable) else 'frozen_handbook'
        variants = ['frozen_handbook','coarse_projected'] if compare_priors and applicable else [chosen]
        available = {'marker_only','context','investigated','cell_only','calibrated'} | ({'direct'} if labels else set())
        if final_method not in available: raise ValueError(f'Unsupported final_method {final_method!r} for this mode')
    if output_dir is None:
        output_dir = Path('results')/('annotation_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    path = Path(output_dir); path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()): raise FileExistsError(f'Output directory is not empty: {path}')
    print(f'LANTHIA {__version__} | counts: {selected_counts} | {source.n_obs:,} cells × {source.n_vars:,} genes')
    print(f'Mode: {"constrained" if labels else "open-ended"}; categories: {labels or "not specified"}; prior: {chosen}; final: {final_method}')
    _json(path/'settings.json', {'version':__version__, 'prompt':prompt, 'allowed_labels':labels, 'counts_source':selected_counts, 'gene_symbol_column':gene_symbol_column, 'analysis':asdict(cfg), 'knowledge_config':asdict(kcfg), 'selected_variant':chosen, 'variants':variants, 'final_method':final_method, 'model':model, 'knowledge_sha256':kb.sha256 if use_prior else None, 'reference_assignments_used_for_inference':False})
    def new_backend():
        return backend if backend is not None else OllamaBackend(model=model, base_url=ollama_url)
    b = new_backend()
    if getattr(b,'demo_mode',False): raise ValueError('A genuine LLM backend is required')
    if hasattr(b,'check_ready'): b.check_ready()
    receiver, initial, splits = prepare_fixed_partition(ReceiverAgent(b,cfg), source, plan, cfg)
    processed = receiver.adata
    clusters = processed.obs[cfg.cluster_key].astype(str)
    qc = pd.Series(adata.obs_names.isin(processed.obs_names),index=adata.obs_names)
    print(f'QC: {processed.n_obs:,}/{adata.n_obs:,} cells; {processed.n_vars:,} genes; {clusters.nunique()} refined clusters')
    _json(path/'receiver_report.json', {'qc':receiver.qc,'local_splits':splits,'batch_corrected':receiver.batch_corrected})
    receiver.markers.to_csv(path/'differential_expression.csv',index=False)
    ann_plan = replace(plan, note=prompt, additional_notes=prompt, allowed_labels=labels)
    ann_cfg = replace(cfg, allowed_labels=labels)
    predictions, coverage, summaries = {}, [], []
    for variant in variants:
        folder = path/variant; folder.mkdir()
        local = new_backend()
        _json(folder/'plan.json',ann_plan.to_dict())
        try:
            if use_prior:
                base = _project(kb,labels,groupspec) if variant=='coarse_projected' else kb
                alias_map = {k:v for k,v in aliases.items() if labels and k in labels and not (variant=='coarse_projected' and k in groupspec)}
                effective = _mapped_knowledge(base,labels or [],alias_map)
                _json(folder/'knowledge_provenance.json', {'original_sha256':kb.sha256, 'effective_sha256':effective.sha256, 'aliases':alias_map, 'coarse_groups':groupspec if variant=='coarse_projected' else None})
                r = predict_fixed(receiver,ann_plan,ann_cfg,local,effective,kcfg,folder) if labels else _open_predictions(receiver,ann_plan,ann_cfg,local,effective,kcfg)
                cover = pd.DataFrame([{'variant':variant,'label':l,'n_measured_markers':len(g),'potentially_scoreable':len(g)>=kcfg.min_hits,'genes':';'.join(g)} for l,g in r['programs'].items()])
                coverage.append(cover); cover.to_csv(folder/'program_summary.csv',index=False)
                r['rows'].to_csv(folder/'matched_knowledge.tsv',sep='\t',index=False)
                pd.DataFrame(r['measurements']).to_csv(folder/'targeted_measurements.csv',index=False)
                if save_scores: pd.DataFrame(r['scores'],index=processed.obs_names,columns=r['score_labels']).to_csv(folder/'cell_scores.csv',index_label='cell_id')
            else:
                agent = AnnotatorAgent(local,n_prompt_markers=cfg.n_prompt_markers)
                anns,issues = agent.annotate(receiver.clusters,ann_plan)
                r={'maps':{'direct':{a.cluster_id:('Unassigned' if a.label.casefold() in {x.casefold() for x in RESERVED} else a.label) for a in anns}},'audit':{'calls':agent.audit,'issues':issues}}
            _json(folder/'annotation_audit.json',r['audit'])
        finally:
            _json(folder/'llm_calls.json',getattr(local,'calls',[])); _json(folder/'llm_transport_failures.json',getattr(local,'failures',[]))
        pred = pd.DataFrame(index=adata.obs_names)
        for name,mapping in r['maps'].items():
            pred[name] = clusters.map(mapping).fillna('Unassigned').reindex(pred.index).fillna('Unassigned_QC').astype(str)
        for name in ('cell_only','calibrated'):
            if name in r: pred[name] = pd.Series(r[name],index=processed.obs_names).reindex(pred.index).fillna('Unassigned_QC').astype(str)
        if labels:
            for name in pred:
                invalid = set(pred[name])-set(labels)-ABSTAIN
                if invalid: raise RuntimeError(f'{name}: invalid labels {invalid}')
        predictions[variant]=pred
        pred.to_csv(folder/'predictions.csv',index_label='cell_id')
        for name in pred:
            assigned=~pred[name].isin(ABSTAIN)
            summaries.append({'variant':variant,'branch':name,'n_cells':len(pred),'n_assigned':int(assigned.sum()),'coverage':float(assigned.mean())})
    out=adata.copy()
    columns={'lanthia_qc_pass':qc,'lanthia_initial_cluster':initial.reindex(out.obs_names).fillna('QC_filtered'),'lanthia_cluster':clusters.reindex(out.obs_names).fillna('QC_filtered')}
    for variant,pred in predictions.items():
        prefix='lanthia_' if variant==chosen else 'lanthia_'+variant+'_'
        columns.update({prefix+b:pred[b] for b in pred})
    columns['lanthia_celltype']=predictions[chosen][final_method]
    collisions=set(columns)&set(out.obs.columns)
    if collisions or 'X_lanthia_umap' in out.obsm or 'lanthia_run' in out.uns:
        raise ValueError(f'Existing LANTHIA outputs; start from original input. Columns: {sorted(collisions)}')
    for col,values in columns.items(): out.obs[col]=values if col=='lanthia_qc_pass' else values.astype('category')
    if 'X_umap' in processed.obsm:
        out.obsm['X_lanthia_umap']=pd.DataFrame(processed.obsm['X_umap'],index=processed.obs_names).reindex(out.obs_names).to_numpy()
    out.uns['lanthia_run']=json.dumps({'version':__version__, 'model':model,'allowed_labels':labels,'selected_variant':chosen,'final_method':final_method,'counts_source':selected_counts,'reference_assignments_used_for_inference':False})
    summary=pd.DataFrame(summaries); summary.to_csv(path/'annotation_summary.csv',index=False)
    cover=pd.concat(coverage,ignore_index=True) if coverage else pd.DataFrame()
    if save_h5ad: out.write_h5ad(path/'annotated.h5ad')
    return DemoResult(out,processed,predictions,summary,cover,path,chosen,final_method,ann_plan,initial,clusters)


def evaluate(result, reference_column, *, reference_mode='named'):
    """Evaluate only after inference. Named labels use exact matching; groups use
    optimal one-to-one matching, which measures group recovery, not identity.
    Abstentions and QC failures count as errors among evaluable reference cells.
    """
    from sklearn.metrics import classification_report, adjusted_rand_score, normalized_mutual_info_score
    from scipy.optimize import linear_sum_assignment
    if reference_mode not in {'named','groups'}: raise ValueError('reference_mode must be named or groups')
    truth=result.adata.obs[reference_column].astype('string').str.strip()
    excluded=truth.isna() | truth.eq('').fillna(False) | truth.str.casefold().isin({x.casefold() for x in RESERVED})
    truth=truth.mask(excluded); idx=truth.index[truth.notna()]; y=truth.loc[idx].astype(str)
    if not len(y): raise ValueError('No evaluable reference cells')
    rows=[]; details=[]; partitions=[]
    for name,c in [('initial',result.initial),('refined',result.clusters)]:
        c=c.reindex(idx); valid=c.notna()
        if valid.any():
            tab=pd.crosstab(c[valid],y[valid]); best=int(tab.max(axis=1).sum())
            partitions.append({'partition':name,'n_clusters':int(c[valid].nunique()),'oracle_purity_qc':best/int(valid.sum()),'oracle_ceiling_all':best/len(y),'ARI_qc':adjusted_rand_score(y[valid],c[valid]),'NMI_qc':normalized_mutual_info_score(y[valid],c[valid])})
    for variant,pred in result.predictions.items():
        for branch in pred:
            p=pred.loc[idx,branch].astype(str); assigned=~p.isin(ABSTAIN)
            tab=pd.crosstab(y,p)
            tab.to_csv(result.output_dir/variant/f'confusion_{branch}.csv')
            row={'variant':variant,'branch':branch,'n_reference':len(y),'coverage':float(assigned.mean())}
            if reference_mode=='groups':
                mat=pd.crosstab(y[assigned],p[assigned]); a,b=linear_sum_assignment(-mat.to_numpy()); matched=int(mat.to_numpy()[a,b].sum())
                row.update(matched_accuracy=matched/len(y),assigned_matched_accuracy=matched/int(assigned.sum()) if assigned.any() else np.nan,ARI_assigned=adjusted_rand_score(y[assigned],p[assigned]) if assigned.any() else np.nan,NMI_assigned=normalized_mutual_info_score(y[assigned],p[assigned]) if assigned.any() else np.nan)
            else:
                correct=p.eq(y); labels=sorted(y.unique(),key=str.casefold)
                report=classification_report(y,p,labels=labels,output_dict=True,zero_division=0)
                detail=pd.DataFrame([{'variant':variant,'branch':branch,'label':l,'n_true':int(report[l]['support']),'precision':report[l]['precision'],'recall':report[l]['recall'],'f1':report[l]['f1-score']} for l in labels]); details.append(detail)
                row.update(accuracy=float(correct.mean()),macro_f1=float(detail.f1.mean()),assigned_accuracy=float(correct[assigned].mean()) if assigned.any() else np.nan,n_correct=int(correct.sum()))
            rows.append(row)
    summary=pd.DataFrame(rows); summary.to_csv(result.output_dir/'benchmark_summary.csv',index=False)
    pd.DataFrame(partitions).to_csv(result.output_dir/'partition_diagnostics.csv',index=False)
    if details: pd.concat(details,ignore_index=True).to_csv(result.output_dir/'per_type_metrics.csv',index=False)
    pd.DataFrame({'reference':truth,'eligible':truth.notna()}).to_csv(result.output_dir/'reference_eligibility.csv',index_label='cell_id')
    return summary,pd.DataFrame(partitions)
