"""User-facing v0.4.0 annotation interface. No simulation labels or truth used.

The constrained path wraps the frozen knowledge benchmark predictor. Open-ended
mode is a new experimental interface, not the validated synthetic benchmark.
"""
from __future__ import annotations
from ._version import __version__

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from .ablation import prepare_fixed_partition
from .agents import AnnotatorAgent, informative_markers
from .knowledge import (MarkerKnowledge, KnowledgeConfig, label_key, species_key,
                        retrieve_context, choose_rank, score_cells)
from .knowledge_benchmark import predict_fixed, annotate_with_prior, investigate
from .hypotheses import ExpressionInvestigator, HypothesisConfig
from .receiver import ReceiverAgent
from .schemas import AnalysisConfig, AnalysisPlan, parse_note, finalize_plan

# Exact terminology equivalents, not mappings between different biological types.
DISPLAY_ALIASES = {
    'tcd4+': 'CD4 T cell', 'cd4+ t cell': 'CD4 T cell', 'cd4+ t cells': 'CD4 T cell',
    'tcd8+': 'CD8 T cell', 'cd8+ t cell': 'CD8 T cell', 'cd8+ t cells': 'CD8 T cell',
    'tcd4': 'CD4 T cell', 'tcd8': 'CD8 T cell',
}
RESERVED = {'Unassigned', 'Unassigned_QC', 'Unknown', 'Uncertain', 'Other', 'QC_filtered'}


def _write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False))
    tmp.replace(path)


def _explicit_labels(note):
    """Recognize common explicit-list prose without letting model rename labels."""
    labels = parse_note(note).allowed_labels
    if labels is None:
        match = re.search(r'(?im)^\s*(?:here are (?:the )?cell types you need to assign|'
                          r'cell types to assign|assign (?:only )?(?:these )?cell types)\s*:\s*([^\n]+)', note)
        if match:
            labels = [x.strip().strip('\"\'') for x in re.split(r'[,;|]', match.group(1)) if x.strip()]
    return labels


def prepare_plan(adata, prompt, backend, analysis=None, *, mode='auto', allowed_labels=None):
    """Interpret prose; expose the resulting plan for inspection before running.

    mode='blind' means no imposed output vocabulary, not no biological prior.
    Explicit labels/config override model interpretation. No note is executed.
    """
    analysis = analysis or AnalysisConfig()
    if mode not in {'auto', 'constrained', 'blind'}:
        raise ValueError('mode must be auto, constrained, or blind')
    if getattr(backend, 'demo_mode', False):
        raise ValueError('A genuine backend is required for real-data annotation')
    explicit = allowed_labels if allowed_labels is not None else analysis.allowed_labels
    if explicit is None:
        explicit = _explicit_labels(prompt)
    # Treat a clear blind instruction as authoritative even if Receiver hallucinates categories.
    blind_note = bool(re.search(r'(?i)\b(?:completely blind|blind annotation|no predefined (?:cell types|labels|categories)|no (?:fixed|restricted) (?:labels|categories|vocabulary))\b', prompt))
    if mode == 'blind' and explicit is not None:
        raise ValueError('Blind mode conflicts with explicit allowed labels')
    if mode == 'auto' and blind_note and explicit is not None:
        raise ValueError('Prompt requests both blind mode and a restricted vocabulary; select one')
    blind = mode == 'blind' or (mode == 'auto' and blind_note)
    cfg = replace(analysis, allowed_labels=explicit)
    plan = ReceiverAgent(backend, cfg).interpret(adata, prompt)
    # Explicit metadata are authoritative (the historical Receiver may overwrite them).
    parsed = parse_note(prompt)
    for field in ('species', 'tissue', 'disease'):
        if getattr(parsed, field) != 'unspecified':
            setattr(plan, field, getattr(parsed, field))
    if blind:
        plan.allowed_labels = None
    if mode == 'constrained' and not plan.allowed_labels:
        raise ValueError('Constrained mode needs an explicit allowed-label list')
    if plan.allowed_labels and any(x.casefold() in {r.casefold() for r in RESERVED} for x in plan.allowed_labels):
        raise ValueError('Unassigned and Unassigned_QC are reserved output labels')
    return plan


def _mapped_knowledge(kb, labels, aliases):
    """Copy matching associations into requested display labels; preserve source table."""
    mapping = dict(DISPLAY_ALIASES)
    mapping.update({str(k).casefold(): str(v) for k,v in (aliases or {}).items()})
    keys = [label_key(mapping.get(l.casefold(), l)) for l in labels]
    if len(keys) != len(set(keys)):
        raise ValueError('Two requested labels map to the same biological category; use distinct categories')
    frame = kb.table.copy()
    extras = []
    for label in labels:
        canonical = mapping.get(label.casefold())
        if canonical is None:
            continue
        if label_key(label) == label_key(canonical):
            continue
        rows = frame[frame.cell_type.map(label_key) == label_key(canonical)].copy()
        rows['cell_type'] = label
        extras.append(rows)
    return MarkerKnowledge(pd.concat([frame, *extras], ignore_index=True)) if extras else kb


def _validate_source(adata, analysis):
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError('Input cell IDs and gene symbols must be unique; resolve duplicates before annotation')
    if getattr(adata, 'isbacked', False):
        raise ValueError('Load AnnData into memory first (backed=None)')
    layer = analysis.counts_layer or ('counts' if 'counts' in adata.layers else None)
    if layer is not None and layer not in adata.layers:
        raise ValueError(f'Counts layer {layer!r} does not exist')
    x = adata.X if layer is None else adata.layers[layer]
    if x is None:
        raise ValueError('No count matrix in X or selected layer')
    values = x.data if sparse.issparse(x) else np.asarray(x).ravel()
    # Validate in chunks, avoiding a full-size temporary float array.
    for start in range(0, len(values), 1_000_000):
        a = values[start:start+1_000_000]
        if not np.isfinite(a).all() or np.any(a < 0) or np.any(np.abs(a-np.rint(a)) > 1e-3):
            raise ValueError('Raw nonnegative integer counts required; choose the correct counts layer')
    return layer


def _open_predictions(receiver, plan, analysis, backend, kb, cfg):
    """Open candidate discovery: all measurable handbook identities can compete.

    Qwen may propose an identity outside the handbook; it is retained in cluster
    output, but no cell-specific marker score is invented for an unknown type.
    The scoring functions and thresholds are frozen v0.4.0 primitives.
    """
    ad = receiver.adata
    candidates = sorted(set(kb.table.loc[kb.table.species == species_key(plan.species),'cell_type']), key=str.casefold)
    programs, rows = kb.programs(plan.species, candidates, ad.var_names, plan.tissue)
    # Not a fixed truth vocabulary; all sufficiently measurable handbook programs
    # are eligible even if absent from cluster top DEGs (minority-cell rescue).
    programs = {k:v for k,v in programs.items() if len(v) >= cfg.min_hits}
    rows = rows[rows.label.isin(programs)].copy()
    if not programs:
        raise ValueError('No sufficiently measured prior programs for the specified species/tissue. Check gene symbols or use_prior=False.')
    maps = {'marker_only': {}, 'context': {}, 'investigated': {}}
    inv = ExpressionInvestigator(ad, analysis.cluster_key, HypothesisConfig(), plan.batch_key)
    audit, measurements = [], []
    for c in receiver.clusters:
        cid = str(c['cluster_id']); markers = informative_markers(c, analysis.n_prompt_markers)
        context, ranks = retrieve_context(markers, programs, rows, cfg)
        ann, record = annotate_with_prior(c, plan, backend, context, analysis.n_prompt_markers)
        # Normalize only known terminology; do not force novel types into handbook.
        match = [l for l in programs if label_key(l) == label_key(ann.label)]
        label = match[0] if len(match) == 1 else ann.label
        if label.casefold() in {r.casefold() for r in RESERVED}:
            label = 'Unassigned'
        maps['marker_only'][cid] = choose_rank(ranks,cfg)
        maps['context'][cid] = label
        # Investigate only bounded relevant candidates, not every handbook type.
        shortlist = {r['label']:programs[r['label']] for r in ranks[:cfg.max_prior_cell_types] if r['hits']}
        if label in programs:
            shortlist[label] = programs[label]
        if shortlist:
            decision, review = investigate(cid, markers, shortlist, ranks, label, inv, cfg)
        else:
            decision, review = label, {'cluster':cid,'decision':label,'reason':'no_retrieved_candidates','measurements':[]}
        maps['investigated'][cid] = decision
        measurements.extend(review['measurements'])
        audit.append({'cluster':cid,'ranks':ranks,'context_call':record,'review':review})
    cp, mat, ordered = score_cells(ad, programs, cfg)
    groups = ad.obs[analysis.cluster_key].astype(str)
    refined = groups.map(maps['investigated']).fillna('Unassigned').to_numpy(dtype=object)
    valid = cp != 'Unassigned'; refined[valid] = cp[valid]
    return {'maps':maps,'cell_only':cp,'calibrated':refined,'scores':mat,'score_labels':ordered,
            'programs':programs,'rows':rows,'audit':audit,'measurements':measurements}


@dataclass
class AnnotationResult:
    adata: Any  # original rows, features, counts and metadata preserved
    processed: Any  # Receiver's QC-filtered, normalized object
    plan: AnalysisPlan
    output_dir: Path
    summary: pd.DataFrame


def annotate_adata(adata, prompt, backend, *, knowledge=None, use_prior=True,
                   mode='auto', allowed_labels=None, label_aliases=None,
                   analysis=None, knowledge_config=None, plan=None,
                   final_method=None, output_dir='results/annotation', save_processed=False,
                   save_scores=False):
    """Annotate actual AnnData; no ground truth is needed or read.

    final_method defaults to cell_only with prior, direct without prior. All
    available branches are saved; calibrated uses the frozen cluster fallback.
    QC-filtered input cells remain present, labeled Unassigned_QC.
    """
    analysis = analysis or AnalysisConfig()
    cfg = knowledge_config or KnowledgeConfig()
    if getattr(backend, 'demo_mode', False):
        raise ValueError('Scripted DemoBackend is not valid for biological annotation')
    layer = _validate_source(adata, analysis)
    if plan is None:
        plan = prepare_plan(adata, prompt, backend, analysis, mode=mode, allowed_labels=allowed_labels)
    else:
        plan = finalize_plan(replace(plan), replace(analysis, allowed_labels=None), list(map(str,adata.obs.columns)))
    if mode not in {'auto','constrained','blind'}:
        raise ValueError('mode must be auto, constrained, or blind')
    if mode == 'blind' and plan.allowed_labels:
        raise ValueError('Blind mode cannot use a restricted plan')
    if mode == 'constrained' and not plan.allowed_labels:
        raise ValueError('Constrained mode requires labels')
    if plan.allowed_labels and any(l.casefold() in {r.casefold() for r in RESERVED} for l in plan.allowed_labels):
        raise ValueError('Reserved labels cannot be assigned categories')
    if use_prior and knowledge is None:
        raise ValueError('Supply MarkerKnowledge or set use_prior=False')
    if use_prior and species_key(plan.species) not in set(knowledge.table.species):
        raise ValueError('Specify a species represented in your knowledge file, or set use_prior=False')
    final_method = final_method or ('cell_only' if use_prior else 'direct')
    if final_method not in ({'direct','marker_only','context','investigated','cell_only','calibrated'} if use_prior else {'direct'}):
        raise ValueError(f'Unsupported final_method {final_method!r}')
    if use_prior and not plan.allowed_labels and final_method == 'direct':
        raise ValueError('Open prior mode has no separate direct branch; use_prior=False for direct annotation')
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    # Avoid mixing an old run with a new one or overwriting user results.
    if any(path.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {path}')
    _write_json(path/'plan.json', plan.to_dict())
    _write_json(path/'settings.json', {'analysis':asdict(analysis),'knowledge_config':asdict(cfg),
                'mode':'constrained' if plan.allowed_labels else 'blind','use_prior':use_prior,
                'final_method':final_method,'counts_layer':layer,'model':getattr(backend,'model',None),
                'knowledge_sha256':knowledge.sha256 if use_prior else None,'label_aliases':label_aliases or {}})
    # Build a lean inference object; never pass pre-existing annotations, raw, uns,
    # or embeddings to Receiver processing. Preserve original only for output.
    import anndata as ad
    obs = pd.DataFrame(index=adata.obs_names.copy())
    if plan.batch_key:
        obs[plan.batch_key] = adata.obs[plan.batch_key].copy()
    source = ad.AnnData(X=(adata.X if layer is None else adata.layers[layer]).copy(),
                        obs=obs, var=pd.DataFrame(index=adata.var_names.copy()))
    if 'spatial' in adata.obsm:
        source.obsm['spatial'] = np.asarray(adata.obsm['spatial']).copy()
    # Counts already selected into X; historical Receiver is unchanged.
    run_analysis = replace(analysis, counts_layer=None, allowed_labels=plan.allowed_labels)
    agent = ReceiverAgent(backend,run_analysis)
    try:
        receiver, initial, splits = prepare_fixed_partition(agent, source, plan, run_analysis)
        if use_prior:
            kb = _mapped_knowledge(knowledge,plan.allowed_labels or [],label_aliases)
            _write_json(path/'knowledge_provenance.json', {'input_sha256':knowledge.sha256, 'effective_sha256':kb.sha256, 'sources':sorted(set(kb.table.source)), 'label_aliases':label_aliases or {}})
            if plan.allowed_labels:
                r = predict_fixed(receiver,plan,run_analysis,backend,kb,cfg,path)
            else:
                r = _open_predictions(receiver,plan,run_analysis,backend,kb,cfg)
            _write_json(path/'annotation_audit.json', r['audit'])
            r['rows'].to_csv(path/'matched_knowledge.tsv',sep='\t',index=False)
            pd.DataFrame([{'cell_type':k,'n_measured_markers':len(v),'genes':', '.join(v)} for k,v in r['programs'].items()]).to_csv(path/'program_summary.csv',index=False)
            pd.DataFrame(r['measurements'] or [],columns=None if r['measurements'] else ['cluster','candidate','gene','status']).to_csv(path/'targeted_measurements.csv',index=False)
        else:
            aa = AnnotatorAgent(backend,n_prompt_markers=analysis.n_prompt_markers)
            anns, issues = aa.annotate(receiver.clusters,plan)
            r={'maps':{'direct':{a.cluster_id:('Unassigned' if a.label.casefold() in {x.casefold() for x in RESERVED} else a.label) for a in anns}}}
            _write_json(path/'annotation_audit.json',{'calls':aa.audit,'issues':issues})
    finally:
        _write_json(path/'llm_calls.json',getattr(backend,'calls',[]))
        _write_json(path/'llm_transport_failures.json',getattr(backend,'failures',[]))
    processed = receiver.adata
    groups = processed.obs[analysis.cluster_key].astype(str)
    branches = {}
    for name, m in r['maps'].items():
        branches[name] = groups.map(m).fillna('Unassigned').astype(str)
    for name in ('cell_only','calibrated'):
        if name in r:
            branches[name]=pd.Series(r[name],index=processed.obs_names,dtype=str)
    output = adata.copy()
    output.obs['lanthia_qc_pass'] = output.obs_names.isin(processed.obs_names)
    output.obs['lanthia_initial_cluster'] = initial.reindex(output.obs_names).fillna('QC_filtered').astype(str)
    output.obs[analysis.cluster_key] = groups.reindex(output.obs_names).fillna('QC_filtered').astype(str)
    for name, series in branches.items():
        col = 'lanthia_'+name
        processed.obs[col] = series.astype(str)
        output.obs[col] = series.reindex(output.obs_names).fillna('Unassigned_QC').astype(str)
    output.obs[analysis.label_key] = output.obs['lanthia_'+final_method].copy()
    processed.obs[analysis.label_key] = processed.obs['lanthia_'+final_method].copy()
    if 'X_umap' in processed.obsm:
        umap = pd.DataFrame(processed.obsm['X_umap'],index=processed.obs_names).reindex(output.obs_names)
        output.obsm['X_lanthia_umap'] = umap.to_numpy()
    if 'scores' in r:
        scores = pd.DataFrame(r['scores'],index=processed.obs_names,columns=r['score_labels'])
        # Store scores in processed result; optional all-cell matrix on full output.
        processed.obsm['lanthia_knowledge_scores'] = scores.to_numpy()
        processed.uns['lanthia_knowledge_labels'] = list(scores.columns)
        if save_scores:
            output.obsm['lanthia_knowledge_scores'] = scores.reindex(output.obs_names).to_numpy()
            output.uns['lanthia_knowledge_labels'] = list(scores.columns)
            scores.to_csv(path/'cell_scores.csv',index_label='cell_id')
    summary = pd.DataFrame([{'branch':name,'n_input':adata.n_obs,'n_qc_pass':processed.n_obs,
            'n_assigned':int((s!='Unassigned').sum()),'coverage_all':float((s!='Unassigned').sum()/adata.n_obs),
            'coverage_qc_pass':float((s!='Unassigned').mean())} for name,s in branches.items()])
    summary.to_csv(path/'annotation_summary.csv',index=False)
    cluster_table = pd.DataFrame([{'cluster':str(c['cluster_id']),'n_cells':c['n_cells'],
                  **{k:m.get(str(c['cluster_id']),'Unassigned') for k,m in r['maps'].items()}} for c in receiver.clusters])
    cluster_table.to_csv(path/'cluster_annotations.csv',index=False)
    cols = ['lanthia_qc_pass','lanthia_initial_cluster',analysis.cluster_key, *['lanthia_'+x for x in branches],analysis.label_key]
    output.obs[list(dict.fromkeys(cols))].to_csv(path/'cell_annotations.csv',index_label='cell_id')
    receiver.markers.to_csv(path/'differential_expression.csv',index=False)
    _write_json(path/'receiver_report.json',{'qc':receiver.qc,'local_splits':splits,'batch_corrected':receiver.batch_corrected})
    output.uns['lanthia_run'] = json.dumps({'version':__version__,'final_method':final_method,'use_prior':use_prior,
        'knowledge_sha256':knowledge.sha256 if use_prior else None,'mode':'constrained' if plan.allowed_labels else 'blind',
        'scores_are_probabilities':False})
    output.write_h5ad(path/'annotated.h5ad')
    if save_processed:
        processed.write_h5ad(path/'processed.h5ad')
    return AnnotationResult(output,processed,plan,path,summary)
