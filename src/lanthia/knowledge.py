"""Optional positive-marker knowledge prior; no atlas or simulator dependencies.
All scores are descriptive heuristics, not probabilities. The starter is a
provisional handbook, not a validated marker database export.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from scipy import sparse

REQUIRED = ['gene','cell_type','species','tissue','lineage','source','evidence']
# Terminology aliases only; do not equate fibroblast with cancer association.
ALIASES = {'natural killer cell':'NK cell','nk cells':'NK cell','t cells':'T cell',
           'b cells':'B cell','plasma cells':'Plasma cell','monocytes':'Monocyte',
           'macrophages':'Macrophage','neutrophils':'Neutrophil','fibroblasts':'Fibroblast',
           'endothelial cells':'Endothelial cell','dendritic cells':'Dendritic cell',
           'cancer-associated fibroblast':'CAF','cancer-associated fibroblasts':'CAF',
           'smooth muscle cells':'Smooth muscle cell','pericytes':'Pericyte'}

def species_key(s):
    return {'hs':'human','homo sapiens':'human','mm':'mouse','mus musculus':'mouse'}.get(str(s).strip().lower(),str(s).strip().lower())

def label_key(s):
    s=str(s).strip();return ALIASES.get(s.casefold(),s).casefold()

@dataclass(frozen=True)
class KnowledgeConfig:
    max_prior_cell_types: int = 8
    max_markers_per_type: int = 8
    max_context_chars: int = 4500
    min_hits: int = 2
    min_margin: float = .12
    max_query_genes: int = 4
    cell_min_margin: float = .20
    def __post_init__(self):
        if min(self.max_prior_cell_types,self.max_markers_per_type,self.min_hits,self.max_query_genes)<1 or self.max_context_chars<256:
            raise ValueError('Invalid knowledge budget')
        if not 0 < self.min_margin <= 1 or self.cell_min_margin<=0:raise ValueError('Invalid margin')

class MarkerKnowledge:
    def __init__(self, frame):
        missing=set(REQUIRED)-set(frame.columns)
        if missing:raise ValueError(f'Missing knowledge fields: {sorted(missing)}')
        self.table=frame[REQUIRED].fillna('').astype(str).apply(lambda x:x.str.strip())
        self.table=self.table[(self.table.gene!='')&(self.table.cell_type!='')&(self.table.species!='')&(self.table.source!='')].drop_duplicates().reset_index(drop=True)
        if self.table.empty:raise ValueError('Empty marker knowledge')
        self.table['species']=self.table.species.map(species_key)
        self.sha256=hashlib.sha256(self.table.to_csv(index=False).encode()).hexdigest()
    @classmethod
    def load(cls, paths):
        if isinstance(paths,(str,Path)):paths=[paths]
        return cls(pd.concat([pd.read_csv(p,sep='\t',dtype=str,keep_default_na=False) for p in paths],ignore_index=True))
    def programs(self,species,labels,vocabulary,tissue=''):
        allowed={label_key(l):l for l in labels};vocab=set(map(str,vocabulary))
        # Species strict; exact symbols, no implicit human-mouse orthology.
        rows=self.table[self.table.species==species_key(species)].copy()
        rows['label']=rows.cell_type.map(label_key).map(allowed)
        rows=rows[rows.label.notna() & rows.gene.isin(vocab)]
        # Keep broad entries and exact tissue entries; exclude other tissue-specific entries
        # only when a real tissue was supplied. Synthetic mixed data have no matching tissue.
        generic={'','general','all','any','unknown'}
        t=str(tissue).casefold().strip()
        if t and 'synthetic' not in t:
            rows=rows[rows.tissue.str.casefold().isin(generic|{t})]
        programs={l:sorted(set(rows.loc[rows.label==l,'gene'])) for l in labels}
        return programs, rows

def weights(programs):
    freq=Counter(g for gs in programs.values() for g in set(gs))
    return {g:1/n for g,n in freq.items()}

def rank_observed(markers,programs,cfg):
    """Shared DEG-weighted overlap, no penalty for absent/unmeasured markers."""
    obs={str(m['gene']):max(0.,min(1.,float(m.get('pct_in',1))-float(m.get('pct_out',0)))) for m in markers}
    # Normalize by total observed marker weight (not program size) and downweight shared markers.
    w=weights(programs);den=sum(obs.values()) or 1.
    result=[]
    for label,genes in programs.items():
        hits=sorted(set(genes)&set(obs),key=lambda g:(-obs[g]*w[g],g))
        result.append({'label':label,'score':sum(obs[g]*w[g] for g in hits)/den,'hits':hits})
    return sorted(result,key=lambda r:(-r['score'],r['label']))

def choose_rank(ranks,cfg):
    if not ranks:return 'Unassigned'
    top=ranks[0];second=ranks[1]['score'] if len(ranks)>1 else 0.
    return top['label'] if len(top['hits'])>=cfg.min_hits and top['score']>0 and top['score']-second>=cfg.min_margin else 'Unassigned'

def retrieve_context(markers,programs,rows,cfg):
    """Bounded compact facts, not numerical verdicts or forced shortlist."""
    import json
    ranks=rank_observed(markers,programs,cfg);context=[]
    for r in ranks:
        label=r['label'];known=programs[label]
        if not known:continue
        genes=(r['hits']+[g for g in known if g not in r['hits']])[:cfg.max_markers_per_type]
        sources=sorted(set(rows.loc[(rows.label==label)&rows.gene.isin(genes),'source']))[:3]
        item={'cell_type':label,'associated_genes':genes,'sources':sources}
        if len(json.dumps(context+[item],ensure_ascii=True))>cfg.max_context_chars:break
        context.append(item)
        if len(context)>=cfg.max_prior_cell_types:break
    return context,ranks

def score_cells(adata,programs,cfg):
    """Positive-only standardized logCP10k evidence, independent of cluster labels.
    No missing/zero signal is treated as an exclusion marker. Not batch corrected.
    """
    labels=list(programs);n=len(adata.obs);gene_index={str(g):i for i,g in enumerate(adata.var_names)}
    counts=adata.layers['lanthia_counts'];lib=np.maximum(1,np.asarray(counts.sum(1)).ravel());w=weights(programs)
    cache={};det={}
    for g in w:
        if g not in gene_index:continue
        col=counts[:,gene_index[g]];col=col.toarray().ravel() if sparse.issparse(col) else np.asarray(col).ravel()
        x=np.log1p(col*1e4/lib);sd=x.std();cache[g]=np.maximum(0,(x-x.mean())/sd) if sd>1e-9 else np.zeros(n);det[g]=col>0
    mat=np.zeros((n,len(labels)));hits=np.zeros_like(mat,dtype=int)
    for j,l in enumerate(labels):
        gs=[g for g in programs[l] if g in cache];den=sum(w[g] for g in gs) or 1.
        for g in gs:mat[:,j]+=w[g]*cache[g]/den;hits[:,j]+=det[g]&(cache[g]>0)
    pred=np.full(n,'Unassigned',dtype=object)
    if labels:
        order=np.argsort(-mat,axis=1,kind='stable');ix=np.arange(n);best=order[:,0];second=mat[ix,order[:,1]] if len(labels)>1 else np.zeros(n)
        margin=mat[ix,best]-second;valid=(hits[ix,best]>=cfg.min_hits)&(margin>=cfg.cell_min_margin)
        pred[valid]=np.array(labels,dtype=object)[best[valid]]
    return pred,mat,labels
