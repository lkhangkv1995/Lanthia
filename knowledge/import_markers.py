#!/usr/bin/env python3
"""Normalize user-obtained marker tables. Raw upstream data are not redistributed."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
from urllib.request import urlretrieve
URL='https://panglaodb.se/markers/PanglaoDB_markers_27_Mar_2020.tsv.gz'

def panglao(df):
    out=[]
    for _,r in df.iterrows():
        for species in str(r['species']).split():
            if species not in ('Hs','Mm'):continue
            out.append({'gene':str(r['official gene symbol']),'cell_type':str(r['cell type']),'species':{'Hs':'human','Mm':'mouse'}[species], 'tissue':str(r.get('organ','general')),'lineage':str(r.get('germ layer','')),'source':'PanglaoDB 2020-03-27','evidence':'database association; species flag'})
    return pd.DataFrame(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--format',choices=['panglaodb','custom'],required=True);p.add_argument('--input',type=Path);p.add_argument('--download',action='store_true');p.add_argument('--output',type=Path,required=True);p.add_argument('--columns',help='JSON mapping canonical names to input columns for custom format');p.add_argument('--source');p.add_argument('--species');p.add_argument('--tissue',default='general');a=p.parse_args()
    if a.download:
        if a.format!='panglaodb':p.error('--download only supports PanglaoDB')
        a.input=a.input or Path('knowledge/PanglaoDB_markers_27_Mar_2020.tsv.gz');a.input.parent.mkdir(parents=True,exist_ok=True);urlretrieve(URL,a.input)
    if a.input is None:p.error('--input required')
    if a.input.suffix in ('.xlsx','.xls'):df=pd.read_excel(a.input,dtype=str).fillna('')
    else:df=pd.read_csv(a.input,sep=',' if a.input.name.endswith('.csv') else '\t',dtype=str).fillna('')
    if a.format=='panglaodb':out=panglao(df)
    else:
        mapping=json.loads(a.columns or '{}');out=pd.DataFrame(index=df.index)
        for k in ['gene','cell_type','species','tissue','lineage','source','evidence']:
            col=mapping.get(k,k)
            if col in df:out[k]=df[col]
            else:out[k]={'species':a.species or '', 'tissue':a.tissue, 'source':a.source or '', 'evidence':'user-supplied association'}.get(k,'')
        if any((out[k].str.strip()=='').all() for k in ['gene','cell_type','species','source']):p.error('Supply gene, cell_type, species and source columns or explicit defaults')
    out=out.drop_duplicates();a.output.parent.mkdir(parents=True,exist_ok=True);out.to_csv(a.output,sep='\t',index=False)
    manifest={'input':str(a.input),'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'format':a.format,'rows':len(out),'types':out.cell_type.nunique(),'source_url':URL if a.format=='panglaodb' else None}
    a.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest)
if __name__=='__main__':main()
