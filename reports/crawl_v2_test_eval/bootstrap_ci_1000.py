import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'.')
from src.eval.metrics import is_item_relevant, load_gender_gt_policy
pol=load_gender_gt_policy(); strict=set(pol["policies"]["hybrid"].get("strict_categories",[]))
D='reports/crawl_v2_test_eval/'
a=pd.read_csv(D+'vit2_app/per_query.csv'); b=pd.read_csv(D+'siglip2_app/per_query.csv')
def addr1(df):
    v=[]
    for _,r in df.iterrows():
        if not isinstance(r['top3'],str): v.append(0.0); continue
        t,g,c=(r['top3'].split(';')[0].split('/')+['','',''])[:3]
        v.append(float(is_item_relevant(json.loads(r['spec']),{'articleType':t,'gender':g,'baseColour':c},'hybrid',strict)))
    df['R@1']=v
addr1(a); addr1(b)
def ci(d,n=1000,seed=42):
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(d),size=(n,len(d))); m=d[idx].mean(1)
    return d.mean(),np.percentile(m,2.5),np.percentile(m,97.5)
for stream,cfg in [('t2i','model_only'),('t2i','cfg_v5_11'),('cir','cir_v1_01'),('cir','cir_v1_08')]:
    A=a[(a.stream==stream)&(a.config==cfg)].set_index('id'); B=b[(b.stream==stream)&(b.config==cfg)].set_index('id').loc[A.index]
    print('##',stream,cfg,'n',len(A))
    groups=[('all',slice(None))]
    if stream=='t2i': groups+= [(k,A.kind==k) for k in A.kind.unique()]
    for gname,mask in groups:
        cols=['R@1','R@10','AP@10','dom_err@10'] if gname=='all' else ['R@10']
        AA=A[mask] if gname!='all' else A; BB=B.loc[AA.index]
        for col in cols:
            x=AA[col].astype(float).values; y=BB[col].astype(float).values
            print(f'  {gname:11s} {col:10s} n={len(x)} SigLIP={x.mean():.3f} SigLIP2={y.mean():.3f}  diff=%+.3f [%+.3f; %+.3f]'%ci(y-x))
q=json.load(open('eval/crawl_v2_test_t2i_queries.json',encoding='utf8'))['queries']
un=[x['id'] for x in q if x['kind']=='template' and not x['has_diacritics']]
print('unaccented ids',len(un), 'no-diac total', sum(not x['has_diacritics'] for x in q))
for cfg in ['model_only','cfg_v5_11']:
    A=a[(a.stream=='t2i')&(a.config==cfg)].set_index('id').loc[un]; B=b[(b.stream=='t2i')&(b.config==cfg)].set_index('id').loc[un]
    x=A['R@10'].values; y=B['R@10'].values
    print(cfg,'unacc', f'{x.mean():.3f} {y.mean():.3f}', '%+.3f [%+.3f; %+.3f]'%ci(y-x))
