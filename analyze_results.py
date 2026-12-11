from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--automated', default='results/evaluation.csv')
p.add_argument('--human', default='results/human_evaluation.csv')
p.add_argument('--out', default='figures')
args = p.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
a = pd.read_csv(args.automated); h = pd.read_csv(args.human)
assert not a.isna().any().any() and not h.isna().any().any()
assert not a.duplicated(['product_id','transformation','method']).any()
assert not h.duplicated(['query_id','method','rank']).any()
assert (a.groupby(['product_id','transformation']).method.nunique()==2).all()
assert (a.groupby(['product_id','method']).transformation.nunique()==5).all()
assert (h.groupby(['query_id','method'])['rank'].apply(lambda x: sorted(x)==list(range(1,7)))).all()
assert (h.groupby('query_id').method.nunique()==2).all()
assert (h.groupby(['query_id','product_id']).similar.nunique()==1).all()
assert h.similar.isin([0,1]).all()
assert (a.hit_at_1==(a['rank']==1)).all() and (a.hit_at_6==(a['rank']<=6)).all()
assert np.allclose(a.reciprocal_rank,1/a['rank'])
metrics=['hit_at_1','hit_at_6','reciprocal_rank','encoding_time','ranking_time']
summary=a.groupby('method')[metrics].mean(); summary.to_csv(out/'automated_summary.csv')
t=a.groupby(['transformation','method'])[metrics].mean(); t.to_csv(out/'transformation_summary.csv')
q=h.groupby(['query_id','method']).similar.mean().unstack(); q.to_csv(out/'human_paired_scores.csv')
rng=np.random.default_rng(42); rows=[]
def bootstrap(metric,z):
    d=(z.fashionclip-z.rgb).to_numpy(); b=d[rng.integers(len(d),size=(20000,len(d)))].mean(1)
    lo,hi=np.quantile(b,[.025,.975]); rows.append([metric,len(d),z.fashionclip.mean(),z.rgb.mean(),d.mean(),lo,hi])
for m in metrics[:3]: bootstrap(m,a.groupby(['product_id','method'])[m].mean().unstack())
bootstrap('match_at_6',q)
ci=pd.DataFrame(rows,columns=['metric','n_units','fashionclip','rgb','difference','ci_low','ci_high']); ci.to_csv(out/'paired_bootstrap.csv',index=False)
print(summary.to_string()); print(ci.to_string(index=False)); print('Human any-match:',(q>0).sum().to_dict()); print('Wins/ties/losses:',(q.fashionclip>q.rgb).sum(),(q.fashionclip==q.rgb).sum(),(q.fashionclip<q.rgb).sum())
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
    fig.tight_layout(pad=.8); fig.savefig(out/(name+'.pdf'),bbox_inches='tight'); fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(3.4,2.4)); z=t.hit_at_1.unstack().loc[['brightness','crop','grayscale','padding','rotation']]; x=np.arange(len(z)); ax.bar(x-.19,z.fashionclip*100,.38,label='FashionCLIP'); ax.bar(x+.19,z.rgb*100,.38,label='RGB histogram',hatch='//'); ax.set_xticks(x,z.index.str.capitalize(),rotation=22,ha='right'); ax.set_ylim(0,110); ax.set_ylabel('Hit@1 (%)'); ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2); save(fig,'transformation')
fig,ax=plt.subplots(figsize=(3.4,2.35)); counts=(q*6).round().astype(int); x=np.arange(7); ax.bar(x-.19,counts.fashionclip.value_counts().reindex(x,fill_value=0),.38,label='FashionCLIP'); ax.bar(x+.19,counts.rgb.value_counts().reindex(x,fill_value=0),.38,label='RGB histogram',hatch='//'); ax.set_xticks(x); ax.set_xlabel('Relevant results among top six'); ax.set_ylabel('Number of queries'); ax.legend(frameon=False); save(fig,'human_distribution')
fig,ax=plt.subplots(figsize=(3.4,1.8)); z=ci.iloc[[0,1,3]]; x=z.difference.to_numpy()*100; y=np.arange(3); ax.errorbar(x,y,xerr=[x-z.ci_low.to_numpy()*100,z.ci_high.to_numpy()*100-x],fmt='o',capsize=3); ax.set_yticks(y,['Hit@1','Hit@6','Match@6']); ax.invert_yaxis(); ax.set_xlim(0,100); ax.axvline(0,ls='--',lw=.7); ax.set_xlabel('FashionCLIP − RGB (percentage points)'); save(fig,'paired_ci')
