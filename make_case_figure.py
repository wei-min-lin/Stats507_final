"""Run in the sneaker project root, where data/catalog.csv and query images exist."""
from pathlib import Path
import argparse
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--human', default='results/human_evaluation.csv')
p.add_argument('--catalog', default='data/catalog.csv')
p.add_argument('--out', default='figures/retrieval_cases.pdf')
a = p.parse_args()
h = pd.read_csv(a.human)
c = pd.read_csv(a.catalog).set_index('id')
q = h.groupby(['query_id','method']).similar.mean().unstack()
diff = q.fashionclip-q.rgb
best = diff.sort_index().idxmax()
fail = q[q.fashionclip.eq(0)&q.rgb.eq(0)].sort_index().index[0]
fig, axes = plt.subplots(4,7,figsize=(7.05,4.0))
for i,(query,label) in enumerate([(best,'Successful case'),(fail,'Failure case')]):
    for j,method in enumerate(['fashionclip','rgb']):
        row=i*2+j
        ax=axes[row,0]
        with Image.open(query) as im: ax.imshow(im.convert('RGB'))
        ax.set_title(label if j==0 else 'Query',fontsize=7)
        ax.set_ylabel('FashionCLIP' if j==0 else 'RGB',fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        rows=h[(h.query_id==query)&(h.method==method)].sort_values('rank')
        for k,(_,item) in enumerate(rows.iterrows(),1):
            ax=axes[row,k]
            with Image.open(c.loc[item.product_id,'image_path']) as im: ax.imshow(im.convert('RGB'))
            ax.set_title(f"{item['rank']}: {'Yes' if item.similar else 'No'}",fontsize=7)
            ax.axis('off')
fig.tight_layout(pad=.5)
out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out,bbox_inches='tight'); fig.savefig(out.with_suffix('.png'),dpi=300,bbox_inches='tight')
print('Cases:',best,fail); print('Saved:',out)
