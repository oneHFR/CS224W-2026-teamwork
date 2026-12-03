"""Rebuild editorial diagrams and data-derived plots; no training is performed.

Usage (from the repo root): python code/make_blog_figures.py
The two graph pictures need PyG and the GraphLand data in data/.
Dependencies: matplotlib, numpy, pandas, pillow, markdown (for render_preview.py).
"""
from pathlib import Path
import json
import os
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'cs224w-refine-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent   # repo root
OUT = ROOT / 'report' / 'assets'
OUT.mkdir(exist_ok=True)
DF = pd.read_json(ROOT / 'results/results.jsonl', lines=True)
DF['stack'] = DF['stack'].eq(True)
DEG = pd.read_csv(ROOT / 'results/degree_quartiles.csv')
INK, MUTED, GRID, PAPER = '#172735', '#586674', '#e3e7eb', '#f5f3ed'
BLUE, BLUE_LIGHT, BLUE_TINT = '#245ad3', '#92b6ee', '#eaf0fc'
ORANGE, ORANGE_TINT, GREY, LIGHT_GREY = '#bf5225', '#fff0e7', '#66737c', '#9ca7ae'
TEAL = '#298579'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 15, 'text.color': INK,
    'axes.labelcolor': MUTED, 'axes.edgecolor': GRID,
    'xtick.color': MUTED, 'ytick.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'svg.fonttype': 'path',
    'savefig.facecolor': 'white', 'axes.titleweight': 'bold',
})
NAMES = {'mlp':'MLP', 'lgb':'LightGBM', 'lgb-nfa':'LightGBM-NFA',
         'gcn':'GCN', 'sage':'GraphSAGE', 'gat':'GAT', 'gps':'GPS'}
SUMMARY = []


def stats(exp, dataset, model, **filters):
    sub = DF[(DF.exp == exp) & (DF.dataset == dataset) & (DF.model == model)]
    for k, value in filters.items():
        sub = sub[sub[k] == value]
    assert len(sub) > 0, (exp, dataset, model, filters)
    n = 3 if exp in ('E4-depth', 'E6-gps') else 5
    assert len(sub) == n, (exp, dataset, model, filters, len(sub))
    mean, sd = sub.test_ap.mean(), sub.test_ap.std(ddof=0)
    SUMMARY.append(dict(experiment=exp, dataset=dataset, model=model,
                        **filters, n=len(sub), mean=float(mean), population_std=float(sd)))
    return mean, sd


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=240)
    fig.savefig(OUT / f'{name}.svg')
    plt.close(fig)


def header(fig, title, sub):
    fig.text(.055, .965, title, fontsize=22, weight='bold', va='top')
    fig.text(.055, .916, sub, fontsize=12.5, color=MUTED, va='top')


def clean(ax, axis='x'):
    ax.grid(axis=axis, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8, labelsize=16)
    if axis == 'x': ax.spines['left'].set_visible(False)
    else: ax.spines['bottom'].set_visible(False)


def box(ax, x, y, w, h, text='', fill='white', edge=GRID, color=INK, size=15, weight='normal'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.12',
                              facecolor=fill,edgecolor=edge,linewidth=1.2))
    if text: ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color=color,weight=weight)


def arrow(ax, a, b, color=MUTED, lw=1.8):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=color,lw=lw,mutation_scale=15))


def cover():
    fig = plt.figure(figsize=(16,9),facecolor=PAPER)
    ax = fig.add_axes([0,0,1,1]); ax.set(xlim=(0,16),ylim=(0,9)); ax.axis('off')
    ax.add_patch(Rectangle((.85,8.1),.45,.1,fc=BLUE,ec='none'))
    ax.text(1.48,8.14,'GRAPH MACHINE LEARNING  /  CS224W',size=15,weight='bold',va='center',color=MUTED)
    ax.text(.85,7.53,'Classic GNNs vs.\nboosted trees',size=49,weight='bold',va='top',linespacing=1.12)
    ax.text(.9,5.32,'When do links help on industrial graphs?',size=24,color=MUTED)
    for x,w in ((.85,4.05),(5.45,4.05),(10.05,5.1)):
        box(ax,x,1.25,w,3.35,fill='white',edge='#dadfdc')
    ax.text(1.15,4.14,'NODE FEATURES',size=16,weight='bold',color=GREY)
    # A stylized feature table: illustration, not measured data.
    tx,ty,tw,th=1.18,2.18,3.35,1.43
    ax.add_patch(Rectangle((tx,ty),tw,th,fc='#f2f4f5',ec=GRID))
    ax.add_patch(Rectangle((tx,ty+th-.32),tw,.32,fc=GREY,ec='none'))
    for i in range(1,4): ax.plot([tx,tx+tw],[ty+i*.28,ty+i*.28],color='white',lw=2)
    for i in range(1,5): ax.plot([tx+i*tw/5]*2,[ty,ty+th],color='white',lw=2)
    for row in range(4):
        for col in range(5):
            ax.plot([tx+.12+col*tw/5,tx+.33+col*tw/5],[ty+.14+row*.28]*2,color='#bac3c9',lw=2.5)
    ax.text(1.15,1.65,'One row per user',size=17,color=MUTED)
    ax.text(5.75,4.14,'USER CONNECTIONS',size=16,weight='bold',color=BLUE)
    points=np.array([[6.0,2.8],[6.75,3.55],[7.25,2.7],[8.35,3.52],[8.92,2.76],[8.0,2.05],[6.35,2.0]])
    for i,j in [(0,1),(0,2),(0,6),(1,2),(1,3),(2,3),(2,4),(2,5),(2,6),(3,4),(4,5)]:
        ax.plot(points[[i,j],0],points[[i,j],1],color='#bdccee',lw=2.2)
    for i,(x,y) in enumerate(points):
        ax.add_patch(Circle((x,y),.14 if i!=2 else .20,fc=BLUE,ec='white',lw=2.4,zorder=4))
    ax.text(5.75,1.65,'Relations between users',size=17,color=MUTED)
    ax.text(4.99,2.86,'+',size=24,weight='bold',ha='center',color=MUTED)
    arrow(ax,(9.57,2.96),(9.97,2.96),BLUE,2)
    ax.text(10.4,4.14,'THE COMPARISON',size=16,weight='bold')
    ax.text(10.4,3.48,'Boosted trees',size=23,weight='bold',color=GREY)
    ax.text(10.4,3.08,'Raw or neighbor-aggregated features',size=13.5,color=MUTED)
    ax.text(10.4,2.53,'Classic GNNs',size=23,weight='bold',color=BLUE)
    ax.text(10.4,2.13,'GCN  ·  GraphSAGE  ·  GAT',size=16,color=MUTED)
    ax.text(10.4,1.57,'+ a tree-prediction feature?',size=16,color=ORANGE,weight='bold')
    ax.text(.9,.61,'TWO GRAPHLAND DATASETS',size=13,weight='bold',color=MUTED)
    ax.text(6.25,.61,'Crowdsourcing workers  ·  Art-network users',size=17,color=MUTED)
    # Keep an exact 2400 × 1350 cover for comfortable web use.
    fig.savefig(OUT/'fig_cover.png',dpi=150,facecolor=PAPER)
    fig.savefig(OUT/'fig_cover.svg',facecolor=PAPER)
    plt.close(fig)


def model_block():
    fig=plt.figure(figsize=(8,6.4)); ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,10),ylim=(0,8));ax.axis('off')
    ax.text(.5,7.48,'One shared message-passing block',size=23,weight='bold')
    ax.text(.5,6.98,'GCN / GraphSAGE / GAT differ in the convolution',size=14,color=MUTED)
    box(ax,.6,5.82,2.5,.66,'Node features',fill=PAPER,size=15)
    box(ax,3.75,5.82,2.5,.66,'Linear encoder',fill=BLUE_TINT,size=15)
    arrow(ax,(3.15,6.15),(3.7,6.15))
    box(ax,1.05,1.65,7.9,3.55,fill='#f9fbff',edge='#c6d6f4')
    ax.text(1.4,4.77,'REPEAT L TIMES',size=12.5,weight='bold',color=BLUE)
    box(ax,3.62,3.80,2.76,.66,'Graph convolution',fill=BLUE,color='white',edge=BLUE,size=15,weight='bold')
    box(ax,3.62,2.70,2.76,.66,'Norm → ReLU → Dropout',fill=BLUE_TINT,edge='#c6d6f4',size=12.2)
    arrow(ax,(5,5.77),(5,4.5),BLUE)
    arrow(ax,(5,3.75),(5,3.41),BLUE)
    arrow(ax,(5,2.65),(5,2.36),BLUE)
    ax.add_patch(Circle((5,2.12),.23,fc=BLUE,ec=BLUE))
    ax.text(5,2.12,'+',ha='center',va='center',size=22,color='white')
    ax.plot([5,7.45,7.45],[5.38,5.38,2.12],color=BLUE,lw=2)
    arrow(ax,(7.45,2.12),(5.28,2.12),BLUE,2)
    ax.text(7.67,3.45,'Residual\npath',ha='left',size=14,color=BLUE,linespacing=1.6)
    ax.text(1.42,4.12,'Edges',va='center',size=14,color=MUTED)
    arrow(ax,(2.45,4.12),(3.55,4.12))
    arrow(ax,(5,1.84),(5,1.24),BLUE)
    box(ax,3.60,.5,2.8,.69,'Linear classifier',fill=PAPER,size=15)
    arrow(ax,(6.45,.85),(7.05,.85))
    ax.text(7.18,.85,'Class scores',va='center',size=14,color=MUTED)
    save(fig,'fig_model_block')


def main_comparison():
    fig,axes=plt.subplots(2,1,figsize=(7.6,13.2))
    fig.subplots_adjust(left=.40,right=.90,top=.86,bottom=.06,hspace=.42)
    header(fig,'Graph information raises the baseline','Random split · mean ± std · five seeds (GPS: three)')
    rows=[('E1-final','mlp',False,'MLP',LIGHT_GREY),('E1-final','lgb',False,'LightGBM',LIGHT_GREY),
          ('E1-final','lgb-nfa',False,'LightGBM-NFA',GREY),('E1-final','gcn',False,'GCN',BLUE),
          ('E1-final','sage',False,'GraphSAGE',BLUE),('E1-final','gat',False,'GAT',BLUE),
          ('E6-gps','gps',False,'GPS (not tuned)',BLUE_LIGHT),('E2-stack','gcn',True,'GCN + stacking',ORANGE),
          ('E2-stack','sage',True,'GraphSAGE + stacking',ORANGE),('E2-stack','gat',True,'GAT + stacking',ORANGE)]
    for ax,ds in zip(axes,['tolokers-2','artnet-exp']):
        for i,(exp,m,stk,label,c) in enumerate(rows):
            mu,sd=stats(exp,ds,m,stack=stk)
            ax.errorbar(mu,i,xerr=sd,fmt='D' if stk else 'o',ms=10 if not stk else 9,color=c,capsize=3,elinewidth=2)
            ax.annotate(f'{mu:.3f}',(mu+sd,i),xytext=(8,0),textcoords='offset points',va='center',fontsize=16,
                        color=c if c in (BLUE,ORANGE) else MUTED)
        ax.set_yticks(range(len(rows)),[r[3] for r in rows],fontsize=15)
        for lab,r in zip(ax.get_yticklabels(),rows):
            if r[4]==ORANGE: lab.set_color(ORANGE)
        ax.set_ylim(len(rows)-.4,-.6)
        ax.axhline(2.5,color=GRID,lw=1); ax.axhline(6.5,color=GRID,lw=1)
        ax.set_title(ds,loc='left',fontsize=19,pad=18)
        ax.set_xlim((.45,.69) if ds=='tolokers-2' else (.425,.56))
        ax.set_xticks([.45,.50,.55,.60,.65] if ds=='tolokers-2' else [.44,.48,.52])
        ax.set_xlabel('Test AP',fontsize=14,labelpad=8);clean(ax)
    save(fig,'fig_main_comparison')


def sanity():
    """Our test AP next to GraphLand's reported AP (Table 3a of the paper, random split)."""
    paper={'tolokers-2':{'lgb':.499,'lgb-nfa':.622,'gcn':.605,'sage':.584,'gat':.638},
           'artnet-exp':{'lgb':.450,'lgb-nfa':.493,'gcn':.498,'sage':.485,'gat':.506}}
    models=['lgb','lgb-nfa','gcn','sage','gat']
    fig,axes=plt.subplots(2,1,figsize=(7.6,8.4))
    fig.subplots_adjust(left=.27,right=.93,top=.75,bottom=.09,hspace=.62)
    header(fig,'Our pipeline matches GraphLand','Random split · ours: mean of five seeds')
    fig.legend(handles=[Line2D([],[],ls='',marker='o',color=BLUE,ms=10,label='Ours'),
                        Line2D([],[],ls='',marker='o',mfc='white',mec=INK,mew=1.8,ms=10,label='GraphLand paper')],
               loc='upper center',bbox_to_anchor=(.55,.875),ncol=2,fontsize=13.5)
    for ax,ds in zip(axes,['tolokers-2','artnet-exp']):
        for i,m in enumerate(models):
            mu,_=stats('E1-final',ds,m,stack=False); g=paper[ds][m]
            ax.plot([mu,g],[i,i],color=GRID,lw=3,zorder=1)
            ax.plot(g,i,'o',mfc='white',mec=INK,mew=1.8,ms=10,zorder=3)
            ax.plot(mu,i,'o',color=BLUE,ms=10,zorder=4)
        ax.set_yticks(range(5),[NAMES[m] for m in models],fontsize=15); ax.set_ylim(4.6,-.6)
        ax.set_title(ds,loc='left',fontsize=19,pad=15); ax.set_xlabel('Test AP',fontsize=14,labelpad=8); clean(ax)
    save(fig,'fig_sanity')


def subgraphs():
    """A small sampled subgraph of each dataset (needs PyG and the GraphLand data in ../../data)."""
    import networkx as nx
    from torch_geometric.datasets import GraphLandDataset
    rng=np.random.default_rng(0)
    fig,axes=plt.subplots(1,2,figsize=(11,6.2))
    fig.subplots_adjust(left=.02,right=.98,top=.78,bottom=.12,wspace=.05)
    header(fig,'Two industrial graphs','About 80 nodes sampled around four test nodes of each graph')
    what={'tolokers-2':('banned worker','other worker'),'artnet-exp':('posts explicit content','other user')}
    for ax,name in zip(axes,['tolokers-2','artnet-exp']):
        d=GraphLandDataset(root=str(ROOT/'data'),name=name,split='RH')[0]
        y=d.y.view(-1).numpy(); src,dst=d.edge_index.numpy()
        order=np.argsort(src,kind='stable'); src,dst=src[order],dst[order]
        start=np.searchsorted(src,np.arange(d.num_nodes+1)); nb=lambda v: dst[start[v]:start[v+1]]
        test=np.where(d.test_mask.numpy())[0]; test=test[[len(nb(v))>=5 for v in test]]
        seeds=np.concatenate([rng.choice(test[y[test]==c],2,replace=False) for c in (1,0)])
        nodes=list(seeds)
        for s_ in seeds:
            h1=rng.choice(nb(s_),min(12,len(nb(s_))),replace=False); nodes+=list(h1)
            for u in h1[:4]: nodes+=list(rng.choice(nb(u),min(3,len(nb(u))),replace=False))
        nodes=list(dict.fromkeys(int(v) for v in nodes))[:80]
        keep=np.isin(src,nodes)&np.isin(dst,nodes)
        g=nx.Graph(); g.add_nodes_from(nodes); g.add_edges_from(zip(src[keep].tolist(),dst[keep].tolist()))
        pos=nx.spring_layout(g,seed=0,k=.35)
        nx.draw_networkx_edges(g,pos,ax=ax,edge_color='#d3d9de',width=.7)
        for lab,c,txt in [(0,LIGHT_GREY,what[name][1]),(1,BLUE,what[name][0])]:
            part=[v for v in g if y[v]==lab]
            nx.draw_networkx_nodes(g,pos,nodelist=part,ax=ax,node_color=c,node_size=80,edgecolors='white',linewidths=1,label=txt)
        nx.draw_networkx_nodes(g,pos,nodelist=[int(v) for v in seeds],ax=ax,node_color='none',node_size=230,
                               edgecolors=INK,linewidths=1.3,label='sampled test node')
        ax.set_title(name,loc='left',fontsize=18,weight='bold'); ax.axis('off')
        ax.legend(loc='lower center',bbox_to_anchor=(.5,-.14),ncol=3,fontsize=11,handletextpad=.2,columnspacing=.8)
    save(fig,'fig_subgraphs')


def normalization():
    fig,axes=plt.subplots(2,1,figsize=(7.6,8.8))
    fig.subplots_adjust(left=.15,right=.95,top=.74,bottom=.09,hspace=.68)
    header(fig,'BatchNorm leads all six comparisons','Residual connections retained · five seeds')
    styles=[('none','None',GREY,'o'),('bn','BatchNorm',BLUE,'s'),('ln','LayerNorm',TEAL,'^')]
    handles=[Line2D([],[],ls='',marker=mk,color=c,markersize=9,label=l) for _,l,c,mk in styles]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.884),ncol=3,fontsize=13.5)
    for ax,ds in zip(axes,['tolokers-2','artnet-exp']):
        for j,m in enumerate(['gcn','sage','gat']):
            for k,(norm,label,c,mk) in enumerate(styles):
                mu,sd=stats('E1-final' if norm=='bn' else 'E3-norm',ds,m,norm=norm)
                ax.errorbar(j+(k-1)*.20,mu,yerr=sd,fmt=mk,color=c,ms=9,capsize=3,lw=1.6)
        ax.set_xticks(range(3),['GCN','GraphSAGE','GAT'],fontsize=15)
        ax.set_xlim(-.55,2.55);ax.set_title(ds,loc='left',fontsize=19,pad=15)
        ax.set_ylabel('Test AP',fontsize=14);clean(ax,'y')
    save(fig,'fig_norm')


def depth():
    fig,axes=plt.subplots(2,1,figsize=(7.6,8.7))
    fig.subplots_adjust(left=.15,right=.94,top=.74,bottom=.09,hspace=.67)
    header(fig,'Residuals change the depth story','GCN with BatchNorm · mean ± std · three seeds')
    fig.legend(handles=[Line2D([],[],color=BLUE,marker='o',lw=2,label='With residual'),
                        Line2D([],[],color=GREY,marker='s',ls='--',lw=2,label='Without')],
               loc='upper center',bbox_to_anchor=(.53,.884),ncol=2,fontsize=14)
    for ax,ds in zip(axes,['tolokers-2','artnet-exp']):
        for res,c,mk,ls in [(True,BLUE,'o','-'),(False,GREY,'s','--')]:
            v=[stats('E4-depth',ds,'gcn',res=res,layers=l) for l in [2,4,8]]
            ax.errorbar([2,4,8],[x[0] for x in v],yerr=[x[1] for x in v],color=c,marker=mk,ls=ls,lw=2,ms=8,capsize=3)
            ax.annotate(f'{v[-1][0]:.3f}',(8,v[-1][0]),xytext=(9,0),textcoords='offset points',va='center',color=c,fontsize=14,weight='bold')
        ax.set_xlim(1.5,9.55);ax.set_xticks([2,4,8],['2 layers','4 layers','8 layers'])
        ax.set_title(ds,loc='left',fontsize=19,pad=16);ax.set_ylabel('Test AP',fontsize=14);clean(ax,'y')
        ax.margins(y=.2)
    save(fig,'fig_depth')


def stacking():
    fig=plt.figure(figsize=(8,7.0));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,10),ylim=(0,8.75));ax.axis('off')
    box(ax,.5,8.12,2.2,.34,fill=ORANGE,edge=ORANGE)
    ax.text(1.6,8.29,'OUR ADDITION',ha='center',va='center',size=12,color='white',weight='bold')
    ax.text(.5,7.75,'Give the GNN one more feature',size=23,weight='bold')
    ax.text(.5,7.28,'A LightGBM probability, without fitting a node’s own label',size=13.5,color=MUTED)
    box(ax,.55,5.1,4.2,1.55,fill=ORANGE_TINT,edge='#e8b496')
    box(ax,5.25,5.1,4.2,1.55,fill=ORANGE_TINT,edge='#e8b496')
    ax.text(2.65,6.22,'TRAINING NODES',ha='center',size=14,color=ORANGE,weight='bold')
    ax.text(2.65,5.63,'5-fold out-of-fold\nLightGBM predictions',ha='center',va='center',size=15,linespacing=1.5)
    ax.text(7.35,6.22,'VALIDATION / TEST',ha='center',size=14,color=ORANGE,weight='bold')
    ax.text(7.35,5.63,'LightGBM fitted on\nall training nodes',ha='center',va='center',size=15,linespacing=1.5)
    arrow(ax,(2.65,5.04),(4.5,4.28),ORANGE);arrow(ax,(7.35,5.04),(5.5,4.28),ORANGE)
    box(ax,3.3,3.35,3.4,.9,'Tree probability p',fill=ORANGE_TINT,edge=ORANGE,color=ORANGE,size=17,weight='bold')
    box(ax,.55,2.05,2.9,.86,'Original features x',fill=PAPER,size=14)
    arrow(ax,(3.5,2.48),(4.03,2.48))
    arrow(ax,(5,3.3),(5,2.97),ORANGE)
    box(ax,4.08,2.04,1.84,.88,'[x, p]',fill=BLUE_TINT,edge=BLUE,size=22,weight='bold')
    arrow(ax,(5,1.99),(5,1.36),BLUE)
    box(ax,3.65,.4,2.7,.9,'Classic GNN',fill=BLUE,edge=BLUE,color='white',size=19,weight='bold')
    ax.text(7.5,1.15,'Graph edges',ha='center',size=14,color=MUTED)
    arrow(ax,(7.45,.84),(6.41,.84),BLUE)
    save(fig,'fig_stacking')


def degree():
    fig,ax=plt.subplots(figsize=(7.6,7.2))
    fig.subplots_adjust(left=.13,right=.95,top=.70,bottom=.18)
    header(fig,'The gain depends on the neighborhood','artnet-exp · degree quartiles · seed 0')
    spec=[('LightGBM (no graph)','LightGBM',GREY,'s','--'),('LightGBM-NFA','LightGBM-NFA',TEAL,'^','--'),
          ('GAT','GAT',BLUE,'o','-'),('GAT + stacking','GAT + stacking',ORANGE,'D','-')]
    sub=DEG[DEG.dataset=='artnet-exp']
    for model,label,c,mk,ls in spec:
        v=sub[sub.model==model].set_index('quartile').loc[['Q1','Q2','Q3','Q4'],'ap'].to_numpy()
        ax.plot(range(4),v,color=c,marker=mk,ls=ls,lw=2,ms=8,label=label)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.855),ncol=2,fontsize=13)
    ax.set_xticks(range(4),['Q1\n1','Q2\n1–2','Q3\n2–8','Q4\n8–198'])
    ax.set_xlabel('Degree quartile / number of neighbors',fontsize=12,labelpad=14)
    ax.set_ylabel('Test AP',fontsize=14);ax.set_ylim(.30,.71);ax.set_yticks([.3,.4,.5,.6,.7]);clean(ax,'y')
    ax.axvspan(-.15,.15,color=ORANGE_TINT,zorder=-2)
    ax.set_xlim(-.2,3.2)
    fig.text(.13,.018,'Compare models within each group; label prevalence can differ.',fontsize=10.8,color=MUTED)
    save(fig,'fig_degree')


def temporal():
    fig,ax=plt.subplots(figsize=(7.6,6.5))
    fig.subplots_adjust(left=.34,right=.95,top=.75,bottom=.14)
    header(fig,'Newer test nodes are harder to predict','artnet-exp · same configurations · five seeds')
    models=['mlp','lgb','lgb-nfa','gcn','sage','gat','gcn']
    labels=[NAMES[m] for m in models[:-1]]+['GCN + stacking']
    for i,m in enumerate(models):
        stack=i==6
        for exp,c,mk in [('E5-TH',GREY,'s'),('E2-stack' if stack else 'E1-final',BLUE,'o')]:
            mu,sd=stats(exp,'artnet-exp',m,stack=stack)
            if exp=='E5-TH': a=mu
            else: b=mu
            ax.errorbar(mu,i,xerr=sd,fmt=mk,color=c,ms=9,capsize=3,zorder=4)
        ax.plot([a,b],[i,i],color=GRID,lw=3,zorder=1)
        ax.annotate(f'{a:.3f}',(a,i),xytext=(-9,0),textcoords='offset points',ha='right',va='center',fontsize=13,color=GREY)
    ax.set_yticks(range(7),labels,fontsize=14);ax.set_ylim(6.6,-.6)
    ax.set_xlim(.32,.535);ax.set_xticks([.35,.40,.45,.50]);ax.set_xlabel('Test AP',fontsize=14,labelpad=12);clean(ax)
    fig.legend(handles=[Line2D([],[],color=GREY,marker='s',ls='',label='Temporal (TH)'),
                        Line2D([],[],color=BLUE,marker='o',ls='',label='Random (RH)')],
               loc='upper center',bbox_to_anchor=(.55,.87),ncol=2,fontsize=13.5)
    save(fig,'fig_split_rh_th')


if __name__ == '__main__':
    for fn in [cover,subgraphs,model_block,main_comparison,sanity,normalization,depth,stacking,degree,temporal]:
        fn()
        print(fn.__name__)
    pd.DataFrame(SUMMARY).drop_duplicates().to_csv(ROOT/'results/plotted-summary.csv',index=False)
