#!/usr/bin/env python3
"""Figures for Sec. 8.7: E8 (encoding error, 4 times x 3 inputs, with reference slopes) and
E9 (worst-case noise amplification Lambda_N(t) against s = sqrt(kappa t) N, and trained-network errors)."""
import sys, csv, json, os
import numpy as np
import heat_stageA as A
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'legend.frameon':False})
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,'..')
OUT=os.path.join(ROOT,'figures'); NOISE=os.path.join(ROOT,'results','noise')
os.makedirs(OUT,exist_ok=True); os.makedirs(NOISE,exist_ok=True)
COL={'interp':'#1f77b4','f15':'#ff7f0e','vp':'#2ca02c'}
MK={'interp':'o','f15':'^','vp':'s'}
LAB={'interp':'interpolation','f15':r'filter $m\approx1.5n$','vp':r'filter $m=2n$ (VP)'}
rows=list(csv.DictReader(open(os.path.join(ROOT,'results','stageA','heat_stageA_results.csv'))))
def sel(**kw): return sorted([r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())],key=lambda r:int(r['N']))

# ---------------- E8
times=['0.0','0.001','0.01','0.1']; kinds=['runge','abs32','abs1']
TT={'runge':r'$u_0=(1-x^2)/(1+25x^2)$','abs32':r'$u_0=(1-x^2)|x|^{3/2}$','abs1':r'$u_0=(1-x^2)|x|$'}
NS=[17,33,65,129,257]; alpha={'abs32':1.5,'abs1':1.0}
fig,axs=plt.subplots(4,3,figsize=(9.2,8.6),sharex=True)
for i,t in enumerate(times):
    for j,k in enumerate(kinds):
        ax=axs[i,j]
        for e in ['interp','f15','vp']:
            rr=sel(u0=k,t=t,enc=e); ax.loglog([int(r['N']) for r in rr],[max(float(r['err_full']),1e-14) for r in rr],color=COL[e],marker=MK[e],ms=4,lw=1.3,label=LAB[e])
        if k in alpha:
            p=alpha[k]+(0 if t=='0.0' else 1); y0=float(sel(u0=k,t=t,enc='vp')[0]['err_full'])
            Nn=np.array([17,257.]); ax.loglog(Nn,y0*(Nn/17)**(-p)*0.45,'k:',lw=1); ax.text(150,y0*(150/17)**(-p)*0.30,r'$N^{-%g}$'%p,fontsize=8)
        if k=='runge': ax.axhline(2e-13,color='gray',lw=.8,ls='--')
        if i==0: ax.set_title(TT[k],fontsize=9)
        if j==0: ax.set_ylabel(r'$t=%s$'%('0' if t=='0.0' else ('10^{-%d}'%round(-np.log10(float(t))))),fontsize=9)
        ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS]); ax.minorticks_off()
        if i==3: ax.set_xlabel('N (sensors)')
axs[0,0].legend(fontsize=7,loc='lower left')
fig.text(0.005,0.5,r'$\|G_t(Eu_0)-G_t(u_0)\|_\infty$',rotation=90,va='center',fontsize=10)
fig.tight_layout(rect=(0.02,0,1,1)); fig.savefig(os.path.join(OUT,'E8_heat_encoding.pdf')); plt.close(fig)

# ---------------- E9: noise amplification collapse
K2,Q2=1500,4000
kk=np.arange(1,K2+1); lam=A.KAPPA*(kk*np.pi/2)**2
xq,wq=np.polynomial.legendre.leggauss(Q2); PHIQ=np.sin(np.outer(xq+1,kk)*np.pi/2)
xe=np.cos(np.pi*np.arange(0,4001)/4000); PHIE=np.sin(np.outer(xe+1,kk)*np.pi/2)
tgrid=np.logspace(-5,-1,17)
res={}
for N in [17,33,65,129,257]:
    for E in A.encoders_for(N):
        Cc=(E['card'](xq)*wq[:,None]).T@PHIQ
        v=[]
        for t in tgrid:
            Am=PHIE@(np.exp(-lam*t)[:,None]*Cc.T); v.append(np.abs(Am).sum(1).max())
        res[(N,E['name'])]=np.array(v)
    print('N',N,'done',flush=True)
json.dump({f'{k[0]}_{k[1]}':list(map(float,v)) for k,v in res.items()},open(os.path.join(NOISE,'noise_collapse.json'),'w'))
with open(os.path.join(NOISE,'noise_amplification.csv'),'w',newline='') as _f:
    _w=csv.writer(_f); _w.writerow(['N','recovery','t','s=sqrt(kappa t)*N','Lambda_N(t)'])
    for (N,e),v in res.items():
        for t,x in zip(tgrid,v): _w.writerow([N,e,repr(float(t)),repr(float(np.sqrt(t)*N)),repr(float(x))])
fig,axs=plt.subplots(1,3,figsize=(9.4,3.0),sharey=True)
cm=plt.cm.viridis(np.linspace(0,.9,5))
for ax,e in zip(axs,['interp','f15','vp']):
    for c,N in zip(cm,[17,33,65,129,257]):
        s=np.sqrt(tgrid)*N; ax.semilogx(s,res[(N,e)],color=c,marker='o',ms=3,lw=1.2,label=f'N={N}')
    ax.axhline(1.0,color='k',lw=.8,ls=':',label=r'$\Lambda=1$ (reference line)'); ax.set_title(LAB[e],fontsize=9); ax.set_xlabel(r'$s=\sqrt{\kappa t}\,N$')
axs[0].set_ylabel(r'$\Lambda_N(t)$ (worst-case noise amplification)'); axs[0].legend(fontsize=7,ncol=1)
fig.tight_layout(); fig.savefig(os.path.join(OUT,'E9_heat_noise.pdf')); plt.close(fig)
print('ok')
