import os
"""Stage 2b: (c) Chebyshev coefficient asymptotics of f_alpha=(1-x^2)|x|^alpha; (b) fixed-time limit
N^beta [G_t(E f) - G_t f] -> -D_alpha K_tau(.,0) for odd N; even-N control; (3) improved vs old upper bound."""
import sys, numpy as np
from scipy.special import gamma, zeta
from scipy.fft import dct
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import heat_stageA as A
B=lambda al: 4/np.pi*gamma(al+1)*np.sin(np.pi*al/2)
D=lambda al: 2**(1-al)*gamma(al+1)*np.sin(np.pi*al/2)*zeta(al+1)
print('--- (c) coefficients a_j of f_alpha: a_j j^beta / T_j(0)  ->  -B_alpha')
M=2**21; th=(2*np.arange(M)+1)*np.pi/(2*M); x=np.cos(th)
for al in [1.0,1.5]:
    f=(1-x**2)*np.abs(x)**al; a=dct(f,type=2)/M
    row=[]
    for j in [50,100,200,400,800,1600]:
        Tj0=np.cos(j*np.pi/2); row.append(a[j]*j**(al+1)/Tj0)
    print('alpha=%.1f  -B=%.5f   ratios at j=50..1600:'%(al,-B(al)),' '.join('%.5f'%r for r in row),'  odd j max |a_j|=%.1e'%np.abs(a[1:2000:2]).max())
print('--- (b) N^beta*(G_t(E f)-G_t f)(x) vs -D_alpha K_tau(x,0), sup-norm and relative profile difference (original scaling)')
kk=A.kk; lam=A.LAM; xe=A.xe; PHIE=A.PHIE
phi0=np.sin(kk*np.pi/2)
for al,kind in [(1.0,'abs1'),(1.5,'abs32')]:
    f=A.u0_fun(kind); cref=A.ref_coef(f)
    for tau in [1e-3,1e-2,1e-1]:
        damp=np.exp(-lam*tau); Ktau0=PHIE@(damp*phi0); pred=-D(al)*Ktau0
        for enc in ['interp','f15','vp']:
            row=[]
            for N in [65,129,257,513]:
                E=[e for e in A.encoders_for(N) if e['name']==enc][0]
                Cc=(E['card'](A.xq)*A.wq[:,None]).T@A.PHIQ
                d=Cc.T@f(E['nodes'])-cref
                err=PHIE@(damp*d); sc=err*N**(al+1)
                row.append((np.abs(sc).max(),np.abs(sc-pred).max()/np.abs(pred).max()))
            print('alpha=%.1f tau=%.0e %-6s | pred norm %.4f | '%(al,tau,enc,np.abs(pred).max())+' | '.join('N=%d: %.4f (rel diff %.2e)'%(n,r[0],r[1]) for n,r in zip([65,129,257,513],row)))
print('--- even-N control (interpolation, tau=0.01): constant changes (alias signs (-1)^i)')
for al,kind in [(1.0,'abs1')]:
    f=A.u0_fun(kind); cref=A.ref_coef(f); damp=np.exp(-lam*1e-2); pred=-D(al)*(PHIE@(damp*phi0))
    for N in [64,128,256,512]:
        E=A.make_interp(N); Cc=(E['card'](A.xq)*A.wq[:,None]).T@A.PHIQ
        err=PHIE@(damp*(Cc.T@f(E['nodes'])-cref)); sc=err*N**(al+1)
        print('N=%3d  sup|N^2 err|=%.4f  rel diff to odd-N prediction %.3f  (alternating-zeta factor eta/zeta=%.4f)'%(N,np.abs(sc).max(),np.abs(sc-pred).max()/np.abs(pred).max(),(1-2**(1-al-1))))
print('--- (3) ratio  err / (A n^-beta (1+tau^-p))  for p=1 (old) and p=1/2 (new), VP and interpolation; A=sup j^beta|a_j|')
import csv
rows=list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','stageA','heat_stageA_results.csv'))))
Aco={'abs1':2.5222,'abs32':4.6248}; bet={'abs1':2.0,'abs32':2.5}
for kind in ['abs1','abs32']:
    for t in ['0.0001','0.001','0.01','0.1']:
        tau=float(t); out=[]
        for p in [1.0,0.5]:
            rr=[]
            for r in rows:
                if r['u0']==kind and r['t']==t and r['enc'] in ('interp','vp'):
                    n=int(r['n']); rr.append(float(r['err_full'])/(Aco[kind]*n**-bet[kind]*(1+tau**-p)))
            out.append('max %.3f  min %.3f'%(max(rr),min(rr)))
        print(kind,'tau',t,'| old (1+tau^-1):',out[0],'| new (1+tau^-1/2):',out[1])
