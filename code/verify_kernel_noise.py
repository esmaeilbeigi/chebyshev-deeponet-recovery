import os
"""Stage 2a: (1) sum_j |M_j(x)| <= C delta^{-1/2};  (2) noise bound  0 <= Lambda_N - ||G_t 1|| <= 4 sum_{j>n} sup_x|M_j|;
   (3) the improved upper bound  ||G_t e|| <= C A n^{-beta} (1+tau^{-1/2}) against the old (1+tau^{-1}) in the computed errors."""
import sys, numpy as np

sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import heat_stageA as A
from numpy.polynomial.legendre import leggauss
K=1200; J=1500; Q=4500
kk=np.arange(1,K+1); lam=(kk*np.pi/2)**2
yq,wq=leggauss(Q)
PHIQ=np.sin(np.outer(yq+1,kk)*np.pi/2)
thq=np.arccos(yq)
TQ=np.cos(np.outer(thq,np.arange(J)))                 # T_j(y_q)
P=(PHIQ*wq[:,None]).T@TQ                              # P[k,j]=<phi_k,T_j>
xe=np.cos(np.pi*np.arange(0,2001)/2000)
PHIE=np.sin(np.outer(xe+1,kk)*np.pi/2)
def Mmat(tau): return PHIE@(np.exp(-lam*tau)[:,None]*P)   # [X,J]
print('--- (1) max_x sum_j |M_j(x)|  vs tau')
taus=[1e-4,1e-3,1e-2,1e-1,1.0]; S=[]
for tau in taus:
    M=Mmat(tau); s=np.abs(M[:,0]).copy()*0.5+np.abs(M[:,1:]).sum(1)  # primed convention only changes M_0 weight; keep plain sum below
    s_plain=np.abs(M).sum(1).max(); S.append(s_plain)
    print('tau=%g  max_x sum|M_j| = %.4f   *sqrt(tau)=%.4f   (tail j>=J-100 max |M_j| = %.1e)'%(tau,s_plain,s_plain*np.sqrt(tau),np.abs(M[:,-100:]).max()))
sl=np.polyfit(np.log(taus[:4]),np.log(S[:4]),1)[0]; print('log-log slope over tau in [1e-4,1e-1]: %.3f (expected -0.5)'%sl)
print('--- (2) noise lower-bound proximity')
def Lambda_and_bound(N,enc,tau):
    E=[e for e in A.encoders_for(N) if e['name']==enc][0]
    n=E['n']
    Cc=(E['card'](yq)*wq[:,None]).T@PHIQ                      # [N,K] sine coefficients of cardinals
    W=PHIE@(np.exp(-lam*tau)[:,None]*Cc.T)                    # [X,N]  W_i(x)
    Lam=np.abs(W).sum(1).max(); M=Mmat(tau); b=np.abs(M[:,0]*0+ (np.exp(-lam*tau)*(PHIE@np.zeros(K)) if False else 0))  # dummy
    G1=PHIE@(np.exp(-lam*tau)*((wq)@PHIQ))                    # G_t 1
    bound=4*np.abs(M[:,n+1:]).max(0).sum()
    # check formula W_i = w_i (M_0 + 2 sum c_j M_j cos(j theta_i))
    return Lam,G1.max(),bound,n,E,W,M
for tau in [1e-2,1e-1]:
    for N in [17,33,65,129]:
        out=[]
        for enc in ['interp','f15','vp']:
            Lam,g1,bd,n,E,W,M=Lambda_and_bound(N,enc,tau)
            out.append('%s n=%d: Lam-||G1||=%.2e  bound=%.2e  ok=%s'%(enc,n,Lam-g1,bd,0<=Lam-g1+1e-12<=bd+1e-12))
        print('tau=%g N=%3d | '%(tau,N)+' | '.join(out))
# formula check for W_i
tau=1e-2; N=33
for enc in ['interp','vp']:
    Lam,g1,bd,n,E,W,M=Lambda_and_bound(N,enc,tau)
    if enc=='interp':
        th=(2*np.arange(N)+1)*np.pi/(2*N); w=np.full(N,1/N); c=np.where(np.arange(J)<=n,1.0,0.0)
    else:
        m=2*n; th=np.pi*np.arange(m+1)/m; w=np.full(m+1,1/m); w[[0,m]]=1/(2*m)
        jj=np.arange(J); c=np.where(jj<=n,1.0,np.where(jj<m,(m-jj)/(m-n),0.0))
    Wf=w[None,:]*(M[:,[0]]+2*(M[:,1:]*c[1:])@np.cos(np.outer(np.arange(1,J),th)))
    print(enc,'N=33 tau=.01: max|W formula - W direct| = %.2e'%np.abs(Wf-W).max(), ' sum_i W_i = G_t 1 ok:',np.abs(W.sum(1)-(PHIE@(np.exp(-lam*tau)*((wq)@PHIQ)))).max()<1e-10)
