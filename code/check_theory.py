import os
import sys, numpy as np

import heat_stageA as A
from scipy.fft import dct
M=2**15
th=(2*np.arange(M)+1)*np.pi/(2*M); xm=np.cos(th)
def cheb_coef(vals):            # coefficients a_j of sum' a_j T_j, from first-kind nodes
    return dct(vals,type=2)/M   # = (1/M) sum f cos(j th) *2 /2 ... a_j = (2/M) sum f cos -> dct gives 2*sum
def cc(vals): return dct(vals,type=2)/M      # scipy dct2 = 2*sum f cos(pi j (2i+1)/(2M)) -> a_j = that / M
for kind,al in [('abs1',1.0),('abs32',1.5)]:
    u0=A.u0_fun(kind); a=cc(u0(xm)); j=np.arange(1,1500)
    print(kind,'sup_j j^(a+1)|a_j| =', np.max(j**(al+1)*np.abs(a[1:1500])), ' (j in 1..1500)')
    for enc in ['interp','vp']:
        row=[]
        for N in [17,33,65,129,257]:
            E=[e for e in A.encoders_for(N) if e['name']==enc][0]
            Eu=E['card'](xm)@u0(E['nodes'])
            e=a-cc(Eu)
            s=np.max(np.abs(e[:3000]))
            row.append(s)
        row=np.array(row); sl=np.polyfit(np.log([17,33,65,129,257]),np.log(row),1)[0]
        print('  ',enc,'sup_j|e_j| =',' '.join('%.2e'%v for v in row),' slope %.2f (expect %.1f)'%(sl,-(al+1)))
# check |<phi_k,e>| <= C (k+1) sup|e_j|
u0=A.u0_fun('abs1'); N=65
E=[e for e in A.encoders_for(N) if e['name']=='vp'][0]
e_fun=lambda x: E['card'](x)@u0(E['nodes'])-u0(x)
ee=e_fun(A.xq); ip=(A.wq*ee)@A.PHIQ   # <phi_k,e>
a=cc(u0(xm)); Eu=E['card'](xm)@u0(E['nodes']); sj=np.max(np.abs(a-cc(Eu))[:3000])
k=np.arange(1,A.K+1)
r=np.abs(ip)/((k+1)*sj); print('max_k |<phi_k,e>|/((k+1) sup|e_j|) =',r.max(), ' at k=',k[r.argmax()])
