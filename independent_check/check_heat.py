"""Recompute the deterministic quantities in Section 8.7. No trained weights required.

Run with Python 3, NumPy and SciPy. Write CSV tables alongside this script.
All maxima are sampled, including those used for the worst-case noise norm.
"""
import csv
from pathlib import Path
import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.special import gamma, zeta, roots_legendre
from scipy.fft import dct

OUT = Path(__file__).resolve().parent
SENSORS = [17, 33, 65, 129, 257]
METHODS = ['interpolation', 'm_approx_1.5n', 'm_2n']
PI = np.pi
TAUS = [0., 1e-4, 1e-3, 1e-2, 1e-1]
NAMES = ['rational', 'alpha_1', 'alpha_1.5']
# In Table 5, ordered by (time, sensor count, method). Only deterministic columns.
PUBLISHED = {
    (.001,17,0):(.025,.071), (.001,17,2):(.060,.068),
    (.001,33,0):(.00049,.031), (.001,33,2):(.0064,.023),
    (.01,17,0):(.0088,.044), (.01,17,2):(.012,.036),
    (.01,33,0):(.000020,.011), (.01,33,2):(.00011,.012)
}

def inputs(x):
    return (1-x[:,None]**2)*np.column_stack([1/(1+25*x*x),abs(x),abs(x)**1.5])

def matrices(N):
    """Samples to ordinary Chebyshev coefficients (constant term already halved)."""
    m = N-1
    a = dct(np.eye(N),type=2,axis=0)/N
    a[0] /= 2
    b = dct(np.eye(N),type=1,axis=0)/m
    b[0] /= 2
    # The multiplier is zero at the last Lobatto mode.
    return [a]+[b*np.clip((m-np.arange(N))/(m-n),0,1)[:,None]
                for n in [2*m//3,m//2]]

def save(name, header, rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def run(quad=2200, nodes=2001, modes=2000):
    # tau = kappa*t. For tau=1e-5 use up to 2000 modes in the reference check.
    w = np.arange(1,modes+1)*PI/2
    eig = w*w
    def phi(x):
        return np.sin(np.outer(1+x,w))
    x = np.cos(np.linspace(0,PI,nodes))
    x[nodes//2] = 0.
    S, V = phi(x), chebvander(x,max(SENSORS)-1)
    y, weights = roots_legendre(quad)
    B = (phi(y).T*weights)@chebvander(y,max(SENSORS)-1)
    # Use x=+/-z^2 on the two halves, independently of the paper's substitution.
    z = (y+1)/2
    f = (phi(z*z).T+phi(-z*z).T)@((weights*z)[:,None]*inputs(z*z))
    errors, table, noise, limits, slopes = {}, [], [], [], []
    for N in SENSORS:
        Rs = matrices(N)
        for t in sorted(set(TAUS+[1e-5,(2.5/N)**2])):
            for p in ([600,modes] if t==1e-5 else [modes]):
                # Omit terms smaller than exp(-46). No truncation at time zero.
                q = min(p,int(np.sqrt(46/t)*2/PI)+1) if t else 0
                T = S[:,:q]*np.exp(-eig[:q]*t)
                H = T@B[:q,:N] if t else V[:,:N]
                lower = np.max(abs(H[:,0]))
                norms = [np.max(np.sum(abs(H@R),axis=1)) for R in Rs]
                noise.append([N,t,N*np.sqrt(t),q,lower,*norms])
        for method,R in enumerate(Rs):
            a = np.arange(N)
            grid = np.cos(PI*((a+.5)/N if method==0 else a/(N-1)))
            grid[N//2] = 0.
            coeff = R@inputs(grid)
            diff = B[:600,:N]@coeff-f[:600]
            for t in TAUS:
                err = ((S[:,:600]*np.exp(-eig[:600]*t))@diff if t
                       else V[:,:N]@coeff-inputs(x))
                mag = abs(err).max(axis=0)
                errors[N,method,t] = mag
                if (t,N,method) in PUBLISHED:
                    # ||(1-x^2)|x|||_infty = 2/(3*sqrt(3)).
                    for j,v in enumerate(mag[:2]*[1,3*np.sqrt(3)/2]):
                        pub = PUBLISHED[t,N,method][j]
                        table.append([N,t,METHODS[method],NAMES[j],v,pub,float(f'{v:.1e}')==pub])
                if t:
                    # Compare the signed profiles with the proposed leading term, not just maxima.
                    K = (S[:,:600]*np.exp(-eig[:600]*t))@np.sin(w[:600])
                    for j,alpha in enumerate([1.,1.5],1):
                        C = 2**(1-alpha)*gamma(alpha+1)*np.sin(PI*alpha/2)*zeta(alpha+1)
                        scaled = err[:,j]*N**(1+alpha)
                        prediction = -C*K
                        denom = max(abs(prediction))
                        limits.append([N,t,METHODS[method],alpha,denom,max(abs(scaled)),
                                       max(abs(scaled-prediction))/denom])
    for t in TAUS:
        for i, method in enumerate(METHODS):
            ns = SENSORS[-3:]
            val = np.stack([errors[N,i,t] for N in ns])
            slopes.append([t,method,*np.polyfit(np.log(ns),np.log(val[:,1:]),1)[0]])
    save('table5.csv',['N','tau','method','input','recomputed','printed','rounding_match'],table)
    save('errors.csv',['N','tau','method',*NAMES],
         [[N,t,METHODS[i],*v] for (N,i,t),v in errors.items()])
    save('slopes.csv',['tau','method','alpha_1','alpha_1.5'],slopes)
    save('noise.csv',['N','tau','s','retained_modes','G_t_one',*METHODS],noise)
    save('profiles.csv',['N','tau','method','alpha','predicted_norm','scaled_norm',
                         'relative_sup_difference_of_signed_profiles'],limits)
    print(sum(r[-1] for r in table),'of',len(table),'Table 5 entries agree after rounding.')
    print('Maximum relative discrepancy for the six signed profiles at N=257, tau=.01:',
          max(row[-1] for row in limits if row[0]==257 and row[1]==.01))
    print('The finite grid is not a certificate for the continuous suprema.')

if __name__ == '__main__':
    run()
