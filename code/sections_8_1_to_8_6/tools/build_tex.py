import json, numpy as np
E = json.load(open('results_exact.json')); T = json.load(open('results_E2b.json')); R3 = json.load(open('results_E3.json'))
tpl = open('exp_template.tex', encoding='utf8').read()
def sci(x, d=1):
    m, e = ("%.*e" % (d, x)).split('e'); return r"%s\cdot10^{%d}" % (m, int(e))
def tab(x, d=1):                        # table entries in e-notation text
    return "%.*e" % (d, x)
def f2(x): return "%.2f" % x
V = {}
# E0
V['REPMAX'] = sci(max(max(r['reproduce_interp'], r['reproduce_vp']) for r in E['E0']))
V['IDMAX'] = sci(max(r['kernel_identity'] for r in E['E0'])); V['FEJMAX'] = sci(max(r['fejer_average'] for r in E['E0']))
# E1/E5
lam = E['E1']['Lambda_n_interp']; V['LAM2'] = f2(lam[0]); V['LAM512'] = f2(lam[-1]); V['LAMLIST'] = ", ".join(f2(x) for x in lam)
A = E['E5']; V['AMPI4'] = f2(A['I_worst'][0]); V['AMPI256'] = f2(A['I_worst'][-1])
V['RANDI4'] = f2(A['I_random'][0]); V['RANDI256'] = f2(A['I_random'][-1]); V['RANDV4'] = f2(A['V_random'][0]); V['RANDV256'] = f2(A['V_random'][-1])
# E2a
rows = E['E2a']; r4 = rows[0]; r256 = rows[-1]
V['I_PLAIN4'] = f2(r4['I_on_uI']); V['I_PLAIN256'] = f2(r256['I_on_uI']); V['I_SPIKE4'] = f2(r4['I_on_uI_spike']); V['I_SPIKE256'] = f2(r256['I_on_uI_spike'])
vs = [r['V_on_uV_spike'] for r in rows]; assert max(vs) - min(vs) < 1e-3, vs
V['V_SPIKE'] = "%.2f" % np.mean(vs)
small = [r['V_on_uV'] for r in rows if r['n'] <= 32]; large = [r['V_on_uV'] for r in rows if r['n'] >= 64]
V['V_PLAIN_SMALL'] = "%.2f--%.2f" % (min(small), max(small)); assert min(large) > 0.98; V['V_PLAIN_LARGE'] = "%.2f" % np.mean(large)
# E2b
m = lambda d, k: float(np.mean(d[k]))
lines = []; epsm = []; isp = []; vsp = []; abl = []
for r in T:
    i, v = r['interp'], r['vp']
    epsm += [m(i, 'eps_box'), m(v, 'eps_box')]; isp.append(m(i, 'total_spike')); vsp.append(m(v, 'total_spike'))
    lines.append("%d & %s\\,(%s) & %.2f & %.2f & %s\\,(%s) & %.2f & %.2f \\\\" % (r['n'], tab(m(i, 'eps_box')), tab(max(i['eps_box'])), m(i, 'total'), m(i, 'total_spike'),
                 tab(m(v, 'eps_box')), tab(max(v['eps_box'])), m(v, 'total'), m(v, 'total_spike')))
    abl += [r['ablation_noskip']['interp']['eps_box'], r['ablation_noskip']['vp']['eps_box']]
V['E2BROWS'] = "\n".join(lines)
V['EPSMIN'] = sci(min(epsm)); V['EPSMAX'] = sci(max(epsm)); V['I_SPIKE_LIST'] = ", ".join("%.2f" % x for x in isp)
V['V_SPIKE_TRAINED'] = "%.2f" % np.mean(vsp); assert max(vsp)-min(vsp) < 0.01; V['ABLRANGE'] = "between $%s$ and $%s$" % (sci(min(abl)), sci(max(abl)))
# E3
ns = sorted(set(x['n'] for x in R3)); tests = ["|x|^{3/2}", "|x|", "1/(1+25x^2)"]
def agg(test, n, key, f=np.mean): return float(f([x[key] for x in R3 if x['test'] == test and x['n'] == n]))
lines = []
for n in ns:
    c = [tab(agg(tests[0], n, 'encoding')), tab(agg(tests[0], n, 'network')), tab(agg(tests[0], n, 'total')),
         tab(agg(tests[1], n, 'encoding')), tab(agg(tests[1], n, 'network')), tab(agg(tests[2], n, 'encoding')), tab(agg(tests[2], n, 'network'))]
    lines.append("%d & " % n + " & ".join(c) + " \\\\")
V['E3ROWS'] = "\n".join(lines)
def slope(test):
    nn = np.array([n for n in ns if n >= 4], float); y = np.array([agg(test, int(n), 'encoding') for n in nn])
    return np.polyfit(np.log(nn), np.log(y), 1)[0]
V['SLOPE32'] = "$%.1f$" % slope(tests[0]); V['SLOPE1'] = "$%.1f$" % slope(tests[1])
nets = [agg(t, n, 'network') for t in tests[:2] for n in ns if n >= 4]; V['NETLEVEL'] = "%s$--$%s" % (sci(min(nets)), sci(max(nets)))
lo, hi = agg(tests[0], 16, 'network', np.min), agg(tests[0], 16, 'network', np.max)
V['NETRANGE'] = "$u=|x|^{3/2}$, $n=16$: $%s$ to $%s$" % (sci(lo), sci(hi))
# E4
eq = {r['N']: r for r in E['E4_equalN']}; k3 = r"$|x|^3$ ($k=3$)"; k1 = r"$|x|$ ($k=1$)"; an = r"$1/(1+25x^2)$ (analytic)"
V['X3I'] = "$%s$" % sci(eq[257][k3]['interp']); V['X3V'] = "$%s$" % sci(eq[257][k3]['vp'])
V['ANI'] = "$%s$" % sci(eq[129][an]['interp']); V['ANV'] = "$%s$" % sci(eq[129][an]['vp'])
V['X1I'] = "$%s$" % sci(eq[129][k1]['interp']); V['X1V'] = "$%s$" % sci(eq[129][k1]['vp'])
V['PLATEAU'] = r"a few times $10^{-14}$"
ld = dict((n, e) for n, e in E['E4'][an]['vp_longdouble']); V['LDVALS'] = "$%s$ and $%s$" % (sci(ld[192]), sci(ld[256]))
# fix: values formatted with $...$ inside text already in template for some keys
for k, v in V.items():
    tpl = tpl.replace("@@%s@@" % k, v)
assert "@@" not in tpl, [x for x in tpl.split("@@")][1:4]
# splice into the manuscript
s = open('main_stage3.tex', encoding='utf8').read()
a = s.index(r"\section{Computational illustrations}"); a = s.rindex("%=====", 0, a)
b = s.index(r"\section{Discussion and limitations}"); b = s.rindex("%=====", 0, b)
s = s[:a] + tpl + s[b:]
open('main_new.tex', 'w', encoding='utf8').write(s)
json.dump(V, open('filled_values.json', 'w'), indent=1)
print("built; sample:", V['E3ROWS'][:300])
