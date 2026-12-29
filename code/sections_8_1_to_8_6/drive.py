"""Driver: runs pending tasks of a plan, appending to a JSON-lines results file; stops starting new tasks after `budget` seconds."""
import sys, json, time, os
from mlp_trunk import *
plan_name, budget = sys.argv[1], float(sys.argv[2])
CFG = dict(H=128, steps=15000, lr0=2e-3, warm=1000, lbfgs=2500, nA=2500)
plans = {
  "main": [dict(n=n, name=nm, seed=s) for s in range(3) for n in [4, 8, 16, 32] for nm in ["interp", "vp"]],
}
plan = plans[plan_name]; out = "res_%s.jsonl" % plan_name
done = set()
if os.path.exists(out):
    for l in open(out): d = json.loads(l); done.add((d["n"], d["name"], d["seed"], d.get("tag", "")))
t0 = time.time()
for task in plan:
    key = (task["n"], task["name"], task["seed"], task.get("tag", ""))
    if key in done: continue
    if time.time() - t0 > budget: break
    cfg = dict(CFG); cfg.update(task.get("cfg", {})); n = task["n"]
    cfg["MLB"] = max(129, 4 * n + 3)
    t = time.time(); r = run(n, task["name"], task["seed"], **cfg)
    rec = dict(task, cfg=cfg, secs=time.time() - t, **r); open(out, "a").write(json.dumps(rec) + "\n")
    done.add(key)
    print("n=%2d %-6s s%d  eps_box adam %.2e -> %.2e | total_spike %.3f (enc %.3f) | total plain %.3f (enc %.3f)  %.0fs" % (
        n, task["name"], task["seed"], r.get("eps_box_adam", float('nan')), r["eps_box"], r["total_spike"], r["encoding_spike"], r["total"], r["encoding"], rec["secs"]), flush=True)
print("pending:", sum(1 for t in plan if (t["n"], t["name"], t["seed"], t.get("tag", "")) not in done))
