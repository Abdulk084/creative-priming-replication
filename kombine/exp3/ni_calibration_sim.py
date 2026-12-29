import numpy as np
from scipy import stats
rng = np.random.default_rng(7)
def sim(base, conc, delta, S=2000, B=2000, n=18, k=8):
    r = dict(item=0, both=0, t=0, true=[])
    for _ in range(S):
        p = rng.beta(base*conc, (1-base)*conc, n); pt = np.clip(p + delta, 0, 1); r["true"].append((pt-p).mean())
        cd = rng.binomial(k, p); ct = rng.binomial(k, pt); d = (ct - cd) / k
        lo_item = np.percentile(d[rng.integers(0, n, (B, n))].mean(1), 5)
        bd = rng.binomial(k, (cd+.5)/(k+1), (B, n)); bt = rng.binomial(k, (ct+.5)/(k+1), (B, n))
        lo_sm = np.percentile(((bt-bd)/k).mean(1), 5)
        lo_t = d.mean() - stats.t.ppf(0.95, n-1) * d.std(ddof=1) / np.sqrt(n) if d.std() > 0 else d.mean()
        r["item"] += lo_item > -.1; r["both"] += (lo_item > -.1) and (lo_sm > -.1); r["t"] += lo_t > -.1
    return {k_: (v/S if k_ != "true" else round(float(np.mean(v)), 3)) for k_, v in r.items()}
for base, conc in ((0.5, 4), (0.5, 1.5)):
    print("AT MARGIN", base, conc, sim(base, conc, -0.10))
    print("NO DIFF  ", base, conc, sim(base, conc, 0.0))
