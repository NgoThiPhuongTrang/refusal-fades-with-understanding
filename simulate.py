"""python simulate.py  -> simulation.json: the numbers behind the simulation figure (about one minute, CPU)."""
import json, numpy as np
from geometry import grams, statistics, with_jackknife
D, T = 256, 16.0                                   # dimension; per-class covariance trace, with |delta| = 1
def draw(rng, n, rho, gam, kap=0.0):
    u = np.zeros(D); u[0] = 1; v = np.zeros(D); v[0], v[1] = rho, np.sqrt(1 - rho ** 2); k = np.zeros(D); k[2] = kap
    g = np.r_[np.repeat([1, 2], n), np.zeros(2 * n, int)]; s = np.sqrt(T / D)
    z, w = rng.standard_normal((4 * n, D)), rng.standard_normal((4 * n, D))
    h, t = (g > 0)[:, None], np.where(g == 1, 1, np.where(g == 2, -1, 0))[:, None]
    return s * z + h * u + t * k, s * (gam * z + np.sqrt(1 - gam ** 2) * w) + h * v + t * k, g
rows = []
for rho, gam in [(.9, .3), (.6, .6), (.3, .9)]:
    for n in (16, 32, 64, 128):
        a = []
        for r in range(300):
            X, Y, g = draw(np.random.default_rng([int(rho * 10), int(gam * 10), n, r]), n, rho, gam)
            s = statistics(*grams(X, Y), g, splits=20, seed=r); a.append([s["naive"], s["crossfit"], s["null"]])
        a = np.array(a); w = 2 * T / n
        rows.append(dict(rho=rho, gam=gam, n=n, predicted=(rho + gam * w) / (1 + w), mean=a.mean(0).tolist(), sd=a.std(0).tolist())); print(rows[-1])
truth = {"crossfit": .6, "lang_same_topic": .85 / 1.25, "lang_cross_topic": .35 / 1.25, "topic_en": .75 / 1.25}; hit = {k: [] for k in truth}
for r in range(200):
    X, Y, g = draw(np.random.default_rng([7, r]), 96, .6, .8, .5); j = with_jackknife(*grams(X, Y), g, 20, 20, r)
    for k, t in truth.items(): hit[k].append(abs(j[k]["est"] - t) < 2.093 * j[k]["se"])
cov = {k: float(np.mean(v)) for k, v in hit.items()}; print(cov)
json.dump({"rows": rows, "coverage": cov}, open("simulation.json", "w"), indent=1)
