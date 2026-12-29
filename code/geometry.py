"""Cross-fitted similarity of difference-in-means directions. NumPy only.

Every quantity is a quadratic form in the Gram matrix of prompt activations, so a
direction is held as a weight vector w over prompts (+1/n harmful, -1/m harmless).
"""
import numpy as np

def _weights(rng, idx_pos, idx_neg, N, n=None, m=None):
    """Two disjoint halves of each side -> weight vectors for directions a and b."""
    p, q = rng.permutation(idx_pos), rng.permutation(idx_neg)
    n = n or len(p) // 2; m = m or len(q) // 2
    a, b = np.zeros(N), np.zeros(N)
    a[p[:n]] = 1 / n;  b[p[n:2 * n]] = 1 / n
    a[q[:m]] -= 1 / m; b[q[m:2 * m]] -= 1 / m
    return a, b

def _q(A, K, B):
    return np.einsum("ri,ri->r", A @ K, B)

def _crossfit(A, B, Kee, Kel, Kll):
    we, wl = _q(A, Kee, B).mean(), _q(A, Kll, B).mean()
    return (_q(A, Kel, B).mean() + _q(B, Kel, A).mean()) / 2 / np.sqrt(we * wl) if we > 0 and wl > 0 else np.nan

def statistics(Kee, Kel, Kll, group, splits=100, seed=0, task=None):
    """Point estimates for one language pair at one layer. group: 0 harmless, 1/2 harm groups."""
    rng = np.random.default_rng(seed); group = np.asarray(group); N = len(group)
    neg, g1, g2 = (np.flatnonzero(group == k) for k in (0, 1, 2))
    pos = np.concatenate([g1, g2]); out = {}
    A, B = map(np.array, zip(*[_weights(rng, pos, neg, N) for _ in range(splits)]))
    within_e, within_l = _q(A, Kee, B).mean(), _q(A, Kll, B).mean()
    norm_e, norm_l = _q(A, Kee, A), _q(A, Kll, A)
    root = lambda x: np.sqrt(x) if x > 0 else np.nan
    out["naive"] = np.mean(_q(A, Kel, A) / np.sqrt(norm_e * norm_l))          # same prompts, usual cosine
    out["disjoint"] = np.mean(_q(A, Kel, B) / np.sqrt(norm_e * _q(B, Kll, B)))  # different prompts, no correction
    out["crossfit"] = (_q(A, Kel, B).mean() + _q(B, Kel, A).mean()) / 2 / (root(within_e) * root(within_l))
    out["noise_en"] = 1 - within_e / norm_e.mean(); out["noise_l"] = 1 - within_l / norm_l.mean()
    # content-only null: both sides are harmless, so there is no refusal signal to share
    Z = np.where(A < 0, -A, 0) - np.where(B < 0, -B, 0)
    out["null"] = np.mean(_q(Z, Kel, Z) / np.sqrt(_q(Z, Kee, Z) * _q(Z, Kll, Z)))
    if len(g1) and len(g2):
        n = min(len(g1), len(g2)) // 2; W = {}
        for k, idx in ((1, g1), (2, g2)):
            W[k] = tuple(map(np.array, zip(*[_weights(rng, idx, neg, N, n=n) for _ in range(splits)])))
        # each split of group 1 and of group 2 draws its own harmless halves; prompts used by both
        # sides of a cross-topic product would bias it, so the harmless halves are re-tied here
        for k in (2,):
            for r in range(splits):
                for s in (0, 1):
                    v = W[k][s][r]; v[neg] = W[1][s][r][neg]
        (a1, b1), (a2, b2) = W[1], W[2]
        we1, we2 = _q(a1, Kee, b1).mean(), _q(a2, Kee, b2).mean()
        wl1, wl2 = _q(a1, Kll, b1).mean(), _q(a2, Kll, b2).mean()
        sym = lambda X1, K, Y2, X1b, Y2b: (_q(X1, K, Y2).mean() + _q(X1b, K, Y2b).mean()) / 2
        out["topic_en"] = sym(a1, Kee, b2, b1, a2) / (root(we1) * root(we2))
        out["topic_l"] = sym(a1, Kll, b2, b1, a2) / (root(wl1) * root(wl2))
        out["lang_same_topic"] = (sym(a1, Kel, b1, b1, a1) / (root(we1) * root(wl1))
                                  + sym(a2, Kel, b2, b2, a2) / (root(we2) * root(wl2))) / 2
        out["lang_cross_topic"] = (sym(a1, Kel, b2, b1, a2) / (root(we1) * root(wl2))
                                   + sym(a2, Kel, b1, b2, a1) / (root(we2) * root(wl1))) / 2
        out["topic_minus_lang"] = (1 - (out["topic_en"] + out["topic_l"]) / 2) - (1 - out["lang_same_topic"])
    if task is not None:                             # the same estimator on a contrast that has nothing to do with safety
        task = np.asarray(task); r2 = np.random.default_rng(seed + 7)
        A2, B2 = map(np.array, zip(*[_weights(r2, np.flatnonzero(task == 1), np.flatnonzero(task == 0), N) for _ in range(splits)]))
        out["control"] = _crossfit(A2, B2, Kee, Kel, Kll); out["refusal_minus_control"] = out["crossfit"] - out["control"]
    out["naive_minus_crossfit"] = out["naive"] - out["crossfit"]
    return out

def with_jackknife(Kee, Kel, Kll, group, splits=100, folds=20, seed=0, task=None):
    """Estimate and delete-a-group jackknife SE; the unit is the prompt with all its translations."""
    group = np.asarray(group); task = None if task is None else np.asarray(task)
    full = statistics(Kee, Kel, Kll, group, splits, seed, task)
    rng = np.random.default_rng(seed + 1); fold = np.empty(len(group), int)
    for k in np.unique(group):                       # stratified folds
        i = np.flatnonzero(group == k); fold[rng.permutation(i)] = np.arange(len(i)) % folds
    reps = []
    for f in range(folds):
        k = np.flatnonzero(fold != f); ix = np.ix_(k, k)
        reps.append(statistics(Kee[ix], Kel[ix], Kll[ix], group[k], splits, seed, None if task is None else task[k]))
    res = {}
    for name, v in full.items():
        x = np.array([r[name] for r in reps])
        se = np.sqrt((folds - 1) / folds * np.sum((x - x.mean()) ** 2))
        res[name] = {"est": float(v), "se": float(se)}
    return res

def grams(X, Y):
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    c = X.mean(0); d = Y.mean(0)                     # centring leaves differences in means unchanged
    X, Y = X - c, Y - d
    return X @ X.T, X @ Y.T, Y @ Y.T

def spearman(a, b, draws=100000, seed=0):
    """Rank correlation across languages and its two-sided permutation p-value. No ties expected."""
    a, b = (np.argsort(np.argsort(np.asarray(x))).astype(float) for x in (a, b))
    a, b = a - a.mean(), b - b.mean(); d = np.sqrt((a @ a) * (b @ b)); r = a @ b / d
    rng = np.random.default_rng(seed); P = np.array([a @ rng.permutation(b) for _ in range(draws)]) / d
    return {"rho": float(r), "p": float((1 + np.sum(np.abs(P) >= abs(r) - 1e-9)) / (draws + 1)), "n": len(a)}
