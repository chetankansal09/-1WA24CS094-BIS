import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(7)
n = 4800
cohort = np.repeat(np.arange(12), n // 12)
dti = np.clip(rng.lognormal(-0.8, 0.45, n), 0.05, 3.0)
cash = np.clip(rng.gamma(2.0, 2.0, n), 0.0, 24.0)
delinq = rng.poisson(0.22, n).astype(float)
rev = np.log1p(np.clip(rng.lognormal(11.5, 0.7, n), 1e3, 1e7))
z = -2.9 + 1.35 * (dti / (cash + 1.0)) + 0.7 * delinq - 0.12 * (rev - 11.5) + 0.05 * cohort
y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
X = np.column_stack([dti, cash, delinq, rev])

OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / (np.abs(b) + 1.0),
}
NAMES = ["dti", "cash", "delinq", "rev", "1"]


def rand_gene():
    return [str(rng.choice(list(OPS))), *[str(rng.choice(NAMES)) for _ in range(2)]]


def eval_gene(g, Xraw):
    env = {k: Xraw[:, i] for i, k in enumerate(NAMES[:4])} | {"1": np.ones(len(Xraw))}
    return np.clip(OPS[g[0]](env[g[1]], env[g[2]]), -6.0, 6.0)


def fit_eval(g, tr, va):
    sc = StandardScaler().fit(X[tr])
    Xtr, Xva = np.clip(sc.transform(X[tr]), -4, 4), np.clip(sc.transform(X[va]), -4, 4)
    if g is not None:
        g_tr, g_va = eval_gene(g, X[tr])[:, None], eval_gene(g, X[va])[:, None]
        gsc = StandardScaler().fit(g_tr)
        Xtr = np.hstack([Xtr, np.clip(gsc.transform(g_tr), -4, 4)])
        Xva = np.hstack([Xva, np.clip(gsc.transform(g_va), -4, 4)])
    m = LogisticRegression(C=0.33).fit(Xtr, y[tr])
    return m, m.predict_proba(Xva)[:, 1]


def cv_score(g):
    return float(
        np.mean([log_loss(y[cohort == c + 1], fit_eval(g, cohort <= c, cohort == c + 1)[1]) for c in (2, 3, 4)])
    )


base_cv = cv_score(None)
pop = [rand_gene() for _ in range(30)]
for _ in range(15):
    pop.sort(key=cv_score)
    pop = pop[:5] + [
        [p[0] if rng.random() > 0.2 else str(rng.choice(list(OPS)))]
        + [t if rng.random() > 0.2 else str(rng.choice(NAMES)) for t in p[1:]]
        for p in (pop[int(rng.integers(10))] for _ in range(25))
    ]

best = pop[0]
best_cv = cv_score(best)
keep = best_cv < base_cv - 0.001
chosen = best if keep else None
tr, ho = cohort <= 5, cohort >= 10

_, p_base = fit_eval(None, tr, ho)
model, p_ho = fit_eval(chosen, tr, ho)

expr = f"{best[1]} / (|{best[2]}| + 1)" if best[0] == "/" else f"{best[1]} {best[0]} {best[2]}"
print("=== GEP CREDIT RISK SUMMARY ===")
print(f"Candidate ratio : {expr}")
print(f"Gate decision   : {'KEEP' if keep else 'REJECT'} (CV LogLoss {base_cv:.4f} -> {best_cv:.4f})")
print(f"Holdout AUC     : {roc_auc_score(y[ho], p_base):.3f} -> {roc_auc_score(y[ho], p_ho):.3f}")
print(f"Holdout LogLoss : {log_loss(y[ho], p_base):.3f} -> {log_loss(y[ho], p_ho):.3f}")

print("\n=== TOP DRIVERS (standardized log-odds) ===")
labels = NAMES[:4] + ([expr] if keep else [])
for name, coef in sorted(zip(labels, model.coef_[0]), key=lambda kv: abs(kv[1]), reverse=True):
    bar = "#" * max(1, int(round(abs(coef) * 10)))
    print(f"{name:16s} | {'+' if coef >= 0 else '-'}risk | {coef:+.2f} | {bar}")

tiers = np.where(p_ho < 0.08, "LOW  (<8%)", np.where(p_ho < 0.18, "MED  (8-18%)", "HIGH (>=18%)"))
print("\n=== RISK TIERS (holdout) ===")
for tier in ("LOW  (<8%)", "MED  (8-18%)", "HIGH (>=18%)"):
    m = tiers == tier
    print(f"{tier:13s} | loans={int(m.sum()):3d} | actual_default={y[ho][m].mean()*100:5.1f}%")
