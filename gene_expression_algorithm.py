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
    "/": lambda a, b: np.where(np.abs(b) > 0.25, a / np.where(np.abs(b) > 0.25, b, 1.0), 0.0),
}
NAMES = ["dti", "cash", "delinq", "rev", "1"]


def rand_gene():
    return [str(rng.choice(list(OPS))), *[str(rng.choice(NAMES)) for _ in range(2)]]


def eval_gene(g, Xs):
    env = {k: Xs[:, i] for i, k in enumerate(NAMES[:4])} | {"1": np.ones(len(Xs))}
    return np.clip(OPS[g[0]](env[g[1]], env[g[2]]), -6.0, 6.0)


def cv_score(g):
    losses = []
    for end in (2, 3, 4):
        tr, va = cohort <= end, cohort == end + 1
        sc = StandardScaler().fit(X[tr])
        Xtr, Xva = np.clip(sc.transform(X[tr]), -4, 4), np.clip(sc.transform(X[va]), -4, 4)
        if g is not None:
            Xtr = np.column_stack([Xtr, eval_gene(g, Xtr)])
            Xva = np.column_stack([Xva, eval_gene(g, Xva)])
        m = LogisticRegression(C=0.33).fit(Xtr, y[tr])
        losses.append(log_loss(y[va], m.predict_proba(Xva)[:, 1]))
    return float(np.mean(losses))


base = cv_score(None)
pop = [rand_gene() for _ in range(30)]
for _ in range(15):
    pop.sort(key=cv_score)
    pop = pop[:5] + [
        [p[0] if rng.random() > 0.2 else str(rng.choice(list(OPS)))]
        + [t if rng.random() > 0.2 else str(rng.choice(NAMES)) for t in p[1:]]
        for p in (pop[int(rng.integers(10))] for _ in range(25))
    ]

best = pop[0]
keep = cv_score(best) < base - 0.001
tr, ho = cohort <= 5, cohort >= 10  # 6-9 gap/recalibration skipped for brevity
sc = StandardScaler().fit(X[tr])
Xtr, Xho = np.clip(sc.transform(X[tr]), -4, 4), np.clip(sc.transform(X[ho]), -4, 4)
if keep:
    Xtr, Xho = np.column_stack([Xtr, eval_gene(best, Xtr)]), np.column_stack([Xho, eval_gene(best, Xho)])

p = LogisticRegression(C=0.33).fit(Xtr, y[tr]).predict_proba(Xho)[:, 1]
print("feature:", f"({best[1]} {best[0]} {best[2]})" if keep else "baseline only")
print(f"holdout AUC={roc_auc_score(y[ho], p):.3f} LogLoss={log_loss(y[ho], p):.3f}")
