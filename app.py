"""
XAI LAB - Breast Cancer Wisconsin, 10 mean nucleus features, 75/25 split (426 train / 143 test)
Run:  pip install -r requirements.txt && python app.py   ->  http://localhost:8000
"""
import os, re, warnings
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp")   # Vercel's disk is read-only except /tmp
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from flask import Flask, jsonify, request, Response
import shap
from sklearn.linear_model import Ridge
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, roc_auc_score

app = Flask(__name__)
# Public servers share ONE dataset between all visitors, so uploads are switched off there (ALLOW_UPLOAD=0).
ALLOW_UPLOAD = os.environ.get("ALLOW_UPLOAD", "0" if os.environ.get("VERCEL") else "1") == "1"

# ======================= DATASET + MODELS (rebuilt whenever a dataset is loaded) =======================
P = lambda m, d: m.predict_proba(d)[:, 1]
SIZE_BC = ["mean radius", "mean perimeter", "mean area"]
MONO_BC = SIZE_BC + ["mean concavity", "mean concave points"]


def setup(Xd, yd, cl, name, size=(), mono_feats=None, geo=False):
    """(Re)build split, all models, SHAP and the surrogate. Every route reads these globals."""
    global X, y, Xtr, Xte, ytr, yte, F, NF, CL, POS, NEG, NAME, SIZE, GEO
    global lr, tree, gam, gb, mono, free, MODELS, SC, Ztr, NN1, THR, expl, SV, BASE, sur, FID
    X = Xd.reset_index(drop=True).astype(float); y = pd.Series(np.asarray(yd)).reset_index(drop=True)
    CL = list(cl); NEG, POS = CL; NAME = name; SIZE = list(size); GEO = geo
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    Xtr, Xte, ytr, yte = [d.reset_index(drop=True) for d in (Xtr, Xte, ytr, yte)]
    F = list(X.columns); NF = len(F)
    if mono_feats is None:      # unknown data: constrain by the sign of each feature's correlation with the label
        cs = [np.corrcoef(Xtr[f], ytr)[0, 1] for f in F]
        MONO = [int(np.sign(v)) if abs(v) > .1 else 0 for v in cs]
    else:
        MONO = [1 if f in mono_feats else 0 for f in F]
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    tree = DecisionTreeClassifier(max_depth=3, random_state=0)
    gam = make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3, include_bias=False),
                        LogisticRegression(C=0.3, max_iter=5000))
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0)
    mono = HistGradientBoostingClassifier(monotonic_cst=MONO, random_state=0)
    free = HistGradientBoostingClassifier(random_state=0)
    MODELS = {"Logistic Reg.": lr, "Decision Tree d3": tree, "GAM (splines)": gam,
              "Gradient Boosting (black box)": gb, "Monotonic Boosting": mono}
    for m in [*MODELS.values(), free]:
        m.fit(Xtr, ytr)
    SC = StandardScaler().fit(Xtr); Ztr = SC.transform(Xtr)
    NN1 = NearestNeighbors(n_neighbors=1).fit(Ztr)
    THR = float(np.percentile(NearestNeighbors(n_neighbors=2).fit(Ztr).kneighbors(Ztr)[0][:, 1], 95))
    expl = shap.TreeExplainer(gb)
    _sv = expl.shap_values(Xte)
    SV = np.asarray(_sv[1] if isinstance(_sv, list) else _sv)
    BASE = float(np.ravel(expl.expected_value)[-1])
    sur = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, gb.predict(Xtr))
    FID = float((sur.predict(Xte) == gb.predict(Xte)).mean())


def load_builtin():
    raw = load_breast_cancer(as_frame=True)
    setup(raw.data[[c for c in raw.data if c.startswith("mean ")]], 1 - raw.target, ["benign", "malignant"],
          "Breast Cancer Wisconsin (built-in)", SIZE_BC, MONO_BC, True)


load_builtin()


# ======================= HELPERS =======================
def tree_json(t, node=0):
    T = t.tree_; v = T.value[node][0]; n = int(T.n_node_samples[node])
    d = dict(n=n, gini=round(float(T.impurity[node]), 3),
             cnt=(v / v.sum() * n).round().astype(int).tolist(), pred=CL[int(np.argmax(v))])
    if T.children_left[node] != -1:
        d.update(f=F[T.feature[node]], thr=round(float(T.threshold[node]), 3),
                 yes=tree_json(t, T.children_left[node]), no=tree_json(t, T.children_right[node]))
    return d


def grid(f, n=25):
    return np.linspace(Xtr[f].quantile(.02), Xtr[f].quantile(.98), n)


def ice(model, f, rows):
    g = grid(f); D = pd.concat([rows] * len(g), ignore_index=True)
    D[f] = np.repeat(g, len(rows))
    return g, P(model, D).reshape(len(g), len(rows)).T      # (patients x grid)


def ale(model, f, K=15):
    x = Xtr[f].values; q = np.unique(np.quantile(x, np.linspace(0, 1, K + 1)))
    b = np.digitize(x, q[1:-1]); eff = np.zeros(len(q) - 1); cnt = np.zeros(len(q) - 1)
    for k in range(len(q) - 1):
        s = Xtr[b == k]
        if len(s):
            lo, hi = s.copy(), s.copy(); lo[f] = q[k]; hi[f] = q[k + 1]
            eff[k] = (P(model, hi) - P(model, lo)).mean(); cnt[k] = len(s)
    c = np.concatenate([[0], np.cumsum(eff)])
    mid = (c[:-1] + c[1:]) / 2
    c = c - (mid * cnt).sum() / cnt.sum()
    return q, c + P(model, Xtr).mean()


def gam_shape(i, n=60):
    sc, sp, lg = gam[0], gam[1], gam[2]; k = sp.n_features_out_ // NF
    g = np.linspace(Xtr[F[i]].quantile(.01), Xtr[F[i]].quantile(.99), n)
    base = np.tile(Xtr.mean().values, (n, 1)); base[:, i] = g
    B = sp.transform(sc.transform(pd.DataFrame(base, columns=F)))[:, i * k:(i + 1) * k]
    f = B @ lg.coef_[0][i * k:(i + 1) * k]
    return g, f - np.interp(Xtr[F[i]].mean(), g, f)


def perm_importance(groups, reps=10):
    base = roc_auc_score(yte, P(gb, Xte)); out = []
    for name, cols in groups:
        d = []
        for s in range(reps):
            Xs = Xte.copy(); Xs[cols] = Xs[cols].values[np.random.default_rng(s).permutation(len(Xs))]  # rows shuffled jointly
            d.append(base - roc_auc_score(yte, P(gb, Xs)))
        out.append(dict(f=name, m=float(np.mean(d)), s=float(np.std(d))))
    return sorted(out, key=lambda o: -o["m"])


def tag(p):
    return ("Borderline / High Uncertainty" if abs(p - .5) < .15 else f"Clear {POS}" if p >= .9
            else f"Clear {NEG}" if p <= .1 else f"Likely {POS}" if p > .5 else f"Likely {NEG}")


@app.errorhandler(Exception)
def err(e):
    return jsonify(error=f"{type(e).__name__}: {e}"), 400


# ======================= ROUTES =======================
@app.get("/")
def index():
    for p in (os.path.join(app.root_path, "templates", "index.html"), os.path.join(app.root_path, "index.html")):
        if os.path.exists(p):
            t = open(p, encoding="utf8").read(); break
    else:
        return jsonify(error=f"index.html not found in {app.root_path}"), 404
    # the page is written for malignant/benign; swap in the current dataset's class names
    t = t.replace("MALIGNANT", "\x00A").replace("malignant", "\x00B").replace("BENIGN", "\x00C").replace("benign", "\x00D")
    t = t.replace("\x00A", POS.upper()).replace("\x00B", POS).replace("\x00C", NEG.upper()).replace("\x00D", NEG)
    return Response(t, mimetype="text/html")


@app.get("/health")
def health():
    return "ok"


@app.get("/plotly.min.js")      # on Vercel the CDN serves public/plotly.min.js before Flask is reached
def plotly_js():
    return Response(open(os.path.join(app.root_path, "public", "plotly.min.js"), encoding="utf8").read(), mimetype="application/javascript")


@app.get("/api/init")
def init():
    pg = P(gb, Xte); pred = pg >= .5
    metrics = [dict(name=n, acc=round(accuracy_score(yte, P(m, Xte) >= .5), 3), auc=round(roc_auc_score(yte, P(m, Xte)), 3))
               for n, m in MODELS.items()]
    pts = [dict(i=i, tag=tag(pg[i]) + (" ⚠ GB wrong" if pred[i] != yte[i] else ""), truth=CL[yte[i]]) for i in range(len(Xte))]
    return jsonify(F=F, metrics=metrics, patients=pts, default=int(np.argmin(abs(pg - .5))), ntr=len(Xtr), nte=len(Xte), name=NAME, up=ALLOW_UPLOAD, geo=GEO, size=bool(SIZE),
                   stats=[dict(min=float(X[f].min()), max=float(X[f].max())) for f in F])


@app.get("/api/lr")
def lr_api():
    a = request.args; i = int(a.get("i", 0))
    m = make_pipeline(StandardScaler(), LogisticRegression(penalty=a.get("pen", "l2"), C=float(a.get("C", 1)), solver="liblinear")).fit(Xtr, ytr)
    coef = m[-1].coef_[0]; terms = m[0].transform(Xte.iloc[[i]])[0] * coef; b = float(m[-1].intercept_[0])
    logit = b + float(terms.sum())
    return jsonify(coef=coef.tolist(), terms=terms.tolist(), b=b, logit=logit, prob=1 / (1 + np.exp(-logit)),
                   acc=float(accuracy_score(yte, m.predict(Xte))), nz=int((abs(coef) > 1e-6).sum()))


@app.get("/api/tree")
def tree_api():
    return jsonify(tree=tree_json(tree))


@app.get("/api/gam")
def gam_api():
    f = request.args["f"]; g, s = gam_shape(F.index(f)); rows = Xtr.sample(150, random_state=0)
    g2, a = ice(free, f, rows); _, b = ice(mono, f, rows)
    return jsonify(g=g.tolist(), f=s.tolist(), rug=Xtr[f].sample(200, random_state=0).tolist(),
                   g2=g2.tolist(), free=a.mean(0).tolist(), mono=b.mean(0).tolist())


@app.get("/api/perm")
def perm_api():
    if request.args.get("g") == "1" and SIZE:
        groups = [("SIZE GROUP (radius+perimeter+area)", SIZE)] + [(f, [f]) for f in F if f not in SIZE]
    else:
        groups = [(f, [f]) for f in F]
    return jsonify(r=perm_importance(groups))


@app.get("/api/pdp")
def pdp_api():
    f = request.args["f"]
    g, I = ice(gb, f, Xte.sample(25, random_state=1)); _, A = ice(gb, f, Xtr.sample(150, random_state=0))
    q, av = ale(gb, f); syn = Xtr.sample(100, random_state=0); off = []
    for v in g:
        s = syn.copy(); s[f] = v
        off.append(float((NN1.kneighbors(SC.transform(s))[0][:, 0] > THR).mean() * 100))
    return jsonify(g=g.tolist(), ice=I.tolist(), pdp=A.mean(0).tolist(), ale_x=q.tolist(), ale=av.tolist(), off=off)


@app.get("/api/surrogate")
def sur_api():
    return jsonify(fid=FID, agree=int(round(FID * len(Xte))), n=len(Xte), tree=tree_json(sur), rules=export_text(sur, feature_names=F))


@app.get("/api/patient")
def patient():
    i = int(request.args["i"]); x = Xte.iloc[[i]]
    return jsonify(x=x.iloc[0].tolist(), shap=SV[i].tolist(), base=BASE, truth=CL[yte[i]],
                   probs={n: float(P(m, x)[0]) for n, m in MODELS.items()})


@app.post("/api/lime")
def lime_api():
    """LIME: perturb around the patient, weight fakes by closeness, fit a weighted linear model on the black box's answers."""
    j = request.json; kw = float(j["kw"]); rng = np.random.default_rng(j.get("seed"))
    sd = Xtr.std().values; x = Xte.iloc[j["idx"]].values
    Z = rng.normal(size=(1000, NF)); Z[0] = 0                     # perturbations measured in standard deviations
    pr = P(gb, pd.DataFrame(x + Z * sd, columns=F))
    w = np.exp(-(Z ** 2).sum(1) / (2 * kw ** 2))                   # kernel width = how local "local" is
    m = Ridge(alpha=1.0).fit(Z, pr, sample_weight=w)
    return jsonify(w=[dict(f=f, w=float(c)) for f, c in zip(F, m.coef_)])


@app.post("/api/whatif")
def whatif():
    x = pd.DataFrame([request.json["x"]], columns=F); d = float(NN1.kneighbors(SC.transform(x))[0][0, 0])
    return jsonify(gb=float(P(gb, x)[0]), mono=float(P(mono, x)[0]), lr=float(P(lr, x)[0]), dist=d, thr=THR, off=d > THR)


@app.post("/api/cf")
def cf():
    """DiCE-style: random search over realistic edits, keep flips, rank by scaled distance, pick 3 diverse."""
    i = request.json["idx"]; x = Xte.iloc[i].values.astype(float); p0 = float(P(gb, Xte.iloc[[i]])[0]); want = p0 < .5
    rng = np.random.default_rng(); N = 6000
    lo, hi, sd = Xtr.quantile(.02).values, Xtr.quantile(.98).values, Xtr.std().values
    sz = [F.index(f) for f in SIZE]; units = [[k] for k in range(NF) if k not in sz] + ([sz] if sz else [])
    A = np.tile(x, (N, 1)); U = []
    for r in range(N):
        pick = rng.choice(len(units), rng.integers(1, 4), replace=False); U.append(tuple(sorted(pick)))
        for u in pick:
            if len(units[u]) == 3:                    # size moves together: perimeter ~ s, area ~ s^2
                s = rng.uniform(.6, 1.4); A[r, sz[0]] *= s; A[r, sz[1]] *= s; A[r, sz[2]] *= s * s
            else:
                A[r, units[u][0]] = rng.uniform(lo[units[u][0]], hi[units[u][0]])
    A = np.clip(A, lo - .1 * abs(lo), hi + .1 * abs(hi)); pa = P(gb, pd.DataFrame(A, columns=F))
    ok = np.where((pa >= .5) == want)[0]; cost = (abs(A - x) / sd).sum(1)
    ok = ok[np.argsort(cost[ok])]; chosen = []
    for strict in (True, False):
        for r in ok:
            if len(chosen) == 3: break
            if r in chosen: continue
            if strict and any(set(U[r]) & set(U[c]) for c in chosen): continue
            if not strict and any(U[r] == U[c] for c in chosen): continue
            chosen.append(r)
    return jsonify(p0=p0, cfs=[dict(p=float(pa[r]), cost=float(cost[r]),
                                   ch=[dict(f=F[k], a=float(x[k]), b=float(A[r, k])) for k in range(NF) if abs(A[r, k] - x[k]) > 1e-9])
                              for r in chosen])


@app.get("/api/nn")
def nn_api():
    i = int(request.args["i"]); d, ix = NearestNeighbors(n_neighbors=3).fit(Ztr).kneighbors(SC.transform(Xte.iloc[[i]]))
    rows = [dict(id=int(k), diag=CL[ytr[k]], dist=round(float(dd), 2), **{f: round(float(Xtr.iloc[k][f]), 3) for f in F}) for dd, k in zip(d[0], ix[0])]
    return jsonify(rows=rows, me=dict(id=i, diag=CL[yte[i]], dist=0, **{f: round(float(Xte.iloc[i][f]), 3) for f in F}))


def _clean(s):
    return re.sub(r"[^\w .+\-/%]", "", str(s))[:30] or "class"


@app.post("/api/upload")
def upload():
    if not ALLOW_UPLOAD:
        raise PermissionError("Uploads are disabled on this public server (they would change the data for everyone).")
    f = request.files["file"]; df = pd.read_csv(f)
    t = request.form.get("target", "").strip() or df.columns[-1]
    if t not in df:
        raise ValueError(f"target column '{t}' not found. Columns: {list(df.columns)[:15]}")
    df = df[df[t].notna()]; vals = df[t].astype(str); vc = vals.value_counts()
    if len(vc) != 2:
        raise ValueError(f"target '{t}' has {len(vc)} distinct values; this lab needs exactly 2 (binary classification)")
    pos = request.form.get("pos", "").strip() or vc.index[-1]          # default: the minority class is the 'event'
    if pos not in vc.index:
        raise ValueError(f"positive class '{pos}' not in {list(vc.index)}")
    neg = [c for c in vc.index if c != pos][0]
    if vc.min() < 10 or len(df) < 80:
        raise ValueError("need at least 80 rows and 10 rows per class")
    yy = (vals == pos).astype(int)
    Xd = df.drop(columns=t).select_dtypes("number"); Xd = Xd.loc[:, Xd.nunique() > 1]; Xd = Xd.fillna(Xd.median())
    if Xd.shape[1] < 2:
        raise ValueError("need at least 2 numeric feature columns (text columns are ignored)")
    if Xd.shape[1] > 12:                                               # keep the page readable and training quick
        keep = set(Xd.corrwith(yy).abs().fillna(0).sort_values(ascending=False).index[:12]); Xd = Xd[[c for c in Xd if c in keep]]
    if len(Xd) > 4000:
        s = np.random.default_rng(0).choice(len(Xd), 4000, replace=False); Xd, yy = Xd.iloc[s], yy.iloc[s]
    Xd.columns = [str(c) for c in Xd.columns]
    a, b = _clean(neg), _clean(pos)
    try:
        setup(Xd, yy, [a if a != b else a + "_0", b], os.path.basename(f.filename) or "uploaded.csv")
    except Exception as e:
        load_builtin(); raise ValueError(f"could not train on this file ({e}); reverted to the built-in data")
    return jsonify(ok=True)


@app.post("/api/builtin")
def builtin():
    if not ALLOW_UPLOAD:
        raise PermissionError("Disabled on this public server.")
    load_builtin(); return jsonify(ok=True)


if __name__ == "__main__":
    print(f"\n  XAI Lab ready -> http://localhost:8000  ({len(Xtr)} train / {len(Xte)} test patients)\n")
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)), threaded=True)
