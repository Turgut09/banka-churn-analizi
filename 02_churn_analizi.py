"""Churn analizi: beş modelin karşılaştırılması, SHAP, risk dilimleri ve adalet denetimi.

Kullanım: python 02_churn_analizi.py banka_churn_sentetik_v6_dogal.csv
Çıktı:    results6.json
"""
import numpy as np, pandas as pd, json, warnings, sys; warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from sklearn.inspection import permutation_importance
import lightgbm as lgb
try: import xgboost as xgb
except Exception: xgb = None
if len(sys.argv) < 2: sys.exit("Kullanım: python 02_churn_analizi.py <veri.csv>")
SEED = 42; P = sys.argv[1]
d = pd.read_csv(P); y = d.churn.values
EDU = {"İlköğretim": 0, "Lise": 1, "Üniversite": 2, "Yüksek Lisans": 3}
X = d.drop(columns=["churn", "cinsiyet", "islem_sikligi"]).copy()          # cinsiyet modelde yok (adalet denetimi için), sıklık = toplam/6 olduğundan çıkarıldı
X["egitim_seviyesi"] = X.egitim_seviyesi.map(EDU); X = pd.get_dummies(X, columns=["medeni_durum"], dtype=float)
LOGC = ["hesap_bakiyesi", "tahmini_gelir", "kredi_karti_limiti", "islem_hacmi", "yillik_kredi_karti_aidati", "toplam_islem_sayisi_6ay"]
XL = X.copy()
for c in LOGC: XL[c] = np.log1p(XL[c])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED); XLtr, XLte = XL.loc[Xtr.index], XL.loc[Xte.index]
def ks(y, p): f, t, _ = roc_curve(y, p); return float((t - f).max())
def ece(y, p, k=10):
    q = pd.qcut(p, k, duplicates="drop"); g = pd.DataFrame(dict(y=y, p=p, q=q)).groupby(q, observed=True); return float((g.size() / len(y) * (g.y.mean() - g.p.mean()).abs()).sum())
def met(y, p):
    o = np.argsort(-p); n = len(y); r = {}
    for k in (10, 20, 30): r[f"recall@{k}"] = float(y[o[:int(n * k / 100)]].sum() / y.sum())
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), brier=brier_score_loss(y, p), ks=ks(y, p), ece=ece(y, p), lift10=r["recall@10"] / .10, **r)
M = {"Lojistik (L2)": (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)), True),
     "Random Forest": (RandomForestClassifier(400, min_samples_leaf=40, max_features=.5, n_jobs=2, random_state=SEED), False),
     "HistGradientBoosting": (HistGradientBoostingClassifier(max_depth=4, learning_rate=.04, max_iter=250, l2_regularization=2, random_state=SEED), False),
     "LightGBM": (lgb.LGBMClassifier(n_estimators=350, learning_rate=.03, num_leaves=7, min_child_samples=80, subsample=.7, subsample_freq=1, colsample_bytree=.8, reg_lambda=2, verbose=-1, n_jobs=2, random_state=SEED), False)}
if xgb: M["XGBoost"] = (xgb.XGBClassifier(n_estimators=350, learning_rate=.03, max_depth=3, subsample=.7, colsample_bytree=.8, min_child_weight=10, reg_lambda=2, n_jobs=2, random_state=SEED, verbosity=0), False)
R = {"n": len(d), "churn": float(y.mean()), "n_churn": int(y.sum()), "models": {}}; PR = {}; cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
for nm, (m, lg) in M.items():
    A, B = (XLtr, XLte) if lg else (Xtr, Xte); m.fit(A, ytr); p = m.predict_proba(B)[:, 1]; PR[nm] = p; r = met(yte, p)
    pcv = cross_val_predict(m, XL if lg else X, y, cv=cv, method="predict_proba")[:, 1]; r["cv_auc"] = roc_auc_score(y, pcv); r["cv_ap"] = average_precision_score(y, pcv); R["models"][nm] = r; print(nm, {k: round(v, 3) for k, v in r.items()}, flush=True)
rg = np.random.default_rng(SEED); idx = np.arange(len(yte)); B_ = []
for _ in range(400):
    s = rg.choice(idx, len(idx)); 
    if yte[s].sum() == 0: continue
    B_.append([roc_auc_score(yte[s], PR["LightGBM"][s]) - roc_auc_score(yte[s], PR["Lojistik (L2)"][s]), roc_auc_score(yte[s], PR["LightGBM"][s]), average_precision_score(yte[s], PR["LightGBM"][s])])
B_ = np.array(B_); R["boot"] = {"dauc": [float(B_[:, 0].mean()), *np.percentile(B_[:, 0], [2.5, 97.5]).tolist()], "lgb_auc": np.percentile(B_[:, 1], [2.5, 97.5]).tolist(), "lgb_ap": np.percentile(B_[:, 2], [2.5, 97.5]).tolist()}
# tek değişkenli
uni = []
for c in X.columns:
    a = roc_auc_score(y, X[c]); q = pd.qcut(X[c].rank(method="first"), 10, labels=False); g = pd.DataFrame(dict(y=y, q=q)).groupby("q").y.agg(["sum", "count"]); b = g["sum"] + .5; gd = (g["count"] - g["sum"]) + .5
    iv = float(((b / b.sum() - gd / gd.sum()) * np.log((b / b.sum()) / (gd / gd.sum()))).sum()); uni.append(dict(var=c, auc=float(a), iv=iv, rho=float(pd.Series(X[c]).corr(pd.Series(y), method="spearman"))))
R["uni"] = sorted(uni, key=lambda u: -u["iv"])
# lojistik OR (standardize)
Z = StandardScaler().fit(XLtr); lr = LogisticRegression(C=1.0, max_iter=3000).fit(Z.transform(XLtr), ytr)
R["or"] = sorted([dict(var=c, OR=float(np.exp(b))) for c, b in zip(XLtr.columns, lr.coef_[0])], key=lambda t: t["OR"])
# permütasyon + SHAP (LightGBM)
lg = M["LightGBM"][0]; pi = permutation_importance(lg, Xte, yte, scoring="roc_auc", n_repeats=15, random_state=SEED, n_jobs=1)
R["perm"] = sorted([dict(var=c, d_auc=float(m_), sd=float(s_)) for c, m_, s_ in zip(Xte.columns, pi.importances_mean, pi.importances_std)], key=lambda t: -t["d_auc"])
import shap; sv = shap.TreeExplainer(lg).shap_values(Xte.sample(4000, random_state=SEED)); sv = sv[1] if isinstance(sv, list) else sv
R["shap"] = sorted([dict(var=c, mean_abs=float(v)) for c, v in zip(Xte.columns, np.abs(sv).mean(0))], key=lambda t: -t["mean_abs"])
# decile (LightGBM)
p = PR["LightGBM"]; q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)[::1]; t = pd.DataFrame(dict(y=yte, p=p, d=10 - q.values)).groupby("d").agg(n=("y", "size"), churn=("y", "mean"), pred=("p", "mean")); t["lift"] = t.churn / yte.mean(); t["cum"] = (t.churn * t.n).cumsum() / (t.churn * t.n).sum(); R["decile"] = t.reset_index().to_dict("records")
# grup analizi: davranış vs yapısal
G = {"Davranış (işlem, başarısız işlem)": ["toplam_islem_sayisi_6ay", "islem_hacmi", "basarisiz_islem_sayisi_6ay", "basarisiz_islem_orani"], "Hizmet kalitesi (şikayet)": ["sikayet_sayisi_6ay", "cozulemeyen_sikayet_sayisi", "ortalama_sikayet_cozum_suresi"],
     "Finansal (gelir, bakiye, skor)": ["tahmini_gelir", "hesap_bakiyesi", "kredi_skoru"], "Ürün/bağlılık": ["urun_sayisi", "bankada_kalma_suresi", "kredi_karti_limiti", "yillik_kredi_karti_aidati"], "Demografik": ["yas", "egitim_seviyesi"] + [c for c in X.columns if c.startswith("medeni")]}
R["group"] = {}
for g, cols in G.items():
    keep = [c for c in X.columns if c not in cols]; mm = lgb.LGBMClassifier(**{**M["LightGBM"][0].get_params()}).fit(Xtr[keep], ytr); mo = lgb.LGBMClassifier(**{**M["LightGBM"][0].get_params()}).fit(Xtr[cols], ytr)
    R["group"][g] = dict(drop_auc=float(roc_auc_score(yte, mm.predict_proba(Xte[keep])[:, 1])), only_auc=float(roc_auc_score(yte, mo.predict_proba(Xte[cols])[:, 1])))
# adalet (cinsiyet, yaş) – top %20 işaretleme
f = []; thr = np.quantile(p, .8); gte = d.loc[Xte.index]
for nm, grp in [("Cinsiyet", gte.cinsiyet), ("Yaş", pd.cut(gte.yas, [17, 29, 44, 59, 85], labels=["18-29", "30-44", "45-59", "60+"]))]:
    for v in sorted(grp.unique(), key=str):
        m_ = (grp == v).values; fl = p[m_] >= thr
        f.append(dict(attr=nm, grup=str(v), n=int(m_.sum()), base=float(yte[m_].mean()), auc=float(roc_auc_score(yte[m_], p[m_])), flag=float(fl.mean()), tpr=float(fl[yte[m_] == 1].mean())))
R["fair"] = f
# OOT yok (tek dönem). Churn kuralı gerçek ağırlıkları ile önem sıralaması karşılaştırması
truth = {"kredi_skoru": .35, "hesap_bakiyesi": .30, "tahmini_gelir": .20, "toplam_islem_sayisi_6ay": .30, "urun_sayisi": .25, "bankada_kalma_suresi": .20, "sikayet_sayisi_6ay": .30, "cozulemeyen_sikayet_sayisi": .25, "basarisiz_islem_orani": .35}
sh = {s["var"]: s["mean_abs"] for s in R["shap"]}; tv = [truth[c] for c in truth]; sv_ = [sh[c] for c in truth]
from scipy.stats import spearmanr; R["truth_rank_corr"] = float(spearmanr(tv, sv_)[0])
json.dump(R, open("results6.json", "w"), ensure_ascii=False, indent=1); print("DONE")
