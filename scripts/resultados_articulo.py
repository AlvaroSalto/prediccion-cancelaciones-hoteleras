"""Recalcula todas las cifras, tablas y figuras del artículo.

Uso (desde la carpeta raíz del repositorio):
    python scripts/resultados_articulo.py

Genera resultados/metricas.json y las figuras en figuras/. Tarda unos 10-15 minutos con 2 núcleos.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, precision_score, recall_score,
                             f1_score, confusion_matrix, precision_recall_curve)
from scipy.optimize import brentq
from scipy.special import expit, logit
import preprocesamiento as P

T0 = time.time()
SEED = P.SEED
CV5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
os.makedirs("figuras", exist_ok=True); os.makedirs("resultados", exist_ok=True)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "grid.linewidth": 0.4, "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
C_NUEVO, C_RF3, C_RF4, C_LR = "#1f5fbf", "#7a7a75", "#d0611f", "#2e8b57"
R = {}

def umbral_para_recall(y, p, r_min=0.70):
    pr, rc, th = precision_recall_curve(y, p)
    ok = np.where(rc[:-1] >= r_min)[0]
    return float(th[ok[np.argmax(pr[:-1][ok])]])

def metricas(y, p, u):
    y = np.asarray(y); pred = (p >= u).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"AUC": roc_auc_score(y, p), "AP": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "Sensibilidad": tp / (tp + fn), "Especificidad": tn / (tn + fp), "Precision": tp / (tp + fp),
            "F1": f1_score(y, pred), "Marcadas": pred.mean(), "Prob_media": p.mean(), "Tasa_real": y.mean(),
            "Umbral": u, "VP": int(tp), "FP": int(fp), "FN": int(fn), "VN": int(tn)}

def bootstrap(y, ps, us, n=1000):
    rng = np.random.default_rng(SEED); y = np.asarray(y)
    out = {m: {k: [] for k in ["AUC", "Sensibilidad", "Especificidad", "Precision"]} for m in ps}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); yy = y[i]
        for m, p in ps.items():
            pp = p[i]; pred = (pp >= us[m]).astype(int)
            tp = np.sum((pred == 1) & (yy == 1)); fn = np.sum((pred == 0) & (yy == 1))
            tn = np.sum((pred == 0) & (yy == 0)); fp = np.sum((pred == 1) & (yy == 0))
            out[m]["AUC"].append(roc_auc_score(yy, pp)); out[m]["Sensibilidad"].append(tp / (tp + fn))
            out[m]["Especificidad"].append(tn / (tn + fp)); out[m]["Precision"].append(tp / (tp + fp))
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}

def ic(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

df, idx_tr, idx_te = P.cargar_datos()
COLS_B, COLS_F = P.columnas(P.CFG_BASE), P.columnas(P.CFG_FINAL)
R["datos"] = {"filas": len(df), "entrenamiento": len(idx_tr), "prueba": len(idx_te),
              "tasa_cancelacion": float(df.is_canceled.mean())}

# ---------------- A. Validación temporal dentro del entrenamiento (Fase 3b) ----------------
tr = df.loc[idx_tr]
aj = tr[tr.fecha_llegada < "2016-07-01"]; va = tr[(tr.fecha_llegada >= "2016-07-01") & (tr.fecha_llegada < "2017-01-01")]
R["validacion_temporal"] = {"ajuste": len(aj), "validacion": len(va), "tasa_ajuste": float(aj.is_canceled.mean()),
                            "tasa_validacion": float(va.is_canceled.mean())}
lr_aj = P.pipe(LogisticRegression(C=0.24810409748678125, max_iter=3000), P.CFG_FINAL)
rf_aj = P.pipe(RandomForestClassifier(n_estimators=300, max_depth=None, max_features="sqrt", min_samples_leaf=171,
                                      n_jobs=2, random_state=SEED), P.CFG_FINAL)
gb_aj = P.pipe(HistGradientBoostingClassifier(learning_rate=0.03313073862781126, max_iter=287, max_depth=6, max_leaf_nodes=22,
                                              min_samples_leaf=290, l2_regularization=0.12563152773938666,
                                              random_state=SEED), P.CFG_FINAL)
CANDIDATOS = {"LR (Fase 3)": (P.lr_fase3(), COLS_B), "RF (Fase 3)": (P.rf_fase3(), COLS_B), "GB (Fase 3)": (P.gb_fase3(), COLS_B),
              "LR regularizada": (lr_aj, COLS_F), "RF regularizado": (rf_aj, COLS_F), "GB regularizado": (gb_aj, COLS_F),
              "Ensemble LR + RF": (P.modelo_final(), COLS_F)}
tv = {}
for n, (m, c) in CANDIDATOS.items():
    f = clone(m).fit(aj[c], aj.is_canceled)
    tv[n] = {"AUC_ajuste": roc_auc_score(aj.is_canceled, f.predict_proba(aj[c])[:, 1]),
             "AUC_temporal": roc_auc_score(va.is_canceled, f.predict_proba(va[c])[:, 1])}
    if n not in ("LR (Fase 3)", "GB (Fase 3)"):
        tv[n]["AUC_aleatoria_CV5"] = float(cross_val_score(clone(m), tr[c], tr.is_canceled, cv=CV5, scoring="roc_auc").mean())
    print(n, {k: round(v, 4) for k, v in tv[n].items()}, flush=True)
R["candidatos"] = tv

fig, ax = plt.subplots(figsize=(3.45, 2.15))
orden = ["RF (Fase 3)", "GB regularizado", "LR regularizada", "RF regularizado", "Ensemble LR + RF"]
for i, n in enumerate(orden):
    a, t = tv[n]["AUC_aleatoria_CV5"], tv[n]["AUC_temporal"]
    ax.plot([t, a], [i, i], color="#b5b5b0", lw=1.6, zorder=1)
    ax.scatter([a], [i], s=22, color=C_RF3, marker="s", zorder=2, label="Partición aleatoria (CV5)" if i == 0 else None)
    ax.scatter([t], [i], s=26, color=C_NUEVO, zorder=3, label="Validación temporal" if i == 0 else None)
    ax.text(t - 0.004, i, f"{t:.3f}", ha="right", va="center", fontsize=6.6)
    ax.text(a + 0.004, i, f"{a:.3f}", ha="left", va="center", fontsize=6.6)
ax.set_yticks(range(len(orden)), orden); ax.invert_yaxis(); ax.set_xlim(0.745, 0.935); ax.set_xlabel("AUC-ROC")
ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.25), ncol=2, frameon=False)
fig.savefig("figuras/fig_validacion.pdf"); plt.close(fig)

# ---------------- B. Evaluación cronológica: entrena hasta 2016, evalúa 2017 ----------------
dev = df[df.fecha_llegada < "2017-01-01"]; eva = df[df.fecha_llegada >= "2017-01-01"]
MODELOS = {"Ensemble LR + RF": (P.modelo_final, COLS_F), "RF (Fase 3)": (P.rf_fase3, COLS_B),
           "RF cronológico (Fase 4)": (P.rf_cronologico_fase4, COLS_B)}
def evaluar(ent, evl):
    out = {}
    for n, (hacer, c) in MODELOS.items():
        u = umbral_para_recall(ent.is_canceled, cross_val_predict(hacer(), ent[c], ent.is_canceled, cv=CV5, method="predict_proba")[:, 1])
        p = hacer().fit(ent[c], ent.is_canceled).predict_proba(evl[c])[:, 1]
        out[n] = (p, u); print(n, "umbral", round(u, 3), flush=True)
    return out
ev = evaluar(dev, eva); y = eva.is_canceled.to_numpy()
bt = bootstrap(y, {m: v[0] for m, v in ev.items()}, {m: v[1] for m, v in ev.items()})
R["cronologica"] = {"entrena": len(dev), "evalua": len(eva), "tasa_entrena": float(dev.is_canceled.mean()), "tasa_evalua": float(y.mean()),
                    "modelos": {m: {**metricas(y, *v), **{f"IC_{k}": ic(bt[m][k]) for k in bt[m]}} for m, v in ev.items()},
                    "dif_AUC_vs_RF3": ic(bt["Ensemble LR + RF"]["AUC"] - bt["RF (Fase 3)"]["AUC"]),
                    "dif_AUC_vs_RF4": ic(bt["Ensemble LR + RF"]["AUC"] - bt["RF cronológico (Fase 4)"]["AUC"])}
# por anticipación
corte = pd.cut(eva.lead_time, [-1, 7, 30, 90, 180, 365, 10_000], labels=["0-7", "8-30", "31-90", "91-180", "181-365", ">365"])
p, u = ev["Ensemble LR + RF"]
R["cronologica"]["recall_por_anticipacion"] = {str(g): float(recall_score(y[(corte == g).to_numpy()], (p[(corte == g).to_numpy()] >= u).astype(int)))
                                              for g in corte.cat.categories}
mens = {}
for m, (p, u) in ev.items():
    mm = eva.fecha_llegada.dt.month.to_numpy()
    mens[m] = {"AUC": [roc_auc_score(y[mm == k], p[mm == k]) for k in range(1, 9)],
               "Recall": [recall_score(y[mm == k], (p[mm == k] >= u).astype(int)) for k in range(1, 9)]}
mm = eva.fecha_llegada.dt.month.to_numpy()
mens["real"] = [float(y[mm == k].mean()) for k in range(1, 9)]
mens["predicha"] = [float(ev["Ensemble LR + RF"][0][mm == k].mean()) for k in range(1, 9)]
R["cronologica"]["mensual"] = mens

meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago"]; x = range(1, 9)
estilo = {"Ensemble LR + RF": (C_NUEVO, "o", "-"), "RF (Fase 3)": (C_RF3, "s", "--"), "RF cronológico (Fase 4)": (C_RF4, "^", "-.")}
fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
for m in MODELOS:
    c, mk, ls = estilo[m]
    etiqueta = {"RF (Fase 3)": "RF (fase original)", "RF cronológico (Fase 4)": "RF reajustado hasta 2016"}.get(m, m)
    ax[0].plot(x, mens[m]["AUC"], ls, marker=mk, ms=3, color=c, label=etiqueta, lw=1.6 if m.startswith("Ens") else 1.1)
    ax[1].plot(x, mens[m]["Recall"], ls, marker=mk, ms=3, color=c, lw=1.6 if m.startswith("Ens") else 1.1)
ax[0].axhline(0.85, color="k", lw=0.7, ls=":"); ax[1].axhline(0.70, color="k", lw=0.7, ls=":")
ax[0].set_ylabel("AUC-ROC"); ax[1].set_ylabel("Sensibilidad (recall)")
ax[1].set_xticks(list(x), meses); ax[1].set_xlabel("Mes de llegada (2017)")
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.55, 1.07), ncol=2, frameon=False)
fig.savefig("figuras/fig_mensual_2017.pdf"); plt.close(fig)

# ---------------- C. Prueba aleatoria ----------------
MODELOS.pop("RF cronológico (Fase 4)")
tr_, te_ = df.loc[idx_tr], df.loc[idx_te]
et = evaluar(tr_, te_); yt = te_.is_canceled.to_numpy()
btt = bootstrap(yt, {m: v[0] for m, v in et.items()}, {m: v[1] for m, v in et.items()})
R["prueba"] = {"modelos": {m: {**metricas(yt, *v), **{f"IC_{k}": ic(btt[m][k]) for k in btt[m]}} for m, v in et.items()},
               "dif_AUC_vs_RF3": ic(btt["Ensemble LR + RF"]["AUC"] - btt["RF (Fase 3)"]["AUC"])}

# ---------------- D. Simulación de mantenimiento en 2017 (Fase 5) ----------------
df["mes"] = df.fecha_llegada.dt.to_period("M")
MESES = pd.period_range("2016-12", "2017-08", freq="M"); M17 = MESES[1:]
U0 = umbral_para_recall(dev.is_canceled, cross_val_predict(P.modelo_final(), dev[COLS_F], dev.is_canceled, cv=CV5, method="predict_proba")[:, 1])
est = P.modelo_final().fit(dev[COLS_F], dev.is_canceled)
EST = {m: (df.loc[df.mes == m, "is_canceled"].to_numpy(), est.predict_proba(df.loc[df.mes == m, COLS_F])[:, 1]) for m in M17}
REE = {}
for m in MESES:
    ent = df[df.mes < m]
    REE[m] = (df.loc[df.mes == m, "is_canceled"].to_numpy(), P.modelo_final().fit(ent[COLS_F], ent.is_canceled).predict_proba(df.loc[df.mes == m, COLS_F])[:, 1])
def correr(pr, recal):
    out = []
    for m in M17:
        yy, pp = pr[m]; u = umbral_para_recall(*pr[m - 1]) if (recal and (m - 1) in pr) else U0
        pred = (pp >= u).astype(int)
        out.append({"AUC": roc_auc_score(yy, pp), "Recall": recall_score(yy, pred), "Precision": precision_score(yy, pred),
                    "Marcadas": pred.mean()})
    return pd.DataFrame(out)
EST_ = {"E1. Sin mantenimiento": correr(EST, False), "E2. Recalibrar umbral": correr(EST, True),
        "E3. Reentrenar": correr({m: REE[m] for m in M17}, False), "E4. Reentrenar y recalibrar": correr(REE, True)}
def corr(p, d): return expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) + d)
err = {"E1": [], "E4": [], "E4c": []}
for m in M17:
    yy, pe = EST[m]; _, pr_ = REE[m]; yp, pp = REE[m - 1]
    d = brentq(lambda dd: corr(pp, dd).mean() - yp.mean(), -5, 5)
    for k, v in [("E1", pe.sum()), ("E4", pr_.sum()), ("E4c", corr(pr_, d).sum())]:
        err[k].append(abs(v - yy.sum()) / yy.sum())
R["mantenimiento"] = {"umbral_inicial": U0,
                      "estrategias": {n: {"AUC_medio": float(d.AUC.mean()), "Recall_medio": float(d.Recall.mean()),
                                          "Recall_min": float(d.Recall.min()), "Meses_recall_070": int((d.Recall >= 0.70).sum()),
                                          "Precision_media": float(d.Precision.mean()), "Marcadas_media": float(d.Marcadas.mean()),
                                          "Recall_mensual": d.Recall.round(4).tolist()} for n, d in EST_.items()},
                      "error_prevision": {k: float(np.mean(v)) for k, v in err.items()}}
fig, ax = plt.subplots(figsize=(3.45, 2.2))
est_st = {"E1. Sin mantenimiento": (C_RF3, "s", "--"), "E2. Recalibrar umbral": (C_RF4, "^", "-."),
          "E3. Reentrenar": (C_LR, "D", ":"), "E4. Reentrenar y recalibrar": (C_NUEVO, "o", "-")}
for n, d in EST_.items():
    c, mk, ls = est_st[n]
    ax.plot(x, d.Recall, ls, marker=mk, ms=3, color=c, label=n, lw=1.6 if n.startswith("E4") else 1.1)
ax.axhline(0.70, color="k", lw=0.7, ls=":")
ax.set_xticks(list(x), meses); ax.set_ylabel("Sensibilidad (recall)"); ax.set_xlabel("Mes de llegada (2017)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False)
fig.savefig("figuras/fig_mantenimiento.pdf"); plt.close(fig)

R["tiempo_min"] = (time.time() - T0) / 60
def conv(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    raise TypeError(type(o))
json.dump(R, open("resultados/metricas.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=conv)
print(f"Listo en {R['tiempo_min']:.1f} min")
