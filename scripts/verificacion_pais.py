"""Verificación de la posible fuga de información por el país (y por las plazas de estacionamiento).

Uso (desde la raíz del repositorio):
    python scripts/verificacion_pais.py

1. Pruebas descriptivas: ¿el país registrado depende de si la reserva se canceló?
2. Efecto de las dos variables en el ensemble de la Fase 3b (validación temporal y evaluación en 2017).
Escribe resultados/verificacion_pais.json. Tarda unos 6 minutos con 2 núcleos.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, precision_recall_curve, recall_score
import preprocesamiento as P

T0 = time.time(); SEED = P.SEED; R = {}
raw = pd.read_csv("datos/hotel_bookings.csv")
df, idx_tr, idx_te = P.cargar_datos()

# ---------------- 1. Evidencia descriptiva ----------------
def resumen_pais(d):
    prt = d.country.eq("PRT")
    return {"n": len(d), "tasa_cancel_PRT": float(d.is_canceled[prt].mean()), "tasa_cancel_resto": float(d.is_canceled[~prt].mean()),
            "PRT_entre_canceladas": float(prt[d.is_canceled == 1].mean()), "PRT_entre_no_canceladas": float(prt[d.is_canceled == 0].mean())}
R["pais_original"] = resumen_pais(raw.assign(country=raw.country.fillna("Unknown")))
R["pais_preparado"] = resumen_pais(df)
seg = df.assign(prt=df.country.eq("PRT")).groupby(["market_segment", "is_canceled"]).prt.mean().unstack()
R["PRT_por_segmento"] = {s: {"no_canceladas": float(r[0]), "canceladas": float(r[1]), "n": int((df.market_segment == s).sum())}
                         for s, r in seg.dropna().iterrows()}
anio = df.assign(prt=df.country.eq("PRT")).groupby(["arrival_date_year", "is_canceled"]).prt.mean().unstack()
R["PRT_por_anio"] = {int(a): {"no_canceladas": float(r[0]), "canceladas": float(r[1])} for a, r in anio.iterrows()}
park = df.required_car_parking_spaces > 0
R["estacionamiento"] = {"reservas_con_plaza": int(park.sum()), "tasa_cancel_con_plaza": float(df.is_canceled[park].mean()),
                        "tasa_cancel_sin_plaza": float(df.is_canceled[~park].mean())}
pet = df.groupby(df.total_of_special_requests.clip(upper=3)).is_canceled.mean()
R["peticiones_especiales"] = {str(int(k)): float(v) for k, v in pet.items()}

# ---------------- 2. Efecto en el ensemble de la Fase 3b ----------------
SOSPECHOSAS = ["country", "required_car_parking_spaces"]
VARIANTES = {"Con país y estacionamiento (31 variables)": P.CFG_FINAL,
             "Sin país": P.sin(P.CFG_FINAL, ["country"]),
             "Sin estacionamiento": P.sin(P.CFG_FINAL, ["required_car_parking_spaces"]),
             "Sin las dos (29 variables)": P.sin(P.CFG_FINAL, SOSPECHOSAS)}
def ensemble(cfg):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    lr = LogisticRegression(C=0.24810409748678125, max_iter=3000)
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, max_features="sqrt", min_samples_leaf=171, n_jobs=2, random_state=SEED)
    return P.PromedioModelos([("LR", P.pipe(lr, cfg)), ("RF", P.pipe(rf, cfg))])

tr = df.loc[idx_tr]
aj = tr[tr.fecha_llegada < "2016-07-01"]; va = tr[(tr.fecha_llegada >= "2016-07-01") & (tr.fecha_llegada < "2017-01-01")]
R["validacion_temporal"] = {}
for v, cfg in VARIANTES.items():
    c = P.columnas(cfg); m = ensemble(cfg).fit(aj[c], aj.is_canceled)
    R["validacion_temporal"][v] = {"AUC_ajuste": roc_auc_score(aj.is_canceled, m.predict_proba(aj[c])[:, 1]),
                                   "AUC_temporal": roc_auc_score(va.is_canceled, m.predict_proba(va[c])[:, 1])}
    print(v, {k: round(x, 4) for k, x in R["validacion_temporal"][v].items()}, flush=True)

def umbral(y, p, r_min=0.70):
    pr, rc, th = precision_recall_curve(y, p); ok = np.where(rc[:-1] >= r_min)[0]
    return float(th[ok[np.argmax(pr[:-1][ok])]])
dev = df[df.fecha_llegada < "2017-01-01"]; eva = df[df.fecha_llegada >= "2017-01-01"]
CV5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
R["cronologica_2017"] = {}
for v in ["Con país y estacionamiento (31 variables)", "Sin las dos (29 variables)"]:
    cfg = VARIANTES[v]; c = P.columnas(cfg)
    u = umbral(dev.is_canceled, cross_val_predict(ensemble(cfg), dev[c], dev.is_canceled, cv=CV5, method="predict_proba")[:, 1])
    p = ensemble(cfg).fit(dev[c], dev.is_canceled).predict_proba(eva[c])[:, 1]
    R["cronologica_2017"][v] = {"AUC": roc_auc_score(eva.is_canceled, p), "Sensibilidad": recall_score(eva.is_canceled, (p >= u).astype(int)),
                                "Umbral": u}
    print(v, {k: round(x, 4) for k, x in R["cronologica_2017"][v].items()}, flush=True)

R["tiempo_min"] = (time.time() - T0) / 60
json.dump(R, open("resultados/verificacion_pais.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"Listo en {R['tiempo_min']:.1f} min")
