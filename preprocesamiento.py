"""Preparación de datos y modelos del proyecto de predicción de cancelaciones hoteleras.

Reúne las funciones de la Fase 2 (preparación), el ensemble de la Fase 3b y las configuraciones
de los modelos comparados, para que los scripts y cuadernos usen exactamente el mismo código.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

SEED = 42

# ---------- Funciones de la Fase 2 (sin cambios) ----------
def quitar_duplicados(d):
    d = d.assign(n_copias=d.groupby(list(d.columns), dropna=False)["hotel"].transform("size"))
    return d.drop_duplicates(subset=[c for c in d.columns if c != "n_copias"]).reset_index(drop=True)

def imputar_faltantes(d):
    d = d.copy()
    d["children"] = d["children"].fillna(0).astype(int)
    d["country"] = d["country"].fillna("Unknown")
    d["tiene_agencia"] = d["agent"].notna().astype(int)
    d["tiene_empresa"] = d["company"].notna().astype(int)
    d["agent"] = d["agent"].map(lambda v: "no_agent" if pd.isna(v) else str(int(v)))
    return d.drop(columns="company")

def eliminar_invalidos(d):
    huespedes = d.adults + d.children + d.babies
    noches = d.stays_in_weekend_nights + d.stays_in_week_nights
    return d[(d.adr >= 0) & (huespedes > 0) & (noches > 0)].reset_index(drop=True)

MESES = {m: i + 1 for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July",
                                         "August", "September", "October", "November", "December"])}

def crear_variables(d):
    d = d.copy()
    mes = d["arrival_date_month"].map(MESES)
    d["fecha_llegada"] = pd.to_datetime(dict(year=d.arrival_date_year, month=mes, day=d.arrival_date_day_of_month))
    d["dia_semana_llegada"] = d["fecha_llegada"].dt.dayofweek
    d["mes_sin"] = np.sin(2 * np.pi * mes / 12)
    d["mes_cos"] = np.cos(2 * np.pi * mes / 12)
    d["total_noches"] = d.stays_in_weekend_nights + d.stays_in_week_nights
    d["total_huespedes"] = d.adults + d.children + d.babies
    d["tiene_menores"] = ((d.children + d.babies) > 0).astype(int)
    d["cancelo_antes"] = (d.previous_cancellations > 0).astype(int)
    d["valor_reserva"] = d.adr * d.total_noches
    d["asignacion_distinta"] = (d.reserved_room_type != d.assigned_room_type).astype(int)
    return d

def preparar_datos(raw):
    return crear_variables(eliminar_invalidos(imputar_faltantes(quitar_duplicados(raw))))

class Winsorizer(BaseEstimator, TransformerMixin):
    """Acota por arriba cada columna en el cuantil q calculado SOLO con los datos de ajuste."""
    def __init__(self, q=0.999):
        self.q = q
    def fit(self, X, y=None):
        self.upper_ = np.quantile(np.asarray(X, dtype=float), self.q, axis=0)
        return self
    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.upper_)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

def construir_preprocesador(num, sesgadas, bin_, cat):
    return ColumnTransformer([
        ("num", Pipeline([("acotar", Winsorizer(0.999)), ("escalar", StandardScaler())]), num),
        ("sesgadas", Pipeline([("acotar", Winsorizer(0.999)),
                               ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                               ("escalar", StandardScaler())]), sesgadas),
        ("bin", "passthrough", bin_),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False), cat),
    ], verbose_feature_names_out=False)

NUM_LIN = ["stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies", "adr",
           "required_car_parking_spaces", "total_of_special_requests", "arrival_date_week_number",
           "total_noches", "total_huespedes"]
SESGADAS = ["lead_time", "days_in_waiting_list", "previous_cancellations", "previous_bookings_not_canceled"]
BIN = ["is_repeated_guest", "tiene_agencia", "tiene_empresa", "tiene_menores", "cancelo_antes", "mes_sin", "mes_cos"]
CAT = ["hotel", "meal", "country", "market_segment", "distribution_channel", "reserved_room_type",
       "deposit_type", "customer_type", "agent", "dia_semana_llegada"]
CFG_BASE = dict(num=NUM_LIN, sesgadas=SESGADAS, bin_=BIN, cat=CAT)
def columnas(cfg): return cfg["num"] + cfg["sesgadas"] + cfg["bin_"] + cfg["cat"]
def sin(cfg, quitar): return {k: [c for c in v if c not in quitar] for k, v in cfg.items()}
def pipe(clf, cfg=CFG_BASE): return Pipeline([("prep", construir_preprocesador(**cfg)), ("clf", clf)])


class PromedioModelos(ClassifierMixin, BaseEstimator):
    """Ensemble por promedio de probabilidades (soft voting) de varios pipelines."""
    def __init__(self, modelos):
        self.modelos = modelos
    def fit(self, X, y):
        self.ajustados_ = [clone(m).fit(X, y) for _, m in self.modelos]
        self.classes_ = np.array([0, 1])
        return self
    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.ajustados_], axis=0)
        return np.column_stack([1 - p, p])
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# Conjunto de variables del modelo final (Fase 3b): las 32 de la Fase 2 sin la semana del año
CFG_FINAL = sin(CFG_BASE, ["arrival_date_week_number"])

def modelo_final():
    """Ensemble elegido en la Fase 3b: regresión logística + random forest regularizado (31 variables)."""
    lr = LogisticRegression(C=0.24810409748678125, max_iter=3000)
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, max_features="sqrt", min_samples_leaf=171,
                                n_jobs=2, random_state=SEED)
    return PromedioModelos([("Regresión logística", pipe(lr, CFG_FINAL)), ("Random forest", pipe(rf, CFG_FINAL))])

def rf_fase3():
    """Random forest elegido en la Fase 3 con validación cruzada aleatoria (32 variables)."""
    return pipe(RandomForestClassifier(n_estimators=399, max_depth=35, max_features=0.2, min_samples_leaf=2,
                                       n_jobs=2, random_state=SEED))

def rf_cronologico_fase4():
    """Random forest reajustado en la Fase 4 solo con datos hasta 2016 (32 variables)."""
    return pipe(RandomForestClassifier(n_estimators=237, max_depth=15, max_features="sqrt", min_samples_leaf=2,
                                       class_weight="balanced_subsample", n_jobs=2, random_state=SEED))

def lr_fase3():
    return pipe(LogisticRegression(C=0.9846738873614566, max_iter=3000))

def gb_fase3():
    return pipe(HistGradientBoostingClassifier(learning_rate=0.06294899142553985, max_iter=278, max_leaf_nodes=58,
                                               min_samples_leaf=17, l2_regularization=0.0011549033124221243,
                                               random_state=SEED))

def cargar_datos(ruta="datos/hotel_bookings.csv"):
    """Devuelve el conjunto preparado (86,638 filas) y la partición estratificada 80/20 de la Fase 2."""
    df = preparar_datos(pd.read_csv(ruta))
    idx_tr, idx_te = train_test_split(df.index, test_size=0.20, stratify=df["is_canceled"], random_state=SEED)
    assert len(df) == 86_638 and len(idx_tr) == 69_310 and len(idx_te) == 17_328, "No coincide con la Fase 2"
    return df, idx_tr, idx_te
