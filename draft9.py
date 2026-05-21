import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import os, warnings, copy, io, json
from datetime import datetime

from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
    matthews_corrcoef, average_precision_score,
    precision_recall_curve, classification_report
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clinical Prediction Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── DARK THEME CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- global dark background ---- */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background-color: #0f1117 !important;
    color: #e0e0e0 !important;
}
[data-testid="stSidebar"] {
    background-color: #161b22 !important;
}
[data-testid="stSidebar"] * { color: #c9d1d9 !important; }

/* metric cards */
[data-testid="metric-container"] {
    background: #1e2530;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 12px 16px;
}
[data-testid="stMetricValue"] { color: #58a6ff !important; font-size: 1.5rem !important; }
[data-testid="stMetricLabel"] { color: #8b949e !important; }
[data-testid="stMetricDelta"] svg { display: none; }

/* tabs */
[data-testid="stTabs"] button {
    color: #8b949e !important;
    font-weight: 600;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom: 2px solid #58a6ff !important;
}

/* dataframe */
[data-testid="stDataFrame"] { border: 1px solid #30363d; border-radius: 8px; }

/* selectbox / slider */
[data-testid="stSelectbox"] > div > div,
[data-testid="stSlider"] { background: #1e2530 !important; }

/* headers */
h1 { color: #79c0ff !important; }
h2, h3 { color: #cae8ff !important; }

/* divider */
hr { border-color: #30363d !important; }

/* download button */
[data-testid="stDownloadButton"] > button {
    background: #238636 !important;
    color: white !important;
    border-radius: 8px;
    font-weight: 600;
    border: none;
}
[data-testid="stDownloadButton"] > button:hover {
    background: #2ea043 !important;
}
</style>
""", unsafe_allow_html=True)

# ── MATPLOTLIB DARK STYLE ─────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0f1117",
    "axes.facecolor":    "#1e2530",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#c9d1d9",
    "text.color":        "#c9d1d9",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "grid.color":        "#30363d",
    "legend.facecolor":  "#1e2530",
    "legend.edgecolor":  "#30363d",
})
PALETTE = ["#58a6ff", "#f78166", "#56d364", "#e3b341", "#bc8cff", "#7ee787"]

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
    "age",              # FIX: use age not birth_year
    "gender",
    "obs_mean", "obs_std",
    "obs_min", "obs_max", "obs_count",   # FIX: added obs aggregates
    "INCOME", "HEALTHCARE_EXPENSES", "is_deceased",
    "encounter_count", "total_claim_cost", "avg_claim_cost",
    "medication_count", "medication_cost",
    "procedure_count", "procedure_cost",
    "allergy_count", "immunization_count",
    "careplan_count", "imaging_count",
    "device_count", "supply_count",
]

REF_DATE = datetime(2024, 1, 1)          # for computing age

# ── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_csv(f):
    path = os.path.join(DATA_DIR, f)
    # chunked read for big datasets
    chunks = []
    for chunk in pd.read_csv(path, engine="python", on_bad_lines="skip", chunksize=50_000):
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


@st.cache_data(show_spinner=False)
def build_master_df():
    p      = load_csv("patients.csv")
    c      = load_csv("conditions.csv")
    o      = load_csv("observations.csv")
    e      = load_csv("encounters.csv")
    m      = load_csv("medications.csv")
    pr     = load_csv("procedures.csv")
    al     = load_csv("allergies.csv")
    im     = load_csv("immunizations.csv")
    ca     = load_csv("careplans.csv")
    im_st  = load_csv("imaging_studies.csv")
    dv     = load_csv("devices.csv")
    su     = load_csv("supplies.csv")

    # --- patients ---
    p = p.rename(columns={"Id": "patient_id"})
    p["birth_year"] = pd.to_datetime(p["BIRTHDATE"], errors="coerce").dt.year
    # FIX: age instead of birth_year
    p["age"] = REF_DATE.year - p["birth_year"]
    p["age"] = p["age"].clip(0, 120)
    p["is_deceased"] = p["DEATHDATE"].notna().astype(int)
    p["gender"] = LabelEncoder().fit_transform(p["GENDER"].fillna("Unknown"))
    demo_cols = ["patient_id", "birth_year", "age", "gender", "GENDER", "RACE",
                 "INCOME", "HEALTHCARE_EXPENSES", "is_deceased"]

    # --- conditions ---
    c = c.rename(columns={"PATIENT": "patient_id"})
    # FIX: temporal split on actual date, not year-median
    c["start_date"] = pd.to_datetime(c["START"], errors="coerce")
    c["year"] = c["start_date"].dt.year
    c = c[c["DESCRIPTION"].notna()].copy()

    def categorize(desc):
        desc = str(desc).lower()
        if any(x in desc for x in ["sinusitis","otitis","rhinitis","pharyngitis",
                                    "bronchitis","infection","viral","bacterial"]):
            return "Infection"
        if any(x in desc for x in ["seizure","epilepsy","migraine","neuropathy",
                                    "concussion","stroke"]):
            return "Neurological"
        if any(x in desc for x in ["fracture","sprain","laceration","injury",
                                    "whiplash","wound","burn"]):
            return "Injury"
        if any(x in desc for x in ["diabetes","hypertension","obesity","hyperlipidemia",
                                    "cholesterol","coronary","cardiac","heart"]):
            return "Cardiometabolic"
        if any(x in desc for x in ["anxiety","depression","stress","mental",
                                    "disorder","suicide"]):
            return "Mental Health"
        if any(x in desc for x in ["allergy","asthma","eczema","dermatitis"]):
            return "Allergy/Respiratory"
        if any(x in desc for x in ["employment","education","social","housing",
                                    "transport","income","review","finding"]):
            return None
        return "Other"

    c["category"] = c["DESCRIPTION"].apply(categorize)
    c = c[c["category"].notna() & (c["category"] != "Other")].copy()

    # --- observations: add min/max/count ---  FIX
    o = o.rename(columns={"PATIENT": "patient_id"})
    o["VALUE"] = pd.to_numeric(o["VALUE"], errors="coerce")
    obs = o.groupby("patient_id")["VALUE"].agg(
        obs_mean="mean", obs_std="std",
        obs_min="min", obs_max="max", obs_count="count"
    ).reset_index().fillna(0)

    # --- encounters ---
    e = e.rename(columns={"PATIENT": "patient_id"})
    enc = e.groupby("patient_id").agg(
        encounter_count=("Id","count"),
        total_claim_cost=("TOTAL_CLAIM_COST","sum"),
        avg_claim_cost=("TOTAL_CLAIM_COST","mean"),
    ).reset_index()

    # --- medications ---
    m = m.rename(columns={"PATIENT": "patient_id"})
    med = m.groupby("patient_id").agg(
        medication_count=("CODE","count"),
        medication_cost=("TOTALCOST","sum"),
    ).reset_index().fillna(0)

    # --- others ---
    def grp(df_, col_patient, col_code, out):
        df_ = df_.rename(columns={col_patient: "patient_id"})
        return df_.groupby("patient_id").agg(**{out: (col_code,"count")}).reset_index().fillna(0)

    pr = pr.rename(columns={"PATIENT": "patient_id"})
    proc = pr.groupby("patient_id").agg(
        procedure_count=("CODE","count"),
        procedure_cost=("BASE_COST","sum"),
    ).reset_index().fillna(0)

    allergy  = grp(al,    "PATIENT", "CODE", "allergy_count")
    immun    = grp(im,    "PATIENT", "CODE", "immunization_count")
    care     = grp(ca,    "PATIENT", "Id",   "careplan_count")
    imaging  = grp(im_st, "PATIENT", "Id",   "imaging_count")
    devices  = grp(dv,    "PATIENT", "CODE", "device_count")
    supplies = grp(su,    "PATIENT", "CODE", "supply_count")

    df = (c.merge(p[demo_cols],   on="patient_id", how="left")
           .merge(obs,            on="patient_id", how="left")
           .merge(enc,            on="patient_id", how="left")
           .merge(med,            on="patient_id", how="left")
           .merge(proc,           on="patient_id", how="left")
           .merge(allergy,        on="patient_id", how="left")
           .merge(immun,          on="patient_id", how="left")
           .merge(care,           on="patient_id", how="left")
           .merge(imaging,        on="patient_id", how="left")
           .merge(devices,        on="patient_id", how="left")
           .merge(supplies,       on="patient_id", how="left"))

    df = df.fillna(0)

    counts = df["category"].value_counts()
    valid  = counts[counts >= 10].index
    df     = df[df["category"].isin(valid)].copy()

    le = LabelEncoder()
    df["target"]      = le.fit_transform(df["category"])
    df["target_name"] = df["category"]
    df["latest_date"] = df["start_date"]         # FIX: keep actual date
    df["latest_year"] = df["year"]

    return df, le


# ── TEMPORAL SPLIT — FIX: by date quantile, not year median ───────────────────
def split_data(df):
    df = df.copy()
    df["latest_date"] = pd.to_datetime(df["latest_date"], errors="coerce")
    split_date = df["latest_date"].quantile(0.5)          # actual date median
    ds1 = df[df["latest_date"] <= split_date].copy()
    ds2 = df[df["latest_date"] > split_date].copy()
    return ds1, ds2, split_date


def prepare(df_):
    avail = [f for f in FEATURES if f in df_.columns]
    return df_[avail].values, df_["target"].values, avail


# ── METRICS ───────────────────────────────────────────────────────────────────
def get_metrics(model, X, y, class_names=None):
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    # FIX: add MCC and PR-AUC
    mcc = matthews_corrcoef(y, y_pred)
    try:
        yp = model.predict_proba(X)
        pr_auc_vals = []
        for i, cls in enumerate(model.classes_):
            if i >= yp.shape[1]:
                continue
            yb = (y == cls).astype(int)
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            pr_auc_vals.append(average_precision_score(yb, yp[:, i]))
        pr_auc = float(np.mean(pr_auc_vals)) if pr_auc_vals else 0.0
    except Exception:
        pr_auc = 0.0

    # per-class F1
    per_cls_f1 = f1_score(y, y_pred, average=None, zero_division=0)

    return {
        "Accuracy":  accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, average="weighted", zero_division=0),
        "Recall":    recall_score(y, y_pred, average="weighted", zero_division=0),
        "F1":        f1_score(y, y_pred, average="weighted", zero_division=0),
        "MCC":       mcc,
        "PR_AUC":    pr_auc,
        "CM":        cm,
        "per_cls_f1": per_cls_f1,
    }


# FIX: ROC — correct OvR, robust to missing proba ─────────────────────────────
def get_roc(model, X, y):
    try:
        probs = model.predict_proba(X)
    except Exception:
        return []
    results = []
    for idx, cls in enumerate(model.classes_):
        if idx >= probs.shape[1]:
            continue
        y_bin = (y == cls).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin, probs[:, idx])
        results.append((fpr, tpr, auc(fpr, tpr), f"class {cls}"))
    return results


# ── MAIN PIPELINE ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def run_pipeline():
    df, le = build_master_df()
    ds1, ds2, split_date = split_data(df)

    X1, y1, feat_cols = prepare(ds1)
    X2, y2, _         = prepare(ds2)

    X1_tr, X1_te, y1_tr, y1_te = train_test_split(X1, y1, test_size=0.2, random_state=42, stratify=y1)
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.2, random_state=42, stratify=y2)

    sc = StandardScaler()
    X1_tr_sc = sc.fit_transform(X1_tr)
    X1_te_sc = sc.transform(X1_te)
    X2_tr_sc = sc.transform(X2_tr)
    X2_te_sc = sc.transform(X2_te)

    # FIX: SVM guard — skip if > 500 k rows  ──────────────────────────────────
    svm_ok = len(X1_tr_sc) <= 500_000
    model_defs = {
        "DT":  DecisionTreeClassifier(max_depth=8, min_samples_leaf=2, random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(128,64), max_iter=500,
                             learning_rate_init=0.001, random_state=42),
    }
    if svm_ok:
        model_defs["SVM"] = SVC(probability=True, kernel="rbf", C=10,
                                gamma="scale", random_state=42)

    models = {}
    for k, v in model_defs.items():
        v.fit(X1_tr_sc, y1_tr)
        models[k] = v

    class_names = le.classes_

    base1 = {k: get_metrics(v, X1_te_sc, y1_te, class_names) for k, v in models.items()}
    base2 = {k: get_metrics(v, X2_te_sc, y2_te, class_names) for k, v in models.items()}

    # ── CONTINUAL LEARNING ── FIX: real partial_fit for MLP ──────────────────
    cont_models = {}

    cont_models["DT"] = DecisionTreeClassifier(max_depth=5, random_state=42)
    cont_models["DT"].fit(np.vstack([X1_tr_sc, X2_tr_sc]),
                         np.concatenate([y1_tr, y2_tr]))

    if svm_ok:
        cont_models["SVM"] = SVC(probability=True, random_state=42)
        cont_models["SVM"].fit(np.vstack([X1_tr_sc, X2_tr_sc]),
                              np.concatenate([y1_tr, y2_tr]))

    # FIX: true continual for MLP — partial_fit (SGD), not warm_start re-fit
    mlp_cont = MLPClassifier(hidden_layer_sizes=(128,64), max_iter=1,
                              warm_start=False, random_state=42,
                              learning_rate_init=0.001)
    all_classes = np.unique(np.concatenate([y1_tr, y2_tr]))
    # phase-1: train on DS1 via partial_fit
    batch = 256
    for start in range(0, len(X1_tr_sc), batch):
        mlp_cont.partial_fit(X1_tr_sc[start:start+batch],
                             y1_tr[start:start+batch],
                             classes=all_classes)
    # save DS1 accuracy snapshot for catastrophic-forgetting check
    cf_acc_before = accuracy_score(y1_te, mlp_cont.predict(X1_te_sc))
    # phase-2: fine-tune on DS2
    for start in range(0, len(X2_tr_sc), batch):
        mlp_cont.partial_fit(X2_tr_sc[start:start+batch],
                             y2_tr[start:start+batch])
    cf_acc_after = accuracy_score(y1_te, mlp_cont.predict(X1_te_sc))
    cont_models["MLP"] = mlp_cont

    cont2 = {k: get_metrics(v, X2_te_sc, y2_te, class_names) for k, v in cont_models.items()}

    # -- DT complexity curve --
    depth_range  = list(range(1, 11))
    dt_train_acc = []
    dt_test_acc  = []
    for d in depth_range:
        tmp = DecisionTreeClassifier(max_depth=d, random_state=42)
        tmp.fit(X1_tr_sc, y1_tr)
        dt_train_acc.append(accuracy_score(y1_tr, tmp.predict(X1_tr_sc)))
        dt_test_acc.append(accuracy_score(y1_te, tmp.predict(X1_te_sc)))

    dt_unscaled = DecisionTreeClassifier(max_depth=8, random_state=42)
    dt_unscaled.fit(X1_tr, y1_tr)
    unscaled_acc = accuracy_score(y1_te, dt_unscaled.predict(X1_te))

    # -- learning curves (DT) --
    lc_sizes, lc_train, lc_val = learning_curve(
        DecisionTreeClassifier(max_depth=8, random_state=42),
        X1_tr_sc, y1_tr, cv=3,
        train_sizes=np.linspace(0.1, 1.0, 8),
        scoring="accuracy", n_jobs=None
    )

    # -- MLP loss curve --
    mlp_loss = copy.deepcopy(models["MLP"]).loss_curve_ if hasattr(models["MLP"], "loss_curve_") else []

    return dict(
        df=df, ds1=ds1, ds2=ds2, split_date=split_date,
        models=models, cont_models=cont_models,
        base1=base1, base2=base2, cont2=cont2,
        X1_tr_sc=X1_tr_sc, y1_tr=y1_tr, X1_te_sc=X1_te_sc, y1_te=y1_te,
        X2_tr_sc=X2_tr_sc, y2_tr=y2_tr, X2_te_sc=X2_te_sc, y2_te=y2_te,
        sc=sc, le=le, feat_cols=feat_cols, class_names=class_names,
        depth_range=depth_range, dt_train_acc=dt_train_acc, dt_test_acc=dt_test_acc,
        unscaled_acc=unscaled_acc,
        lc_sizes=lc_sizes, lc_train=lc_train, lc_val=lc_val,
        mlp_loss=mlp_loss,
        cf_before=cf_acc_before, cf_after=cf_acc_after,
        svm_ok=svm_ok,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Clinical Dashboard")
    st.markdown("---")
    st.markdown("**BITS F464 — Assignment 2**")
    st.markdown("---")
    sidebar_model = st.selectbox("Default Model", ["DT","MLP","SVM"], key="sidebar_model")
    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "Multi-model clinical condition classifier with "
        "temporal split, continual learning, and drift analysis."
    )
    st.markdown("---")
    run_btn = st.button("🔄 Re-run Pipeline", use_container_width=True)

# ── LOAD ───────────────────────────────────────────────────────────────────────
st.title("🏥 Clinical Prediction Dashboard")
st.caption("BITS F464 Machine Learning – Assignment 2")

with st.spinner("Loading & training (cached after first run)…"):
    D = run_pipeline()

(df, ds1, ds2, split_date, models, cont_models,
 base1, base2, cont2,
 X1_tr_sc, y1_tr, X1_te_sc, y1_te,
 X2_tr_sc, y2_tr, X2_te_sc, y2_te,
 sc, le, feat_cols, class_names,
 depth_range, dt_train_acc, dt_test_acc, unscaled_acc,
 lc_sizes, lc_train, lc_val, mlp_loss,
 cf_before, cf_after, svm_ok) = (
    D["df"], D["ds1"], D["ds2"], D["split_date"],
    D["models"], D["cont_models"],
    D["base1"], D["base2"], D["cont2"],
    D["X1_tr_sc"], D["y1_tr"], D["X1_te_sc"], D["y1_te"],
    D["X2_tr_sc"], D["y2_tr"], D["X2_te_sc"], D["y2_te"],
    D["sc"], D["le"], D["feat_cols"], D["class_names"],
    D["depth_range"], D["dt_train_acc"], D["dt_test_acc"], D["unscaled_acc"],
    D["lc_sizes"], D["lc_train"], D["lc_val"], D["mlp_loss"],
    D["cf_before"], D["cf_after"], D["svm_ok"],
)

model_names = list(models.keys())

# ── TABS ────────────────────────────────────────────────────────────────────
tab_eda, tab_eval, tab_feat, tab_cl, tab_drift, tab_live = st.tabs([
    "📊 EDA", "📈 Model Evaluation", "🔬 Feature Analysis",
    "🔄 Continual Learning", "📡 Data Drift", "🎯 Live Predictor"
])


# ══════════════════════════════════════════════════════════════════════════════
#  EDA
# ══════════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.header("Exploratory Data Analysis")
    sd_str = split_date.strftime("%Y-%m-%d") if hasattr(split_date, "strftime") else str(split_date)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric(f"DS1 (≤ {sd_str})", f"{len(ds1):,}")
    c3.metric(f"DS2 (> {sd_str})", f"{len(ds2):,}")
    c4.metric("Classes", len(class_names))

    avail = [f for f in feat_cols if f in ds1.columns]

    st.subheader("Descriptive Statistics")
    tab_s1, tab_s2 = st.tabs(["Dataset 1", "Dataset 2"])
    with tab_s1:
        st.dataframe(ds1[avail].describe().round(3), use_container_width=True)
    with tab_s2:
        st.dataframe(ds2[avail].describe().round(3), use_container_width=True)

    st.subheader("Class Distribution")
    ca, cb = st.columns(2)
    for ax_col, subset, label in [(ca, ds1,"DS1"), (cb, ds2,"DS2")]:
        with ax_col:
            cts = subset["target_name"].value_counts().head(12)
            fig, ax = plt.subplots(figsize=(6,4))
            ax.barh(cts.index[::-1], cts.values[::-1], color=PALETTE[0])
            ax.set_title(label); ax.set_xlabel("Count")
            plt.tight_layout(); st.pyplot(fig); plt.close()

    st.subheader("Feature Distribution Comparison (DS1 vs DS2)")
    feat_sel = st.selectbox("Feature", avail, key="eda_feat")
    fig, ax = plt.subplots(figsize=(7,3))
    ax.hist(ds1[feat_sel].dropna(), bins=30, alpha=0.7, label="DS1", color=PALETTE[0])
    ax.hist(ds2[feat_sel].dropna(), bins=30, alpha=0.7, label="DS2", color=PALETTE[1])
    ax.set_title(feat_sel); ax.legend(); plt.tight_layout(); st.pyplot(fig); plt.close()

    st.subheader("Demographics")
    cd, ce = st.columns(2)
    with cd:
        fig, axes = plt.subplots(1,2,figsize=(6,3))
        for ax2, (sub, lbl) in zip(axes,[(ds1,"DS1"),(ds2,"DS2")]):
            gc = sub["GENDER"].value_counts()
            ax2.pie(gc.values, labels=gc.index, autopct="%1.1f%%",
                   colors=PALETTE[:len(gc)])
            ax2.set_title(lbl)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with ce:
        fig, ax = plt.subplots(figsize=(6,3))
        r1 = ds1["RACE"].value_counts().rename("DS1")
        r2 = ds2["RACE"].value_counts().rename("DS2")
        rdf = pd.concat([r1,r2],axis=1).fillna(0)
        rdf.plot(kind="bar", ax=ax, color=PALETTE[:2])
        ax.set_title("Race Distribution"); plt.xticks(rotation=45, ha="right")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # FIX: age column (not birth_year)
    if "age" in ds1.columns:
        st.subheader("Age Distribution")
        fig, ax = plt.subplots(figsize=(7,3))
        ax.hist(ds1["age"].clip(0,100), bins=25, alpha=0.7, label="DS1", color=PALETTE[2])
        ax.hist(ds2["age"].clip(0,100), bins=25, alpha=0.7, label="DS2", color=PALETTE[3])
        ax.set_xlabel("Age (years)"); ax.set_title("Patient Age"); ax.legend()
        plt.tight_layout(); st.pyplot(fig); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
with tab_eval:
    st.header("Model Evaluation")

    model_sel = st.selectbox("Model", model_names, key="eval_sel")
    m = models[model_sel]

    # ── Summary table with MCC + PR-AUC ──────────────────────────────────────
    st.subheader("Summary – All Models")
    rows = []
    for name in model_names:
        rows.append({
            "Model": name,
            "DS1 Acc": round(base1[name]["Accuracy"],3),
            "DS1 F1":  round(base1[name]["F1"],3),
            "DS1 MCC": round(base1[name]["MCC"],3),
            "DS1 PR-AUC": round(base1[name]["PR_AUC"],3),
            "DS2 Acc": round(base2[name]["Accuracy"],3),
            "DS2 F1":  round(base2[name]["F1"],3),
            "DS2 MCC": round(base2[name]["MCC"],3),
            "DS2 PR-AUC": round(base2[name]["PR_AUC"],3),
        })
    summary_df = pd.DataFrame(rows)
    st.dataframe(summary_df, use_container_width=True)

    # ── Download metrics button ───────────────────────────────────────────────
    csv_buf = summary_df.to_csv(index=False).encode()
    st.download_button("⬇️ Download Metrics CSV", csv_buf,
                       "metrics_summary.csv", "text/csv")

    st.divider()

    # ── Per-selected model metrics ────────────────────────────────────────────
    st.subheader(f"Metrics — {model_sel}")
    for ds_label, bm in [("DS1", base1[model_sel]), ("DS2", base2[model_sel])]:
        st.markdown(f"**{ds_label}**")
        mc1,mc2,mc3,mc4,mc5,mc6 = st.columns(6)
        mc1.metric("Accuracy",  round(bm["Accuracy"],3))
        mc2.metric("Precision", round(bm["Precision"],3))
        mc3.metric("Recall",    round(bm["Recall"],3))
        mc4.metric("F1",        round(bm["F1"],3))
        mc5.metric("MCC",       round(bm["MCC"],3))
        mc6.metric("PR-AUC",    round(bm["PR_AUC"],3))

    st.divider()

    # ── Confusion matrices — FIX: labelled axes ───────────────────────────────
    st.subheader("Confusion Matrices")
    cm1_col, cm2_col = st.columns(2)
    for col, bm, lbl in [(cm1_col, base1[model_sel],"DS1"),
                          (cm2_col, base2[model_sel],"DS2")]:
        with col:
            cm_arr = bm["CM"]
            n = cm_arr.shape[0]
            tick_labels = class_names[:n] if n <= len(class_names) else [str(i) for i in range(n)]
            fig, ax = plt.subplots(figsize=(5,4))
            sns.heatmap(cm_arr, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=tick_labels, yticklabels=tick_labels,
                        linewidths=0.4, linecolor="#30363d")
            ax.set_title(f"{model_sel} – {lbl}")
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            plt.xticks(rotation=45, ha="right", fontsize=7)
            plt.yticks(fontsize=7)
            plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Per-class F1 heatmap ──────────────────────────────────────────────────
    st.subheader("Per-Class F1 Heatmap")
    f1_data = {}
    for name in model_names:
        pcf = base1[name]["per_cls_f1"]
        n   = min(len(pcf), len(class_names))
        f1_data[name] = {class_names[i]: round(pcf[i],3) for i in range(n)}
    f1_df = pd.DataFrame(f1_data).T.fillna(0)
    fig, ax = plt.subplots(figsize=(max(6, len(f1_df.columns)*1.2), 3))
    sns.heatmap(f1_df, annot=True, fmt=".2f", cmap="YlGn", ax=ax,
                linewidths=0.4, linecolor="#30363d",
                vmin=0, vmax=1)
    ax.set_title("Per-Class F1 (DS1)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── ROC curves — FIX: uses correct model variable ─────────────────────────
    st.subheader("ROC Curves")
    r1c, r2c = st.columns(2)
    for col, X, y, lbl in [(r1c, X1_te_sc, y1_te,"DS1"),
                            (r2c, X2_te_sc, y2_te,"DS2")]:
        with col:
            roc_data = get_roc(m, X, y)
            fig, ax = plt.subplots(figsize=(5,4))
            if roc_data:
                for i,(fpr,tpr,roc_auc,lbl2) in enumerate(roc_data[:8]):
                    ax.plot(fpr, tpr, label=f"{lbl2} ({roc_auc:.2f})",
                            color=PALETTE[i % len(PALETTE)], lw=1.5)
                ax.plot([0,1],[0,1],"--", color="#555", lw=1)
            else:
                ax.text(0.5,0.5,"No ROC (model lacks proba)",
                        ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{model_sel} ROC – {lbl}")
            ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
            ax.legend(fontsize=6); plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── All-model bar comparison ───────────────────────────────────────────────
    st.subheader("All-Model Comparison")
    metric_keys = ["Accuracy","Precision","Recall","F1","MCC"]
    x = np.arange(len(metric_keys)); width = 0.25
    fig, axes = plt.subplots(1,2,figsize=(14,4))
    for ax2,(ds_m,ds_lbl) in zip(axes,[(base1,"DS1"),(base2,"DS2")]):
        for i,name in enumerate(model_names):
            vals = [ds_m[name][k] for k in metric_keys]
            ax2.bar(x + i*width, vals, width, label=name, color=PALETTE[i])
        ax2.set_xticks(x + width*(len(model_names)-1)/2)
        ax2.set_xticklabels(metric_keys); ax2.set_ylim(0,1.1)
        ax2.set_title(f"Model Comparison – {ds_lbl}"); ax2.legend()
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Bias-variance ─────────────────────────────────────────────────────────
    st.subheader("Bias–Variance (Train vs Test)")
    fig, axes = plt.subplots(1, len(model_names), figsize=(4*len(model_names),4))
    if len(model_names)==1: axes=[axes]
    for ax2, name in zip(axes, model_names):
        tr_a = accuracy_score(y1_tr, models[name].predict(X1_tr_sc))
        te_a = accuracy_score(y1_te, models[name].predict(X1_te_sc))
        ax2.bar(["Train","Test"],[tr_a,te_a], color=PALETTE[:2])
        ax2.set_ylim(0,1.1); ax2.set_title(name); ax2.set_ylabel("Accuracy")
    plt.suptitle("Train vs Test Accuracy (DS1)"); plt.tight_layout()
    st.pyplot(fig); plt.close()

    # ── DT complexity ─────────────────────────────────────────────────────────
    st.subheader("DT Complexity (max_depth)")
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(depth_range, dt_train_acc, "o-", label="Train", color=PALETTE[0])
    ax.plot(depth_range, dt_test_acc,  "o-", label="Test",  color=PALETTE[1])
    ax.set_xlabel("max_depth"); ax.set_ylabel("Accuracy")
    ax.set_title("DT Complexity vs Accuracy"); ax.legend()
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Learning curves ───────────────────────────────────────────────────────
    st.subheader("Learning Curves (DT, DS1, 3-fold CV)")
    fig, ax = plt.subplots(figsize=(7,4))
    tr_mean = lc_train.mean(1); tr_std = lc_train.std(1)
    va_mean = lc_val.mean(1);   va_std = lc_val.std(1)
    ax.plot(lc_sizes, tr_mean, "o-", label="Train", color=PALETTE[0])
    ax.fill_between(lc_sizes, tr_mean-tr_std, tr_mean+tr_std, alpha=0.2, color=PALETTE[0])
    ax.plot(lc_sizes, va_mean, "o-", label="CV Val", color=PALETTE[1])
    ax.fill_between(lc_sizes, va_mean-va_std, va_mean+va_std, alpha=0.2, color=PALETTE[1])
    ax.set_xlabel("Training samples"); ax.set_ylabel("Accuracy")
    ax.set_title("Learning Curves"); ax.legend()
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── MLP loss curve ────────────────────────────────────────────────────────
    if mlp_loss:
        st.subheader("MLP Loss Curve (DS1 Training)")
        fig, ax = plt.subplots(figsize=(7,3))
        ax.plot(mlp_loss, color=PALETTE[2], lw=1.5)
        ax.set_xlabel("Iteration"); ax.set_ylabel("Loss")
        ax.set_title("MLP Training Loss"); plt.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Feature representation ────────────────────────────────────────────────
    st.divider()
    st.subheader("Feature Representation Analysis")
    fr1, fr2 = st.columns(2)
    fr1.metric("Accuracy (Standardized)", round(base1["DT"]["Accuracy"],3))
    fr2.metric("Accuracy (Raw/Unscaled)",  round(unscaled_acc,3))


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab_feat:
    st.header("Feature Analysis")

    avail_f = feat_cols

    # DT importances
    st.subheader("Decision Tree – Feature Importance")
    dt_imp = models["DT"].feature_importances_
    n_f = min(len(dt_imp), len(avail_f))
    fig, ax = plt.subplots(figsize=(8,4))
    idx = np.argsort(dt_imp[:n_f])[::-1]
    ax.bar(np.array(avail_f[:n_f])[idx], dt_imp[:n_f][idx], color=PALETTE[0])
    plt.xticks(rotation=45, ha="right", fontsize=8); ax.set_title("DT Feature Importances")
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # MLP weights
    st.subheader("MLP – First-Layer Weight Magnitudes")
    mlp_w = np.abs(models["MLP"].coefs_[0]).mean(axis=1)
    n_m   = min(len(mlp_w), len(avail_f))
    fig, ax = plt.subplots(figsize=(8,4))
    idx = np.argsort(mlp_w[:n_m])[::-1]
    ax.bar(np.array(avail_f[:n_m])[idx], mlp_w[:n_m][idx], color=PALETTE[2])
    plt.xticks(rotation=45, ha="right", fontsize=8); ax.set_title("MLP Avg Abs Input Weights")
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # SVM perm importance (guarded)
    if "SVM" in models and svm_ok:
        st.subheader("SVM – Permutation Importance (DS1 Test)")
        with st.spinner("Computing permutation importance…"):
            perm = permutation_importance(models["SVM"], X1_te_sc, y1_te,
                                          n_repeats=5, random_state=42, scoring="accuracy")
        n_p = min(len(perm.importances_mean), len(avail_f))
        fig, ax = plt.subplots(figsize=(8,4))
        idx = np.argsort(perm.importances_mean[:n_p])[::-1]
        ax.bar(np.array(avail_f[:n_p])[idx], perm.importances_mean[:n_p][idx],
               yerr=perm.importances_std[:n_p][idx], color=PALETTE[1])
        plt.xticks(rotation=45, ha="right", fontsize=8)
        ax.set_title("SVM Permutation Importance"); plt.tight_layout()
        st.pyplot(fig); plt.close()

    # Correlation heatmap
    st.subheader("Feature Correlation Heatmap")
    feat_df = df[avail_f].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    fig, ax = plt.subplots(figsize=(max(10, len(feat_df.columns)), max(8, len(feat_df.columns)-2)))
    sns.heatmap(feat_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                annot_kws={"size":7}, linewidths=0.4, linecolor="#1e2530")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    ax.set_title("Feature Correlation Matrix"); plt.tight_layout()
    st.pyplot(fig); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  CONTINUAL LEARNING
# ══════════════════════════════════════════════════════════════════════════════
with tab_cl:
    st.header("Continual Learning")
    st.info(
        "**DT/SVM**: retrained on DS1+DS2 combined. "
        "**MLP**: true incremental learning via `partial_fit` — DS1 then DS2 — "
        "preserving weights between phases (no warm_start re-init bug)."
    )

    cl_sel = st.selectbox("Model", [k for k in cont_models], key="cl_sel")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Base Acc (DS2)",       round(base2[cl_sel]["Accuracy"],3))
    m2.metric("Continual Acc (DS2)",  round(cont2[cl_sel]["Accuracy"],3),
              delta=round(cont2[cl_sel]["Accuracy"]-base2[cl_sel]["Accuracy"],3))
    m3.metric("Base F1 (DS2)",        round(base2[cl_sel]["F1"],3))
    m4.metric("Continual F1 (DS2)",   round(cont2[cl_sel]["F1"],3),
              delta=round(cont2[cl_sel]["F1"]-base2[cl_sel]["F1"],3))

    # Continual CM with labels
    st.subheader("Confusion Matrix – Continual on DS2")
    cm_arr = cont2[cl_sel]["CM"]
    n = cm_arr.shape[0]
    tick_labels = class_names[:n] if n <= len(class_names) else [str(i) for i in range(n)]
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm_arr, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=tick_labels, yticklabels=tick_labels,
                linewidths=0.4, linecolor="#30363d")
    ax.set_title(f"{cl_sel} (Continual) – DS2"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.xticks(rotation=45, ha="right", fontsize=8); plt.tight_layout()
    st.pyplot(fig); plt.close()

    # Base vs Continual bar
    st.subheader("Base vs Continual – All Models")
    names = list(cont_models.keys())
    x = np.arange(len(names)); width = 0.35
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    for ax2, metric in zip(axes,["Accuracy","F1"]):
        before = [base2[n][metric] for n in names]
        after  = [cont2[n][metric] for n in names]
        ax2.bar(x-width/2, before, width, label="Base",      color=PALETTE[0])
        ax2.bar(x+width/2, after,  width, label="Continual", color=PALETTE[1])
        ax2.set_xticks(x); ax2.set_xticklabels(names)
        ax2.set_ylim(0,1.1); ax2.set_title(f"{metric} – Base vs Continual (DS2)"); ax2.legend()
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # Catastrophic forgetting check
    st.subheader("⚠️ Catastrophic Forgetting Check (MLP)")
    delta_cf = cf_after - cf_before
    ff1, ff2, ff3 = st.columns(3)
    ff1.metric("DS1 Acc before DS2 fine-tune", round(cf_before,3))
    ff2.metric("DS1 Acc after DS2 fine-tune",  round(cf_after,3))
    ff3.metric("Δ (forgetting)", round(delta_cf,3),
               delta=round(delta_cf,3))
    if delta_cf < -0.05:
        st.warning("Significant catastrophic forgetting detected (>5% drop on DS1 after DS2 training).")
    else:
        st.success("No significant catastrophic forgetting detected.")


# ══════════════════════════════════════════════════════════════════════════════
#  DATA DRIFT
# ══════════════════════════════════════════════════════════════════════════════
with tab_drift:
    st.header("📡 Data Drift Analysis")
    st.write("Compare feature distributions DS1 → DS2 to detect covariate shift.")

    avail_d = [f for f in feat_cols if f in ds1.columns and f in ds2.columns]

    # KS statistic per feature
    from scipy import stats as scipy_stats
    drift_rows = []
    for f in avail_d:
        s1 = ds1[f].dropna().astype(float)
        s2 = ds2[f].dropna().astype(float)
        if len(s1) < 2 or len(s2) < 2:
            continue
        ks, pval = scipy_stats.ks_2samp(s1, s2)
        drift_rows.append({"Feature": f, "KS Stat": round(ks,4), "p-value": round(pval,4),
                           "Drift": "🔴 YES" if pval < 0.05 else "🟢 NO"})
    drift_df = pd.DataFrame(drift_rows).sort_values("KS Stat", ascending=False)
    st.dataframe(drift_df, use_container_width=True)

    # Visual: top drifted features
    top_drift = drift_df[drift_df["Drift"]=="🔴 YES"]["Feature"].head(6).tolist()
    if top_drift:
        st.subheader("Top Drifted Feature Distributions")
        cols = st.columns(min(3, len(top_drift)))
        for i, f in enumerate(top_drift):
            with cols[i % 3]:
                fig, ax = plt.subplots(figsize=(4,3))
                ax.hist(ds1[f].dropna(), bins=20, alpha=0.7, label="DS1", color=PALETTE[0], density=True)
                ax.hist(ds2[f].dropna(), bins=20, alpha=0.7, label="DS2", color=PALETTE[1], density=True)
                ax.set_title(f, fontsize=9); ax.legend(fontsize=7)
                plt.tight_layout(); st.pyplot(fig); plt.close()
    else:
        st.success("No significant drift detected across features.")

    # Class prior shift
    st.subheader("Class Prior Shift (DS1 vs DS2)")
    p1 = ds1["target_name"].value_counts(normalize=True).rename("DS1")
    p2 = ds2["target_name"].value_counts(normalize=True).rename("DS2")
    prior_df = pd.concat([p1,p2],axis=1).fillna(0)
    fig, ax = plt.subplots(figsize=(8,4))
    prior_df.plot(kind="bar", ax=ax, color=PALETTE[:2])
    ax.set_title("Class Prior Proportions"); plt.xticks(rotation=45, ha="right")
    plt.tight_layout(); st.pyplot(fig); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  LIVE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
with tab_live:
    st.header("🎯 Live Patient Predictor")
    st.write("Enter patient features and get a real-time model prediction.")

    pred_model_sel = st.selectbox("Choose Model", model_names, key="live_model")
    pred_model     = models[pred_model_sel]

    st.markdown("#### Patient Features")
    input_vals = {}
    default_means = {f: float(df[f].mean()) if f in df.columns else 0.0 for f in feat_cols}

    # Layout: 3 cols
    n_cols = 3
    feat_chunks = [feat_cols[i:i+n_cols] for i in range(0, len(feat_cols), n_cols)]
    for chunk in feat_chunks:
        cols = st.columns(n_cols)
        for col, f in zip(cols, chunk):
            with col:
                mn = float(df[f].min()) if f in df.columns else 0.0
                mx = float(df[f].max()) if f in df.columns else 100.0
                mean_val = default_means[f]
                if f in ["gender","is_deceased"]:
                    input_vals[f] = float(st.selectbox(f, [0,1], key=f"live_{f}"))
                else:
                    input_vals[f] = st.number_input(
                        f, value=round(mean_val,2), key=f"live_{f}",
                        help=f"Range: {mn:.1f} – {mx:.1f}"
                    )

    if st.button("🔍 Predict", type="primary"):
        row = np.array([[input_vals.get(f, 0.0) for f in feat_cols]])
        row_sc = sc.transform(row)
        pred_class = pred_model.predict(row_sc)[0]
        pred_name  = le.inverse_transform([pred_class])[0]

        st.success(f"**Predicted Condition Class: {pred_name}**")

        if hasattr(pred_model, "predict_proba"):
            probs = pred_model.predict_proba(row_sc)[0]
            prob_df = pd.DataFrame({
                "Class": [le.inverse_transform([c])[0] for c in pred_model.classes_],
                "Probability": probs
            }).sort_values("Probability", ascending=False)
            fig, ax = plt.subplots(figsize=(7,3))
            ax.barh(prob_df["Class"].values[::-1], prob_df["Probability"].values[::-1],
                    color=PALETTE[0])
            ax.set_xlabel("Probability"); ax.set_title(f"{pred_model_sel} – Class Probabilities")
            ax.set_xlim(0,1); plt.tight_layout(); st.pyplot(fig); plt.close()
            st.dataframe(prob_df.reset_index(drop=True), use_container_width=True)
        else:
            st.info("This model does not support probability output.")