import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import export_text

FEATURES = ["PM2.5", "PM10", "NO2", "SO2", "CO"]
CLASS_ORDER = ["good", "moderate", "poor", "very poor"]

SLIDER_BOUNDS = {
    "PM2.5": (0.0, 300.0, 1.0),
    "PM10": (0.0, 2000.0, 5.0),
    "NO2": (0.0, 200.0, 1.0),
    "SO2": (0.0, 250.0, 1.0),
    "CO": (0.0, 7000.0, 25.0),
}

PRESETS = {
    "Clean Day": (18.0, 29.0, 11.0, 7.0, 300.0),
    "Moderate City": (70.0, 125.0, 29.0, 28.0, 780.0),
    "Poor Haze": (97.0, 175.0, 40.0, 37.0, 1000.0),
    "Severe Smog": (145.0, 235.0, 62.0, 58.0, 1550.0),
}

CATEGORY_ADVICE = {
    "good": ("success", "Air quality is satisfactory with minimal health risk."),
    "moderate": ("info", "Acceptable air quality; sensitive groups should limit prolonged outdoor exertion."),
    "poor": ("warning", "Unhealthy air quality; reduce outdoor exposure and tighten emission checks."),
    "very poor": ("error", "Severe health risk; issue public health advisory and enforce pollution controls."),
}

st.set_page_config(page_title="AQI Category Classifier", page_icon="🌿", layout="centered")
st.title("AQI Category Classifier")
st.caption("City Pollution Board Dashboard — Supervised Decision Tree Classification")


@st.cache_resource
def load_model():
    return joblib.load("aqi_tree_model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv("aqi_daily_readings.csv")


def apply_preset(name):
    for feat, val in zip(FEATURES, PRESETS[name]):
        st.session_state[feat] = val
    st.toast(f"Loaded '{name}' pollutant profile")


def trace_decision_path(model, sample_df):
    tree = model.tree_
    node_indicator = model.decision_path(sample_df)
    node_ids = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]
    row = sample_df.iloc[0]
    rules = []
    for node_id in node_ids[:-1]:
        feat = FEATURES[tree.feature[node_id]]
        thresh = tree.threshold[node_id]
        op = "<=" if row[feat] <= thresh else ">"
        rules.append(f"`{feat}` ({row[feat]:.1f}) {op} {thresh:.2f}")
    return rules


for feat, val in zip(FEATURES, PRESETS["Moderate City"]):
    if feat not in st.session_state:
        st.session_state[feat] = val

model = load_model()
df = load_data()
good_baseline = df[df["category"] == "good"][FEATURES].mean()

predict_tab, about_tab = st.tabs(["Predict", "About Data"])

with predict_tab:
    st.markdown("**Quick Sample Profiles** (click to load):")
    preset_cols = st.columns(4)
    for col, preset_name in zip(preset_cols, PRESETS):
        col.button(
            preset_name,
            use_container_width=True,
            on_click=apply_preset,
            args=(preset_name,),
        )

    with st.container(border=True):
        st.subheader("Adjust Pollutant Readings (µg/m³)")
        c1, c2 = st.columns(2)
        for idx, feat in enumerate(FEATURES):
            low, high, step = SLIDER_BOUNDS[feat]
            col = c1 if idx % 2 == 0 else c2
            col.slider(f"{feat} (µg/m³)", min_value=low, max_value=high, step=step, key=feat)

        classify_clicked = st.button("Classify Air Quality", type="primary", use_container_width=True)

    sample = pd.DataFrame([[st.session_state[f] for f in FEATURES]], columns=FEATURES)
    category = model.predict(sample)[0]
    probs = dict(zip(model.classes_, model.predict_proba(sample)[0]))
    status_fn, advice = CATEGORY_ADVICE[category]

    if classify_clicked:
        st.toast(f"Classified as {category.upper()} ({probs[category] * 100:.1f}% confidence)")
        if category == "good":
            st.balloons()

    with st.container(border=True):
        getattr(st, status_fn)(f"**Predicted Category: {category.upper()}** — {advice}")
        st.write(f"**Confidence:** {probs[category] * 100:.1f}%")
        st.write("**Decision Path:** " + " → ".join(trace_decision_path(model, sample)))

        metric_cols = st.columns(5)
        for col, feat in zip(metric_cols, FEATURES):
            val = st.session_state[feat]
            delta = val - good_baseline[feat]
            col.metric(feat, f"{val:.1f}", f"{delta:+.1f} vs good", delta_color="inverse")

        st.markdown("**Class Probability Breakdown**")
        prob_df = pd.DataFrame(
            {"Probability (%)": [round(probs[c] * 100, 1) for c in CLASS_ORDER]},
            index=CLASS_ORDER,
        )
        st.bar_chart(prob_df, height=200)

with about_tab:
    X = df[FEATURES]
    y = df["category"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Daily Readings", len(df))
    m2.metric("Features", len(FEATURES))
    m3.metric("Categories", len(CLASS_ORDER))
    m4.metric("Test Accuracy", f"{acc * 100:.2f}%")

    with st.container(border=True):
        st.markdown("**Interactive Pollutant Comparison by Category**")
        selected_feat = st.selectbox("Choose pollutant to inspect:", FEATURES, index=0)
        cat_means = (
            df.groupby("category")[selected_feat]
            .mean()
            .reindex(CLASS_ORDER)
            .round(2)
            .rename("Mean (µg/m³)")
        )
        st.bar_chart(cat_means, height=220)

    st.markdown("**Pollutant Ranges per Category (µg/m³)**")
    range_table = (
        df.groupby("category")[FEATURES]
        .agg(["min", "mean", "max"])
        .reindex(CLASS_ORDER)
        .round(2)
    )
    st.dataframe(range_table, use_container_width=True)

    st.markdown("**Explore Dataset Readings**")
    selected_cats = st.multiselect("Filter by category:", CLASS_ORDER, default=CLASS_ORDER)
    filtered = df[df["category"].isin(selected_cats)] if selected_cats else df
    st.dataframe(filtered, height=240, use_container_width=True)

    st.markdown("**Confusion Matrix (20% Stratified Test Split)**")
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual: {c}" for c in CLASS_ORDER],
        columns=[f"Pred: {c}" for c in CLASS_ORDER],
    )
    st.dataframe(cm_df, use_container_width=True)

    root_feat = FEATURES[model.tree_.feature[0]]
    root_thresh = model.tree_.threshold[0]
    st.markdown("**Which Pollutant the Tree Uses First and Why**")
    st.info(
        f"The tree splits first on **{root_feat} <= {root_thresh:.2f} µg/m³** "
        f"(Gini importance: **{model.feature_importances_[0]:.3f}**). "
        f"`PM2.5` cleanly separates `good` days from polluted days with the highest reduction in "
        f"Gini impurity, while `PM10` and `CO` refine borderline `poor` vs `very poor` days deeper in the tree."
    )

    with st.expander("View Full Decision Tree Rules"):
        st.code(export_text(model, feature_names=FEATURES), language="text")
