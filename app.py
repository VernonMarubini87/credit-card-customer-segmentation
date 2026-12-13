"""Streamlit app: explore the credit card customer segments and assign new customers to one.

Run locally:  streamlit run app.py
"""
import io

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Customer Segments", page_icon="💳", layout="wide")


@st.cache_resource
def load():
    bundle = joblib.load("model.joblib")
    profiles = pd.read_csv("reports/segment_profiles.csv", index_col=0)
    return bundle, profiles


bundle, profiles = load()
pipe, names, FEATURES, SEGMENTS = bundle["pipeline"], bundle["names"], bundle["features"], bundle["segments"]
ICONS = {"Active shoppers": "🛍️", "Heavy revolvers": "🔁", "Cash-advance users": "💵", "Light users": "🌱"}

LABELS = {
    "BALANCE": "Balance",
    "PURCHASES": "Purchases (12 months)",
    "ONEOFF_PURCHASES": "One-off purchases",
    "INSTALLMENTS_PURCHASES": "Instalment purchases",
    "CASH_ADVANCE": "Cash advances (12 months)",
    "CREDIT_LIMIT": "Credit limit",
    "PAYMENTS": "Payments made",
    "MINIMUM_PAYMENTS": "Minimum payments",
    "PURCHASES_TRX": "Number of purchases",
    "CASH_ADVANCE_TRX": "Number of cash advances",
    "TENURE": "Months as a customer",
    "BALANCE_FREQUENCY": "How often the balance is updated (0–1)",
    "PURCHASES_FREQUENCY": "Purchase frequency (0–1)",
    "ONEOFF_PURCHASES_FREQUENCY": "One-off purchase frequency (0–1)",
    "PURCHASES_INSTALLMENTS_FREQUENCY": "Instalment purchase frequency (0–1)",
    "CASH_ADVANCE_FREQUENCY": "Cash advance frequency (0–1)",
    "PRC_FULL_PAYMENT": "Share of months paid in full (0–1)",
}
MAIN = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT", "PURCHASES_FREQUENCY", "PRC_FULL_PAYMENT"]


def assign(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(pipe.predict(frame[FEATURES]), index=frame.index).map(names)


st.title("💳 Credit Card Customer Segments")
st.write(
    "8,950 credit card customers grouped into four segments by how they use their card over 12 months, "
    "each with a recommended marketing action."
)

tab_overview, tab_score, tab_batch = st.tabs(["Segments", "Score a customer", "Score a file"])

with tab_overview:
    cols = st.columns(4)
    for col, seg in zip(cols, SEGMENTS):
        p = profiles.loc[seg]
        with col:
            st.subheader(f"{ICONS[seg]} {seg}")
            st.metric("Share of customers", f"{p['Share']:.0%}")
            st.caption(f"{int(p['Customers']):,} customers")
            st.write(SEGMENTS[seg]["who"])
            st.info(f"**Action:** {SEGMENTS[seg]['action']}")
    st.image("reports/figures/segment_profiles.png", use_container_width=True)
    with st.expander("Typical (median) customer in each segment"):
        show = profiles.drop(columns=["Customers", "Share"]).rename(columns={**LABELS, "UTILISATION": "Credit utilisation"})
        st.dataframe(show.T.style.format("{:,.2f}"), use_container_width=True)

with tab_score:
    start = st.selectbox("Start from a typical customer in", list(SEGMENTS), index=0)
    base = profiles.loc[start, FEATURES]
    values = {}
    c1, c2 = st.columns(2)
    for i, f in enumerate(MAIN):
        with (c1 if i % 2 == 0 else c2):
            is_share = "FREQUENCY" in f or f == "PRC_FULL_PAYMENT"
            values[f] = st.number_input(
                LABELS[f], min_value=0.0, max_value=1.0 if is_share else None,
                value=float(base[f]), step=0.05 if is_share else 100.0, key=f"{start}-{f}",
            )
    with st.expander("More behaviours (pre-filled with the typical customer's values)"):
        c3, c4 = st.columns(2)
        for i, f in enumerate([f for f in FEATURES if f not in MAIN]):
            with (c3 if i % 2 == 0 else c4):
                is_share = "FREQUENCY" in f
                values[f] = st.number_input(
                    LABELS[f], min_value=0.0, max_value=1.0 if is_share else None,
                    value=float(base[f]), step=0.05 if is_share else 1.0, key=f"{start}-{f}",
                )
    seg = assign(pd.DataFrame([values]))[0]
    st.success(f"### {ICONS[seg]} {seg}")
    st.write(SEGMENTS[seg]["who"])
    st.markdown(f"**Recommended action:** {SEGMENTS[seg]['action']}")

with tab_batch:
    st.write(
        "Upload a CSV with one row per customer and these columns: "
        + ", ".join(f"`{f}`" for f in FEATURES)
        + ". The app adds each customer's segment and recommended action."
    )
    template = profiles[FEATURES].reset_index(drop=True)
    st.download_button("Download a template (one typical customer per segment)", template.to_csv(index=False), "customers_template.csv")
    upload = st.file_uploader("Customer file", type="csv")
    if upload is not None:
        data = pd.read_csv(upload)
        missing = [f for f in FEATURES if f not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            data[FEATURES] = data[FEATURES].fillna(profiles[FEATURES].median())
            data["Segment"] = assign(data)
            data["Recommended action"] = data["Segment"].map(lambda s: SEGMENTS[s]["action"])
            st.bar_chart(data["Segment"].value_counts())
            st.dataframe(data, use_container_width=True)
            buf = io.StringIO()
            data.to_csv(buf, index=False)
            st.download_button("Download with segments", buf.getvalue(), "customers_with_segments.csv")

st.caption(
    "Method: log transform → scaling → K-Means (k = 4). Data: Credit Card Dataset for Clustering (Kaggle). "
    "[Code on GitHub](https://github.com/VernonMarubini87/bank_marketing_data_science_project)"
)
