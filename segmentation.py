"""Credit card customer segmentation: data prep, clustering and segment profiles.

Run:  python segmentation.py   (expects data/Marketing_data.csv)
Outputs:
  model.joblib                 pipeline (log transform + scaling + K-Means) used by app.py
  reports/segment_profiles.csv median behaviour of each segment
  reports/metrics.json         cluster-quality scores used to choose the number of segments
  reports/figures/*.png        charts used in the README
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
N_SEGMENTS = 4
DATA = Path("data/Marketing_data.csv")
FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "BALANCE", "BALANCE_FREQUENCY", "PURCHASES", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES",
    "CASH_ADVANCE", "PURCHASES_FREQUENCY", "ONEOFF_PURCHASES_FREQUENCY", "PURCHASES_INSTALLMENTS_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY", "CASH_ADVANCE_TRX", "PURCHASES_TRX", "CREDIT_LIMIT", "PAYMENTS",
    "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT", "TENURE",
]

# Names and actions are assigned by inspecting each cluster's profile (see the notebook).
SEGMENTS = {
    "Active shoppers": {
        "who": "Spend the most and buy almost every month, mostly with one-off purchases. Rarely take cash advances and use about a fifth of their limit.",
        "action": "Reward and grow: cashback or points on purchases, a premium-card upgrade and credit-limit increases for those who pay reliably.",
    },
    "Heavy revolvers": {
        "who": "Highest balances. They both buy and take cash advances, use about 60% of their limit and almost never pay in full.",
        "action": "Most profitable but highest risk: offer balance-transfer or consolidation deals, steer spending from cash to purchases, and monitor arrears closely.",
    },
    "Cash-advance users": {
        "who": "Hardly ever buy with the card. They use it to draw cash and run about 60% of their limit.",
        "action": "Shift behaviour: a 0% purchase promotion to build card spend, a personal-loan cross-sell as a cheaper alternative to cash advances, and risk monitoring.",
    },
    "Light users": {
        "who": "Low balances, small purchases about every other month and the lowest credit limits. Along with active shoppers, the most likely to pay in full.",
        "action": "Activate: spend-and-get offers, instalment deals on bigger purchases and digital nudges. Keep acquisition costs low.",
    },
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    # A frequency can't exceed 1 (8 rows do): treat as data-entry errors and cap at 1.
    df["CASH_ADVANCE_FREQUENCY"] = df["CASH_ADVANCE_FREQUENCY"].clip(upper=1)
    # 313 customers have no minimum-payment record and 1 has no credit limit: use the median.
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
    return df


def make_pipeline(k: int = N_SEGMENTS) -> Pipeline:
    # Spending data is heavily right-skewed (a few customers spend 50x the median).
    # A log transform stops those few from dominating the distances K-Means relies on.
    return Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=SEED)),
        ]
    )


def name_clusters(profile: pd.DataFrame) -> dict:
    """Map raw cluster ids to business names using their median behaviour."""
    names = {}
    remaining = profile.copy()
    cash = remaining.loc[remaining["PURCHASES"] < 50].index  # barely buy
    names[cash[0]] = "Cash-advance users"
    remaining = remaining.drop(cash[0])
    revolver = remaining["CASH_ADVANCE"].idxmax()
    names[revolver] = "Heavy revolvers"
    remaining = remaining.drop(revolver)
    names[remaining["PURCHASES"].idxmax()] = "Active shoppers"
    names[remaining["PURCHASES"].idxmin()] = "Light users"
    return names


def main() -> None:
    df = load_data()
    X = df[FEATURES]
    Z = make_pipeline()[:-1].fit_transform(X)

    # 1. Choosing the number of segments: elbow, silhouette and stability across random starts.
    ks = range(2, 11)
    inertia, silhouette = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        inertia.append(km.inertia_)
        silhouette.append(silhouette_score(Z, km.labels_, sample_size=4000, random_state=0))
    runs = [KMeans(n_clusters=N_SEGMENTS, n_init=10, random_state=s).fit_predict(Z) for s in range(5)]
    stability = float(np.mean([adjusted_rand_score(runs[0], r) for r in runs[1:]]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(list(ks), inertia, "o-", color="#2b8a7e")
    axes[0].set_title("Elbow: within-cluster distance")
    axes[1].plot(list(ks), silhouette, "o-", color="#d9822b")
    axes[1].set_title("Silhouette score (higher = better separated)")
    for ax in axes:
        ax.axvline(N_SEGMENTS, color="grey", ls="--", lw=1)
        ax.set_xlabel("Number of segments")
    fig.tight_layout()
    fig.savefig(FIG / "choosing_k.png", dpi=120)
    plt.close(fig)

    # 2. Final model
    pipe = make_pipeline().fit(X)
    raw = pipe.predict(X)
    df["UTILISATION"] = df["BALANCE"] / df["CREDIT_LIMIT"]
    cols = FEATURES + ["UTILISATION"]
    raw_profile = df.groupby(raw)[cols].median()
    names = name_clusters(raw_profile)
    df["Segment"] = pd.Series(raw).map(names)

    order = list(SEGMENTS)
    profile = df.groupby("Segment")[cols].median().loc[order]
    profile.insert(0, "Customers", df["Segment"].value_counts().loc[order])
    profile.insert(1, "Share", (profile["Customers"] / len(df)).round(3))
    profile.round(2).to_csv("reports/segment_profiles.csv")

    joblib.dump({"pipeline": pipe, "names": names, "features": FEATURES, "segments": SEGMENTS}, "model.joblib")
    metrics = {
        "customers": len(df),
        "segments": N_SEGMENTS,
        "silhouette_by_k": {k: round(s, 3) for k, s in zip(ks, silhouette)},
        "stability_adjusted_rand_index": round(stability, 3),
        "segment_sizes": df["Segment"].value_counts().loc[order].to_dict(),
    }
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(profile.round(2).T.to_string())

    # 3. Charts
    colors = {"Active shoppers": "#2b8a7e", "Heavy revolvers": "#c0392b", "Cash-advance users": "#d9822b", "Light users": "#8c8c8c"}
    pcs = PCA(n_components=2, random_state=SEED).fit_transform(pipe[:-1].transform(X))
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for seg in order:
        m = (df["Segment"] == seg).to_numpy()
        ax.scatter(pcs[m, 0], pcs[m, 1], s=4, alpha=0.45, color=colors[seg], label=seg)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("Customer segments (PCA view of 17 behaviours)")
    ax.legend(markerscale=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "segments_pca.png", dpi=120)
    plt.close(fig)

    show = {
        "PURCHASES": "Purchases (12 months)",
        "CASH_ADVANCE": "Cash advances (12 months)",
        "BALANCE": "Balance",
        "PURCHASES_FREQUENCY": "Purchase frequency",
        "UTILISATION": "Credit utilisation",
        "PRC_FULL_PAYMENT": "Share of months paid in full",
    }
    means = df.groupby("Segment")[list(show)].mean().loc[order]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, (col, title) in zip(axes.ravel(), show.items()):
        means[col].plot.barh(ax=ax, color=[colors[s] for s in order])
        ax.set_title(title)
        ax.set_ylabel("")
        ax.invert_yaxis()
    fig.suptitle("How the segments differ (averages)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "segment_profiles.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
