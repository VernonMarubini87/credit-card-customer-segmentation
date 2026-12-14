# 💳 Credit Card Customer Segmentation

Groups 8,950 credit card customers into four segments based on 12 months of card behaviour, and recommends a marketing action for each. It comes with a Streamlit app for exploring the segments and assigning new customers to one.

**Live demo:** [Open the app](https://credit-card-customer-segmentation-ryvcjxlrak624f7nwpbp3g.streamlit.app/)

## Business problem

The bank's marketing team sends every cardholder the same campaigns. To target offers, they need to know **which customers behave alike** and **what each group should be offered**.

## The four segments

| Segment | Share | Who they are | Recommended action |
|---|---|---|---|
| 🛍️ **Active shoppers** | 25% | Spend the most and buy almost every month. Rarely take cash; use about a fifth of their limit | **Reward and grow:** cashback or points, a premium-card upgrade, and limit increases for reliable payers |
| 🔁 **Heavy revolvers** | 17% | Highest balances. Buy *and* take cash; about 60% of limit used; rarely pay in full | **Manage value and risk:** balance-transfer or consolidation offers, steer spending from cash to purchases, monitor arrears |
| 💵 **Cash-advance users** | 28% | Hardly buy with the card. Use it for cash; about 60% of limit used | **Shift behaviour:** a 0% purchase promotion, and a personal-loan cross-sell as a cheaper alternative to cash advances |
| 🌱 **Light users** | 31% | Low balances, small purchases and the lowest limits. Often pay in full | **Activate:** spend-and-get offers, instalment deals and low-cost digital nudges |

![How the segments differ](reports/figures/segment_profiles.png)

## Method

1. **Cleaning:** missing minimum payments (313) and credit limit (1) are filled with the median. 8 impossible cash-advance frequencies above 100% are capped at 1.
2. **Log transform and scaling:** spending is heavily skewed. The top 1% of customers spend many times more than the median, and without a log transform those few accounts would dominate the clustering.
3. **K-Means with 4 segments**, chosen as follows:
   - **No clear statistical winner:** there's no sharp elbow, and silhouette scores are modest for every option (0.19–0.26). 4 scores 0.21, slightly below 5 to 7 (about 0.23). Card behaviour is a continuum, not sharply separated groups.
   - **Very stable:** different random starts give almost identical segments (adjusted Rand index 0.99).
   - **Most actionable:** four clearly different behaviours, each with its own campaign. With 5, the light users split into two groups that would most likely get the same offer.
4. **Naming:** each cluster is named from its median behaviour, and the names are assigned by rules in the code, not by hand.

<p float="left">
  <img src="reports/figures/choosing_k.png" width="62%" />
  <img src="reports/figures/segments_pca.png" width="34%" />
</p>

## The app

- **Segments:** size, behaviour and recommended action for each segment.
- **Score a customer:** start from a typical customer, change their behaviour and see which segment they fall into.
- **Score a file:** upload a CSV of customers and download it with each customer's segment and action added.

## Project structure

```
├── app.py                         # Streamlit app
├── segmentation.py                # cleaning, choosing k, clustering, profiles, charts
├── customer_segmentation.ipynb    # walkthrough: data quality, choosing k, segments, actions
├── model.joblib                   # fitted pipeline (log → scale → K-Means) + segment names
├── reports/
│   ├── segment_profiles.csv       # median behaviour per segment
│   ├── metrics.json               # silhouette by k, stability, segment sizes
│   └── figures/
├── requirements.txt               # app only
└── requirements-dev.txt           # full analysis
```

## Run it locally

1. Download the [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) from Kaggle and save it as `data/Marketing_data.csv`.
2. Run:

```bash
pip install -r requirements-dev.txt
python segmentation.py     # refits the model and regenerates reports/
streamlit run app.py       # the app only needs model.joblib and reports/
```

## Next steps

- Test one campaign per segment against a control group to measure the real uplift.
- Re-segment every quarter and track how customers move between segments, for example light users becoming active shoppers.

## Tech stack

Python · pandas · scikit-learn (K-Means, PCA, Pipeline) · matplotlib · Streamlit

## Author

**Vernon Marubini**: Data Analyst & Data Scientist · [Portfolio](https://vernonmarubini87.github.io) · [LinkedIn](https://www.linkedin.com/in/vernon-marubini-04321a20/)
