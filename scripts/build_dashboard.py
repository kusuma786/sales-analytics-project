"""
build_dashboard.py
--------------------
Builds a single self-contained HTML report (dashboard/index.html) that
embeds all charts (as base64) and key metrics. No server required —
just double-click and open in a browser.

Run from the project root, AFTER analysis.py and model.py:
    python3 scripts/build_dashboard.py
"""

import base64
import json
from pathlib import Path

OUT = Path("outputs")

def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode("utf-8")

summary = json.loads((OUT / "summary_metrics.json").read_text())
model_metrics = json.loads((OUT / "model_metrics.json").read_text())

charts = {
    "monthly": b64(OUT / "monthly_revenue_trend.png"),
    "category": b64(OUT / "revenue_by_category.png"),
    "region": b64(OUT / "revenue_by_region.png"),
    "weekday": b64(OUT / "revenue_by_weekday.png"),
    "segment": b64(OUT / "segment_distribution.png"),
    "corr": b64(OUT / "correlation_heatmap.png"),
    "pred_vs_actual": b64(OUT / "prediction_vs_actual.png"),
    "feat_imp": b64(OUT / "feature_importance.png"),
}

def money(v):
    return f"${v:,.0f}"

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Retail Sales — Performance Ledger</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

  :root {{
    --bg: #EFF1EC;
    --paper: #FBFBF9;
    --ink: #0F3B3C;
    --ink-soft: #4A5D5D;
    --accent: #C97A2B;
    --rule: #C9CDC3;
    --good: #2E7D5B;
  }}

  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: 'IBM Plex Sans', sans-serif;
    line-height: 1.5;
  }}

  .wrap {{ max-width: 980px; margin: 0 auto; padding: 48px 24px 96px; }}

  header {{ margin-bottom: 40px; border-bottom: 2px solid var(--ink); padding-bottom: 24px; }}
  .eyebrow {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin: 0 0 8px;
  }}
  h1 {{
    font-family: 'Fraunces', serif;
    font-weight: 600;
    font-size: 42px;
    margin: 0 0 6px;
    letter-spacing: -0.01em;
  }}
  .subtitle {{ color: var(--ink-soft); font-size: 15px; margin: 0; }}

  /* Ledger KPI strip */
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0;
    background: var(--paper);
    border: 1px solid var(--rule);
    margin-bottom: 48px;
  }}
  .kpi {{
    padding: 20px 18px;
    border-right: 1px dashed var(--rule);
    position: relative;
  }}
  .kpi:last-child {{ border-right: none; }}
  .kpi-label {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-soft);
    display: flex;
    justify-content: space-between;
  }}
  .kpi-value {{
    font-family: 'Fraunces', serif;
    font-size: 30px;
    font-weight: 600;
    margin-top: 6px;
    font-variant-numeric: tabular-nums;
  }}

  section {{ margin-bottom: 52px; }}
  .section-head {{
    display: flex;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 8px;
  }}
  .section-num {{
    font-family: 'IBM Plex Mono', monospace;
    color: var(--accent);
    font-size: 13px;
  }}
  h2 {{
    font-family: 'Fraunces', serif;
    font-weight: 600;
    font-size: 22px;
    margin: 0;
  }}

  .chart-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
  }}
  .chart-grid.full {{ grid-template-columns: 1fr; }}
  figure {{
    background: var(--paper);
    border: 1px solid var(--rule);
    margin: 0;
    padding: 14px;
  }}
  figure img {{ width: 100%; display: block; }}
  figcaption {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    color: var(--ink-soft);
    margin-top: 8px;
  }}

  .model-summary {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-bottom: 20px;
  }}
  .metric-card {{
    background: var(--paper);
    border: 1px solid var(--rule);
    border-left: 3px solid var(--good);
    padding: 16px 18px;
  }}
  .metric-card .k {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    text-transform: uppercase;
    color: var(--ink-soft);
    letter-spacing: 0.06em;
  }}
  .metric-card .v {{
    font-family: 'Fraunces', serif;
    font-size: 26px;
    font-weight: 600;
    margin-top: 4px;
  }}

  .note {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12.5px;
    color: var(--ink-soft);
    background: var(--paper);
    border: 1px dashed var(--rule);
    padding: 12px 16px;
  }}

  footer {{
    margin-top: 60px;
    border-top: 2px solid var(--ink);
    padding-top: 16px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    color: var(--ink-soft);
    display: flex;
    justify-content: space-between;
  }}

  @media (max-width: 720px) {{
    .kpi-strip {{ grid-template-columns: 1fr 1fr; }}
    .kpi:nth-child(2) {{ border-right: none; }}
    .chart-grid {{ grid-template-columns: 1fr; }}
    .model-summary {{ grid-template-columns: 1fr; }}
    h1 {{ font-size: 30px; }}
  }}
</style>
</head>
<body>
<div class="wrap">

  <header>
    <p class="eyebrow">Sales Analytics Project · Jan 2024 – Dec 2025</p>
    <h1>Retail Sales Performance Ledger</h1>
    <p class="subtitle">A full data-analysis walkthrough: cleaning → exploration → prediction, generated entirely in Python.</p>
  </header>

  <div class="kpi-strip">
    <div class="kpi">
      <div class="kpi-label"><span>Total Revenue</span><span>$</span></div>
      <div class="kpi-value">{money(summary['total_revenue'])}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label"><span>Transactions</span><span>#</span></div>
      <div class="kpi-value">{summary['total_transactions']:,}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label"><span>Avg Order Value</span><span>$</span></div>
      <div class="kpi-value">{money(summary['avg_order_value'])}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label"><span>Units Sold</span><span>#</span></div>
      <div class="kpi-value">{summary['total_units_sold']:,}</div>
    </div>
  </div>

  <section>
    <div class="section-head"><span class="section-num">01</span><h2>Revenue Over Time</h2></div>
    <div class="chart-grid full">
      <figure>
        <img src="data:image/png;base64,{charts['monthly']}" alt="Monthly revenue trend">
        <figcaption>Monthly revenue shows clear holiday-season seasonality (Nov–Dec).</figcaption>
      </figure>
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">02</span><h2>Where the Revenue Comes From</h2></div>
    <div class="chart-grid">
      <figure>
        <img src="data:image/png;base64,{charts['category']}" alt="Revenue by category">
        <figcaption>Top category: {summary['top_category']}</figcaption>
      </figure>
      <figure>
        <img src="data:image/png;base64,{charts['region']}" alt="Revenue by region">
        <figcaption>Top region: {summary['top_region']}</figcaption>
      </figure>
      <figure>
        <img src="data:image/png;base64,{charts['weekday']}" alt="Revenue by weekday">
        <figcaption>Weekends outperform weekdays.</figcaption>
      </figure>
      <figure>
        <img src="data:image/png;base64,{charts['segment']}" alt="Segment distribution">
        <figcaption>Regular customers drive transaction volume.</figcaption>
      </figure>
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">03</span><h2>Feature Relationships</h2></div>
    <div class="chart-grid full">
      <figure>
        <img src="data:image/png;base64,{charts['corr']}" alt="Correlation heatmap">
        <figcaption>Correlation matrix of numeric fields — guides which features matter for prediction.</figcaption>
      </figure>
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">04</span><h2>Predicting Sales with Machine Learning</h2></div>
    <p class="subtitle">A Random Forest Regressor trained to predict a transaction's sales amount from its attributes (units, price, discount, marketing spend, region, category, segment, channel).</p>
    <div class="model-summary">
      <div class="metric-card">
        <div class="k">Mean Absolute Error</div>
        <div class="v">${model_metrics['mae']}</div>
      </div>
      <div class="metric-card">
        <div class="k">RMSE</div>
        <div class="v">${model_metrics['rmse']}</div>
      </div>
      <div class="metric-card">
        <div class="k">R² Score</div>
        <div class="v">{model_metrics['r2']}</div>
      </div>
    </div>
    <div class="chart-grid">
      <figure>
        <img src="data:image/png;base64,{charts['pred_vs_actual']}" alt="Predicted vs actual">
        <figcaption>Predicted vs. actual sales amount on held-out test data.</figcaption>
      </figure>
      <figure>
        <img src="data:image/png;base64,{charts['feat_imp']}" alt="Feature importance">
        <figcaption>Which features the model relied on most.</figcaption>
      </figure>
    </div>
    <p class="note">Trained on {model_metrics['n_train']:,} transactions, tested on {model_metrics['n_test']:,}. Model saved to <code>models/sales_prediction_model.joblib</code> and reusable via <code>joblib.load()</code>.</p>
  </section>

  <footer>
    <span>sales_analytics_project</span>
    <span>generated with pandas · seaborn · scikit-learn</span>
  </footer>

</div>
</body>
</html>
"""

Path("dashboard/index.html").write_text(html, encoding="utf-8")
print("Dashboard built -> dashboard/index.html")
