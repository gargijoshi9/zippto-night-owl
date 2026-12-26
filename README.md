# Zippto Night Owl

[Live Dashboard](https://zippto-night-owl-gargijoshi.streamlit.app/) · [Executive Report (PDF)](reports/Zippto_Report.pdf) · [Reproducible DuckDB SQL](reports/Zippto.sql) · [12 Official Questions](docs/questions.md)

## Overview

Zippto launched midnight-to-4 AM grocery delivery across four cities (Bengaluru, Gurugram, Hyderabad, Mumbai) on **28 September 2026**, alongside a randomised free-delivery experiment covering **42,000 customers**. This project evaluates whether late-night delivery is financially sustainable, whether waiving delivery fees improves customer behaviour and contribution, and what four-week demand looks like under current unit economics.

## Key Findings

| Area | Evidence | Takeaway |
| --- | --- | --- |
| Night profitability | Over 8 post-launch weeks, **29,343** delivered night orders lost **₹6.32 L** (**−₹21.52/order**); only **1 of 16** night-enabled stores (`SBEN01`) earned positive contribution. | Restructure before expanding. |
| Cost structure | Variable contribution averages **₹48.71/order** before fixed costs vs. **₹70.23/order** in allocated overnight store overhead (**₹20,60,800** total). | Volume must clear store-level fixed costs. |
| Free-delivery experiment | Across **42,000** assigned users (`21,098` free delivery, `20,902` control), orders/user rose **+14.85%** while night variable contribution fell **−₹12.48/user** and combined Day + Night variable contribution fell **−₹7.47/user**. | Test targeted offers against paid delivery rather than blanket free delivery. |
| Customer retention | **8,968** post-launch night customers (**85.72%** repeat rate); daytime demand shows no statistically significant causal lift from free delivery. | Repeat usage alone does not offset per-order losses. |
| 4-week demand forecast | Projected **~506 orders/day** over 23 Nov–20 Dec 2026 vs. **~756 orders/day** required to break even. | Short-term organic growth alone does not close the gap. |

## Tech Stack

- **Data & SQL:** Python, Pandas, NumPy, DuckDB, PyArrow (Parquet)
- **Statistics & Forecasting:** SciPy, Statsmodels
- **Visualisation & App:** Plotly, Streamlit
- **Testing & Notebooks:** pytest, Jupyter

## Repository Structure

```text
zippto-night-owl/
├── app.py                         # Streamlit entrypoint
├── assets/
│   └── night_owl.png              # Shared brand mascot and favicon
├── data/
│   ├── processed/                 # Cleaned and modelled Parquet/CSV outputs
│   └── raw/                       # Config tracked (cost_sheet, rider costs, stores)
├── docs/
│   ├── README_dataset.md          # Original dataset notes
│   └── questions.md               # 12 official business questions & definitions
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_unit_economics.ipynb
│   ├── 04_business_questions.ipynb
│   ├── 05_experiment_analysis.ipynb
│   └── 06_customer_behaviour_and_forecast.ipynb
├── reports/
│   ├── Zippto.sql                 # Standalone DuckDB SQL script (Q1–Q12)
│   ├── Zippto_Report.pdf          # Executive memo and full report
│   └── answer_table.csv           # Structured Q1–Q12 answers
├── sql/
│   ├── business_questions.sql     # Reusable analytical SQL queries
│   └── unit_economics.sql         # Core unit economics SQL layer
├── src/
│   ├── business_questions.py
│   ├── customer_behaviour.py
│   ├── dashboard_pages.py
│   ├── dashboard_utils.py
│   ├── experiment_analysis.py
│   ├── forecasting.py
│   ├── preprocessing.py
│   ├── unit_economics.py
│   └── ui/                        # Theme, components, and landing page
└── tests/                         # Automated pytest suite (42 tests)
```

## Enhancements

- **Ask Night Owl (AI Data Assistant):** Floating owl assistant available on all dashboard pages. Uses the OpenRouter API (via the OpenAI-compatible Python SDK) for natural-language explanations while executing all numerical calculations deterministically in Python/SQL against verified datasets, with automatic fallback when no API key is configured. Never sends raw customer-level data to the LLM.
- **Store Strategy Decision Engine:** Added on the Economics page below Store Profitability. Evaluates all 16 night-enabled stores against fixed overhead and break-even demand using proposed decision-support rules (`Maintain`, `Optimise`, `Restructure`, `Review Operations`), with city/action filters, sorting, and expandable formulas.
- **Break-Even Sensitivity Heatmap:** Added directly below the What-If Simulator on the Economics page. Maps contribution across demand changes (`-20%` to `+50%`) and additional delivery fees (`₹0` to `₹25`), highlighting the baseline and break-even boundary.

## OpenRouter Configuration (Optional)

Ask Night Owl works out-of-the-box in verified local fallback mode without an API key. To enable OpenRouter-enhanced explanations:

- **Local (`.env` or shell):**
  ```bash
  export OPENROUTER_API_KEY="your_openrouter_api_key"
  export OPENROUTER_MODEL="openai/gpt-4o-mini"
  ```
- **Streamlit Community Cloud (`Settings → Secrets`):**
  ```toml
  OPENROUTER_API_KEY = "your_openrouter_api_key"
  OPENROUTER_MODEL = "openai/gpt-4o-mini"
  ```

## Installation & Running Locally

```bash
git clone https://github.com/gargijoshi9/zippto-night-owl.git
cd zippto-night-owl
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The repository includes the processed Parquet datasets and reference configuration files under `data/processed/` and `data/raw/`, so the dashboard runs immediately from a fresh clone without re-executing notebooks.

## Methodology

- **Time windows:** Pre-launch covers 3 Aug–27 Sep 2026; post-launch covers 28 Sep–22 Nov 2026. Night is `00:00` inclusive to `04:00` exclusive **IST** (`Asia/Kolkata`).
- **Data cleaning:** Deterministic deduplication removes **3,702** duplicate rows (**1,133** exact, **2,569** near-duplicate), converts **102,224** raw UTC-stamped rows to IST, standardises city aliases to canonical names, excludes test orders using `is_test`, excludes cancelled transactions, and attributes **10,005** refunds to their original delivered orders (final dataset: **316,981** delivered orders).
- **Unit economics:** Follows `data/raw/cost_sheet.json` exactly (`net_revenue = 0.22 × (GMV − discount) + delivery_fee`), subtracting hourly rider cost, packaging cost, and allocated fixed night store cost across all **896** expected store-nights (16 stores × 56 nights).
- **Experiment & behaviour:** Uses intention-to-treat (ITT) across all **42,000** assigned customers, keeping non-buyers in the denominator and retaining full floating-point precision until final display formatting.
- **Forecasting:** Evaluates lightweight time-series baselines using time-ordered rolling validation without future leakage over a 28-day horizon.

### Reproduce the 12 SQL Answers Independently

Extract the original Zippto Night Owl v1.1 dataset CSVs and `cost_sheet.json` into a single directory, then run from the repository root:

```bash
python -m pip install duckdb
python - /path/to/extracted/dataset <<'PY'
import os, pathlib, re, sys, duckdb
sql = pathlib.Path("reports/Zippto.sql").read_text()
os.chdir(sys.argv[1])
db = duckdb.connect()
setup, *queries = re.split(r"-- Q[0-9]+\n", sql)
db.execute(setup)
for number, query in enumerate(queries, 1):
    print(number, db.execute(query).fetchall())
PY
```

## Testing

Run the full automated validation suite (42 tests covering preprocessing, unit economics, SQL business questions, experiment statistics, forecasting, and dashboard rendering):

```bash
pytest -v tests/
```

## Limitations

- Historical data spans 16 weeks (8 weeks post-launch); forecasts carry uncertainty from a short baseline and 7-day rolling validation windows.
- The what-if simulator holds demand constant when testing delivery fee and cost changes.
- Experiment incremental impacts overlap with total operating results and should not be summed with the −₹6.32 L accounting loss.
- Dataset contains no traffic or weather features; causal claims for faster night delivery times are intentionally avoided.
- Non-significant daytime treatment effects indicate insufficient statistical evidence rather than proof of zero cannibalisation or halo effect.

## AI Usage & Review

AI assistance was used to accelerate code drafting, notebook structuring, and documentation checks. All calculations, SQL outputs, and narrative interpretations were verified against raw data and automated tests. During review, several AI-generated interpretations were identified and corrected—for example, weekly experiment lift does not decline monotonically (weeks 4 and 6 show temporary increases), and an intermediate 4-decimal rounding step in `customer_behaviour.py` that caused `-₹7.465029...` to display as `-₹7.46` instead of `-₹7.47` was fixed to preserve full precision.
