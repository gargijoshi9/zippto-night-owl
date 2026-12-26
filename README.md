# Zippto Night Owl

[Live dashboard](https://zippto-night-owl-gargijoshi.streamlit.app/) · [CFO memo and full report](reports/Zippto_Report.pdf) · [12 reproducible DuckDB queries](reports/Zippto.sql)

**Should Zippto expand midnight grocery delivery?** Restructure first. Over eight weeks, 29,343 night deliveries lost ₹6.32 lakh after overnight store costs. Only one of 16 stores covered those costs.

## Findings

| Question | Evidence | Decision |
|---|---|---|
| Can volume cover the shift? | ₹48.71 per order before store costs, ₹70.23 in allocated overhead | Prioritise stores close to break-even. |
| Should delivery be free? | Across 42,000 assigned customers, orders per user rose 14.85% but night variable contribution fell ₹12.48 per user. | Test targeted offers against paid delivery. |
| Is demand likely to close the gap? | The four-week projection averages 506 orders/day versus 756 required. | Monitor store-level costs before expanding. |

## Explore the dashboard

Start with Overview and select a city. In Economics, change one assumption at a time. Experiment compares randomised groups, while Customers distinguishes observed repeat purchases from causal effects. Forecast compares models. Data contains the cleaning audit and all 12 SQL answers.

## Reproduce the SQL answers independently

Use the original Zippto Night Owl v1.1 distribution. Extract the CSVs and cost sheet together in one directory. From the repository root, run the following in a fresh Python environment, replacing the example dataset path.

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

Expected checks include 316,981 deliveries, 3,702 duplicate rows removed and 102,224 raw UTC timestamps. In the answer tables, true means night and false means day.

## Scope and limitations

- History covers 3 August–22 November 2026. Post-launch starts 28 September. Night is midnight to before 04:00 IST.
- Refunds reduce net GMV on the original order. Contribution follows the supplied cost formula. All enabled store-nights incur a fixed cost, including empty shifts.
- The experiment includes non-buyers. Its estimated incremental effect overlaps with the operating result and must never be added to that loss.
- The simulator holds demand fixed when changing fees. The forecast uses short historical data and seven-day validation windows.
- An AI-generated explanation initially described weekly lift as monotonically decreasing. Checking the weekly series revealed increases in weeks 4 and 6. The analysis distinguishes a declining trend from proof of a novelty effect.
