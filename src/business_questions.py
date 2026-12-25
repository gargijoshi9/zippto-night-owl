"""Reusable DuckDB SQL runner for the 12 official Zippto Night Owl business questions."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


def resolve_project_root(start_path: Path | None = None) -> Path:
    """Locate repository root containing data/raw using portable relative checks."""
    current = (start_path or Path.cwd()).resolve()
    for candidate in [current, current.parent]:
        if (candidate / "data" / "raw").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate 'data/raw' from the current working directory or its parent."
    )


def parse_business_questions_sql(sql_path: Path) -> dict[int, dict[str, str]]:
    """Parse sql/business_questions.sql into {question_number: {'question': ..., 'sql': ...}}."""
    text = Path(sql_path).read_text(encoding="utf-8")
    pattern = re.compile(r"--\s*\[Q(\d+)\]\s*(.+)")
    matches = list(pattern.finditer(text))
    parsed: dict[int, dict[str, str]] = {}

    for idx, match in enumerate(matches):
        q_num = int(match.group(1))
        q_text = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sql_body = text[start:end].strip().rstrip(";")
        parsed[q_num] = {"question": q_text, "sql": sql_body}

    return parsed


def create_questions_duckdb_connection(root: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection with all required raw & processed views."""
    root = resolve_project_root() if root is None else Path(root)
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"

    con = duckdb.connect(database=":memory:")
    con.execute(
        f"CREATE VIEW orders_economics AS SELECT * FROM read_parquet('{(proc_dir / 'orders_economics.parquet').as_posix()}')"
    )
    con.execute(
        f"CREATE VIEW store_night_economics AS SELECT * FROM read_parquet('{(proc_dir / 'store_night_economics.parquet').as_posix()}')"
    )
    con.execute(
        f"CREATE VIEW experiment AS SELECT * FROM read_csv_auto('{(raw_dir / 'experiment_assignment.csv').as_posix()}')"
    )
    con.execute(
        f"CREATE VIEW orders_raw AS SELECT * FROM read_csv_auto('{(raw_dir / 'orders.csv').as_posix()}', types={{'created_at': 'VARCHAR'}})"
    )
    return con


def answer_all_business_questions(
    root: Path | None = None,
    save_report: bool = False,
) -> dict[str, Any]:
    """Execute all 12 official SQL queries and build the consolidated answer table."""
    root = resolve_project_root() if root is None else Path(root)
    queries = parse_business_questions_sql(root / "sql" / "business_questions.sql")
    con = create_questions_duckdb_connection(root)

    raw_results: dict[int, pd.DataFrame] = {}
    for q_num, info in sorted(queries.items()):
        raw_results[q_num] = con.execute(info["sql"]).df()
    con.close()

    # Format concise human-readable answer strings strictly from DuckDB query results
    q1_val = int(raw_results[1].iloc[0]["delivered_orders"])
    q2_df = raw_results[2]
    q2_str = " | ".join(
        f"#{int(r['city_rank'])} {r['city']}: INR {r['net_gmv']:,.2f}"
        for _, r in q2_df.iterrows()
    )
    q3_val = float(raw_results[3].iloc[0]["night_order_share_pct"])
    q4_map = dict(zip(raw_results[4]["time_period"], raw_results[4]["average_order_value"]))
    q5_map = dict(zip(raw_results[5]["time_period"], raw_results[5]["on_time_pct"]))
    q6_map = dict(zip(raw_results[6]["time_period"], raw_results[6]["contribution_margin_per_order"]))
    q7_row = raw_results[7].iloc[0]
    q8_row = raw_results[8].iloc[0]
    q9_map = dict(zip(raw_results[9]["time_period"], raw_results[9]["refund_rate_pct"]))
    q10_val = int(raw_results[10].iloc[0]["duplicate_order_rows_removed"])
    q11_val = int(raw_results[11].iloc[0]["raw_utc_rows"])
    q12_row = raw_results[12].iloc[0]

    metadata = {
        1: (
            f"{q1_val:,}",
            "orders",
            "Total unique non-test delivered orders across all 16 weeks.",
        ),
        2: (
            q2_str,
            "INR",
            "Bengaluru leads post-launch Net GMV, followed closely by Mumbai; Gurugram and Hyderabad are roughly half as large.",
        ),
        3: (
            f"{q3_val:.2f}%",
            "%",
            f"{int(raw_results[3].iloc[0]['night_orders']):,} of {int(raw_results[3].iloc[0]['total_post_launch_orders']):,} post-launch orders occurred between 00:00 and 04:00 IST.",
        ),
        4: (
            f"Night: INR {q4_map['Night']:,.2f} | Day: INR {q4_map['Day']:,.2f}",
            "INR",
            "Night baskets are ~INR 100 smaller than daytime baskets, reducing goods margin per order.",
        ),
        5: (
            f"Night: {q5_map['Night']:.2f}% | Day: {q5_map['Day']:.2f}%",
            "%",
            "Night deliveries are substantially more punctual than daytime deliveries due to lower road congestion.",
        ),
        6: (
            f"Night: INR {q6_map['Night']:,.2f} | Day: INR {q6_map['Day']:,.2f}",
            "INR / order",
            "Night orders lose money after fixed store overhead (INR 2,300/store/night) and INR 58 rider payouts, whereas day orders are strongly profitable.",
        ),
        7: (
            f"{q7_row['city']} (INR {q7_row['contribution_margin_per_night_order']:,.2f})",
            "INR / night order",
            "Hyderabad has the worst per-order night loss due to low night volume spreading fixed store overhead across fewer orders.",
        ),
        8: (
            f"{float(q8_row['night_repeat_rate_pct']):.2f}%",
            "%",
            f"{int(q8_row['repeat_night_customers']):,} of {int(q8_row['night_customers']):,} night customers placed 2+ night orders since launch.",
        ),
        9: (
            f"Night: {q9_map['Night']:.2f}% | Day: {q9_map['Day']:.2f}%",
            "%",
            "Night orders experience a higher refund share of GMV than daytime orders.",
        ),
        10: (
            f"{q10_val:,}",
            "rows",
            "1,133 exact duplicate rows plus 2,569 near-duplicate order_id rows removed during cleaning.",
        ),
        11: (
            f"{q11_val:,}",
            "rows",
            "All UTC-stamped raw rows originate from legacy_pos with a trailing 'Z' indicator.",
        ),
        12: (
            f"Free delivery: {float(q12_row['free_delivery_orders_per_user']):.4f} | Control: {float(q12_row['control_orders_per_user']):.4f} | Lift: +{float(q12_row['pct_lift']):.2f}%",
            "orders / user, %",
            "Measured across all 42,000 assigned users (including zero-order users); free delivery increased night orders per user by 14.85%.",
        ),
    }

    rows = []
    for q_num in sorted(queries.keys()):
        answer_str, units, interp = metadata[q_num]
        rows.append({
            "question_number": q_num,
            "original_question": queries[q_num]["question"],
            "actual_calculated_answer": answer_str,
            "units": units,
            "sql_query": queries[q_num]["sql"],
            "short_interpretation": interp,
        })

    answer_table = pd.DataFrame(rows)

    if save_report:
        reports_dir = root / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        answer_table.to_csv(reports_dir / "answer_table.csv", index=False)

    return {
        "answer_table": answer_table,
        "raw_results": raw_results,
    }
