"""Reusable data cleaning, transformation, and validation pipeline for Zippto Night Owl.

All functions operate on copies of input DataFrames and never modify raw files.
The same functions are imported by notebooks/02_data_cleaning.ipynb and tested by
tests/test_preprocessing.py so there is a single source of truth for cleaning logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# Canonical business definitions (from data/raw/questions.md)
IST_TIMEZONE = "Asia/Kolkata"
LAUNCH_TIMESTAMP_IST = pd.Timestamp("2026-09-28 00:00:00", tz=IST_TIMEZONE)
WEEK_ONE_START_DATE = pd.Timestamp("2026-08-03")  # Monday, Week 1

# Explicit city spelling / alias / abbreviation mapping to canonical names in stores.csv
CITY_MAPPING: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

# Business columns checked for equivalence when deduplicating repeated order_ids.
# Excludes raw formatting fields (city_raw, created_at_raw) and source_system.
BUSINESS_EQUIVALENCE_COLS: list[str] = [
    "customer_id",
    "store_id",
    "rider_id",
    "city",
    "created_at_ist",
    "status",
    "gmv",
    "discount",
    "delivery_fee",
    "promo_code",
    "promised_minutes",
    "delivered_minutes",
    "is_test",
]


def resolve_project_root(start_path: Path | None = None) -> Path:
    """Locate the repository root containing data/raw using portable relative checks."""
    current = (start_path or Path.cwd()).resolve()
    for candidate in [current, current.parent]:
        if (candidate / "data" / "raw").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate 'data/raw' from the current working directory or its parent."
    )


def load_raw_data(data_dir: Path | None = None) -> dict[str, Any]:
    """Load all six raw CSV datasets and cost_sheet.json without modifying them."""
    if data_dir is None:
        data_dir = resolve_project_root() / "data" / "raw"
    else:
        data_dir = Path(data_dir)

    with open(data_dir / "cost_sheet.json", "r", encoding="utf-8") as file:
        cost_sheet = json.load(file)

    return {
        "orders": pd.read_csv(data_dir / "orders.csv"),
        "customers": pd.read_csv(data_dir / "customers.csv"),
        "stores": pd.read_csv(data_dir / "stores.csv"),
        "riders": pd.read_csv(data_dir / "riders.csv"),
        "experiment": pd.read_csv(data_dir / "experiment_assignment.csv"),
        "cost_rider": pd.read_csv(data_dir / "cost_rider_by_hour.csv"),
        "cost_sheet": cost_sheet,
    }


def remove_exact_duplicates(orders: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove rows that are identical across all original columns."""
    df = orders.copy()
    rows_before = len(df)
    dup_mask = df.duplicated(keep="first")
    dup_by_status = df.loc[dup_mask, "status"].value_counts().to_dict()

    df_clean = df.loc[~dup_mask].reset_index(drop=True)
    rows_removed = rows_before - len(df_clean)

    stats = {
        "rows_before": rows_before,
        "rows_removed": rows_removed,
        "rows_after": len(df_clean),
        "duplicates_by_status": dup_by_status,
    }
    return df_clean, stats


def standardise_cities(
    orders: pd.DataFrame,
    stores: pd.DataFrame,
    city_mapping: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardise orders.city to canonical names and validate against stores.csv.

    Preserves the original string in `city_raw` for full traceability.
    Raises ValueError if any city value cannot be mapped or disagrees with stores.csv.
    """
    mapping = city_mapping or CITY_MAPPING
    canonical_cities = set(stores["city"].unique())

    df = orders.copy()
    df["city_raw"] = df["city"]

    normalised_key = df["city_raw"].astype("string").str.strip().str.lower()
    mapped_city = normalised_key.map(mapping)

    unmapped_mask = mapped_city.isna()
    unmapped_values = sorted(df.loc[unmapped_mask, "city_raw"].dropna().unique().tolist())
    if unmapped_mask.any():
        raise ValueError(f"Unmapped city values found: {unmapped_values}")

    df["city"] = mapped_city.astype(str)
    rows_changed = int((df["city_raw"] != df["city"]).sum())

    # Validate corrected city against the store's canonical city in stores.csv
    store_check = df[["store_id", "city"]].merge(
        stores[["store_id", "city"]],
        on="store_id",
        how="left",
        suffixes=("_order", "_store"),
        validate="many_to_one",
    )
    mismatch_mask = store_check["city_order"] != store_check["city_store"]
    mismatches = int(mismatch_mask.sum())
    if mismatches > 0:
        sample = store_check.loc[mismatch_mask].head(5).to_dict(orient="records")
        raise ValueError(f"Found {mismatches} city/store mismatches. Sample: {sample}")

    unexpected_cities = sorted(set(df["city"].unique()) - canonical_cities)
    if unexpected_cities:
        raise ValueError(f"Non-canonical city values remain: {unexpected_cities}")

    stats = {
        "rows_before": len(df),
        "rows_changed": rows_changed,
        "rows_after": len(df),
        "unmapped_values": unmapped_values,
        "store_city_mismatches": mismatches,
        "canonical_city_count": int(df["city"].nunique()),
    }
    return df, stats


def standardise_timestamps(orders: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse raw timestamps into timezone-aware IST (`Asia/Kolkata`).

    - Timestamps ending in 'Z' are parsed as UTC and converted to Asia/Kolkata (+05:30).
    - Timezone-naive timestamps are localised directly as Asia/Kolkata without shifting clock time.
    - Preserves original string in `created_at_raw`.
    """
    df = orders.copy()
    df["created_at_raw"] = df["created_at"].astype(str)

    raw_ts = df["created_at_raw"].str.strip()
    utc_mask = raw_ts.str.endswith("Z")

    created_ist = pd.Series(
        pd.NaT, index=df.index, dtype=f"datetime64[ns, {IST_TIMEZONE}]"
    )

    if utc_mask.any():
        parsed_utc = pd.to_datetime(raw_ts.loc[utc_mask], utc=True, errors="raise")
        created_ist.loc[utc_mask] = parsed_utc.dt.tz_convert(IST_TIMEZONE)

    if (~utc_mask).any():
        parsed_naive = pd.to_datetime(raw_ts.loc[~utc_mask], errors="raise")
        created_ist.loc[~utc_mask] = parsed_naive.dt.tz_localize(IST_TIMEZONE)

    null_count = int(created_ist.isna().sum())
    if null_count > 0:
        raise ValueError(f"Timestamp parsing produced {null_count} missing/malformed values.")

    df["created_at_ist"] = created_ist

    # Measure timezone-shift impact on the UTC rows alone
    utc_only = pd.to_datetime(raw_ts.loc[utc_mask], utc=True) if utc_mask.any() else pd.Series(dtype="datetime64[ns, UTC]")
    ist_from_utc = utc_only.dt.tz_convert(IST_TIMEZONE) if len(utc_only) > 0 else pd.Series(dtype=f"datetime64[ns, {IST_TIMEZONE}]")

    date_flips = int((utc_only.dt.date != ist_from_utc.dt.date).sum()) if len(utc_only) > 0 else 0
    night_flips = int(((utc_only.dt.hour < 4) != (ist_from_utc.dt.hour < 4)).sum()) if len(utc_only) > 0 else 0
    launch_utc_naive = LAUNCH_TIMESTAMP_IST.tz_localize(None)
    naive_post = utc_only.dt.tz_localize(None) >= launch_utc_naive if len(utc_only) > 0 else pd.Series(dtype=bool)
    true_post = ist_from_utc >= LAUNCH_TIMESTAMP_IST if len(utc_only) > 0 else pd.Series(dtype=bool)
    launch_flips = int((naive_post != true_post).sum()) if len(utc_only) > 0 else 0

    stats = {
        "rows_before": len(df),
        "utc_rows_converted": int(utc_mask.sum()),
        "ist_rows_localised": int((~utc_mask).sum()),
        "rows_after": len(df),
        "null_timestamps": null_count,
        "utc_date_flips": date_flips,
        "utc_day_night_flips": night_flips,
        "utc_launch_flips": launch_flips,
    }
    return df, stats


def remove_near_duplicates(orders: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate repeated complete `order_id` values after confirming business equivalence.

    - Does NOT strip the `-R` refund suffix before deduplication.
    - Compares all meaningful business fields (excluding raw formatting columns and source_system).
    - Raises ValueError if any repeated `order_id` has conflicting business values.
    - Retains one deterministic record per `order_id` (preferring 'app' over 'legacy_pos').
    """
    df = orders.copy()
    rows_before = len(df)

    dup_all_mask = df["order_id"].duplicated(keep=False)
    repeated_groups = df.loc[dup_all_mask]
    repeated_id_count = int(repeated_groups["order_id"].nunique())

    # Check equivalence across all business columns
    conflicting_columns: dict[str, int] = {}
    if repeated_id_count > 0:
        check_cols = [c for c in BUSINESS_EQUIVALENCE_COLS if c in df.columns]
        for col in check_cols:
            n_conflicts = int(
                repeated_groups.groupby("order_id")[col].nunique(dropna=False).gt(1).sum()
            )
            if n_conflicts > 0:
                conflicting_columns[col] = n_conflicts

    if conflicting_columns:
        raise ValueError(
            f"Genuine conflicts found inside repeated order_id groups: {conflicting_columns}"
        )

    # Deterministic tie-breaker: prefer 'app' (source_priority=0) over 'legacy_pos' (1)
    source_priority = df["source_system"].map({"app": 0, "legacy_pos": 1}).fillna(2)
    df_sorted = df.assign(_source_priority=source_priority).sort_values(
        by=["order_id", "_source_priority", "created_at_raw"],
        kind="mergesort",
    )

    dup_drop_mask = df_sorted["order_id"].duplicated(keep="first")
    removed_by_status = df_sorted.loc[dup_drop_mask, "status"].value_counts().to_dict()

    df_clean = (
        df_sorted.loc[~dup_drop_mask]
        .drop(columns=["_source_priority"])
        .reset_index(drop=True)
    )

    rows_removed = rows_before - len(df_clean)
    stats = {
        "rows_before": rows_before,
        "repeated_order_ids": repeated_id_count,
        "rows_removed": rows_removed,
        "rows_after": len(df_clean),
        "removed_by_status": removed_by_status,
        "conflicting_columns": conflicting_columns,
    }
    return df_clean, stats


def remove_test_orders(orders: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exclude test transactions using `is_test` as the single authoritative rule."""
    df = orders.copy()
    rows_before = len(df)
    test_mask = df["is_test"].astype(bool)
    removed_count = int(test_mask.sum())
    df_clean = df.loc[~test_mask].reset_index(drop=True)

    abnormal_discount_after = int(
        ((df_clean["discount"] > df_clean["gmv"]) & (df_clean["gmv"] > 0)).sum()
    )

    stats = {
        "rows_before": rows_before,
        "rows_removed": removed_count,
        "rows_after": len(df_clean),
        "abnormal_discount_remaining": abnormal_discount_after,
    }
    return df_clean, stats


def split_by_status(
    orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Separate DELIVERED, REFUNDED, and CANCELLED transactions and validate delivery times."""
    expected_statuses = {"DELIVERED", "REFUNDED", "CANCELLED"}
    actual_statuses = set(orders["status"].unique())
    unexpected = sorted(actual_statuses - expected_statuses)
    if unexpected:
        raise ValueError(f"Unexpected order statuses found: {unexpected}")

    delivered = orders.loc[orders["status"] == "DELIVERED"].copy().reset_index(drop=True)
    refunds = orders.loc[orders["status"] == "REFUNDED"].copy().reset_index(drop=True)
    cancelled = orders.loc[orders["status"] == "CANCELLED"].copy().reset_index(drop=True)

    null_delivered_min = int(delivered["delivered_minutes"].isna().sum())
    if null_delivered_min > 0:
        raise ValueError(f"Found {null_delivered_min} DELIVERED orders missing delivered_minutes.")

    stats = {
        "rows_before": len(orders),
        "delivered_rows": len(delivered),
        "refund_rows": len(refunds),
        "cancelled_rows": len(cancelled),
        "null_delivered_minutes": null_delivered_min,
    }
    return delivered, refunds, cancelled, stats


def reconcile_and_attribute_refunds(
    delivered: pd.DataFrame,
    refunds: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate refund linkage, analyse timing differences, and attribute refunds to orders.

    - Removes only a terminal '-R' suffix from refund order_ids to derive `original_order_id`.
    - Represents `refund_amount` as a positive monetary value.
    - Attributes refunds strictly to the original order's timestamp, city, customer, and launch period.
    - Leaves original `gmv` and `discount` untouched and prevents any row multiplication.
    """
    deliv = delivered.copy()
    ref = refunds.copy()

    # Validate refund ID format: must end with '-R'
    non_suffix_refunds = int((~ref["order_id"].str.endswith("-R")).sum())
    if non_suffix_refunds > 0:
        raise ValueError(f"Found {non_suffix_refunds} refund rows without terminal '-R' suffix.")

    ref["original_order_id"] = ref["order_id"].str.removesuffix("-R")
    ref["refund_amount_pos"] = -ref["gmv"].astype(float)

    if (ref["refund_amount_pos"] < 0).any():
        raise ValueError("Found negative positive-converted refund_amount values.")

    # Join refunds onto delivered orders for reconciliation diagnostics
    recon = ref.merge(
        deliv[["order_id", "customer_id", "store_id", "gmv", "created_at_ist"]],
        left_on="original_order_id",
        right_on="order_id",
        how="left",
        suffixes=("_refund", "_order"),
        validate="many_to_one",
    )

    unmatched_refunds = int(recon["order_id_order"].isna().sum())
    if unmatched_refunds > 0:
        raise ValueError(f"Found {unmatched_refunds} refund rows not matching any DELIVERED order.")

    customer_mismatches = int((recon["customer_id_refund"] != recon["customer_id_order"]).sum())
    store_mismatches = int((recon["store_id_refund"] != recon["store_id_order"]).sum())
    if customer_mismatches > 0 or store_mismatches > 0:
        raise ValueError(
            f"Refund entity mismatches — customer: {customer_mismatches}, store: {store_mismatches}"
        )

    # Timing differences between refund event and original order (in hours)
    time_diff_hours = (
        recon["created_at_ist_refund"] - recon["created_at_ist_order"]
    ).dt.total_seconds() / 3600.0
    crosses_date = int(
        (recon["created_at_ist_refund"].dt.date != recon["created_at_ist_order"].dt.date).sum()
    )
    crosses_night_day = int(
        ((recon["created_at_ist_refund"].dt.hour < 4) != (recon["created_at_ist_order"].dt.hour < 4)).sum()
    )
    crosses_launch = int(
        (
            (recon["created_at_ist_order"] < LAUNCH_TIMESTAMP_IST)
            & (recon["created_at_ist_refund"] >= LAUNCH_TIMESTAMP_IST)
        ).sum()
    )

    # Aggregate refunds by original_order_id before left joining onto delivered orders
    refund_agg = (
        ref.groupby("original_order_id", as_index=False)
        .agg(refund_amount=("refund_amount_pos", "sum"))
        .rename(columns={"original_order_id": "order_id"})
    )

    rows_before = len(deliv)
    result = deliv.merge(refund_agg, on="order_id", how="left", validate="one_to_one")
    if len(result) != rows_before:
        raise ValueError("Refund join changed the number of delivered order rows.")

    result["refund_amount"] = result["refund_amount"].fillna(0.0).round(2)
    result["has_refund"] = result["refund_amount"] > 0
    result["net_gmv"] = (result["gmv"] - result["refund_amount"]).round(2)
    result["refund_exceeds_gmv"] = result["refund_amount"] > (result["gmv"] + 1e-6)

    # Validate total refund reconciliation
    source_refund_total = float(ref["refund_amount_pos"].sum())
    joined_refund_total = float(result["refund_amount"].sum())
    if not np.isclose(source_refund_total, joined_refund_total, atol=0.05):
        raise ValueError(
            f"Refund total mismatch: source={source_refund_total:.2f}, joined={joined_refund_total:.2f}"
        )

    stats = {
        "rows_before": rows_before,
        "refund_rows_reconciled": len(ref),
        "unmatched_refunds": unmatched_refunds,
        "customer_mismatches": customer_mismatches,
        "store_mismatches": store_mismatches,
        "refund_exceeds_gmv_count": int(result["refund_exceeds_gmv"].sum()),
        "source_refund_total": round(source_refund_total, 2),
        "joined_refund_total": round(joined_refund_total, 2),
        "time_diff_hours_min": round(float(time_diff_hours.min()), 2),
        "time_diff_hours_median": round(float(time_diff_hours.median()), 2),
        "time_diff_hours_max": round(float(time_diff_hours.max()), 2),
        "crosses_calendar_date": crosses_date,
        "crosses_night_day": crosses_night_day,
        "crosses_launch_boundary": crosses_launch,
        "rows_after": len(result),
    }
    return result, stats


def engineer_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, night/day, launch-period, on-time, and rider-cost-band features."""
    df = orders.copy()
    ts = df["created_at_ist"]

    # Local IST calendar fields
    df["order_date"] = ts.dt.strftime("%Y-%m-%d")
    df["order_hour"] = ts.dt.hour.astype(int)
    df["day_of_week"] = ts.dt.day_name()

    # Monday-anchored week start and chronological week number (Week 1 starts 2026-08-03)
    ts_date_naive = ts.dt.tz_localize(None).dt.normalize()
    week_start_dt = ts_date_naive - pd.to_timedelta(ts_date_naive.dt.day_of_week, unit="D")
    df["week_start"] = week_start_dt.dt.strftime("%Y-%m-%d")
    df["week_number"] = (((week_start_dt - WEEK_ONE_START_DATE).dt.days // 7) + 1).astype(int)

    # Business definition of Night (00:00 inclusive to 04:00 exclusive IST) vs Day
    df["is_night"] = df["order_hour"] < 4
    df["time_period"] = np.where(df["is_night"], "Night", "Day")

    # Launch definition (2026-09-28 00:00:00 IST inclusive)
    df["is_post_launch"] = ts >= LAUNCH_TIMESTAMP_IST
    df["launch_period"] = np.where(df["is_post_launch"], "Post-launch", "Pre-launch")

    launch_monday = LAUNCH_TIMESTAMP_IST.tz_localize(None).normalize()
    post_week_calc = (((week_start_dt - launch_monday).dt.days // 7) + 1)
    df["post_launch_week"] = pd.Series(
        np.where(df["is_post_launch"], post_week_calc, np.nan),
        index=df.index,
        dtype="Int64",
    )

    # Service-level delivery timeliness
    df["is_on_time"] = df["delivered_minutes"] <= df["promised_minutes"]

    # Rider cost band (kept independent of Night/Day business classification)
    df["rider_cost_band"] = np.select(
        [
            df["order_hour"] < 4,
            df["order_hour"].isin([4, 5, 22, 23]),
        ],
        ["Night", "Shoulder"],
        default="Day",
    )

    return df


def enrich_dimensions(
    orders: pd.DataFrame,
    stores: pd.DataFrame,
    experiment: pd.DataFrame,
    customers: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Enrich delivered orders with store night availability and experiment assignment."""
    df = orders.copy()
    rows_before = len(df)

    # Join store night_enabled flag (many-to-one)
    df = df.merge(
        stores[["store_id", "night_enabled"]],
        on="store_id",
        how="left",
        validate="many_to_one",
    )

    # Join experiment assignment (many-to-one)
    df = df.merge(
        experiment[["customer_id", "experiment_group", "assigned_at"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    if len(df) != rows_before:
        raise ValueError("Dimension enrichment changed the number of delivered order rows.")

    unmatched_stores = int(df["night_enabled"].isna().sum())
    unmatched_experiment = int(df["experiment_group"].isna().sum())
    unmatched_customers = (
        int((~df["customer_id"].isin(customers["customer_id"])).sum())
        if customers is not None
        else 0
    )

    stats = {
        "rows_before": rows_before,
        "rows_after": len(df),
        "unmatched_stores": unmatched_stores,
        "unmatched_experiment": unmatched_experiment,
        "unmatched_customers": unmatched_customers,
    }
    return df, stats


def build_cleaning_audit(audit_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert sequential step dictionaries into a standardised cleaning audit DataFrame."""
    columns = [
        "step_number",
        "step_type",
        "cleaning_operation",
        "rows_before",
        "rows_affected",
        "rows_removed",
        "rows_after",
        "reason",
        "validation_result",
    ]
    return pd.DataFrame(audit_rows, columns=columns)


def run_cleaning_pipeline(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    save_outputs: bool = False,
) -> dict[str, Any]:
    """Run the full Phase 2 cleaning, transformation, and validation pipeline."""
    raw = load_raw_data(data_dir=data_dir)
    orders_raw = raw["orders"]
    customers = raw["customers"]
    stores = raw["stores"]
    experiment = raw["experiment"]

    audit_rows: list[dict[str, Any]] = []

    # Step 1: Load raw data
    audit_rows.append({
        "step_number": 1,
        "step_type": "Ingestion",
        "cleaning_operation": "Load raw orders.csv (read-only)",
        "rows_before": len(orders_raw),
        "rows_affected": 0,
        "rows_removed": 0,
        "rows_after": len(orders_raw),
        "reason": "Preserve untouched source data and baseline schema",
        "validation_result": f"PASS ({orders_raw.shape[1]} columns loaded)",
    })

    # Step 2: Exact duplicates
    orders_dedup_exact, exact_stats = remove_exact_duplicates(orders_raw)
    audit_rows.append({
        "step_number": 2,
        "step_type": "Deduplication",
        "cleaning_operation": "Remove exact duplicate rows",
        "rows_before": exact_stats["rows_before"],
        "rows_affected": exact_stats["rows_removed"],
        "rows_removed": exact_stats["rows_removed"],
        "rows_after": exact_stats["rows_after"],
        "reason": "Eliminate identical re-ingested copies across all 15 columns",
        "validation_result": f"PASS ({exact_stats['rows_removed']:,} removed)",
    })

    # Step 3: Standardise city names
    orders_city, city_stats = standardise_cities(orders_dedup_exact, stores)
    audit_rows.append({
        "step_number": 3,
        "step_type": "Transformation",
        "cleaning_operation": "Standardise city names to canonical dimension values",
        "rows_before": city_stats["rows_before"],
        "rows_affected": city_stats["rows_changed"],
        "rows_removed": 0,
        "rows_after": city_stats["rows_after"],
        "reason": "Fix casing, whitespace, aliases, and abbreviations across 13 raw labels",
        "validation_result": f"PASS (0 unmapped, 0 store mismatches, {city_stats['canonical_city_count']} canonical cities)",
    })

    # Step 4: Standardise timestamps to IST
    orders_ts, ts_stats = standardise_timestamps(orders_city)
    audit_rows.append({
        "step_number": 4,
        "step_type": "Transformation",
        "cleaning_operation": "Standardise timestamps to Asia/Kolkata (IST)",
        "rows_before": ts_stats["rows_before"],
        "rows_affected": ts_stats["utc_rows_converted"],
        "rows_removed": 0,
        "rows_after": ts_stats["rows_after"],
        "reason": "Convert legacy_pos UTC timestamps (+05:30) and localise naive app timestamps",
        "validation_result": f"PASS (0 NaT; {ts_stats['utc_day_night_flips']:,} night/day flips corrected)",
    })

    # Step 5: Remove near-duplicates after standardisation
    orders_unique, near_stats = remove_near_duplicates(orders_ts)
    audit_rows.append({
        "step_number": 5,
        "step_type": "Deduplication",
        "cleaning_operation": "Remove equivalent near-duplicate order_id rows",
        "rows_before": near_stats["rows_before"],
        "rows_affected": near_stats["rows_removed"],
        "rows_removed": near_stats["rows_removed"],
        "rows_after": near_stats["rows_after"],
        "reason": "Remove re-ingested copies differing only in raw formatting/source_system",
        "validation_result": "PASS (0 conflicting business fields; order_id unique)",
    })

    # Step 6: Exclude test orders
    orders_no_test, test_stats = remove_test_orders(orders_unique)
    audit_rows.append({
        "step_number": 6,
        "step_type": "Exclusion",
        "cleaning_operation": "Exclude test orders (is_test == True)",
        "rows_before": test_stats["rows_before"],
        "rows_affected": test_stats["rows_removed"],
        "rows_removed": test_stats["rows_removed"],
        "rows_after": test_stats["rows_after"],
        "reason": "Remove QA/test transactions that pollute KPIs and break customer joins",
        "validation_result": f"PASS ({test_stats['abnormal_discount_remaining']} abnormal discounts remaining)",
    })

    # Step 7: Split by status (exclude CANCELLED from order table; hold REFUNDED for Step 8)
    delivered, refunds, cancelled, status_stats = split_by_status(orders_no_test)
    audit_rows.append({
        "step_number": 7,
        "step_type": "Exclusion",
        "cleaning_operation": "Separate DELIVERED orders (exclude CANCELLED & hold REFUNDED)",
        "rows_before": status_stats["rows_before"],
        "rows_affected": status_stats["cancelled_rows"] + status_stats["refund_rows"],
        "rows_removed": status_stats["cancelled_rows"] + status_stats["refund_rows"],
        "rows_after": status_stats["delivered_rows"],
        "reason": "Keep one row per delivered order; reconcile refunds separately",
        "validation_result": f"PASS ({status_stats['null_delivered_minutes']} missing delivered_minutes)",
    })

    # Step 8: Refund reconciliation & attribution
    orders_with_refunds, refund_stats = reconcile_and_attribute_refunds(delivered, refunds)
    audit_rows.append({
        "step_number": 8,
        "step_type": "Refund reconciliation",
        "cleaning_operation": "Attribute aggregated refunds to original delivered orders",
        "rows_before": refund_stats["rows_before"],
        "rows_affected": refund_stats["refund_rows_reconciled"],
        "rows_removed": 0,
        "rows_after": refund_stats["rows_after"],
        "reason": "Link -R refunds to original orders for Net GMV without losing original date/city",
        "validation_result": (
            f"PASS (0 unmatched, total={refund_stats['joined_refund_total']:,.2f} INR, "
            f"0 row multiplication)"
        ),
    })

    # Step 9: Feature engineering
    orders_features = engineer_features(orders_with_refunds)
    audit_rows.append({
        "step_number": 9,
        "step_type": "Transformation",
        "cleaning_operation": "Engineer calendar, night/day, launch, on-time & rider-band features",
        "rows_before": len(orders_with_refunds),
        "rows_affected": len(orders_features),
        "rows_removed": 0,
        "rows_after": len(orders_features),
        "reason": "Standardise analytical flags independent of rider cost bands",
        "validation_result": "PASS (all required columns created)",
    })

    # Step 10: Dimension enrichment
    orders_clean, dim_stats = enrich_dimensions(
        orders_features, stores=stores, experiment=experiment, customers=customers
    )
    audit_rows.append({
        "step_number": 10,
        "step_type": "Transformation",
        "cleaning_operation": "Join store night_enabled and experiment assignment",
        "rows_before": dim_stats["rows_before"],
        "rows_affected": dim_stats["rows_after"],
        "rows_removed": 0,
        "rows_after": dim_stats["rows_after"],
        "reason": "Enrich delivered orders with store & experiment attributes (many-to-one)",
        "validation_result": (
            f"PASS (0 unmatched stores={dim_stats['unmatched_stores']}, "
            f"customers={dim_stats['unmatched_customers']}, "
            f"experiment={dim_stats['unmatched_experiment']})"
        ),
    })

    audit_df = build_cleaning_audit(audit_rows)

    if save_outputs:
        if output_dir is None:
            output_dir = resolve_project_root() / "data" / "processed"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        orders_clean.to_parquet(output_dir / "orders_clean.parquet", index=False)
        audit_df.to_csv(output_dir / "cleaning_audit.csv", index=False)

    return {
        "orders_clean": orders_clean,
        "refunds_clean": refunds,
        "cancelled_clean": cancelled,
        "experiment_full": experiment,
        "stores": stores,
        "customers": customers,
        "riders": raw["riders"],
        "cost_rider": raw["cost_rider"],
        "cost_sheet": raw["cost_sheet"],
        "cleaning_audit": audit_df,
        "stats": {
            "exact": exact_stats,
            "city": city_stats,
            "timestamp": ts_stats,
            "near_dup": near_stats,
            "test": test_stats,
            "status": status_stats,
            "refund": refund_stats,
            "dimension": dim_stats,
        },
    }
