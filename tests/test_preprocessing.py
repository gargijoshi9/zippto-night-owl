"""Automated pytest validation suite for Zippto Night Owl Phase 2 preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    LAUNCH_TIMESTAMP_IST,
    engineer_features,
    reconcile_and_attribute_refunds,
    resolve_project_root,
    run_cleaning_pipeline,
    standardise_timestamps,
)


@pytest.fixture(scope="module")
def pipeline_result() -> dict:
    """Run the full cleaning pipeline once for dataset-level validation tests."""
    return run_cleaning_pipeline(save_outputs=False)


def test_unique_final_delivered_order_ids(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    assert df["order_id"].is_unique, "Final delivered order_ids must be strictly unique."


def test_no_test_transactions(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    assert (~df["is_test"]).all(), "No test transactions should remain."
    assert not df["order_id"].str.startswith("T").any(), "No T-prefixed test IDs should remain."
    assert (df["customer_id"] != "C_TEST_QA").all(), "No C_TEST_QA rows should remain."


def test_only_delivered_status_rows(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    assert set(df["status"].unique()) == {"DELIVERED"}
    assert not df["order_id"].str.endswith("-R").any()


def test_no_invalid_timestamps_and_ist_timezone(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    assert df["created_at_ist"].notna().all()
    assert str(df["created_at_ist"].dt.tz) == "Asia/Kolkata"


def test_night_and_launch_boundaries_on_synthetic_data() -> None:
    sample = pd.DataFrame({
        "order_id": ["B1", "B2", "B3", "B4", "B5"],
        "created_at": [
            "2026-09-27 23:59:59",  # Pre-launch, Day (23:59 IST)
            "2026-09-28 00:00:00",  # Post-launch, Night (00:00 IST)
            "2026-09-28 03:59:59",  # Post-launch, Night (03:59 IST)
            "2026-09-28 04:00:00",  # Post-launch, Day (04:00 IST), Shoulder rider band
            "2026-09-27T18:30:00Z", # UTC crossing midnight -> 2026-09-28 00:00:00 IST
        ],
        "source_system": ["app", "app", "app", "app", "legacy_pos"],
        "promised_minutes": [10, 10, 10, 10, 10],
        "delivered_minutes": [10.0, 11.0, 8.0, 10.0, 9.0],
    })
    ts_df, _ = standardise_timestamps(sample)
    feat = engineer_features(ts_df).set_index("order_id")

    # Pre-launch vs post-launch exact boundary
    assert feat.loc["B1", "is_post_launch"] == False
    assert feat.loc["B2", "is_post_launch"] == True
    assert feat.loc["B5", "is_post_launch"] == True

    # Night vs Day exact boundaries
    assert feat.loc["B1", "time_period"] == "Day"
    assert feat.loc["B2", "time_period"] == "Night"
    assert feat.loc["B3", "time_period"] == "Night"
    assert feat.loc["B4", "time_period"] == "Day"
    assert feat.loc["B5", "time_period"] == "Night"

    # Rider cost band independence
    assert feat.loc["B4", "rider_cost_band"] == "Shoulder"
    assert feat.loc["B5", "rider_cost_band"] == "Night"

    # UTC crossing midnight verification
    assert feat.loc["B5", "order_date"] == "2026-09-28"
    assert feat.loc["B5", "created_at_ist"] == LAUNCH_TIMESTAMP_IST

    # On-time check (delivered <= promised)
    assert feat.loc["B1", "is_on_time"] == True
    assert feat.loc["B2", "is_on_time"] == False


def test_canonical_cities_only(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    stores = pipeline_result["stores"]
    assert set(df["city"].unique()).issubset(set(stores["city"].unique()))


def test_no_unmatched_foreign_keys(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    customers = pipeline_result["customers"]
    stores = pipeline_result["stores"]
    riders = pipeline_result["riders"]
    assert df["customer_id"].isin(customers["customer_id"]).all()
    assert df["store_id"].isin(stores["store_id"]).all()
    assert df["rider_id"].isin(riders["rider_id"]).all()
    assert df["experiment_group"].notna().all()
    assert df["night_enabled"].notna().all()


def test_no_missing_delivery_times(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    assert df["delivered_minutes"].notna().all()
    assert (df["delivered_minutes"] > 0).all()


def test_on_time_classification(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    expected = df["delivered_minutes"] <= df["promised_minutes"]
    assert (df["is_on_time"] == expected).all()


def test_refund_and_net_gmv_reconciliation(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    refunds = pipeline_result["refunds_clean"]

    assert (df["refund_amount"] >= 0).all()
    expected_source_refund = float((-refunds["gmv"]).sum())
    actual_joined_refund = float(df["refund_amount"].sum())
    assert np.isclose(expected_source_refund, actual_joined_refund, atol=0.05)

    expected_net = (df["gmv"] - df["refund_amount"]).round(2)
    assert np.allclose(df["net_gmv"].to_numpy(), expected_net.to_numpy(), atol=0.01)


def test_no_row_multiplication_after_joins(pipeline_result: dict) -> None:
    stats = pipeline_result["stats"]
    df = pipeline_result["orders_clean"]
    assert len(df) == stats["status"]["delivered_rows"]
    assert len(df) == stats["refund"]["rows_after"]
    assert len(df) == stats["dimension"]["rows_after"]


def test_chronological_week_assignment(pipeline_result: dict) -> None:
    df = pipeline_result["orders_clean"]
    assert df["week_number"].min() >= 1
    assert df.loc[~df["is_post_launch"], "post_launch_week"].isna().all()
    assert df.loc[df["is_post_launch"], "post_launch_week"].between(1, 8).all()


def test_synthetic_refund_six_hours_later_crossing_night_to_day() -> None:
    delivered = pd.DataFrame({
        "order_id": ["O100"],
        "customer_id": ["C1"],
        "store_id": ["S1"],
        "city": ["Bengaluru"],
        "created_at_ist": [pd.Timestamp("2026-09-28 01:00:00", tz="Asia/Kolkata")],
        "gmv": [500.0],
        "discount": [0.0],
        "promised_minutes": [10],
        "delivered_minutes": [9.0],
    })
    refund = pd.DataFrame({
        "order_id": ["O100-R"],
        "customer_id": ["C1"],
        "store_id": ["S1"],
        "city": ["Bengaluru"],
        "created_at_ist": [pd.Timestamp("2026-09-28 07:00:00", tz="Asia/Kolkata")],
        "gmv": [-500.0],
        "discount": [0.0],
    })
    reconciled, stats = reconcile_and_attribute_refunds(delivered, refund)
    feat = engineer_features(reconciled)

    assert stats["time_diff_hours_median"] == 6.0
    assert stats["crosses_night_day"] == 1
    assert feat.loc[0, "time_period"] == "Night"
    assert feat.loc[0, "is_post_launch"] == True
    assert feat.loc[0, "refund_amount"] == 500.0
    assert feat.loc[0, "net_gmv"] == 0.0
    assert feat.loc[0, "has_refund"] == True


def test_parquet_roundtrip_if_present() -> None:
    parquet_path = resolve_project_root() / "data" / "processed" / "orders_clean.parquet"
    if not parquet_path.exists():
        pytest.skip("orders_clean.parquet not exported yet")
    reloaded = pd.read_parquet(parquet_path)
    assert reloaded["order_id"].is_unique
    assert str(reloaded["created_at_ist"].dt.tz) == "Asia/Kolkata"
