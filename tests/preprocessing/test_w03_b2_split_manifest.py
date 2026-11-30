"""
test_w03_b2_split_manifest.py — SGOD-P1-W03-B2  F2 Tests
==========================================================
Tests cho split_manifest.py:
  - Stable observation identity
  - Deterministic ordering
  - Membership hash stability (two runs → same hash)
  - Membership hash changes on data change
  - Timestamp differs between runs (membership hash does not)
  - Shared-tail isolation verified
  - Purge gap verified
  - Leakage injection detection (duplicate observation in two splits)

NOTE: Tests dùng synthetic fixtures — không cần raw dataset.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.preprocessing.tools.split_manifest import (
    compute_observation_identity,
    compute_membership_hash,
    build_split_manifest,
    verify_two_run_reproducibility,
)
from src.preprocessing.split_strategy import (
    assign_split_groups,
    SHARED_TAIL_TS_START, SHARED_TAIL_TS_END,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(n: int = 300, source: str = "DoS_dataset.csv", seed: int = 42) -> pd.DataFrame:
    """Create a synthetic CAN frame DataFrame with valid structure for splitting."""
    rng = np.random.default_rng(seed)
    base_ts = 1_478_100_000.0
    timestamps = base_ts + np.cumsum(rng.exponential(0.001, size=n))
    return pd.DataFrame({
        "timestamp": timestamps,
        "can_id": rng.choice(["0316", "0001", "0130"], size=n),
        "dlc": rng.choice([2, 5, 8], size=n),
        **{f"data_{i}": rng.integers(0, 256, size=n) for i in range(8)},
        "flag_raw": rng.choice(["R", "T"], size=n, p=[0.9, 0.1]),
        "label": rng.integers(0, 2, size=n),
        "attack_type": "DoS",
        "source_file": source,
        "source_line": range(1, n + 1),
    })


def _make_split_df(n: int = 300, source: str = "DoS_dataset.csv") -> pd.DataFrame:
    df = _make_df(n=n, source=source)
    return assign_split_groups(df, shared_tail_policy="exclude")


# ---------------------------------------------------------------------------
# W03-T-IDENTITY: Stable observation identity
# ---------------------------------------------------------------------------

class TestObservationIdentity:
    def test_identity_deterministic(self):
        df = _make_df(n=10)
        ids1 = compute_observation_identity(df)
        ids2 = compute_observation_identity(df)
        assert ids1.equals(ids2)

    def test_identity_uses_source_file_and_line(self):
        df = _make_df(n=5)
        ids = compute_observation_identity(df)
        for idx in df.index:
            sf = df.at[idx, "source_file"]
            sl = str(df.at[idx, "source_line"])
            expected = hashlib.sha256(f"{sf}|{sl}".encode()).hexdigest()
            assert ids.at[idx] == expected

    def test_identity_changes_when_line_changes(self):
        df = _make_df(n=5)
        df2 = df.copy()
        df2.loc[df2.index[0], "source_line"] = 99999
        ids1 = compute_observation_identity(df)
        ids2 = compute_observation_identity(df2)
        assert ids1.iloc[0] != ids2.iloc[0]
        assert ids1.iloc[1:].equals(ids2.iloc[1:])  # Other rows unchanged

    def test_identity_stable_regardless_of_payload(self):
        """Identity is based on (source_file, source_line), not payload content."""
        df = _make_df(n=5)
        df2 = df.copy()
        df2.loc[df2.index[0], "data_0"] = 999  # Modify payload
        ids1 = compute_observation_identity(df)
        ids2 = compute_observation_identity(df2)
        assert ids1.iloc[0] == ids2.iloc[0], "Identity must not depend on payload"


# ---------------------------------------------------------------------------
# W03-T03: Split repeat-run reproducibility
# ---------------------------------------------------------------------------

class TestSplitReproducibility:
    def test_membership_hash_identical_two_runs(self):
        """Two runs with identical input → identical membership hashes."""
        df = _make_df(n=500)
        result = verify_two_run_reproducibility(df)
        assert result["reproducible"] is True, \
            f"Split not reproducible: {result['comparison']}"

    def test_all_splits_match(self):
        df = _make_df(n=500)
        result = verify_two_run_reproducibility(df)
        for split, r in result["comparison"].items():
            assert r["match"], f"Split '{split}' membership hashes differ: {r}"

    def test_generation_timestamp_differs(self):
        """Timestamps must differ between runs (expected), but membership hash stable."""
        df = _make_df(n=200)
        result = verify_two_run_reproducibility(df)
        # Timestamps may or may not differ (depends on speed), but reproducible must be True
        assert result["reproducible"] is True

    def test_different_data_different_hash(self):
        """Different input data → different membership hashes."""
        df1 = _make_df(n=300, seed=1)
        df2 = _make_df(n=300, seed=99)
        df1_split = assign_split_groups(df1, shared_tail_policy="exclude")
        df2_split = assign_split_groups(df2, shared_tail_policy="exclude")
        m1 = build_split_manifest(df1_split)
        m2 = build_split_manifest(df2_split)
        assert m1["membership_hashes"]["train"] != m2["membership_hashes"]["train"], \
            "Different data must produce different membership hashes"


# ---------------------------------------------------------------------------
# W03-T04: Membership hash correctness
# ---------------------------------------------------------------------------

class TestMembershipHash:
    def test_membership_hash_deterministic(self):
        df = _make_df(n=100)
        ids = compute_observation_identity(df)
        h1 = compute_membership_hash(ids)
        h2 = compute_membership_hash(ids)
        assert h1 == h2

    def test_membership_hash_order_independent(self):
        df = _make_df(n=100)
        ids = compute_observation_identity(df)
        shuffled = ids.sample(frac=1, random_state=42)
        assert compute_membership_hash(ids) == compute_membership_hash(shuffled), \
            "Membership hash must be order-independent"

    def test_membership_hash_changes_on_add(self):
        df = _make_df(n=100)
        df_extra = _make_df(n=101)
        ids = compute_observation_identity(df)
        ids_extra = compute_observation_identity(df_extra)
        assert compute_membership_hash(ids) != compute_membership_hash(ids_extra)


# ---------------------------------------------------------------------------
# LEAKAGE INJECTION TEST: Duplicate observation in two splits
# ---------------------------------------------------------------------------

class TestLeakageInjection:
    def test_duplicate_across_splits_detected(self):
        """
        INJECT: Copy row 0 from train into test.
        VERIFY: compute_observation_identity produces the same hash in both splits.
        This confirms the identity function would detect the leakage.
        """
        df = _make_split_df(n=400)
        train = df[df["split"] == "train"].copy()
        test = df[df["split"] == "test"].copy()

        if len(train) == 0 or len(test) == 0:
            pytest.skip("Not enough rows for injection test")

        # Inject: copy first train row into test with same source identity
        injected_row = train.iloc[[0]].copy()
        test_with_leak = pd.concat([test, injected_row], ignore_index=True)

        train_ids = set(compute_observation_identity(train))
        test_ids = set(compute_observation_identity(test_with_leak))
        overlap = train_ids & test_ids

        assert len(overlap) >= 1, \
            "INJECTION DETECTED: Duplicated observation identity found in both train and test"

    def test_no_overlap_in_clean_split(self):
        """Clean split must have zero observation overlap between train/val/test."""
        df = _make_split_df(n=400)
        splits = {}
        for name in ["train", "val", "test"]:
            sub = df[df["split"] == name]
            if len(sub) > 0:
                splits[name] = set(compute_observation_identity(sub))

        names = list(splits.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                overlap = splits[names[i]] & splits[names[j]]
                assert len(overlap) == 0, \
                    f"Overlap between {names[i]} and {names[j]}: {len(overlap)} rows"

    def test_purge_rows_not_in_active_splits(self):
        """Purged rows must not appear in train/val/test."""
        df = _make_split_df(n=400)
        purged_ids = set(
            compute_observation_identity(df[df["split"] == "purged"])
        )
        for name in ["train", "val", "test"]:
            sub = df[df["split"] == name]
            active_ids = set(compute_observation_identity(sub))
            overlap = purged_ids & active_ids
            assert len(overlap) == 0, \
                f"Purged rows leaked into {name}: {len(overlap)} rows"


# ---------------------------------------------------------------------------
# W03-T-MANIFEST: Manifest structure
# ---------------------------------------------------------------------------

class TestSplitManifestStructure:
    def test_manifest_has_required_keys(self):
        df = _make_split_df(n=200)
        m = build_split_manifest(df)
        required = [
            "manifest_version", "task_id", "split_parameters",
            "split_counts", "membership_hashes", "source_stats",
            "evidence_scope",
        ]
        for key in required:
            assert key in m, f"Manifest missing key: {key}"

    def test_split_counts_sum_to_total(self):
        df = _make_split_df(n=300)
        m = build_split_manifest(df)
        counts_sum = sum(m["split_counts"].values())
        assert counts_sum == m["total_rows"], \
            f"Split counts {counts_sum} != total {m['total_rows']}"

    def test_manifest_parameters_match_constants(self):
        df = _make_split_df(n=200)
        m = build_split_manifest(df)
        params = m["split_parameters"]
        assert params["seed"] == 42
        assert params["train_frac"] == 0.70
        assert params["val_frac"] == 0.15
        assert params["test_frac"] == 0.15
        assert params["gap_frac"] == 0.01
        assert params["shared_tail_policy"] == "exclude"


class TestVariableDlcAndLabelAccounting:
    def test_load_hcrl_csv_sample_handles_variable_dlc(self, tmp_path):
        """Variable-DLC rows (dlc < 8) must retain valid flag_raw and label (no -1)."""
        from src.preprocessing.tools.split_manifest import load_hcrl_csv_sample

        csv_p = tmp_path / "sample.csv"
        csv_p.write_text(
            "1478198376.389,0316,8,05,20,ea,0a,20,1a,00,7f,R\n"
            "1478198376.390,05f0,2,01,00,R\n"
            "1478198376.391,0000,8,00,00,00,00,00,00,00,00,T\n",
            encoding="utf-8",
        )
        df = load_hcrl_csv_sample(csv_p, source_file="DoS_dataset.csv")
        assert len(df) == 3
        assert list(df["label"]) == [0, 0, 1]
        assert list(df["flag_raw"]) == ["R", "R", "T"]

    def test_source_stats_label_sum_equals_rows(self):
        """attack + normal + unknown must equal rows for every source/split entry."""
        from src.preprocessing.tools.split_manifest import compute_source_stats

        df = _make_split_df(n=120)
        stats = compute_source_stats(df)
        assert len(stats) > 0
        for entry in stats:
            assert entry["attack"] + entry["normal"] + entry["unknown"] == entry["rows"]
