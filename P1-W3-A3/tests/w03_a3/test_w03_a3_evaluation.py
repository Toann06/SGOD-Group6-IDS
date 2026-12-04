"""Comprehensive unit tests for SGOD-P1-W03-A3 (Config, Labels, Purged Temporal Split, Metrics, Phase 2 Harness)."""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.w03_a3.config_loader import (
    CANONICAL_FEATURE_ORDERS,
    load_experiment_config,
    reconcile_label_value,
)
from training.w03_a3.data_split_protocol import (
    allocate_clients,
    build_synthetic_hcrl_stream,
    check_cross_split_duplicate_rate,
    client_class_histogram,
    purged_temporal_split,
    stratified_group_split,
    validate_sample_ids,
    validate_splits,
)
from training.w03_a3.evaluation_metrics import (
    aggregate_multi_seed_metrics,
    check_split_attack_coverage,
    compute_classification_metrics,
    compute_provenance_stratified_metrics,
    compute_roc_ap,
    multiclass_probs_to_attack_score,
)
from training.w03_a3.fedavg_demo import (
    fedavg,
    select_best_checkpoint,
    summarize_separated_latency,
)
from training.w03_a3.phase2_evaluator import (
    MetricsLogger,
    Phase2Evaluator,
    run_smoke_evaluation,
)


class TestConfigAndLabelAlignment(unittest.TestCase):
    def test_load_default_dual_schema_config_passes(self):
        cfg = load_experiment_config()
        self.assertEqual(cfg["active_schema_version"], "1.0.0")
        self.assertEqual(cfg["temporal_split_status"], "IMPLEMENTED_VERIFIED_W03")
        self.assertEqual(cfg["purge_gap_status"], "IMPLEMENTED_VERIFIED_W03")
        for prof, expected_order in CANONICAL_FEATURE_ORDERS.items():
            self.assertEqual(cfg["feature_profiles"][prof]["feature_order"], expected_order)

    def test_rejects_leakage_column_inside_feature_order(self):
        cfg = load_experiment_config()
        bad = copy.deepcopy(cfg)
        bad["feature_profiles"]["hcrl_frame_18"]["feature_order"][0] = "timestamp"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment_config(p)

    def test_rejects_feature_order_drift(self):
        cfg = load_experiment_config()
        bad = copy.deepcopy(cfg)
        bad["feature_profiles"]["b2_baseline_b_22"]["feature_order"][0], bad["feature_profiles"]["b2_baseline_b_22"]["feature_order"][1] = (
            bad["feature_profiles"]["b2_baseline_b_22"]["feature_order"][1],
            bad["feature_profiles"]["b2_baseline_b_22"]["feature_order"][0],
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment_config(p)

    def test_rejects_invalid_split_ratios_and_shared_tail_policy(self):
        cfg = load_experiment_config()
        bad1 = copy.deepcopy(cfg)
        bad1["split"]["test"] = 0.25
        bad2 = copy.deepcopy(cfg)
        bad2["split"]["shared_tail_policy"] = "drop_random"
        with tempfile.TemporaryDirectory() as td:
            for idx, b in enumerate((bad1, bad2)):
                p = Path(td) / f"bad_{idx}.json"
                p.write_text(json.dumps(b), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_experiment_config(p)

    def test_reconcile_label_value_hcrl_multiclass_and_binary(self):
        self.assertEqual(reconcile_label_value("normal", 0, "multiclass"), 0)
        self.assertEqual(reconcile_label_value("dos", 1, "multiclass"), 1)
        self.assertEqual(reconcile_label_value("fuzzy", 1, "multiclass"), 2)
        self.assertEqual(reconcile_label_value("gear", 1, "multiclass"), 3)
        self.assertEqual(reconcile_label_value("rpm", 1, "multiclass"), 4)
        self.assertEqual(reconcile_label_value("rpm", 1, "binary"), 1)
        self.assertEqual(reconcile_label_value("normal", 0, "binary"), 0)

    def test_reconcile_label_value_rejects_unknown_or_conflict(self):
        with self.assertRaises(ValueError):
            reconcile_label_value("spoofing_gas", 1, "multiclass")
        with self.assertRaises(ValueError):
            reconcile_label_value("dos", 0, "multiclass")
        with self.assertRaises(ValueError):
            reconcile_label_value("normal", 1, "binary")


class TestPurgedTemporalSplitAndClients(unittest.TestCase):
    def test_purged_temporal_split_exclude_policy_clean_and_monotonic(self):
        records = build_synthetic_hcrl_stream(n_per_source=200, n_tail=40)
        res = purged_temporal_split(
            records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15,
            purge_gap_frac=0.01, shared_tail_policy="exclude", min_window_seconds=1.0,
        )
        self.assertEqual(res["excluded_shared_tail_count"], 160)
        self.assertEqual(res["observation_overlap_count"], 0)
        self.assertTrue(res["all_sources_temporal_order_ok"])
        self.assertTrue(res["all_sources_purge_covers_window"])
        self.assertEqual(res["warnings"], [])
        for audit in res["per_source_audit"].values():
            self.assertGreater(audit["test_attack_count"], 0)

    def test_purged_temporal_split_isolate_separates_tail(self):
        records = build_synthetic_hcrl_stream(n_per_source=100, n_tail=25)
        res = purged_temporal_split(records, shared_tail_policy="isolate")
        self.assertEqual(res["excluded_shared_tail_count"], 0)
        self.assertEqual(res["isolated_shared_tail_count"], 100)
        self.assertEqual(res["observation_overlap_count"], 0)

    def test_purged_temporal_split_keep_emits_k2_warning_and_zero_test_attack(self):
        records = build_synthetic_hcrl_stream(n_per_source=200, n_tail=40)
        res = purged_temporal_split(records, shared_tail_policy="keep")
        self.assertTrue(any("K2_WARNING" in w for w in res["warnings"]))
        # Because tail starts after a 600s gap, keep pushes all attacks into train -> 0 test attacks
        total_test_attacks = sum(a["test_attack_count"] for a in res["per_source_audit"].values())
        self.assertEqual(total_test_attacks, 0)

    def test_purged_temporal_split_rejects_duplicate_observation_identity(self):
        records = build_synthetic_hcrl_stream(n_per_source=20, n_tail=5)
        records.append(dict(records[0]))
        with self.assertRaises(ValueError):
            purged_temporal_split(records)

    def test_purged_temporal_split_rejects_nan_or_negative_timestamp(self):
        records = build_synthetic_hcrl_stream(n_per_source=20, n_tail=5)
        records[0]["timestamp"] = float("nan")
        with self.assertRaises(ValueError):
            purged_temporal_split(records)

    def test_stratified_group_split_disjoint_and_reproducible(self):
        labels = {i: i % 5 for i in range(100)}
        s1 = stratified_group_split(labels, 0.7, 0.15, 0.15, seed=42)
        s2 = stratified_group_split(labels, 0.7, 0.15, 0.15, seed=42)
        self.assertEqual(s1, s2)
        check = validate_splits(s1, labels)
        self.assertTrue(check["valid"])
        self.assertEqual(check["missing_classes"], {"train": [], "validation": [], "test": []})

    def test_validate_splits_detects_group_and_sample_leakage(self):
        labels = {0: 0, 1: 0, 2: 1, 3: 1}
        with self.assertRaises(ValueError):
            validate_splits({"train": [0, 1], "validation": [1, 2], "test": [3]}, labels)
        with self.assertRaises(ValueError):
            validate_sample_ids(
                {"train": [0], "validation": [1], "test": [2]},
                {0: ["s1", "s2"], 1: ["s2"], 2: ["s3"]},
            )

    def test_allocate_clients_iid_shard_dirichlet_and_histograms(self):
        labels = {i: i % 5 for i in range(75)}
        train_ids = list(labels.keys())
        sizes = {i: 5 for i in train_ids}
        for mode in ("iid", "non_iid_shard", "non_iid_dirichlet"):
            clients = allocate_clients(train_ids, labels, num_clients=5, mode=mode, dirichlet_alpha=0.5, seed=42, group_size=sizes)
            self.assertEqual(len(clients), 5)
            hist = client_class_histogram(clients, labels, num_classes=5, group_size=sizes)
            self.assertEqual(sum(sum(h.values()) for h in hist), 75 * 5)

    def test_cross_split_duplicate_rate(self):
        rate = check_cross_split_duplicate_rate([(1, 2), (3, 4)], [(1, 2), (9, 9)])
        self.assertEqual(rate["overlap_count"], 1)
        self.assertAlmostEqual(rate["overlap_rate"], 0.5)


class TestEvaluationMetrics(unittest.TestCase):
    def test_hcrl_5class_metrics_fnr_and_probability_conversion(self):
        y_true = [0, 0, 1, 2, 3, 4]
        y_pred = [0, 1, 1, 2, 3, 0]
        probs = [
            [0.90, 0.04, 0.02, 0.02, 0.02],
            [0.40, 0.45, 0.05, 0.05, 0.05],
            [0.05, 0.85, 0.04, 0.03, 0.03],
            [0.05, 0.05, 0.80, 0.05, 0.05],
            [0.05, 0.05, 0.05, 0.80, 0.05],
            [0.60, 0.05, 0.05, 0.05, 0.25],
        ]
        res = compute_classification_metrics(
            y_true, y_pred, num_classes=5, y_score=probs,
            class_names=["normal", "dos", "fuzzy", "gear", "rpm"],
        )
        self.assertTrue(res["macro_comparable"])
        self.assertAlmostEqual(res["accuracy"], 4 / 6)
        self.assertAlmostEqual(res["benign_fpr"], 0.5)
        self.assertAlmostEqual(res["per_class"][4]["fnr"], 1.0)
        self.assertIsNotNone(res["attack_roc_auc"])
        self.assertIsNotNone(res["attack_average_precision"])

    def test_missing_class_sets_macro_f1_none(self):
        res = compute_classification_metrics([0, 0, 1, 1], [0, 0, 1, 1], num_classes=5)
        self.assertFalse(res["macro_comparable"])
        self.assertEqual(res["missing_classes"], [2, 3, 4])
        self.assertIsNone(res["macro_f1"])

    def test_multiclass_probs_validation(self):
        scores = multiclass_probs_to_attack_score([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]], benign_class=0)
        self.assertAlmostEqual(scores[0], 0.2)
        self.assertAlmostEqual(scores[1], 0.8)
        with self.assertRaises(ValueError):
            multiclass_probs_to_attack_score([[0.8, 0.5]])

    def test_compute_roc_ap_handles_single_class_none(self):
        res = compute_roc_ap([0, 0, 0], [0.1, 0.2, 0.3])
        self.assertIsNone(res["roc_auc"])
        self.assertIsNone(res["average_precision"])

    def test_provenance_stratified_metrics_separates_inferred_normal(self):
        y_true = [0, 0, 0, 1, 2, 3, 4]
        y_pred = [0, 1, 0, 1, 2, 3, 4]
        provs = ["inferred_from_source", "inferred_from_source", "observed_flag", "observed_flag", "observed_flag", "observed_flag", "observed_flag"]
        strat = compute_provenance_stratified_metrics(y_true, y_pred, provs, num_classes=5)
        self.assertAlmostEqual(strat["inferred_normal_only"]["inferred_normal_fpr"], 0.5)
        self.assertAlmostEqual(strat["observed_only"]["accuracy"], 1.0)

    def test_provenance_rejects_attack_in_inferred_normal_txt(self):
        with self.assertRaises(ValueError):
            compute_provenance_stratified_metrics([1, 0], [1, 0], ["inferred_from_source", "observed_flag"], num_classes=2)

    def test_split_attack_coverage_flags_deficient_classes(self):
        cov = check_split_attack_coverage([0, 0, 1, 1, 2], num_classes=5, min_attack_per_class=2)
        self.assertFalse(cov["coverage_sufficient"])
        self.assertEqual(cov["deficient_attack_classes"], {2: 1, 3: 0, 4: 0})

    def test_aggregate_multi_seed_metrics(self):
        agg = aggregate_multi_seed_metrics(
            [{"macro_f1": 0.80}, {"macro_f1": 0.90}, {"macro_f1": 0.85}],
            ("macro_f1",),
        )
        self.assertAlmostEqual(agg["macro_f1"]["mean"], 0.85)
        self.assertEqual(agg["macro_f1"]["n"], 3)


class TestFedAvgAndPhase2Harness(unittest.TestCase):
    def test_fedavg_excludes_rejected_and_nonfinite_updates(self):
        w, st = fedavg(
            [([1.0, 2.0], 10, True), ([3.0, 4.0], 30, True), ([99.0, 99.0], 50, False), ([float("nan"), 1.0], 20, True)],
            [0.0, 0.0],
        )
        self.assertEqual(w, [2.5, 3.5])
        self.assertEqual(st["accepted_clients"], 2)
        self.assertEqual(st["total_samples"], 40)

    def test_fedavg_keeps_previous_when_no_valid_updates(self):
        w, st = fedavg([([1.0, 2.0], 10, False)], [0.5, 0.5])
        self.assertEqual(w, [0.5, 0.5])
        self.assertTrue(st["round_failed"])

    def test_select_best_checkpoint_tie_break_and_early_stopping(self):
        logs = [
            {"round": 1, "macro_f1": 0.70, "val_loss": 0.60},
            {"round": 2, "macro_f1": 0.80, "val_loss": 0.50},
            {"round": 3, "macro_f1": 0.80, "val_loss": 0.42},
            {"round": 4, "macro_f1": 0.79, "val_loss": 0.43},
            {"round": 5, "macro_f1": 0.78, "val_loss": 0.44},
        ]
        ckpt = select_best_checkpoint(logs, patience=2)
        self.assertEqual(ckpt["best_round"], 3)
        self.assertEqual(ckpt["stopped_early_at"], 5)

    def test_select_best_checkpoint_rejects_none_macro_f1(self):
        with self.assertRaises(ValueError):
            select_best_checkpoint([{"round": 1, "macro_f1": None, "val_loss": 0.5}])

    def test_summarize_separated_latency(self):
        summary = summarize_separated_latency([
            {"ids_inference_ms": 0.4, "fl_communication_ms": 18.0, "blockchain_verify_ms": 11.0},
            {"ids_inference_ms": 0.6, "fl_communication_ms": 20.0, "blockchain_verify_ms": 13.0},
        ])
        self.assertAlmostEqual(summary["ids_inference_ms"]["mean_ms"], 0.5)
        self.assertEqual(summary["blockchain_verify_ms"]["max_ms"], 13.0)

    def test_phase2_evaluator_smoke_and_lf_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rep = run_smoke_evaluation(out_dir)
            self.assertTrue(rep["is_mock_or_sample"])
            self.assertEqual(len(rep["runs"]), 3)
            self.assertEqual(len(rep["comparisons"]), 2)
            for fname in ("phase2_eval_smoke_report.json", "comparison_table_mock.csv"):
                raw = (out_dir / fname).read_bytes()
                self.assertNotIn(b"\r\n", raw)
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))

    def test_phase2_evaluator_rejects_unknown_profile(self):
        ev = Phase2Evaluator()
        with self.assertRaises(ValueError):
            ev.evaluate_run("R1", "B0", "unknown_profile_99", "binary", 42, [0, 1], [0, 1])

    def test_metrics_logger_writes_valid_sha256(self):
        ev = Phase2Evaluator()
        r = ev.evaluate_run("R1", "B0", "hcrl_frame_18", "binary", 42, [0, 0, 1, 1], [0, 0, 1, 0], y_score=[0.1, 0.2, 0.9, 0.4])
        with tempfile.TemporaryDirectory() as td:
            logger = MetricsLogger(Path(td))
            bundle = logger.write_bundle([r], [])
            self.assertEqual(len(bundle["comparison_csv_sha256"]), 64)


class TestV11StrictGuardsAndA2Audit(unittest.TestCase):
    VALID_DIGEST = "a" * 64
    ALT_DIGEST = "b" * 64

    def test_rejects_class_order_mismatch(self):
        ev = Phase2Evaluator()
        with self.assertRaises(ValueError):
            ev.evaluate_run(
                "R1", "B0", "hcrl_frame_18", "multiclass", 42,
                [0, 1, 2, 3, 4], [0, 1, 2, 3, 4],
                class_order=["rpm", "gear", "fuzzy", "dos", "normal"],
            )

    def test_test_split_requires_checkpoint_frozen_gate(self):
        ev = Phase2Evaluator()
        with self.assertRaises(ValueError):
            ev.evaluate_run(
                "R1", "B0", "hcrl_frame_18", "binary", 42,
                [0, 1], [0, 1], split="test", checkpoint_frozen=False,
            )

    def test_test_split_succeeds_when_checkpoint_frozen_true(self):
        ev = Phase2Evaluator()
        r = ev.evaluate_run(
            "R1", "B0", "hcrl_frame_18", "binary", 42,
            [0, 1], [0, 1], split="test", checkpoint_frozen=True,
        )
        self.assertEqual(r["split"], "test")
        self.assertTrue(r["checkpoint_frozen"])

    def test_origin_real_blocked_in_w03_by_default_and_unlockable(self):
        ev = Phase2Evaluator()
        with self.assertRaises(ValueError):
            ev.evaluate_run("R1", "B0", "hcrl_frame_18", "binary", 42, [0, 1], [0, 1], origin="REAL")
        r = ev.evaluate_run(
            "R1", "B0", "hcrl_frame_18", "binary", 42, [0, 1], [0, 1],
            origin="REAL", allow_real_in_w03=True, is_mock_or_sample=False,
        )
        self.assertEqual(r["origin"], "REAL")
        self.assertFalse(r["is_mock_or_sample"])

    def test_rejects_duplicate_or_empty_sample_ids(self):
        ev = Phase2Evaluator()
        with self.assertRaises(ValueError):
            ev.evaluate_run(
                "R1", "B0", "hcrl_frame_18", "binary", 42,
                [0, 1], [0, 1], sample_ids=["S1", "S1"],
            )
        with self.assertRaises(ValueError):
            ev.evaluate_run(
                "R1", "B0", "hcrl_frame_18", "binary", 42,
                [0, 1], [0, 1], sample_ids=["S1", "   "],
            )

    def test_rejects_invalid_split_manifest_sha256(self):
        ev = Phase2Evaluator()
        for bad_digest in ("short", "Z" * 64, "A" * 64):
            with self.assertRaises(ValueError):
                ev.evaluate_run(
                    "R1", "B0", "hcrl_frame_18", "binary", 42,
                    [0, 1], [0, 1], split_manifest_sha256=bad_digest,
                )

    def test_comparable_runs_pass_and_reordered_sample_ids_fail(self):
        ev = Phase2Evaluator()
        r1 = ev.evaluate_run(
            "R1", "B0", "b2_baseline_a_23", "binary", 42,
            [0, 1, 0, 1], [0, 1, 0, 1],
            origin="SYNTHETIC", split="validation",
            sample_ids=["S1", "S2", "S3", "S4"],
            split_manifest_sha256=self.VALID_DIGEST,
        )
        r2 = ev.evaluate_run(
            "R2", "B1", "b2_baseline_b_22", "binary", 42,
            [0, 1, 0, 1], [0, 1, 1, 1],
            origin="SYNTHETIC", split="validation",
            sample_ids=["S1", "S2", "S3", "S4"],
            split_manifest_sha256=self.VALID_DIGEST,
        )
        r_reordered = ev.evaluate_run(
            "R3", "B1", "b2_baseline_b_22", "binary", 42,
            [0, 1, 0, 1], [0, 1, 0, 1],
            origin="SYNTHETIC", split="validation",
            sample_ids=["S4", "S3", "S2", "S1"],
            split_manifest_sha256=self.VALID_DIGEST,
        )
        self.assertTrue(ev.is_comparable(r1, r2))
        ok, issues = ev.are_runs_comparable(r1, r_reordered)
        self.assertFalse(ok)
        self.assertIn("mismatch:sample_ids_sha256", issues)

    def test_comparable_rejects_manifest_digest_or_split_mismatch(self):
        ev = Phase2Evaluator()
        r1 = ev.evaluate_run(
            "R1", "B0", "hcrl_frame_18", "binary", 42,
            [0, 1], [0, 1], origin="SYNTHETIC", split="validation",
            sample_ids=["S1", "S2"], split_manifest_sha256=self.VALID_DIGEST,
        )
        r2 = ev.evaluate_run(
            "R2", "B1", "hcrl_frame_18", "binary", 42,
            [0, 1], [0, 1], origin="SYNTHETIC", split="validation",
            sample_ids=["S1", "S2"], split_manifest_sha256=self.ALT_DIGEST,
        )
        ok, issues = ev.are_runs_comparable(r1, r2)
        self.assertFalse(ok)
        self.assertIn("mismatch:split_manifest_sha256", issues)

    def test_compute_comparison_delta_require_comparable_enforced(self):
        ev = Phase2Evaluator()
        r1 = ev.evaluate_run("R1", "B0", "hcrl_frame_18", "binary", 42, [0, 1], [0, 1])
        r2 = ev.evaluate_run("R2", "B1", "hcrl_frame_18", "binary", 42, [0, 1], [0, 0])
        with self.assertRaises(ValueError):
            ev.compute_comparison_delta(r1, r2, "UNVERIFIED", require_comparable=True)

    def test_a2_artifact_audit_json_structure_and_findings(self):
        audit_path = ROOT / "results" / "w03_a3" / "a2_artifact_audit.json"
        self.assertTrue(audit_path.exists())
        data = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(data["summary"]["npz_files_audited"], 3)
        self.assertEqual(data["summary"]["arrays_audited"], 16)
        self.assertTrue(data["summary"]["all_finite"])
        self.assertTrue(data["summary"]["all_shapes_match_meta"])
        self.assertTrue(data["summary"]["all_dtypes_match_meta"])
        self.assertEqual(len(data["summary"]["single_class_label_arrays"]), 2)


if __name__ == "__main__":
    unittest.main()
