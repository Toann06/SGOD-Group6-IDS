"""Report, CSV/JSON Export, and SHA-256 Manifest Generation for SGOD-P3-W09-A3."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.w09_a3.before_after_metrics import (
    CLASS_ORDER_MULTICLASS,
    evaluate_w09_a3_from_artifacts,
)
from src.w09_a3.visualization import (
    plot_before_after_macro_f1_by_scenario,
    plot_counterfactual_defense_rescue,
    plot_security_rates_and_per_class_fnr,
)


def _fmt_float(val: float | None, digits: int = 6) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def _fmt_pp(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:+.{digits}f} pp"


def _fmt_rate_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{digits}f}%"


def write_sha256sums(
    out_root: Path,
    tracked_rel_paths: Sequence[str],
    sha_path: Path,
) -> dict[str, str]:
    """Write deterministic SHA256SUMS.txt using POSIX relative paths and LF."""
    hashes: dict[str, str] = {}
    lines: list[str] = []
    for rel in tracked_rel_paths:
        target = out_root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Cannot checksum missing W09-A3 artifact: {rel}")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        norm_rel = rel.replace("\\", "/")
        hashes[norm_rel] = digest
        lines.append(f"{digest}  {norm_rel}")
    sha_path.parent.mkdir(parents=True, exist_ok=True)
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return hashes


def export_within_round_csv(records: Sequence[Mapping[str, Any]], csv_path: Path) -> None:
    """Export Axis 1 (28-run Before Round vs After Round) CSV with zero-div status."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "model_label",
        "model_id",
        "model_version",
        "scenario_id",
        "scenario_group",
        "defense_mode",
        "ledger_backend",
        "round_status",
        "accepted_clients",
        "rejected_submissions",
        "quarantined_submissions",
        "before_accuracy",
        "after_accuracy",
        "delta_accuracy",
        "rel_accuracy_pct",
        "before_macro_f1",
        "after_macro_f1",
        "delta_macro_f1",
        "rel_macro_f1_pct",
        "before_benign_fpr",
        "after_benign_fpr",
        "delta_benign_fpr",
        "rel_benign_fpr_pct",
    ]
    for c in CLASS_ORDER_MULTICLASS:
        header.extend([f"before_fnr_{c}", f"after_fnr_{c}", f"delta_fnr_{c}", f"rel_fnr_{c}_status"])
    header.append("reject_codes")

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for r in records:
            row: list[Any] = [
                r["model_label"],
                r["model_id"],
                r["model_version"],
                r["scenario_id"],
                r["scenario_group"],
                r["defense_mode"],
                r["ledger_backend"],
                r["round_status"],
                r["accepted_clients"],
                r["rejected_submissions"],
                r["quarantined_submissions"],
                _fmt_float(r["before_accuracy"]),
                _fmt_float(r["after_accuracy"]),
                _fmt_float(r["delta_accuracy"]),
                _fmt_float(r["rel_accuracy_pct"], 4),
                _fmt_float(r["before_macro_f1"]),
                _fmt_float(r["after_macro_f1"]),
                _fmt_float(r["delta_macro_f1"]),
                _fmt_float(r["rel_macro_f1_pct"], 4),
                _fmt_float(r["before_benign_fpr"]),
                _fmt_float(r["after_benign_fpr"]),
                _fmt_float(r["delta_benign_fpr"]),
                _fmt_float(r["rel_benign_fpr_pct"], 4),
            ]
            for c in CLASS_ORDER_MULTICLASS:
                cd = r["per_class_fnr"][c]
                row.extend(
                    [
                        _fmt_float(cd["before"]),
                        _fmt_float(cd["after"]),
                        _fmt_float(cd["delta"]),
                        cd["relative_status"],
                    ]
                )
            row.append("|".join(r["reject_codes"]))
            writer.writerow(row)


def export_counterfactual_csv(pairs: Sequence[Mapping[str, Any]], csv_path: Path) -> None:
    """Export Axis 2 (Before Defense vs After Defense Counterfactual Pairs) CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "pair_id",
        "model_label",
        "model_id",
        "model_version",
        "category",
        "attack_target",
        "before_mode",
        "before_scenario",
        "after_mode",
        "after_scenario",
        "status",
        "comparable",
        "before_defense_accuracy",
        "after_defense_accuracy",
        "defense_gain_accuracy",
        "before_defense_macro_f1",
        "after_defense_macro_f1",
        "defense_gain_macro_f1",
        "defense_gain_macro_f1_rel_pct",
        "before_defense_benign_fpr",
        "after_defense_benign_fpr",
        "benign_fpr_reduction",
        "delta_fnr_dos_after_minus_before",
        "delta_fnr_fuzzy_after_minus_before",
        "delta_fnr_gear_after_minus_before",
        "delta_fnr_rpm_after_minus_before",
        "after_reject_codes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for p in pairs:
            fnr_c = p.get("per_class_fnr_comparison", {})
            writer.writerow(
                [
                    p["pair_id"],
                    p["model_label"],
                    p.get("model_id", "N/A"),
                    p.get("model_version", "N/A"),
                    p["category"],
                    p["attack_target"],
                    p["before_mode"],
                    p["before_scenario"],
                    p["after_mode"],
                    p["after_scenario"],
                    p["status"],
                    p.get("comparable", False),
                    _fmt_float(p.get("before_defense_accuracy")),
                    _fmt_float(p.get("after_defense_accuracy")),
                    _fmt_float(p.get("defense_gain_accuracy")),
                    _fmt_float(p.get("before_defense_macro_f1")),
                    _fmt_float(p.get("after_defense_macro_f1")),
                    _fmt_float(p.get("defense_gain_macro_f1")),
                    _fmt_float(p.get("defense_gain_macro_f1_rel_pct"), 4),
                    _fmt_float(p.get("before_defense_benign_fpr")),
                    _fmt_float(p.get("after_defense_benign_fpr")),
                    _fmt_float(p.get("benign_fpr_reduction")),
                    _fmt_float(fnr_c.get("dos", {}).get("delta_after_minus_before")),
                    _fmt_float(fnr_c.get("fuzzy", {}).get("delta_after_minus_before")),
                    _fmt_float(fnr_c.get("gear", {}).get("delta_after_minus_before")),
                    _fmt_float(fnr_c.get("rpm", {}).get("delta_after_minus_before")),
                    "|".join(p.get("after_reject_codes", [])),
                ]
            )


def render_before_after_analysis_markdown(report_data: Mapping[str, Any]) -> str:
    """Dynamically render W09_A3_BEFORE_AFTER_ANALYSIS.md directly from validated outputs."""
    prov = report_data["provenance"]
    kpis = report_data["security_kpis"]
    all_kpi = kpis["all_models"]
    pairs = report_data["counterfactual_defense_pairs"]
    within = report_data["within_round_metrics"]

    total_runs = len(within)
    total_events = int(all_kpi["total_audit_events"])
    model_labels_seen: list[str] = []
    for rec in within:
        ml = str(rec["model_label"])
        if ml not in model_labels_seen:
            model_labels_seen.append(ml)
    model_names_display = " & ".join(f"`{m}`" for m in model_labels_seen) or "`N/A`"
    seed_display = prov.get("seed", "N/A")

    zero_fnr_notes: list[str] = []
    nonzero_fnr_notes: list[str] = []
    for ml in model_labels_seen:
        first_rec = next((r for r in within if r["model_label"] == ml), None)
        if first_rec is None:
            continue
        z_cls = [
            c.upper()
            for c in ("dos", "fuzzy", "gear", "rpm")
            if first_rec["per_class_fnr"][c]["before"] is not None
            and abs(float(first_rec["per_class_fnr"][c]["before"])) <= 1e-12
        ]
        nz_cls = [
            f"{c.upper()}={float(first_rec['per_class_fnr'][c]['before']) * 100.0:.2f}%"
            for c in ("dos", "fuzzy", "gear", "rpm")
            if first_rec["per_class_fnr"][c]["before"] is not None
            and abs(float(first_rec["per_class_fnr"][c]["before"])) > 1e-12
        ]
        if z_cls:
            zero_fnr_notes.append(f"`{ml}` ({'/'.join(z_cls)})")
        if nz_cls:
            nonzero_fnr_notes.append(f"`{ml}` ({', '.join(nz_cls)})")
    zero_fnr_clause = (
        f"như {', '.join(zero_fnr_notes)}"
        + (f"; trong khi các lớp còn lại có baseline khác 0 như {', '.join(nonzero_fnr_notes)}" if nonzero_fnr_notes else "")
        if zero_fnr_notes
        else "khi giá trị nền `before == 0.0`"
    )

    lines: list[str] = [
        "# PHÂN TÍCH ĐỊNH LƯỢNG BEFORE–AFTER METRICS (`SGOD-P3-W09-A3` / `REQ-09`)",
        "",
        f"- **Nhiệm vụ / Yêu cầu:** `{report_data['task_id']}` (`{report_data['requirement']}`)",
        f"- **Owner:** `{report_data['owner']}` · **Reviewer đề xuất:** `{report_data['reviewer']}`",
        f"- **Nguồn dữ liệu đầu vào:** `{prov['upstream_task']}` trên nhánh `{prov['upstream_branch']}` (`{prov['dataset_scope']}`, `seed={seed_display}`, sổ cái `{prov['ledger_backend']}`)",
        f"- **Loại dữ liệu:** `{report_data['data_origin']}` (`{total_runs}` lượt chạy trên checkpoint đóng băng {model_names_display}, `{total_events}` sự kiện verify)",
        f"- **Chính sách ngưỡng:** `{report_data['threshold_policy']}` *(Không tự chốt ngưỡng nghiệm thu thay Mentor)*",
        "",
        "---",
        "",
        "## 1. Phương pháp tách hai trục Before–After (Đảm bảo So sánh Công bằng)",
        "",
        "Để tránh nhầm lẫn giữa biến động tự nhiên sau 1 vòng FedAvg với tác động thực sự của cơ chế bảo mật, W09-A3 tách biệt hai trục đo lường:",
        "",
        f"1. **Trục 1 — Within-Round (`Before Round W_{{t-1}}` vs `After Round W_t`):** Đo dịch chuyển Accuracy, Macro-F1, Benign FPR và FNR từng lớp trên cùng phạm vi dữ liệu đánh giá khóa (`{prov['dataset_scope']}`) sau 1 vòng tổng hợp.",
        f"2. **Trục 2 — Counterfactual Defense Intervention (`Before Defense` vs `After Defense`):** Khóa cứng `model_label`, `model_version`, `baseline_global_hash`, `seed={seed_display}`, `dataset_scope` rồi đối chứng trực tiếp `no_verify` vs `layer1_hash_ledger` (với sửa đường truyền) và `layer1_hash_ledger` vs `three_layer_gate` (với đầu độc có hash hợp lệ).",
        "",
        f"> **Quy tắc chia cho 0 & thiếu dữ liệu:** Các giá trị nền `before == 0.0` ({zero_fnr_clause}) chỉ báo cáo chênh lệch tuyệt đối (điểm phần trăm, pp), không tính `%` tương đối (`N/A_ZERO_BASELINE`). Độ trễ & băng thông `CFG-B vs CFG-A` hiện giữ **`{report_data['overhead_cfg_b_vs_cfg_a']['status']}`**.",
        "",
        "---",
        "",
        f"## 2. Kết quả Tổng hợp Cổng Kiểm chứng Bảo mật (Từ `{total_events}` sự kiện Audit Log)",
        "",
        "| Phạm vi | HMDR Before (`no_verify`) | HMDR After (`L1 Gate`) | Benign FRR (Active Gates) | Replay & Metadata RRR | Poison L1-Only Blocked | Poison L1+L2+L3 Quarantined |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    scope_order = [*model_labels_seen, "all_models"]
    for scope_key in scope_order:
        if scope_key not in kpis:
            continue
        sk = kpis[scope_key]
        h_b = sk["hmdr_before_no_verify"]
        h_a = sk["hmdr_after_l1_verified"]
        frr = sk["frr_benign_honest"]
        rrr = sk["rrr_replay_and_metadata"]
        p1 = sk["poisoning_l1_only"]
        p3 = sk["poisoning_three_layer_gate"]
        p1_blk = p1["total"] - p1["bypassed"]
        lines.append(
            f"| `{scope_key}` | {h_b['detected_hash_mismatches']}/{h_b['total_tampered_updates']} ({_fmt_rate_pct(h_b['value'])}) "
            f"| {h_a['detected_hash_mismatches']}/{h_a['total_tampered_updates']} ({_fmt_rate_pct(h_a['value'])}) "
            f"| {frr['falsely_rejected_valid_updates']}/{frr['total_benign_valid_updates']} ({_fmt_rate_pct(frr['value'])}) "
            f"| {rrr['rejected_replay_attempts']}/{rrr['total_replay_attempts']} ({_fmt_rate_pct(rrr['value'])}) "
            f"| {p1_blk}/{p1['total']} ({_fmt_rate_pct(p1['detection_rate'])}) "
            f"| {p3['quarantined']}/{p3['total']} ({_fmt_rate_pct(p3['quarantine_rate'])}) |"
        )

    lines.extend(
        [
            "",
            f"- **Độ trễ & Băng thông (`SEC-M05`, `CFG-B vs CFG-A`):** `{report_data['overhead_cfg_b_vs_cfg_a']['status']}` *(chưa có số liệu đo thời gian 3 lớp trực tuyến từ `C2/C3/C4`)*. ",
            "",
            "---",
            "",
            "## 3. Bảng Đối chứng Counterfactual (`Before Defense` vs `After Defense`)",
            "",
            "| Mã cặp | Mô hình | Tác nhân / Kịch bản | Trước bảo vệ (`After Macro-F1`) | Sau bảo vệ (`After Macro-F1`) | Mức cứu vãn `ΔMacro-F1` | `ΔBenign FPR` (After−Before) | Mã từ chối / cách ly |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for p in pairs:
        if p.get("status") != "COMPUTED":
            lines.append(
                f"| `{p['pair_id']}` | `{p['model_label']}` | {p['attack_target']} | PENDING | PENDING | PENDING | PENDING | - |"
            )
            continue
        lines.append(
            f"| `{p['pair_id']}` | `{p['model_label']}` | {p['attack_target']} "
            f"| {p['before_defense_macro_f1']*100:.2f}% | {p['after_defense_macro_f1']*100:.2f}% "
            f"| {_fmt_pp(p['defense_gain_macro_f1'])} | {_fmt_pp(p['defense_delta_benign_fpr'])} "
            f"| `{', '.join(p['after_reject_codes']) or 'NONE'}` |"
        )

    lines.extend(
        [
            "",
            "![Before vs After Macro-F1](../../../results/w09_a3/figures/fig1_w09_a3_before_after_macro_f1_by_scenario.png)",
            "",
            "![Counterfactual Defense Rescue](../../../results/w09_a3/figures/fig2_w09_a3_defense_counterfactual_rescue.png)",
            "",
            "![Security Gate Rates and Per-Class FNR](../../../results/w09_a3/figures/fig3_w09_a3_security_gate_rates_and_per_class_fnr.png)",
            "",
            "---",
            "",
            f"## 4. Bảng chi tiết Trục 1 (`Before Round` vs `After Round`, `{total_runs}` lượt)",
            "",
            "| Mô hình | Kịch bản (`scenario_id`) | Chế độ | Accept/Total | Before Acc | After Acc | Before F1 | After F1 | `ΔMacro-F1` | `ΔFNR Fuzzy` | `ΔFNR DoS` |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in within:
        lines.append(
            f"| `{r['model_label']}` | `{r['scenario_id']}` | `{r['defense_mode']}` "
            f"| {r['accepted_clients']}/{r['total_submissions']} "
            f"| {r['before_accuracy']*100:.2f}% | {r['after_accuracy']*100:.2f}% "
            f"| {r['before_macro_f1']*100:.2f}% | {r['after_macro_f1']*100:.2f}% "
            f"| {_fmt_pp(r['delta_macro_f1'])} "
            f"| {_fmt_pp(r['per_class_fnr']['fuzzy']['delta'])} "
            f"| {_fmt_pp(r['per_class_fnr']['dos']['delta'])} |"
        )

    # Dynamically compute Section 5 narrative highlights from validated data (zero hardcoded conclusions)
    h_det = int(all_kpi["hmdr_after_l1_verified"]["detected_hash_mismatches"])
    h_tot = int(all_kpi["hmdr_after_l1_verified"]["total_tampered_updates"])
    r_rej = int(all_kpi["rrr_replay_and_metadata"]["rejected_replay_attempts"])
    r_tot = int(all_kpi["rrr_replay_and_metadata"]["total_replay_attempts"])

    exp_pair_notes: list[str] = []
    for p in pairs:
        if p.get("status") == "COMPUTED" and p["pair_id"] == "CF-TRANSIT-EXP":
            gain = float(p["defense_gain_macro_f1"])
            if gain > 1e-9:
                verb = "cải thiện `Macro-F1`"
            elif gain < -1e-9:
                verb = "làm giảm `Macro-F1`"
            else:
                verb = "giữ nguyên `Macro-F1`"
            fuzzy_delta = p.get("per_class_fnr_comparison", {}).get("fuzzy", {}).get("delta_after_minus_before")
            fuzzy_txt = f", `ΔFuzzy FNR` `{fuzzy_delta * 100.0:+.2f} pp`" if fuzzy_delta is not None else ""
            fpr_delta = float(p["defense_delta_benign_fpr"])
            fpr_txt = f", `ΔBenign FPR` `{fpr_delta * 100.0:+.2f} pp`"
            exp_pair_notes.append(
                f"`{p['model_label']}` {verb} `{p['before_defense_macro_f1'] * 100.0:.2f}% -> "
                f"{p['after_defense_macro_f1'] * 100.0:.2f}%` ({_fmt_pp(gain)}{fuzzy_txt}{fpr_txt})"
            )
    exp_clause = " ".join(f"Với lỗi lật bit số mũ, {note}." for note in exp_pair_notes)

    def gate_evidence(group: str, blocked: int, total: int) -> str:
        if total == 0:
            return f"Chưa đủ bằng chứng về {group} (`0/0`)."
        if blocked == total:
            return f"Chặn toàn bộ `{blocked}/{total}` ca {group} đã thử."
        if blocked == 0:
            return f"Không chặn được ca {group} nào trong `{total}` ca đã thử."
        return f"Chặn một phần các ca {group} (`{blocked}/{total}`), còn lọt `{total - blocked}` ca."

    transit_note = gate_evidence("sửa đổi đường truyền", h_det, h_tot)
    replay_note = gate_evidence("replay/metadata", r_rej, r_tot)
    l1_bullet = f"1. **Lớp 1 Hash/Ledger.** {transit_note} {replay_note}"
    if h_tot and exp_clause:
        l1_bullet += f" {exp_clause}"

    p1_byp = int(all_kpi["poisoning_l1_only"]["bypassed"])
    p1_tot = int(all_kpi["poisoning_l1_only"]["total"])
    p3_quar = int(all_kpi["poisoning_three_layer_gate"]["quarantined"])
    p3_tot = int(all_kpi["poisoning_three_layer_gate"]["total"])

    poison_l1_parts: list[str] = []
    poison_l123_parts: list[str] = []
    for ml in model_labels_seen:
        l1_f1s = [
            float(r["after_macro_f1"]) * 100.0
            for r in within
            if r["model_label"] == ml
            and r["scenario_group"] == "valid_hash_poisoning"
            and r["defense_mode"] == "layer1_hash_ledger"
        ]
        l123_f1s = [
            float(r["after_macro_f1"]) * 100.0
            for r in within
            if r["model_label"] == ml
            and r["scenario_group"] == "valid_hash_poisoning"
            and r["defense_mode"] == "three_layer_gate"
        ]
        if l1_f1s:
            lo, hi = min(l1_f1s), max(l1_f1s)
            rng_txt = f"`{lo:.2f}%`" if abs(hi - lo) < 0.005 else f"`{lo:.2f}%–{hi:.2f}%`"
            poison_l1_parts.append(f"{rng_txt} (`{ml}`)")
        if l123_f1s:
            lo, hi = min(l123_f1s), max(l123_f1s)
            rng_txt = f"`{lo:.2f}%`" if abs(hi - lo) < 0.005 else f"`{lo:.2f}%–{hi:.2f}%`"
            poison_l123_parts.append(f"{rng_txt} (`{ml}`)")
    poison_l1_summary = " và ".join(poison_l1_parts) if poison_l1_parts else "`N/A`"
    poison_l123_summary = " và ".join(poison_l123_parts) if poison_l123_parts else "`N/A`"

    if p1_tot == 0 and p3_tot == 0:
        poison_bullet = (
            "2. **Giới hạn của Hash trước Model Poisoning (`0/0` L1-only, `0/0` L1+L2+L3):** "
            "Chưa đủ bằng chứng thử nghiệm đầu độc trong tập sự kiện đầu vào."
        )
    else:
        if p1_tot == 0:
            l1_poison_clause = "chưa có mẫu đầu độc ở chế độ `layer1_hash_ledger`"
        elif p1_byp == p1_tot:
            l1_poison_clause = (
                f"`layer1_hash_ledger` cho qua toàn bộ `{p1_byp}/{p1_tot}` ca đầu độc có hash hợp lệ "
                f"(sau tổng hợp, `Macro-F1` ở mức {poison_l1_summary})"
            )
        else:
            l1_poison_clause = (
                f"`layer1_hash_ledger` để lọt `{p1_byp}/{p1_tot}` ca đầu độc có hash hợp lệ "
                f"(sau tổng hợp, `Macro-F1` ở mức {poison_l1_summary})"
            )
        if p3_tot == 0:
            l123_poison_clause = "chưa có mẫu đối chứng ở chế độ `three_layer_gate`"
        else:
            l123_poison_clause = (
                f"khi bật `three_layer_gate`, hệ thống cách ly `{p3_quar}/{p3_tot}` ca đầu độc "
                f"(`Macro-F1` ở mức {poison_l123_summary}). Kết quả này chỉ áp dụng cho các kịch bản đã thử"
            )
        poison_bullet = (
            f"2. **Đầu độc có hash hợp lệ (`{p1_byp}/{p1_tot}` L1 bypass).** "
            f"Khi client bị chiếm quyền đăng ký hash hợp lệ qua gateway lên sổ cái, {l1_poison_clause}. {l123_poison_clause[0].upper()}{l123_poison_clause[1:]}."
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Kết luận ranh giới `REQ-09` & Giới hạn trung thực",
            "",
            l1_bullet,
            poison_bullet,
            "3. **Các phần còn `PENDING`:**",
        ]
    )
    for item in report_data["limitations_and_pending"]:
        lines.append(f"   - {item}")

    lines.append("")
    lines.append("### Mã SHA-256 đầu vào `W09-A2` đã xác minh")
    for name, digest in prov["artifact_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.append("")
    return "\n".join(lines)


def run_w09_a3_pipeline(w09_a2_root: Path, out_root: Path) -> dict[str, Any]:
    """Execute full W09-A3 validation, metric computation, charting, and Markdown export."""
    report_data = evaluate_w09_a3_from_artifacts(w09_a2_root)

    res_dir = out_root / "results" / "w09_a3"
    fig_dir = res_dir / "figures"
    rep_dir = out_root / "reports" / "a3" / "week09"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    within_csv = res_dir / "w09_a3_within_round_before_after.csv"
    pair_csv = res_dir / "w09_a3_defense_counterfactual_pairs.csv"
    summary_json = res_dir / "w09_a3_before_after_summary.json"
    analysis_md = rep_dir / "W09_A3_BEFORE_AFTER_ANALYSIS.md"

    export_within_round_csv(report_data["within_round_metrics"], within_csv)
    export_counterfactual_csv(report_data["counterfactual_defense_pairs"], pair_csv)

    fig1 = plot_before_after_macro_f1_by_scenario(
        report_data["within_round_metrics"],
        fig_dir / "fig1_w09_a3_before_after_macro_f1_by_scenario.png",
        dataset_scope=str(report_data["provenance"].get("dataset_scope") or ""),
    )
    fig2 = plot_counterfactual_defense_rescue(
        report_data["counterfactual_defense_pairs"],
        fig_dir / "fig2_w09_a3_defense_counterfactual_rescue.png",
    )
    fig3 = plot_security_rates_and_per_class_fnr(
        report_data["security_kpis"],
        report_data["within_round_metrics"],
        fig_dir / "fig3_w09_a3_security_gate_rates_and_per_class_fnr.png",
    )

    rel_figs = [f.relative_to(out_root).as_posix() for f in (fig1, fig2, fig3)]
    full_payload = {
        **report_data,
        "generated_outputs": {
            "within_round_csv": within_csv.relative_to(out_root).as_posix(),
            "counterfactual_pairs_csv": pair_csv.relative_to(out_root).as_posix(),
            "analysis_markdown": analysis_md.relative_to(out_root).as_posix(),
            "figures": rel_figs,
        },
    }
    summary_json.write_text(
        json.dumps(full_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    analysis_md.write_text(
        render_before_after_analysis_markdown(full_payload),
        encoding="utf-8",
        newline="\n",
    )
    return full_payload
