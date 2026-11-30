#!/usr/bin/env python3
"""Sinh bang tong hop + bieu do EDA tu cac bang THAT da co (B3 EDA v1 chay 15/11, B1 verify 13/11).

Khong doc du lieu raw. Moi con so trong outputs/eda_real deu truy duoc ve inputs/.
Cac cot "derived_*" la so suy ra bang phep tinh don gian tu inputs (cong thuc ghi trong ten cot/README).
Can: pandas, matplotlib.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

CSV_FILES = ["DoS_dataset.csv", "Fuzzy_dataset.csv", "gear_dataset.csv", "RPM_dataset.csv"]
ALL_FILES = [*CSV_FILES, "normal_run_data.txt"]
SHORT = {"DoS_dataset.csv": "DoS", "Fuzzy_dataset.csv": "Fuzzy", "gear_dataset.csv": "gear",
         "RPM_dataset.csv": "RPM", "normal_run_data.txt": "normal TXT"}
# Timestamp sau gap (giong nhau o ca 4 file, xem timestamp_gaps.csv) va timestamp cuoi file (B1 README).
TAIL_START_TS = 1478200727.419470
END_TS = 1478201209.058944


def build_summary(inp: Path) -> pd.DataFrame:
    b3, b1 = inp / "b3_real_tables", inp / "b1_verification"
    overview = pd.read_csv(b3 / "overview.csv").set_index("source_file")
    labels = pd.read_csv(b3 / "label_distribution.csv").pivot(index="source_file", columns="label", values="count").fillna(0).astype(int)
    gaps = pd.read_csv(b3 / "timestamp_gaps.csv").set_index("source_file")
    b1sum = pd.read_csv(b1 / "summary.csv").set_index("file")
    dur = pd.read_csv(b1 / "timestamp_duration_min.csv").set_index("source_file")
    tail = pd.read_csv(inp / "b1w02_real_run" / "tail_summary.csv").set_index("source_file")

    rows = []
    for f in ALL_FILES:
        valid = int(overview.loc[f, "valid"])
        normal, attack = int(labels.loc[f].get(0, 0)), int(labels.loc[f].get(1, 0))
        row = {
            "source_file": f, "records": int(overview.loc[f, "records"]), "valid": valid,
            "malformed": int(overview.loc[f, "malformed"]), "label0_normal": normal, "label1_attack": attack,
            "attack_pct": round(100 * attack / valid, 2) if f in CSV_FILES else None,
            "label_provenance": "observed_flag" if f in CSV_FILES else "inferred_from_source",
            "unique_can_ids_b1": int(b1sum.loc[f, "unique_ids"]),
            "duration_min_b1": float(dur.loc[f, "duration_min_b1"]),
            "large_gaps": int(overview.loc[f, "large_timestamp_gaps"]),
        }
        if f in CSV_FILES:
            gap_line, gap_s = int(gaps.loc[f, "line_number"]), float(gaps.loc[f, "gap_seconds"])
            row.update({
                "gap_line": gap_line, "gap_seconds": round(gap_s, 6),
                "derived_pre_gap_rows": gap_line - 1,
                "derived_tail_rows": int(overview.loc[f, "records"]) - gap_line + 1,
                "tail_T_measured": int(tail.loc[f, "tail_T"]), "tail_R_measured": int(tail.loc[f, "tail_R"]),
                "derived_capture_min_excl_gap": round(row["duration_min_b1"] - gap_s / 60, 1),
                "derived_pre_gap_min_approx": round(row["duration_min_b1"] - gap_s / 60 - (END_TS - TAIL_START_TS) / 60, 1),
            })
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in ["gap_line", "derived_pre_gap_rows", "derived_tail_rows", "tail_T_measured", "tail_R_measured"]:
        df[col] = df[col].astype("Int64")
    # Doi chieu so do that cua doan duoi voi so suy ra tu dong gap: phai bang nhau
    c = df[df.source_file.isin(CSV_FILES)]
    assert (c.derived_tail_rows == c.tail_T_measured + c.tail_R_measured).all(), "tail rows mismatch"
    # Doan duoi co 0 nhan T (do), nen moi T nam o truoc gap
    df["derived_pre_gap_normal"] = df.label0_normal - df.tail_R_measured
    df["derived_pre_gap_attack_pct"] = (100 * (df.label1_attack - df.tail_T_measured) /
                                        (df.derived_pre_gap_rows.astype("float"))).round(2)
    return df


def build_dedup(s: pd.DataFrame) -> pd.DataFrame:
    """Tong so khi doan duoi giong nhau chi tinh 1 lan (bo 3 trong 4 ban sao)."""
    csv_rows = s[s.source_file.isin(CSV_FILES)]
    tail_rows = int(csv_rows.derived_tail_rows.iloc[0])
    dup = tail_rows * (len(csv_rows) - 1)
    out = []
    for scope, valid, normal in [("4 file CSV", int(csv_rows.valid.sum()), int(csv_rows.label0_normal.sum())),
                                 ("4 file CSV + normal TXT", int(s.valid.sum()), int(s.label0_normal.sum()))]:
        attack = int(s.label1_attack.sum())
        out.append({"scope": scope, "valid_as_is": valid, "duplicate_rows_removed": dup,
                    "valid_dedup": valid - dup, "normal_as_is": normal, "normal_dedup": normal - dup,
                    "attack": attack, "attack_pct_as_is": round(100 * attack / valid, 2),
                    "attack_pct_dedup": round(100 * attack / (valid - dup), 2)})
    return pd.DataFrame(out)


def build_dlc(inp: Path) -> pd.DataFrame:
    d = pd.read_csv(inp / "b3_real_tables" / "dlc_distribution.csv")
    pv = d.pivot(index="source_file", columns="dlc", values="count").fillna(0).astype(int).reindex(ALL_FILES)
    pv.columns = [f"dlc_{c}" for c in pv.columns]
    return pv.reset_index()


def build_attack_id(inp: Path) -> pd.DataFrame:
    t = pd.read_csv(inp / "b3_real_tables" / "top_can_ids_by_label.csv", dtype={"can_id": str})
    spec = {"DoS_dataset.csv": "0000", "gear_dataset.csv": "043f", "RPM_dataset.csv": "0316"}
    rows = []
    for f, cid in spec.items():
        sub = t[(t.source_file == f) & (t.can_id == cid)].set_index("label")["count"]
        if 0 in sub.index:
            r_count, r_src = int(sub[0]), "b3_top20_table"
        elif f == "DoS_dataset.csv":
            # B1 README: so tin co ID 0000 (587.521) dung bang so nhan T => khong co 0000 voi Flag R
            r_count, r_src = 0, "b1_readme_note_id0000_count_equals_T_count"
        else:
            r_count, r_src = None, "not_in_top20_unknown"
        rows.append({"source_file": f, "attack_can_id": cid, "as_attack_T": int(sub.get(1, 0)),
                     "as_normal_R": r_count, "as_normal_R_source": r_src})
    df = pd.DataFrame(rows)
    df["as_normal_R"] = df["as_normal_R"].astype("Int64")
    return df


def fig_labels(s: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(s))
    ax.bar(x, s.label0_normal / 1e6, label="label 0 (normal)", color="#4c78a8")
    ax.bar(x, s.label1_attack / 1e6, bottom=s.label0_normal / 1e6, label="label 1 (attack, Flag T)", color="#e45756")
    for i, r in s.iterrows():
        txt = f"{r.attack_pct:.1f}% T" if pd.notna(r.attack_pct) else "nhãn suy ra"
        ax.text(i, (r.label0_normal + r.label1_attack) / 1e6 + 0.05, txt, ha="center", fontsize=9)
    ax.set_xticks(list(x), [SHORT[f] for f in s.source_file])
    ax.set_ylabel("Số bản ghi hợp lệ (triệu)")
    ax.set_title("Phân phối nhãn theo file (dữ liệu thật, B3 EDA v1)")
    ax.set_ylim(0, 5.8)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "label_distribution.png", dpi=150)
    plt.close(fig)


def fig_composition(s: pd.DataFrame, out: Path) -> None:
    c = s[s.source_file.isin(CSV_FILES)].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(c))
    ax.bar(x, c.label1_attack / 1e6, label="attack (Flag T), chỉ nằm trước gap", color="#e45756")
    ax.bar(x, c.derived_pre_gap_normal / 1e6, bottom=c.label1_attack / 1e6, label="normal trước gap (riêng từng file)", color="#4c78a8")
    ax.bar(x, c.tail_R_measured.astype(float) / 1e6, bottom=(c.label1_attack + c.derived_pre_gap_normal) / 1e6,
           label="normal đoạn đuôi (GIỐNG HỆT ở cả 4 file)", color="#f58518", hatch="//", edgecolor="white")
    for i, r in c.iterrows():
        ax.text(i, r.records / 1e6 + 0.05, f"attack {r.derived_pre_gap_attack_pct:.1f}% phần trước gap", ha="center", fontsize=8)
    ax.set_xticks(list(x), [SHORT[f] for f in c.source_file])
    ax.set_ylim(0, 5.8)
    ax.set_ylabel("Số dòng (triệu)")
    ax.set_title("Thành phần mỗi file CSV: đoạn đuôi toàn nhãn R và trùng ở cả 4 file")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "label_composition.png", dpi=150)
    plt.close(fig)


def fig_dlc(d: pd.DataFrame, out: Path) -> None:
    cols = [c for c in d.columns if c.startswith("dlc_")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(cols)
    for j, c in enumerate(cols):
        ax.bar([i + j * width for i in range(len(d))], d[c].replace(0, float("nan")), width, label=c.replace("dlc_", "DLC "))
    ax.set_yscale("log")
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(d))], [SHORT[f] for f in d.source_file])
    ax.set_ylabel("Số bản ghi (log)")
    ax.set_title("Phân phối DLC theo file: DLC không cố định 8")
    ax.set_ylim(top=1e8)
    ax.legend(loc="upper center", ncol=len(cols))
    fig.tight_layout()
    fig.savefig(out / "dlc_distribution.png", dpi=150)
    plt.close(fig)


def fig_segments(s: pd.DataFrame, out: Path) -> None:
    c = s[s.source_file.isin(CSV_FILES)].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(range(len(c)), c.derived_pre_gap_rows / 1e6, label="trước gap", color="#72b7b2")
    ax.barh(range(len(c)), c.derived_tail_rows / 1e6, left=c.derived_pre_gap_rows / 1e6, label="đoạn đuôi sau gap", color="#f58518")
    for i, r in c.iterrows():
        gap_txt = f"{r.gap_seconds:.0f} giây" if r.gap_seconds < 60 else f"{r.gap_seconds / 60:.1f} phút"
        ax.text((r.derived_pre_gap_rows + r.derived_tail_rows) / 1e6 + 0.05, i,
                f"gap {gap_txt}; đuôi {int(r.derived_tail_rows):,}".replace(",", "."), va="center", fontsize=8)
    ax.set_yticks(range(len(c)), [SHORT[f] for f in c.source_file])
    ax.invert_yaxis()
    ax.set_xlim(0, 8.2)
    ax.set_xlabel("Số dòng (triệu)")
    ax.set_title("Vị trí gap: đoạn đuôi luôn 891.068 dòng ở cả 4 file")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "gap_segments.png", dpi=150)
    plt.close(fig)


def fig_attack_id(a: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(a))
    ax.bar([i - 0.2 for i in x], a.as_attack_T / 1e3, 0.4, label="Flag T", color="#e45756")
    ax.bar([i + 0.2 for i in x], a.as_normal_R.fillna(0).astype(float) / 1e3, 0.4, label="Flag R", color="#4c78a8")
    ax.set_xticks(list(x), [f"{SHORT[f]}\nID {i}" for f, i in zip(a.source_file, a.attack_can_id)])
    ax.set_ylabel("Số bản ghi (nghìn)")
    ax.set_title("CAN ID đặc trưng của tấn công: DoS tách rõ, gear/RPM lẫn với normal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "attack_id_vs_normal.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--inputs", type=Path, default=root / "inputs")
    ap.add_argument("--output-dir", type=Path, default=root / "outputs" / "eda_real")
    a = ap.parse_args()
    tables, figs = a.output_dir / "tables", a.output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    summary, dlc, attack_id = build_summary(a.inputs), build_dlc(a.inputs), build_attack_id(a.inputs)
    summary.to_csv(tables / "eda_summary_by_file.csv", index=False)
    build_dedup(summary).to_csv(tables / "dedup_totals.csv", index=False)
    dlc.to_csv(tables / "dlc_by_file_wide.csv", index=False)
    attack_id.to_csv(tables / "attack_id_vs_normal.csv", index=False)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig_labels(summary, figs)
    fig_composition(summary, figs)
    fig_dlc(dlc, figs)
    fig_segments(summary, figs)
    fig_attack_id(attack_id, figs)
    print("done:", a.output_dir)


if __name__ == "__main__":
    main()
