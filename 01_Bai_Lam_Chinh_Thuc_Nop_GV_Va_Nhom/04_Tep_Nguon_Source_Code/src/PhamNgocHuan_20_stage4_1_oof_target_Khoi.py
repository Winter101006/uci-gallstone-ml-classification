# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 4.1 (Mục 2.4c — Bước 1): Xây dựng biến đầu ra liên tục bằng OOF Logistic
Người thực hiện : Nguyễn Tuấn Khôi (MSV: 24002031)
Nguyên tắc chống rò rỉ tuyệt đối:
  - Không bao giờ huấn luyện Logistic trên toàn bộ 319 mẫu để sinh nhãn hồi quy.
  - Tại mỗi tỷ lệ chia (4:1, 7:3, 6:4), chọn C* bằng CV 5x3 trên riêng Train.
  - Sinh y_reg_train bằng xác suất ngoài fold (OOF, Stratified 5-Fold trên Train).
  - Sinh y_reg_test bằng refit 1 lần trên toàn Train rồi dự đoán trên Test (0 chạm y_test).
  - Xuất kèm thang log-odds (z = w^T x + b) làm nhánh đối chiếu lý thuyết cho SVR.
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

sys.dont_write_bytecode = True
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(
        os.environ.get("TEMP", os.path.expanduser("~")), "matplotlib_cache"
    )

import matplotlib
if matplotlib.get_backend().lower() != "agg" and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from PhamNgocHuan_20_data_loader_unified import (
    RANDOM_STATE,
    RETAINED_COLS,
    SHORT_VN_NAMES,
    SPLIT_CONFIGS,
    build_preprocessor,
    load_raw_split,
    make_cv_splits,
    resolve_project_dirs,
    select_best_cv_record,
)

from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

plt.rcParams["font.sans-serif"] = ["Arial", "Segoe UI", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

NAVY = "#0f2744"
TEAL = "#0f766e"
RED = "#b91c1c"
BLUE = "#1d4ed8"
AMBER = "#b45309"

LR_C_GRID = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0]


def _select_best_c_logistic(X_sub, y_sub, c_candidates=LR_C_GRID, seed=RANDOM_STATE, n_splits=5, n_repeats=1):
    """Chọn hệ số C cho Logistic L2 chỉ trên (X_sub, y_sub) với tiền xử lý nằm kín trong từng fold."""
    cv_splits = make_cv_splits(X_sub, y_sub, n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    fold_cache = []
    for f_tr, f_va in cv_splits:
        pre = build_preprocessor(scale_binary=False)
        Ztr_f = pre.fit_transform(X_sub.iloc[f_tr])
        Zva_f = pre.transform(X_sub.iloc[f_va])
        fold_cache.append((Ztr_f, Zva_f, y_sub.iloc[f_tr].values, y_sub.iloc[f_va].values))

    c_records = []
    for c_val in c_candidates:
        aucs, f1s, accs = [], [], []
        for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache:
            clf = LogisticRegression(C=c_val, max_iter=2000).fit(Ztr_f, ytr_f)
            yp_f = clf.predict(Zva_f)
            aucs.append(roc_auc_score(yva_f, clf.predict_proba(Zva_f)[:, 1]))
            f1s.append(f1_score(yva_f, yp_f, average="macro", zero_division=0))
            accs.append(accuracy_score(yva_f, yp_f))
        c_records.append({
            "C": float(c_val),
            "CV_ROC_AUC_Mean": float(np.mean(aucs)),
            "CV_ROC_AUC_Std": float(np.std(aucs)),
            "CV_F1_Macro_Mean": float(np.mean(f1s)),
            "CV_Acc_Mean": float(np.mean(accs)),
        })
    return select_best_cv_record(c_records)


def generate_oof_and_test_targets(
    X_tr, y_tr, X_te, c_candidates=LR_C_GRID, seed=RANDOM_STATE,
    oof_splits=5, c_splits=5, c_repeats=1, refit_c_repeats=3,
):
    """
    Sinh điểm phân loại liên tục OOF (Train) và refit (Test) cách ly hoàn toàn y_te
    VÀ chọn C kín trong từng fold tạo OOF (f_va không ảnh hưởng tới C_fold hay scaler hay trọng số).
    """
    skf = StratifiedKFold(n_splits=oof_splits, shuffle=True, random_state=seed)
    y_prob_tr = np.zeros(len(X_tr), dtype=float)
    y_logit_tr = np.zeros(len(X_tr), dtype=float)
    oof_fold_cs = []
    for f_tr, f_va in skf.split(X_tr, y_tr):
        rec_f = _select_best_c_logistic(
            X_tr.iloc[f_tr], y_tr.iloc[f_tr],
            c_candidates=c_candidates, seed=seed, n_splits=c_splits, n_repeats=c_repeats,
        )
        c_f = float(rec_f["C"])
        oof_fold_cs.append(c_f)
        pipe = Pipeline([
            ("pre", build_preprocessor(scale_binary=False)),
            ("lr", LogisticRegression(C=c_f, max_iter=2000)),
        ])
        pipe.fit(X_tr.iloc[f_tr], y_tr.iloc[f_tr])
        y_prob_tr[f_va] = pipe.predict_proba(X_tr.iloc[f_va])[:, 1]
        y_logit_tr[f_va] = pipe.decision_function(X_tr.iloc[f_va])

    best_c_rec = _select_best_c_logistic(
        X_tr, y_tr,
        c_candidates=c_candidates, seed=seed, n_splits=5, n_repeats=refit_c_repeats,
    )
    best_c = float(best_c_rec["C"])
    pipe_full = Pipeline([
        ("pre", build_preprocessor(scale_binary=False)),
        ("lr", LogisticRegression(C=best_c, max_iter=2000)),
    ]).fit(X_tr, y_tr)
    y_prob_te = pipe_full.predict_proba(X_te)[:, 1].astype(float)
    y_logit_te = pipe_full.decision_function(X_te).astype(float)

    assert np.all(np.isfinite(y_prob_tr)) and np.all(np.isfinite(y_prob_te))
    assert np.all((y_prob_tr >= 0.0) & (y_prob_tr <= 1.0))
    assert np.all((y_prob_te >= 0.0) & (y_prob_te <= 1.0))
    assert np.all(np.isfinite(y_logit_tr)) and np.all(np.isfinite(y_logit_te))

    return {
        "best_C": best_c,
        "oof_fold_Cs": oof_fold_cs,
        "cv_auc_mean": best_c_rec["CV_ROC_AUC_Mean"],
        "cv_auc_std": best_c_rec["CV_ROC_AUC_Std"],
        "y_prob_tr": y_prob_tr,
        "y_prob_te": y_prob_te,
        "y_logit_tr": y_logit_tr,
        "y_logit_te": y_logit_te,
    }


def main():
    _, _, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage4_regression")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_4c_tao_dau_ra_oof")
    os.makedirs(dir_proc, exist_ok=True)
    os.makedirs(dir_out, exist_ok=True)

    print("=" * 84)
    print("GIAI ĐOẠN 4.1 (MỤC 2.4c): TẠO ĐẦU RA LIÊN TỤC TỪ XÁC SUẤT OOF LOGISTIC L2")
    print("=" * 84)

    audit_rows = []
    targets_pkg = {}

    for key, cfg in SPLIT_CONFIGS.items():
        ratio = cfg["ratio_str"]
        X_tr, X_te, y_tr, y_te, tr_idx, te_idx = load_raw_split(ratio=ratio)
        t_out = generate_oof_and_test_targets(X_tr, y_tr, X_te)

        ks_stat, ks_p = ks_2samp(t_out["y_prob_tr"], t_out["y_prob_te"])
        oof_auc = float(roc_auc_score(y_tr.values, t_out["y_prob_tr"]))
        te_auc = float(roc_auc_score(y_te.values, t_out["y_prob_te"]))
        oof_acc = float(accuracy_score(y_tr.values, (t_out["y_prob_tr"] >= 0.5).astype(int)))
        te_acc = float(accuracy_score(y_te.values, (t_out["y_prob_te"] >= 0.5).astype(int)))

        targets_pkg[ratio] = {
            **t_out,
            "train_indices": tr_idx,
            "val_indices": te_idx,
            "y_cls_tr": y_tr.values.astype(int),
            "y_cls_te": y_te.values.astype(int),
        }

        audit_rows.append({
            "Ty_Le": ratio,
            "Vai_Tro": cfg["role"],
            "N_Train": int(len(X_tr)),
            "N_Test": int(len(X_te)),
            "C_Toi_Uu_CV": t_out["best_C"],
            "C_Theo_5Fold_OOF": str(t_out["oof_fold_Cs"]),
            "OOF_Train_AUC": round(oof_auc, 4),
            "OOF_Train_Acc (%)": round(oof_acc * 100, 2),
            "Test_Refit_AUC": round(te_auc, 4),
            "Test_Refit_Acc (%)": round(te_acc * 100, 2),
            "Prob_Tr_Mean": round(float(t_out["y_prob_tr"].mean()), 4),
            "Prob_Tr_Std": round(float(t_out["y_prob_tr"].std()), 4),
            "Prob_Tr_MinMax": f"[{t_out['y_prob_tr'].min():.4f}, {t_out['y_prob_tr'].max():.4f}]",
            "Prob_Te_Mean": round(float(t_out["y_prob_te"].mean()), 4),
            "Prob_Te_Std": round(float(t_out["y_prob_te"].std()), 4),
            "Prob_Te_MinMax": f"[{t_out['y_prob_te'].min():.4f}, {t_out['y_prob_te'].max():.4f}]",
            "Logit_Tr_MinMax": f"[{t_out['y_logit_tr'].min():.2f}, {t_out['y_logit_tr'].max():.2f}]",
            "Logit_Te_MinMax": f"[{t_out['y_logit_te'].min():.2f}, {t_out['y_logit_te'].max():.2f}]",
            "KS_Stat_Tr_vs_Te": round(float(ks_stat), 4),
            "KS_p_value": round(float(ks_p), 4),
        })
        print(f"  - {ratio} | C*={t_out['best_C']:<4} | OOF AUC={oof_auc:.4f} (Acc={oof_acc*100:.2f}%) | "
              f"Test AUC={te_auc:.4f} (Acc={te_acc*100:.2f}%) | KS={ks_stat:.4f} (p={ks_p:.3f})")

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(os.path.join(dir_out, "bang_01_kiem_toan_dau_ra_oof_logistic_3_ty_le.csv"), index=False, encoding="utf-8-sig")

    # Tương quan Spearman giữa y_prob (OOF Train 4:1) và toàn bộ 32 thuộc tính đầu vào
    X_tr4, X_te4, y_tr4, y_te4, _, _ = load_raw_split("4:1")
    t4 = targets_pkg["4:1"]
    corr_rows = []
    for col in RETAINED_COLS:
        vals = X_tr4[col].values.astype(float)
        rho, pval = spearmanr(vals, t4["y_prob_tr"])
        rho_lbl, _ = spearmanr(vals, y_tr4.values.astype(float))
        corr_rows.append({
            "Thuoc_Tinh_Goc": col,
            "Ten_Viet": SHORT_VN_NAMES.get(col, col),
            "Spearman_vs_OOF_Prob": round(float(rho), 4),
            "Abs_Spearman": round(abs(float(rho)), 4),
            "p_value": float(pval),
            "Spearman_vs_NhanGoc": round(float(rho_lbl), 4),
        })
    df_corr = pd.DataFrame(corr_rows).sort_values("Abs_Spearman", ascending=False).head(15).reset_index(drop=True)
    df_corr.to_csv(os.path.join(dir_out, "bang_02_tuong_quan_dau_ra_oof_voi_dac_trung_sinh_hoc.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(dir_proc, "oof_targets.pkl"), "wb") as f:
        pickle.dump(targets_pkg, f)

    # ------------------------------------------------------------------
    # Biểu đồ 1: Phân bố OOF Train vs Test & Đường cong Sigmoid Logit -> Prob (4:1)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.2, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.25})
    bins = np.linspace(0.0, 1.0, 17)
    axL.hist(t4["y_prob_tr"], bins=bins, density=True, alpha=0.38, color=NAVY, edgecolor=NAVY, linewidth=0.9,
             label=f"Huấn luyện OOF (n = 255, TB = {t4['y_prob_tr'].mean():.3f})")
    axL.hist(t4["y_prob_te"], bins=bins, density=True, alpha=0.40, color=TEAL, edgecolor=TEAL, linewidth=0.9,
             label=f"Kiểm tra refit (n = 64, TB = {t4['y_prob_te'].mean():.3f})")
    sns.kdeplot(t4["y_prob_tr"][y_tr4.values == 0], clip=(0, 1), bw_adjust=0.75, color=BLUE, linewidth=1.8, linestyle="--", label="OOF — Mã 0 (Đối chứng)", ax=axL)
    sns.kdeplot(t4["y_prob_tr"][y_tr4.values == 1], clip=(0, 1), bw_adjust=0.75, color=RED, linewidth=1.8, linestyle="--", label="OOF — Mã 1 (Có sỏi)", ax=axL)
    axL.axvline(0.5, color="#334155", linestyle=":", linewidth=1.4, label="Ngưỡng 0.50")
    axL.set_xlim(-0.02, 1.02)
    axL.set_xlabel("Điểm phân loại mục tiêu P(Mã 1 | x) từ Logistic L2", fontsize=9.8, fontweight="bold")
    axL.set_ylabel("Mật độ xác suất", fontsize=9.8, fontweight="bold")
    ks4 = df_audit[df_audit["Ty_Le"] == "4:1"].iloc[0]
    axL.set_title(f"Phân bố đầu ra OOF Train vs. Test (4:1)\nKS = {ks4['KS_Stat_Tr_vs_Te']:.3f} (p = {ks4['KS_p_value']:.3f} — chưa bác bỏ khác biệt)", fontsize=10.6, fontweight="bold", color=NAVY)
    axL.legend(fontsize=7.9, loc="upper center", frameon=True)
    axL.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    z_grid = np.linspace(-8.0, 8.0, 400)
    axR.plot(z_grid, 1.0 / (1.0 + np.exp(-z_grid)), color=NAVY, linewidth=2.0, alpha=0.75, label=r"Đường cong Sigmoid $\sigma(z)$")
    z_clip_tr = np.clip(t4["y_logit_tr"], -8.0, 8.0)
    axR.scatter(z_clip_tr[y_tr4.values == 0], t4["y_prob_tr"][y_tr4.values == 0], c=TEAL, s=22, alpha=0.72, edgecolors="white", linewidths=0.3, label="Train OOF (0)")
    axR.scatter(z_clip_tr[y_tr4.values == 1], t4["y_prob_tr"][y_tr4.values == 1], c=RED, s=22, alpha=0.72, edgecolors="white", linewidths=0.3, label="Train OOF (1)")
    axR.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    axR.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    axR.set_xlim(-8.3, 8.3)
    axR.set_ylim(-0.06, 1.06)
    axR.set_xlabel(r"Điểm Log-odds $z = w^\top x + b$ (giới hạn hiển thị $[-8, 8]$)", fontsize=9.8, fontweight="bold")
    axR.set_ylabel(r"Xác suất mục tiêu $p = \sigma(z)$", fontsize=9.8, fontweight="bold")
    axR.set_title("Ánh xạ phi tuyến Sigmoid giữa thang Log-odds và Xác suất\n(Nguyên nhân SVR tuyến tính vượt biên [0, 1] ở 2 đầu)", fontsize=10.6, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.0, loc="center right", frameon=True)
    axR.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "01_oof_target_phan_bo_train_vs_test_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Top 12 tương quan Spearman & scatter CRP / Vitamin D vs y_prob
    # ------------------------------------------------------------------
    fig, (axL, axR1, axR2) = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0], "wspace": 0.30})
    top12 = df_corr.head(12).iloc[::-1]
    colors_bar = [RED if v >= 0 else TEAL for v in top12["Spearman_vs_OOF_Prob"]]
    axL.barh(top12["Ten_Viet"], top12["Spearman_vs_OOF_Prob"], color=colors_bar, alpha=0.88)
    axL.axvline(0.0, color="#334155", linewidth=0.9)
    for i, (_, r) in enumerate(top12.iterrows()):
        offset = 0.02 if r["Spearman_vs_OOF_Prob"] >= 0 else -0.02
        ha = "left" if r["Spearman_vs_OOF_Prob"] >= 0 else "right"
        axL.text(r["Spearman_vs_OOF_Prob"] + offset, i, f"{r['Spearman_vs_OOF_Prob']:+.3f}", va="center", ha=ha, fontsize=7.8, fontweight="bold", color=NAVY)
    axL.set_xlim(-0.82, 0.82)
    axL.set_xlabel("Tương quan Spearman (ρ) với điểm phân loại OOF", fontsize=9.5, fontweight="bold")
    axL.set_title("Top 12 thuộc tính tương quan với điểm Logistic OOF\n(Tập huấn luyện 4:1 · 255 mẫu · mô tả, không nhân quả)", fontsize=10.1, fontweight="bold", color=NAVY)
    axL.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    for ax, col_x, xlab in [
        (axR1, "C-Reactive Protein (CRP)", "CRP (mg/L, trục log1p)"),
        (axR2, "Vitamin D", "Vitamin D (ng/mL)"),
    ]:
        xv = np.log1p(np.maximum(0.0, X_tr4[col_x].values)) if "CRP" in col_x else X_tr4[col_x].values
        for cls_id, col_c, lab in [(0, TEAL, "Mã 0 (Đối chứng)"), (1, RED, "Mã 1 (Có sỏi)")]:
            m = y_tr4.values == cls_id
            ax.scatter(xv[m], t4["y_prob_tr"][m], c=col_c, s=26, alpha=0.72, edgecolors="white", linewidths=0.3, label=lab)
        rho_v = spearmanr(X_tr4[col_x].values, t4["y_prob_tr"]).statistic
        ax.set_xlabel(xlab, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Điểm phân loại OOF (Logistic)", fontsize=9.5, fontweight="bold")
        ax.set_title(f"{SHORT_VN_NAMES[col_x]} vs. Điểm Logistic OOF\n(Spearman ρ = {rho_v:+.3f})", fontsize=10.2, fontweight="bold", color=NAVY)
        ax.legend(fontsize=7.9, frameon=True)
        ax.grid(linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.savefig(os.path.join(dir_out, "02_oof_target_tuong_quan_sinh_hoc_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất oof_targets.pkl, 2 bảng CSV & 2 biểu đồ vào: {dir_out}")


if __name__ == "__main__":
    main()
