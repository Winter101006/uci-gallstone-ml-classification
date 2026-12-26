# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 4.2 (Mục 2.4c — Mô hình hồi quy 1): K-NN Regression
Người thực hiện : Phạm Ngọc Huân (MSV: 24002015 — Trưởng nhóm)
Cấu hình thực nghiệm:
  - Không gian chính: Dữ liệu gốc (32D) vs. PCA 11D (~1/3 của 32 chiều, giữ ~88.2% p.sai).
  - Đối chiếu phụ: Kernel PCA 11D (Cosine) qua 3 tỷ lệ & thang Log-odds (4:1).
  - Tinh chỉnh CV RepeatedKFold(5x3) trong Pipeline theo tiêu chí chính RMSE nhỏ nhất.
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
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
    PCA_REG_COMPONENTS,
    SPLIT_CONFIGS,
    build_kpca_transformer,
    build_preprocessor,
    evaluate_regression_predictions,
    load_raw_split,
    make_reg_cv_splits,
    resolve_project_dirs,
    round_hu,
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

K_RANGE = list(range(1, 26))
WEIGHTS_LIST = ["uniform", "distance"]
P_LIST = [1, 2]
SPACE_LABELS = {"raw": "Gốc (32D)", "pca11": "PCA (11D)", "kpca11": "Kernel PCA (11D)"}


def make_knn_reg_pipe(space, k, weights, p_metric):
    steps = [("pre", build_preprocessor(scale_binary=False))]
    if space == "pca11":
        steps.append(("dim", PCA(n_components=PCA_REG_COMPONENTS, svd_solver="full")))
    elif space == "kpca11":
        steps.append(("dim", build_kpca_transformer("cosine", n_components=PCA_REG_COMPONENTS)))
    steps.append(("reg", KNeighborsRegressor(n_neighbors=k, weights=weights, p=p_metric)))
    return Pipeline(steps)


def tune_knn_reg(X_tr, yreg_tr, X_te, yreg_te, y_cls_te, ratio, role, space, target_mode):
    cv_splits = make_reg_cv_splits(X_tr, n_splits=5, n_repeats=3)
    fold_cache = []
    for f_tr, f_va in cv_splits:
        pre = build_preprocessor(scale_binary=False)
        Ztr_f = pre.fit_transform(X_tr.iloc[f_tr])
        Zva_f = pre.transform(X_tr.iloc[f_va])
        if space == "pca11":
            dim = PCA(n_components=PCA_REG_COMPONENTS, svd_solver="full")
            Ztr_f, Zva_f = dim.fit_transform(Ztr_f), dim.transform(Zva_f)
        elif space == "kpca11":
            dim = build_kpca_transformer("cosine", n_components=PCA_REG_COMPONENTS)
            Ztr_f, Zva_f = dim.fit_transform(Ztr_f), dim.transform(Zva_f)
        fold_cache.append((Ztr_f, Zva_f, yreg_tr[f_tr], yreg_tr[f_va]))

    g_rows = []
    best_rec = None
    for p_m in P_LIST:
        for w_mode in WEIGHTS_LIST:
            for k in K_RANGE:
                rmses = []
                for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache:
                    yp_f = KNeighborsRegressor(n_neighbors=k, weights=w_mode, p=p_m).fit(Ztr_f, ytr_f).predict(Zva_f)
                    rmses.append(root_mean_squared_error(yva_f, yp_f))
                arr = np.asarray(rmses, dtype=float)
                rec = {
                    "Ty_Le": ratio, "Khong_Gian": space, "Thang_Muc_Tieu": target_mode,
                    "K": k, "Weights": w_mode, "P_Metric": p_m,
                    "CV_RMSE_Mean": float(arr.mean()), "CV_RMSE_Std": float(arr.std()),
                }
                g_rows.append(rec)
                if best_rec is None or rec["CV_RMSE_Mean"] < best_rec["CV_RMSE_Mean"]:
                    best_rec = rec

    pipe = make_knn_reg_pipe(space, best_rec["K"], best_rec["Weights"], best_rec["P_Metric"]).fit(X_tr, yreg_tr)
    yp_tr = pipe.predict(X_tr)
    yp_te = pipe.predict(X_te)
    clip_b = (0.0, 1.0) if target_mode == "prob" else None
    thr = 0.5 if target_mode == "prob" else 0.0
    m_tr = evaluate_regression_predictions(yreg_tr, yp_tr, clip_bounds=clip_b)
    m_te = evaluate_regression_predictions(yreg_te, yp_te, y_cls_true=y_cls_te, threshold=thr, clip_bounds=clip_b)

    # Đối chiếu quá khớp K=1 uniform
    pipe_k1 = make_knn_reg_pipe(space, 1, "uniform", 2).fit(X_tr, yreg_tr)
    m_k1_te = evaluate_regression_predictions(yreg_te, pipe_k1.predict(X_te), clip_bounds=clip_b)

    n_dim = 32 if space == "raw" else PCA_REG_COMPONENTS
    hp_str = f"K={best_rec['K']}, {best_rec['Weights']}, p={best_rec['P_Metric']}"
    summary = {
        "Mo_Hinh": "K-NN Reg",
        "Ty_Le": ratio,
        "Vai_Tro": role,
        "Khong_Gian": space,
        "So_Chieu": n_dim,
        "Thang_Muc_Tieu": target_mode,
        "Sieu_Tham_So_CV": hp_str,
        "CV_RMSE_Mean": round(best_rec["CV_RMSE_Mean"], 4),
        "CV_RMSE_Std": round(best_rec["CV_RMSE_Std"], 4),
        "Train_R2": round(m_tr["R2"], 4),
        "Train_RMSE": round(m_tr["RMSE"], 4),
        "Test_R2": round(m_te["R2"], 4),
        "Test_RMSE": round(m_te["RMSE"], 4),
        "Test_MAE": round(m_te["MAE"], 4),
        "Overfit_Gap_R2": round(m_tr["R2"] - m_te["R2"], 4),
        "Spearman_Rho": round(m_te["Spearman_Rho"], 4),
        "Pearson_r": round(m_te["Pearson_r"], 4),
        "OOB_Count": (int(m_te["OOB_Count"]) if m_te["OOB_Count"] is not None else "N/A"),
        "Clipped_R2": round(m_te["Clipped_R2"], 4),
        "Clipped_RMSE": round(m_te["Clipped_RMSE"], 4),
        "RT_Acc (%)": round_hu(m_te["RT_Acc"] * 100, 2),
        "RT_F1_Macro": round(m_te["RT_F1_Macro"], 4),
        "RT_ROC_AUC": round(m_te["RT_ROC_AUC"], 4),
        "K1_Uniform_Test_R2": round(m_k1_te["R2"], 4),
        "K1_Uniform_Test_RMSE": round(m_k1_te["RMSE"], 4),
    }
    pred_obj = {
        "model_name": "K-NN Reg", "ratio": ratio, "space": space, "target_mode": target_mode,
        "best_params": hp_str, "best_params_dict": {"K": best_rec["K"], "weights": best_rec["Weights"], "p": best_rec["P_Metric"]},
        "cv_rmse_mean": best_rec["CV_RMSE_Mean"], "y_true": yreg_te, "y_pred": yp_te,
        "y_cls_true": y_cls_te, "metrics_test": m_te, "metrics_train": m_tr,
    }
    return summary, g_rows, pred_obj


def main():
    _, _, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage4_regression")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_4c_hoi_quy_knn")
    os.makedirs(dir_out, exist_ok=True)

    with open(os.path.join(dir_proc, "oof_targets.pkl"), "rb") as f:
        targets_pkg = pickle.load(f)

    print("=" * 84)
    print("GIAI ĐOẠN 4.2 (MỤC 2.4c): MÔ HÌNH HỒI QUY K-NN REGRESSION (32D vs. PCA 11D)")
    print("=" * 84)

    grid_rows, main_rows, extra_rows = [], [], []
    preds_main, preds_extra = {}, {}

    for key, cfg in SPLIT_CONFIGS.items():
        ratio = cfg["ratio_str"]
        X_tr, X_te, y_tr, y_te, _, _ = load_raw_split(ratio=ratio)
        tgt = targets_pkg[ratio]

        for space in ["raw", "pca11", "kpca11"]:
            s_row, g_r, p_obj = tune_knn_reg(
                X_tr, tgt["y_prob_tr"], X_te, tgt["y_prob_te"], tgt["y_cls_te"],
                ratio, cfg["role"], space, "prob"
            )
            if space in ("raw", "pca11"):
                main_rows.append(s_row)
                grid_rows.extend(g_r)
                preds_main[(ratio, space)] = p_obj
                tag = "[MAIN]"
            else:
                extra_rows.append(s_row)
                preds_extra[(ratio, space, "prob")] = p_obj
                tag = "[AUX] "
            print(f"  {tag} {ratio} | {space:6s} | prob  | {s_row['Sieu_Tham_So_CV']:20s} | "
                  f"CV_RMSE={s_row['CV_RMSE_Mean']:.4f} | Test R2={s_row['Test_R2']:+.4f} | "
                  f"RMSE={s_row['Test_RMSE']:.4f} | rho={s_row['Spearman_Rho']:.4f} | RT_AUC={s_row['RT_ROC_AUC']:.4f}")

        if ratio == "4:1":
            for space in ["raw", "pca11", "kpca11"]:
                s_row, _, p_obj = tune_knn_reg(
                    X_tr, tgt["y_logit_tr"], X_te, tgt["y_logit_te"], tgt["y_cls_te"],
                    ratio, cfg["role"], space, "logit"
                )
                extra_rows.append(s_row)
                preds_extra[(ratio, space, "logit")] = p_obj
                print(f"  [LOGIT] {ratio} | {space:6s} | logit | {s_row['Sieu_Tham_So_CV']:20s} | "
                      f"CV_RMSE={s_row['CV_RMSE_Mean']:.4f} | Test R2={s_row['Test_R2']:+.4f} | RMSE={s_row['Test_RMSE']:.4f}")

    df_grid = pd.DataFrame(grid_rows)
    df_main = pd.DataFrame(main_rows)
    df_ext = pd.DataFrame(extra_rows)
    df_grid.to_csv(os.path.join(dir_out, "bang_01_luoi_cv_KNN_Regression.csv"), index=False, encoding="utf-8-sig")
    df_main.to_csv(os.path.join(dir_out, "bang_02_ket_qua_KNN_Regression_6_kich_ban_chinh.csv"), index=False, encoding="utf-8-sig")
    df_ext.to_csv(os.path.join(dir_out, "bang_03_doi_chieu_phu_KPCA11_va_Logit_KNN.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(dir_proc, "knn_reg_results.pkl"), "wb") as f:
        pickle.dump({"predictions_main": preds_main, "predictions_extra": preds_extra, "summary_main": df_main, "summary_extra": df_ext}, f)

    # ------------------------------------------------------------------
    # Biểu đồ 1: Đường cong CV RMSE theo K (4:1, Gốc 32D vs PCA 11D)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 4.9), sharey=True, gridspec_kw={"wspace": 0.16})
    for idx, space in enumerate(["raw", "pca11"]):
        ax = axes[idx]
        p_info = preds_main[("4:1", space)]
        bp = p_info["best_params_dict"]
        sub = df_grid[(df_grid["Ty_Le"] == "4:1") & (df_grid["Khong_Gian"] == space) & (df_grid["P_Metric"] == bp["p"])]
        for w_mode, col_c, ls in [("uniform", NAVY, "-"), ("distance", TEAL, "--")]:
            sw = sub[sub["Weights"] == w_mode].sort_values("K")
            ax.plot(sw["K"], sw["CV_RMSE_Mean"], color=col_c, linestyle=ls, marker="o", markersize=3.5, linewidth=1.9, label=f"CV RMSE ({w_mode}, p={bp['p']})")
            ax.fill_between(sw["K"], sw["CV_RMSE_Mean"] - sw["CV_RMSE_Std"], sw["CV_RMSE_Mean"] + sw["CV_RMSE_Std"], color=col_c, alpha=0.10)
        ax.scatter([bp["K"]], [p_info["cv_rmse_mean"]], color=RED, s=95, zorder=6, label=f"Chọn: K={bp['K']} ({p_info['cv_rmse_mean']:.4f})")
        ax.axvspan(0.8, 3.2, color="#fee2e2", alpha=0.55, label="Vùng K nhỏ (quá khớp)")
        ax.set_title(f"K-NN Regression — {SPACE_LABELS[space]} (4:1)", fontsize=11.0, fontweight="bold", color=NAVY)
        ax.set_xlabel("Số láng giềng K", fontsize=9.8, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("CV RMSE (RepeatedKFold 5×3)", fontsize=9.8, fontweight="bold")
        ax.set_xticks([1, 5, 10, 15, 20, 25])
        ax.legend(fontsize=8.0, loc="upper right", frameon=True)
        ax.grid(linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.suptitle("KHẢO SÁT SỐ LÁNG GIỀNG K CỦA K-NN REGRESSION (TỶ LỆ CHÍNH 4:1 · ĐẦU RA OOF)", fontsize=12.2, fontweight="bold", y=1.02, color=NAVY)
    fig.savefig(os.path.join(dir_out, "01_knn_reg_duong_cong_CV_RMSE_theo_K_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Quá khớp K=1 uniform vs K* tối ưu trên 6 kịch bản chính
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9), sharey=True, gridspec_kw={"wspace": 0.14})
    for idx, space in enumerate(["raw", "pca11"]):
        ax = axes[idx]
        sub = df_main[df_main["Khong_Gian"] == space]
        xs = np.arange(3)
        w = 0.26
        ax.bar(xs - w, sub["K1_Uniform_Test_R2"], w, color="#fca5a5", edgecolor=RED, label="K=1 uniform (Test R²)")
        ax.bar(xs, sub["Train_R2"], w, color="#94a3b8", label="K* tối ưu (Train R²)")
        ax.bar(xs + w, sub["Test_R2"], w, color=TEAL, label="K* tối ưu (Test R²)")
        ax.axhline(0.0, color="#334155", linewidth=0.9)
        for i, (_, r) in enumerate(sub.iterrows()):
            y_k1 = r["K1_Uniform_Test_R2"]
            ax.text(xs[i] - w, y_k1 + (0.03 if y_k1 >= 0 else -0.07), f"{y_k1:.2f}", ha="center", fontsize=7.6, color=RED)
            ax.text(xs[i] + w, r["Test_R2"] + 0.03, f"{r['Test_R2']:.2f}", ha="center", fontsize=8.0, fontweight="bold", color=TEAL)
        ax.set_xticks(xs)
        ax.set_xticklabels(["4:1 (Chính)", "7:3 (Độ nhạy)", "6:4 (Độ nhạy)"], fontsize=9.4, fontweight="bold")
        ax.set_ylim(-0.36, 1.16)
        ax.set_title(SPACE_LABELS[space], fontsize=11.0, fontweight="bold", color=NAVY)
        if idx == 0:
            ax.set_ylabel("Hệ số xác định R²", fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=7.9, loc="lower left", frameon=True)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.suptitle("MINH HỌA QUÁ KHỚP K = 1 VÀ HIỆU QUẢ TINH CHỈNH K* (K-NN REGRESSION · 32D vs. PCA 11D)", fontsize=12.0, fontweight="bold", y=1.02, color=NAVY)
    fig.savefig(os.path.join(dir_out, "02_knn_reg_qua_khop_K1_vs_Ktoi_uu_3_ty_le.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 3: Scatter Thực tế vs. Dự đoán K-NN Reg (4:1, 32D vs PCA 11D)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.1), gridspec_kw={"wspace": 0.24})
    for idx, space in enumerate(["raw", "pca11"]):
        ax = axes[idx]
        p = preds_main[("4:1", space)]
        m = p["metrics_test"]
        for cls_id, col_c, lab in [(0, TEAL, "Mã 0 (Đối chứng)"), (1, RED, "Mã 1 (Có sỏi)")]:
            msk = p["y_cls_true"] == cls_id
            ax.scatter(p["y_true"][msk], p["y_pred"][msk], c=col_c, s=42, alpha=0.82, edgecolors="white", linewidths=0.45, label=lab)
        ax.plot([0, 1], [0, 1], color=NAVY, linestyle="--", linewidth=1.4, label="Đường lý tưởng y = ŷ")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Xác suất mục tiêu OOF (y thực tế)", fontsize=9.8, fontweight="bold")
        ax.set_ylabel("Giá trị dự đoán (ŷ)", fontsize=9.8, fontweight="bold")
        ax.set_title(f"K-NN Reg • {SPACE_LABELS[space]} ({p['best_params']})\nR² = {m['R2']:.3f} | RMSE = {m['RMSE']:.3f} | ρ = {m['Spearman_Rho']:.3f}", fontsize=10.3, fontweight="bold", color=NAVY)
        ax.legend(fontsize=8.1, loc="upper left", frameon=True)
        ax.grid(linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.savefig(os.path.join(dir_out, "03_knn_reg_actual_vs_pred_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất 3 bảng CSV & 3 biểu đồ K-NN Regression vào: {dir_out}")


if __name__ == "__main__":
    main()
