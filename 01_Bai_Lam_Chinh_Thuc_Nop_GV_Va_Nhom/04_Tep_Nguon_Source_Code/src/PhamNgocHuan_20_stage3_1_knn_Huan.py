# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 3.1 (Mục 2.4a — Mô hình 1): K láng giềng gần nhất (K-NN)
Người thực hiện : Phạm Ngọc Huân (MSV: 24002015 — Trưởng nhóm)
Chống rò rỉ dữ liệu:
  - Luôn nạp X_train_raw, X_val_raw (chưa chuẩn hóa, chưa giảm chiều).
  - StandardScaler, PCA(n_components=0.85) và Kernel PCA(10D) nằm trọn trong Pipeline
    của từng fold RepeatedStratifiedKFold(5x3 = 15 folds).
  - Chọn siêu tham số DUY NHẤT theo ROC-AUC trung bình trên CV của Train;
    đánh giá trên tập Validation giữ lại đúng 1 lần sau khi khóa cấu hình.
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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
    KPCA_N_COMPONENTS,
    SPLIT_CONFIGS,
    build_kpca_transformer,
    build_preprocessor,
    evaluate_binary_predictions,
    get_continuous_score,
    load_raw_split,
    make_cv_splits,
    resolve_project_dirs,
    round_hu,
    select_best_cv_record,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

plt.rcParams["font.sans-serif"] = ["Arial", "Segoe UI", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

NAVY = "#0f2744"
TEAL = "#0f766e"
RED = "#b91c1c"
AMBER = "#b45309"

K_RANGE = list(range(1, 26))
WEIGHTS_LIST = ["uniform", "distance"]
SPACES = ["raw", "pca", "kpca"]
SPACE_LABELS = {"raw": "Gốc (32D)", "pca": "PCA (10D)", "kpca": "Kernel PCA (10D)"}


def make_knn_pipeline(space, k, weights, kpca_mode="cosine", scale_binary=False, impute_median=False):
    steps = [("pre", build_preprocessor(scale_binary=scale_binary, impute_median=impute_median))]
    if space == "pca":
        steps.append(("dim", PCA(n_components=0.85, svd_solver="full")))
    elif space == "kpca":
        steps.append(("dim", build_kpca_transformer(kpca_mode, n_components=KPCA_N_COMPONENTS)))
    steps.append(("clf", KNeighborsClassifier(n_neighbors=k, weights=weights)))
    return Pipeline(steps)


def main():
    _, _, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage3_results")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_4a_phan_loai_knn")
    os.makedirs(dir_proc, exist_ok=True)
    os.makedirs(dir_out, exist_ok=True)

    print("=" * 84)
    print("GIAI ĐOẠN 3.1 (MỤC 2.4a): MÔ HÌNH K-NN — TUNING BẰNG CV 5x3 TRONG PIPELINE")
    print("=" * 84)

    grid_rows = []
    summary_rows = []
    preds_pkg = {}

    for key, cfg in SPLIT_CONFIGS.items():
        ratio = cfg["ratio_str"]
        X_tr_raw, X_va_raw, y_tr, y_va, tr_idx, va_idx = load_raw_split(ratio=ratio)
        cv_splits = make_cv_splits(X_tr_raw, y_tr)

        for space in SPACES:
            kpca_candidates = ["cosine", "rbf"] if space == "kpca" else ["none"]
            space_records = []

            for kpca_mode in kpca_candidates:
                # Tiền tính transformer đúng 1 lần trên từng fold Train (vẫn 100% chống rò rỉ, tăng tốc ~15 lần)
                fold_cache = []
                for f_tr, f_va in cv_splits:
                    pre = build_preprocessor(scale_binary=False)
                    Ztr_f = pre.fit_transform(X_tr_raw.iloc[f_tr])
                    Zva_f = pre.transform(X_tr_raw.iloc[f_va])
                    if space == "pca":
                        dim = PCA(n_components=0.85, svd_solver="full")
                        Ztr_f = dim.fit_transform(Ztr_f)
                        Zva_f = dim.transform(Zva_f)
                    elif space == "kpca":
                        dim = build_kpca_transformer(kpca_mode, n_components=KPCA_N_COMPONENTS)
                        Ztr_f = dim.fit_transform(Ztr_f)
                        Zva_f = dim.transform(Zva_f)
                    fold_cache.append((Ztr_f, Zva_f, y_tr.iloc[f_tr].values, y_tr.iloc[f_va].values))

                for w_mode in WEIGHTS_LIST:
                    for k in K_RANGE:
                        aucs, accs, f1s = [], [], []
                        for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache:
                            clf = KNeighborsClassifier(n_neighbors=k, weights=w_mode).fit(Ztr_f, ytr_f)
                            yp_f = clf.predict(Zva_f)
                            aucs.append(roc_auc_score(yva_f, clf.predict_proba(Zva_f)[:, 1]))
                            accs.append(accuracy_score(yva_f, yp_f))
                            f1s.append(f1_score(yva_f, yp_f, average="macro", zero_division=0))
                        cv_auc = np.asarray(aucs, dtype=float)
                        cv_acc = np.asarray(accs, dtype=float)
                        cv_f1 = np.asarray(f1s, dtype=float)
                        assert np.all(np.isfinite(cv_auc)), f"NaN/Inf CV AUC KNN {ratio} {space} K={k}"

                        # Fit trên Train để đo Train Acc phục vụ quan sát hiện tượng K=1 ghi nhớ mẫu
                        pipe = make_knn_pipeline(space, k, w_mode, kpca_mode=kpca_mode)
                        pipe.fit(X_tr_raw, y_tr)
                        tr_acc = float((pipe.predict(X_tr_raw) == y_tr.values).mean())

                        rec = {
                            "Ty_Le": ratio,
                            "Vai_Tro": cfg["role"],
                            "Khong_Gian": space,
                            "KPCA_Kernel": kpca_mode,
                            "K": k,
                            "Weights": w_mode,
                            "CV_ROC_AUC_Mean": float(cv_auc.mean()),
                            "CV_ROC_AUC_Std": float(cv_auc.std()),
                            "CV_F1_Macro_Mean": float(cv_f1.mean()),
                            "CV_F1_Macro_Std": float(cv_f1.std()),
                            "CV_Acc_Mean": float(cv_acc.mean()),
                            "CV_Acc_Std": float(cv_acc.std()),
                            "Train_Acc": tr_acc,
                        }
                        grid_rows.append(rec)
                        space_records.append(rec)

            # Chọn cấu hình thắng CV theo quy tắc ROC-AUC + chống suy biến + phá hòa F1-Macro/Acc
            best_row = select_best_cv_record(space_records)

            # Refit DUY NHẤT cấu hình thắng CV trên toàn bộ Train rồi đánh giá 1 lần trên Validation
            best_pipe = make_knn_pipeline(
                space, best_row["K"], best_row["Weights"], kpca_mode=best_row["KPCA_Kernel"]
            )
            best_pipe.fit(X_tr_raw, y_tr)
            y_pred_va = best_pipe.predict(X_va_raw)
            y_score_va = get_continuous_score(best_pipe, X_va_raw)
            y_pred_tr = best_pipe.predict(X_tr_raw)
            y_score_tr = get_continuous_score(best_pipe, X_tr_raw)

            m_va = evaluate_binary_predictions(y_va.values, y_pred_va, y_score_va)
            m_tr = evaluate_binary_predictions(y_tr.values, y_pred_tr, y_score_tr)
            n_dim = (
                X_tr_raw.shape[1]
                if space == "raw"
                else int(best_pipe.named_steps["dim"].n_components_ if space == "pca" else KPCA_N_COMPONENTS)
            )
            hp_str = f"K={best_row['K']}, {best_row['Weights']}" + (
                f", kpca={best_row['KPCA_Kernel']}" if space == "kpca" else ""
            )

            # Lưu thêm kết quả K=1 uniform để minh họa quá khớp (không dùng chọn mô hình!)
            pipe_k1 = make_knn_pipeline(space, 1, "uniform", kpca_mode=best_row["KPCA_Kernel"]).fit(X_tr_raw, y_tr)
            k1_va_acc = float((pipe_k1.predict(X_va_raw) == y_va.values).mean())

            summary_rows.append({
                "Mo_Hinh": "K-NN",
                "Ty_Le": ratio,
                "Vai_Tro": cfg["role"],
                "Khong_Gian": space,
                "So_Chieu_Refit": n_dim,
                "Sieu_Tham_So_CV": hp_str,
                "CV_ROC_AUC_Mean": round(best_row["CV_ROC_AUC_Mean"], 4),
                "CV_ROC_AUC_Std": round(best_row["CV_ROC_AUC_Std"], 4),
                "CV_Acc_Mean (%)": round_hu(best_row["CV_Acc_Mean"] * 100, 2),
                "Train_Acc (%)": round_hu(m_tr["Acc"] * 100, 2),
                "Val_Acc (%)": round_hu(m_va["Acc"] * 100, 2),
                "Overfit_Gap (%)": round_hu((m_tr["Acc"] - m_va["Acc"]) * 100, 2),
                "K1_Uniform_Val_Acc (%)": round_hu(k1_va_acc * 100, 2),
                "Score_Type": "probability",
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_va.items()},
            })

            preds_pkg[(ratio, space)] = {
                "model_name": "K-NN",
                "ratio": ratio,
                "space": space,
                "n_dim": n_dim,
                "best_params": hp_str,
                "best_params_dict": {
                    "K": best_row["K"],
                    "weights": best_row["Weights"],
                    "kpca_mode": best_row["KPCA_Kernel"],
                },
                "cv_roc_auc_mean": best_row["CV_ROC_AUC_Mean"],
                "cv_roc_auc_std": best_row["CV_ROC_AUC_Std"],
                "train_indices": tr_idx,
                "val_indices": va_idx,
                "y_true": y_va.values,
                "y_pred": y_pred_va,
                "y_score": y_score_va,
                "score_type": "probability",
                "metrics_val": m_va,
                "metrics_train": m_tr,
            }

            print(f"  - {ratio} | {space:3s} (d={n_dim:2d}) | {hp_str:28s} | "
                  f"CV_AUC={best_row['CV_ROC_AUC_Mean']:.4f}±{best_row['CV_ROC_AUC_Std']:.4f} | "
                  f"Train={m_tr['Acc']*100:5.2f}% | Val={m_va['Acc']*100:5.2f}% | "
                  f"Val_AUC={m_va['ROC_AUC']:.4f} | Recall1={m_va['Recall_Pos']*100:5.1f}%")

    df_grid = pd.DataFrame(grid_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_grid.to_csv(os.path.join(dir_out, "bang_01_luoi_sieu_tham_so_KNN_day_du.csv"), index=False, encoding="utf-8-sig")
    df_sum.to_csv(os.path.join(dir_out, "bang_02_ket_qua_KNN_9_kich_ban.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(dir_proc, "knn_results.pkl"), "wb") as f:
        pickle.dump({"predictions": preds_pkg, "summary": df_sum, "grid": df_grid}, f)

    # ------------------------------------------------------------------
    # Biểu đồ 1: Đường cong CV ROC-AUC theo K (4:1) trên 3 không gian
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), sharey=True, gridspec_kw={"wspace": 0.16})
    for idx, space in enumerate(SPACES):
        ax = axes[idx]
        best_r = df_sum[(df_sum["Ty_Le"] == "4:1") & (df_sum["Khong_Gian"] == space)].iloc[0]
        sub_g = df_grid[(df_grid["Ty_Le"] == "4:1") & (df_grid["Khong_Gian"] == space)]
        if space == "kpca":
            best_kpca = preds_pkg[("4:1", "kpca")]["best_params_dict"]["kpca_mode"]
            sub_g = sub_g[sub_g["KPCA_Kernel"] == best_kpca]
            sp_title = f"Kernel PCA 10D ({best_kpca})"
        else:
            sp_title = SPACE_LABELS[space]

        for w_mode, col_c, ls in [("uniform", NAVY, "-"), ("distance", TEAL, "--")]:
            sw = sub_g[sub_g["Weights"] == w_mode].sort_values("K")
            ax.plot(sw["K"], sw["CV_ROC_AUC_Mean"], color=col_c, linestyle=ls, marker="o", markersize=3.5, linewidth=1.8, label=f"CV AUC ({w_mode})")
            ax.fill_between(sw["K"], sw["CV_ROC_AUC_Mean"] - sw["CV_ROC_AUC_Std"], sw["CV_ROC_AUC_Mean"] + sw["CV_ROC_AUC_Std"], color=col_c, alpha=0.10)
        b_k = preds_pkg[("4:1", space)]["best_params_dict"]["K"]
        b_auc = best_r["CV_ROC_AUC_Mean"]
        ax.scatter([b_k], [b_auc], color=RED, s=90, zorder=6, label=f"Chọn: K={b_k} ({b_auc:.3f})")
        ax.axvspan(0.8, 3.2, color="#fee2e2", alpha=0.55, label="Vùng K nhỏ (nhạy nhiễu)")
        ax.set_title(f"Không gian {sp_title}", fontsize=11, fontweight="bold", color=NAVY)
        ax.set_xlabel("Số láng giềng K", fontsize=9.8, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("ROC-AUC trên CV 5×3 (Train)", fontsize=9.8, fontweight="bold")
        ax.set_xticks([1, 5, 10, 15, 20, 25])
        ax.set_ylim(0.50, 0.96)
        ax.legend(fontsize=7.8, loc="lower right", frameon=True)
        ax.grid(linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.suptitle("KHẢO SÁT SỐ LÁNG GIỀNG K & TRỌNG SỐ CỦA K-NN QUA CV 5×3 (TỶ LỆ CHÍNH 4:1)", fontsize=12.5, fontweight="bold", y=1.02, color=NAVY)
    fig.savefig(os.path.join(dir_out, "01_knn_duong_cong_CV_AUC_theo_K_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Quá khớp K=1 (uniform) vs K* tối ưu trên 9 kịch bản
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True, gridspec_kw={"wspace": 0.14})
    for idx, space in enumerate(SPACES):
        ax = axes[idx]
        sub_s = df_sum[df_sum["Khong_Gian"] == space]
        xs = np.arange(3)
        w = 0.26
        ax.bar(xs - w, sub_s["K1_Uniform_Val_Acc (%)"], w, color="#fca5a5", edgecolor=RED, label="K=1 uniform (Val)")
        ax.bar(xs, sub_s["Train_Acc (%)"], w, color="#94a3b8", label="K* tối ưu (Train)")
        ax.bar(xs + w, sub_s["Val_Acc (%)"], w, color=TEAL, label="K* tối ưu (Val)")
        for i, (_, r) in enumerate(sub_s.iterrows()):
            ax.text(xs[i] - w, r["K1_Uniform_Val_Acc (%)"] + 1.2, f"{r['K1_Uniform_Val_Acc (%)']:.1f}", ha="center", fontsize=7.6, color=RED)
            ax.text(xs[i] + w, r["Val_Acc (%)"] + 1.2, f"{r['Val_Acc (%)']:.1f}", ha="center", fontsize=8.0, fontweight="bold", color=TEAL)
        ax.set_xticks(xs)
        ax.set_xticklabels(sub_s["Ty_Le"].tolist(), fontsize=9.8, fontweight="bold")
        ax.set_ylim(40, 112)
        ax.set_title(SPACE_LABELS[space], fontsize=11, fontweight="bold", color=NAVY)
        if idx == 0:
            ax.set_ylabel("Độ chính xác (%)", fontsize=9.8, fontweight="bold")
        if idx == 2:
            ax.legend(fontsize=7.8, loc="upper right", frameon=True)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.suptitle("MINH HỌA QUÁ KHỚP K = 1 VÀ HIỆU QUẢ TINH CHỈNH K* BẰNG CV TRÊN 9 KỊCH BẢN (K-NN)", fontsize=12.5, fontweight="bold", y=1.02, color=NAVY)
    fig.savefig(os.path.join(dir_out, "02_knn_qua_khop_K1_vs_K_toi_uu_9_kich_ban.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 3: Ma trận nhầm lẫn K-NN trên 3 không gian (tỷ lệ chính 4:1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), gridspec_kw={"wspace": 0.30})
    for idx, space in enumerate(SPACES):
        ax = axes[idx]
        p = preds_pkg[("4:1", space)]
        m = p["metrics_val"]
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Mã 0 (Đối chứng)", "Mã 1 (Có sỏi)"],
            yticklabels=["Mã 0 (Đối chứng)", "Mã 1 (Có sỏi)"],
            annot_kws={"size": 13, "fontweight": "bold"}, linewidths=1.0, linecolor="white", ax=ax,
        )
        ax.set_title(f"K-NN • {SPACE_LABELS[space]} ({p['best_params']})\nAcc={m['Acc']*100:.1f}% | AUC={m['ROC_AUC']:.3f} | $\\mathrm{{Rec}}_1$={m['Recall_Pos']*100:.1f}%", fontsize=9.5, fontweight="bold", color=NAVY)
        ax.set_xlabel("Dự đoán", fontsize=9.5, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Thực tế", fontsize=9.5, fontweight="bold")

    fig.savefig(os.path.join(dir_out, "03_knn_confusion_matrix_3_khong_gian_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất 3 biểu đồ K-NN vào: {dir_out}")


if __name__ == "__main__":
    main()
