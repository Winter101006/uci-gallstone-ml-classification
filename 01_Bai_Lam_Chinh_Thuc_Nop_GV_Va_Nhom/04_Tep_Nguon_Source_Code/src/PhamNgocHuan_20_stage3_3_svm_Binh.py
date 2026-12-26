# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 3.3 (Mục 2.4a — Mô hình 4 & Đối chứng):
  - SVM Tuyến tính (kernel='linear') — báo cáo tách riêng 9 kịch bản
  - SVM Phi tuyến (kernel='rbf')     — báo cáo tách riêng 9 kịch bản
  - Mốc đối chứng: DummyClassifier(most_frequent)
  - Ba không gian: Gốc (32D), PCA (10D, >= 85%), Kernel PCA (10D: cosine/rbf)
Người thực hiện : Lê Phú Bình (MSV: 24001978)
Lưu ý scikit-learn 1.9.1:
  - KHÔNG truyền probability=True (deprecated). Dùng trực tiếp decision_function()
    để tính ROC-AUC & Average Precision (ghi rõ là điểm hàm quyết định, không phải xác suất).
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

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
    RANDOM_STATE,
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

SVM_C_LIN = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
SVM_C_RBF = [0.01, 0.1, 1.0, 10.0, 100.0]
SVM_GAMMA_RBF = [0.001, 0.01, "scale", 0.1, 0.5, 1.0]
SPACES = ["raw", "pca", "kpca"]
SPACE_LABELS = {"raw": "Gốc (32D)", "pca": "PCA (10D)", "kpca": "Kernel PCA (10D)"}


def make_svm_pipe(space, clf, kpca_mode="cosine", scale_binary=False, impute_median=False):
    steps = [("pre", build_preprocessor(scale_binary=scale_binary, impute_median=impute_median))]
    if space == "pca":
        steps.append(("dim", PCA(n_components=0.85, svd_solver="full")))
    elif space == "kpca":
        steps.append(("dim", build_kpca_transformer(kpca_mode, n_components=KPCA_N_COMPONENTS)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def main():
    _, _, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage3_results")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_4c_phan_loai_svm")
    os.makedirs(dir_proc, exist_ok=True)
    os.makedirs(dir_out, exist_ok=True)

    print("=" * 84)
    print("GIAI ĐOẠN 3.3 (MỤC 2.4a): SVM TUYẾN TÍNH, SVM RBF & MỐC ĐỐI CHỨNG DUMMY")
    print("=" * 84)

    lin_grid_rows, rbf_grid_rows = [], []
    summary_rows, baseline_rows = [], []
    preds_lin, preds_rbf, preds_dummy = {}, {}, {}

    for key, cfg in SPLIT_CONFIGS.items():
        ratio = cfg["ratio_str"]
        X_tr_raw, X_va_raw, y_tr, y_va, tr_idx, va_idx = load_raw_split(ratio=ratio)
        cv_splits = make_cv_splits(X_tr_raw, y_tr)

        # A. Mốc đối chứng: DummyClassifier(most_frequent)
        dummy = DummyClassifier(strategy="most_frequent").fit(X_tr_raw, y_tr)
        yp_d = dummy.predict(X_va_raw)
        ys_d = dummy.predict_proba(X_va_raw)[:, 1]
        m_d = evaluate_binary_predictions(y_va.values, yp_d, ys_d)
        baseline_rows.append({
            "Mo_Hinh": "Dummy (most_frequent)", "Ty_Le": ratio, "Vai_Tro": cfg["role"],
            "Khong_Gian": "none", "Sieu_Tham_So_CV": "strategy=most_frequent",
            "CV_ROC_AUC_Mean": 0.5, "CV_ROC_AUC_Std": 0.0,
            "Val_Acc (%)": round(m_d["Acc"] * 100, 2),
            "Score_Type": "probability",
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_d.items()},
        })
        preds_dummy[ratio] = {"y_true": y_va.values, "y_pred": yp_d, "y_score": ys_d, "metrics_val": m_d}
        print(f"  [BASE] {ratio} | Dummy Acc={m_d['Acc']*100:.2f}% | AUC={m_d['ROC_AUC']:.4f}")

        # B. SVM TUYẾN TÍNH (9 kịch bản)
        for space in SPACES:
            kpca_candidates = ["cosine", "rbf"] if space == "kpca" else ["none"]
            space_records = []
            for kpca_mode in kpca_candidates:
                fold_cache = []
                for f_tr, f_va in cv_splits:
                    pre = build_preprocessor(scale_binary=False)
                    Ztr_f = pre.fit_transform(X_tr_raw.iloc[f_tr])
                    Zva_f = pre.transform(X_tr_raw.iloc[f_va])
                    if space == "pca":
                        dim = PCA(n_components=0.85, svd_solver="full")
                        Ztr_f, Zva_f = dim.fit_transform(Ztr_f), dim.transform(Zva_f)
                    elif space == "kpca":
                        dim = build_kpca_transformer(kpca_mode, n_components=KPCA_N_COMPONENTS)
                        Ztr_f, Zva_f = dim.fit_transform(Ztr_f), dim.transform(Zva_f)
                    fold_cache.append((Ztr_f, Zva_f, y_tr.iloc[f_tr].values, y_tr.iloc[f_va].values))

                for c_val in SVM_C_LIN:
                    aucs, accs, f1s = [], [], []
                    for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache:
                        clf = SVC(kernel="linear", C=c_val, random_state=RANDOM_STATE).fit(Ztr_f, ytr_f)
                        yp_f = clf.predict(Zva_f)
                        aucs.append(roc_auc_score(yva_f, clf.decision_function(Zva_f)))
                        accs.append(accuracy_score(yva_f, yp_f))
                        f1s.append(f1_score(yva_f, yp_f, average="macro", zero_division=0))
                    cv_auc, cv_acc, cv_f1 = np.asarray(aucs, dtype=float), np.asarray(accs, dtype=float), np.asarray(f1s, dtype=float)
                    assert np.all(np.isfinite(cv_auc))
                    pipe = make_svm_pipe(space, SVC(kernel="linear", C=c_val, random_state=RANDOM_STATE), kpca_mode=kpca_mode)
                    pipe.fit(X_tr_raw, y_tr)
                    tr_acc = float((pipe.predict(X_tr_raw) == y_tr.values).mean())
                    n_sv = int(pipe.named_steps["clf"].n_support_.sum())
                    rec = {
                        "Ty_Le": ratio, "Khong_Gian": space, "KPCA_Kernel": kpca_mode,
                        "C": c_val, "CV_ROC_AUC_Mean": float(cv_auc.mean()),
                        "CV_ROC_AUC_Std": float(cv_auc.std()),
                        "CV_F1_Macro_Mean": float(cv_f1.mean()), "CV_F1_Macro_Std": float(cv_f1.std()),
                        "CV_Acc_Mean": float(cv_acc.mean()), "Train_Acc": tr_acc, "N_Support_Vectors": n_sv,
                    }
                    lin_grid_rows.append(rec)
                    space_records.append(rec)

            best_row = select_best_cv_record(space_records)
            best_pipe = make_svm_pipe(space, SVC(kernel="linear", C=best_row["C"], random_state=RANDOM_STATE), kpca_mode=best_row["KPCA_Kernel"])
            best_pipe.fit(X_tr_raw, y_tr)
            yp_va, ys_va = best_pipe.predict(X_va_raw), get_continuous_score(best_pipe, X_va_raw)
            yp_tr, ys_tr = best_pipe.predict(X_tr_raw), get_continuous_score(best_pipe, X_tr_raw)
            m_va = evaluate_binary_predictions(y_va.values, yp_va, ys_va)
            m_tr = evaluate_binary_predictions(y_tr.values, yp_tr, ys_tr)
            n_dim = X_tr_raw.shape[1] if space == "raw" else int(best_pipe.named_steps["dim"].n_components_ if space == "pca" else KPCA_N_COMPONENTS)
            n_sv_best = int(best_pipe.named_steps["clf"].n_support_.sum())
            hp_str = f"linear C={best_row['C']}" + (f", kpca={best_row['KPCA_Kernel']}" if space == "kpca" else "")

            summary_rows.append({
                "Mo_Hinh": "SVM Linear", "Ty_Le": ratio, "Vai_Tro": cfg["role"],
                "Khong_Gian": space, "So_Chieu_Refit": n_dim, "Sieu_Tham_So_CV": hp_str,
                "CV_ROC_AUC_Mean": round(best_row["CV_ROC_AUC_Mean"], 4),
                "CV_ROC_AUC_Std": round(best_row["CV_ROC_AUC_Std"], 4),
                "CV_Acc_Mean (%)": round_hu(best_row["CV_Acc_Mean"] * 100, 2),
                "Train_Acc (%)": round_hu(m_tr["Acc"] * 100, 2),
                "Val_Acc (%)": round_hu(m_va["Acc"] * 100, 2),
                "Overfit_Gap (%)": round_hu((m_tr["Acc"] - m_va["Acc"]) * 100, 2),
                "N_SV": n_sv_best, "Score_Type": "decision_function",
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_va.items()},
            })
            preds_lin[(ratio, space)] = {
                "model_name": "SVM Linear", "ratio": ratio, "space": space, "n_dim": n_dim,
                "best_params": hp_str,
                "best_params_dict": {"C": best_row["C"], "kpca_mode": best_row["KPCA_Kernel"]},
                "cv_roc_auc_mean": best_row["CV_ROC_AUC_Mean"], "cv_roc_auc_std": best_row["CV_ROC_AUC_Std"],
                "n_sv": n_sv_best, "train_indices": tr_idx, "val_indices": va_idx,
                "y_true": y_va.values, "y_pred": yp_va, "y_score": ys_va,
                "score_type": "decision_function", "metrics_val": m_va, "metrics_train": m_tr,
            }
            print(f"  [SVM-Lin] {ratio} | {space:4s} | {hp_str:26s} | SV={n_sv_best:3d} | CV_AUC={best_row['CV_ROC_AUC_Mean']:.4f} | Val_Acc={m_va['Acc']*100:5.2f}% | Val_AUC={m_va['ROC_AUC']:.4f}")

        # C. SVM RBF (9 kịch bản)
        for space in SPACES:
            kpca_candidates = ["cosine", "rbf"] if space == "kpca" else ["none"]
            space_records = []
            for kpca_mode in kpca_candidates:
                fold_cache = []
                for f_tr, f_va in cv_splits:
                    pre = build_preprocessor(scale_binary=False)
                    Ztr_f = pre.fit_transform(X_tr_raw.iloc[f_tr])
                    Zva_f = pre.transform(X_tr_raw.iloc[f_va])
                    if space == "pca":
                        dim = PCA(n_components=0.85, svd_solver="full")
                        Ztr_f, Zva_f = dim.fit_transform(Ztr_f), dim.transform(Zva_f)
                    elif space == "kpca":
                        dim = build_kpca_transformer(kpca_mode, n_components=KPCA_N_COMPONENTS)
                        Ztr_f, Zva_f = dim.fit_transform(Ztr_f), dim.transform(Zva_f)
                    fold_cache.append((Ztr_f, Zva_f, y_tr.iloc[f_tr].values, y_tr.iloc[f_va].values))

                for c_val in SVM_C_RBF:
                    for g_val in SVM_GAMMA_RBF:
                        aucs, accs, f1s = [], [], []
                        for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache:
                            clf = SVC(kernel="rbf", C=c_val, gamma=g_val, random_state=RANDOM_STATE).fit(Ztr_f, ytr_f)
                            yp_f = clf.predict(Zva_f)
                            aucs.append(roc_auc_score(yva_f, clf.decision_function(Zva_f)))
                            accs.append(accuracy_score(yva_f, yp_f))
                            f1s.append(f1_score(yva_f, yp_f, average="macro", zero_division=0))
                        cv_auc, cv_acc, cv_f1 = np.asarray(aucs, dtype=float), np.asarray(accs, dtype=float), np.asarray(f1s, dtype=float)
                        assert np.all(np.isfinite(cv_auc))
                        pipe = make_svm_pipe(space, SVC(kernel="rbf", C=c_val, gamma=g_val, random_state=RANDOM_STATE), kpca_mode=kpca_mode)
                        pipe.fit(X_tr_raw, y_tr)
                        tr_acc = float((pipe.predict(X_tr_raw) == y_tr.values).mean())
                        n_sv = int(pipe.named_steps["clf"].n_support_.sum())
                        rec = {
                            "Ty_Le": ratio, "Khong_Gian": space, "KPCA_Kernel": kpca_mode,
                            "C": c_val, "Gamma": str(g_val), "Gamma_Raw": g_val,
                            "CV_ROC_AUC_Mean": float(cv_auc.mean()),
                            "CV_ROC_AUC_Std": float(cv_auc.std()),
                            "CV_F1_Macro_Mean": float(cv_f1.mean()),
                            "CV_F1_Macro_Std": float(cv_f1.std()),
                            "CV_Acc_Mean": float(cv_acc.mean()),
                            "Train_Acc": tr_acc, "N_Support_Vectors": n_sv,
                        }
                        rbf_grid_rows.append(rec)
                        space_records.append(rec)

            best_row = select_best_cv_record(space_records)
            best_pipe = make_svm_pipe(
                space,
                SVC(kernel="rbf", C=best_row["C"], gamma=best_row["Gamma_Raw"], random_state=RANDOM_STATE),
                kpca_mode=best_row["KPCA_Kernel"],
            )
            best_pipe.fit(X_tr_raw, y_tr)
            yp_va, ys_va = best_pipe.predict(X_va_raw), get_continuous_score(best_pipe, X_va_raw)
            yp_tr, ys_tr = best_pipe.predict(X_tr_raw), get_continuous_score(best_pipe, X_tr_raw)
            m_va = evaluate_binary_predictions(y_va.values, yp_va, ys_va)
            m_tr = evaluate_binary_predictions(y_tr.values, yp_tr, ys_tr)
            n_dim = X_tr_raw.shape[1] if space == "raw" else int(best_pipe.named_steps["dim"].n_components_ if space == "pca" else KPCA_N_COMPONENTS)
            n_sv_best = int(best_pipe.named_steps["clf"].n_support_.sum())
            hp_str = f"rbf C={best_row['C']}, γ={best_row['Gamma']}" + (f", kpca={best_row['KPCA_Kernel']}" if space == "kpca" else "")

            summary_rows.append({
                "Mo_Hinh": "SVM RBF", "Ty_Le": ratio, "Vai_Tro": cfg["role"],
                "Khong_Gian": space, "So_Chieu_Refit": n_dim, "Sieu_Tham_So_CV": hp_str,
                "CV_ROC_AUC_Mean": round(best_row["CV_ROC_AUC_Mean"], 4),
                "CV_ROC_AUC_Std": round(best_row["CV_ROC_AUC_Std"], 4),
                "CV_Acc_Mean (%)": round_hu(best_row["CV_Acc_Mean"] * 100, 2),
                "Train_Acc (%)": round_hu(m_tr["Acc"] * 100, 2),
                "Val_Acc (%)": round_hu(m_va["Acc"] * 100, 2),
                "Overfit_Gap (%)": round_hu((m_tr["Acc"] - m_va["Acc"]) * 100, 2),
                "N_SV": n_sv_best, "Score_Type": "decision_function",
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_va.items()},
            })
            preds_rbf[(ratio, space)] = {
                "model_name": "SVM RBF", "ratio": ratio, "space": space, "n_dim": n_dim,
                "best_params": hp_str,
                "best_params_dict": {"C": best_row["C"], "gamma": best_row["Gamma_Raw"], "kpca_mode": best_row["KPCA_Kernel"]},
                "cv_roc_auc_mean": best_row["CV_ROC_AUC_Mean"], "cv_roc_auc_std": best_row["CV_ROC_AUC_Std"],
                "n_sv": n_sv_best, "train_indices": tr_idx, "val_indices": va_idx,
                "y_true": y_va.values, "y_pred": yp_va, "y_score": ys_va,
                "score_type": "decision_function", "metrics_val": m_va, "metrics_train": m_tr,
            }
            print(f"  [SVM-RBF] {ratio} | {space:4s} | {hp_str:32s} | SV={n_sv_best:3d} | CV_AUC={best_row['CV_ROC_AUC_Mean']:.4f} | Val_Acc={m_va['Acc']*100:5.2f}% | Val_AUC={m_va['ROC_AUC']:.4f}")

    df_lin_g = pd.DataFrame(lin_grid_rows)
    df_rbf_g = pd.DataFrame(rbf_grid_rows).drop(columns=["Gamma_Raw"])
    df_sum = pd.DataFrame(summary_rows)
    df_base = pd.DataFrame(baseline_rows)

    df_lin_g.to_csv(os.path.join(dir_out, "bang_01_luoi_SVM_Linear.csv"), index=False, encoding="utf-8-sig")
    df_rbf_g.to_csv(os.path.join(dir_out, "bang_02_luoi_SVM_RBF.csv"), index=False, encoding="utf-8-sig")
    df_sum.to_csv(os.path.join(dir_out, "bang_03_ket_qua_SVM_Linear_va_RBF_18_kich_ban.csv"), index=False, encoding="utf-8-sig")
    df_base.to_csv(os.path.join(dir_out, "bang_04_doi_chung_Dummy.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(dir_proc, "svm_baselines_results.pkl"), "wb") as f:
        pickle.dump({
            "predictions_svm_lin": preds_lin,
            "predictions_svm_rbf": preds_rbf,
            "predictions_dummy": preds_dummy,
            "summary": df_sum,
            "baselines": df_base,
        }, f)

    # Biểu đồ 1: Heatmap tinh chỉnh (C, gamma) của SVM RBF trên CV 5x3 (4:1)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.2), gridspec_kw={"wspace": 0.24, "hspace": 0.36})
    gamma_order = [str(g) for g in SVM_GAMMA_RBF]
    for col_i, space in enumerate(SPACES):
        sub_r = df_rbf_g[(df_rbf_g["Ty_Le"] == "4:1") & (df_rbf_g["Khong_Gian"] == space)]
        if space == "kpca":
            best_km = preds_rbf[("4:1", "kpca")]["best_params_dict"]["kpca_mode"]
            sub_r = sub_r[sub_r["KPCA_Kernel"] == best_km]
            stitle = f"Kernel PCA 10D ({best_km})"
        else:
            stitle = SPACE_LABELS[space]
        piv_auc = sub_r.pivot(index="C", columns="Gamma", values="CV_ROC_AUC_Mean").reindex(index=SVM_C_RBF, columns=gamma_order)
        piv_gap = (sub_r.assign(Gap=sub_r["Train_Acc"] - sub_r["CV_Acc_Mean"]).pivot(index="C", columns="Gamma", values="Gap") * 100.0).reindex(index=SVM_C_RBF, columns=gamma_order)

        sns.heatmap(piv_auc, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.55, vmax=0.92, cbar=col_i == 2,
                    annot_kws={"size": 8.0}, ax=axes[0, col_i])
        axes[0, col_i].set_title(f"CV ROC-AUC (5×3) — {stitle}", fontsize=10.5, fontweight="bold", color=NAVY)
        axes[0, col_i].set_xlabel("")
        axes[0, col_i].set_ylabel("Hệ số phạt C" if col_i == 0 else "")

        sns.heatmap(piv_gap, annot=True, fmt="+.1f", cmap="YlOrRd", vmin=0, vmax=45, cbar=col_i == 2,
                    annot_kws={"size": 8.0}, ax=axes[1, col_i])
        axes[1, col_i].set_title(f"Chênh lệch Train − CV Acc (%) — {stitle}", fontsize=10.5, fontweight="bold", color=NAVY)
        axes[1, col_i].set_xlabel("Hệ số gamma (γ)", fontsize=9.5, fontweight="bold")
        axes[1, col_i].set_ylabel("Hệ số phạt C" if col_i == 0 else "")

    fig.suptitle("LƯỚI NHIỆT TINH CHỈNH (C, γ) CHO SVM RBF QUA CV 5×3 (TỶ LỆ CHÍNH 4:1)", fontsize=12.5, fontweight="bold", y=1.01, color=NAVY)
    fig.savefig(os.path.join(dir_out, "01_svm_rbf_heatmap_C_gamma_CV_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Biểu đồ 2: Đường cong hệ số phạt C của SVM Linear (4:1)
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    for space, col_c, ls in [("raw", NAVY, "-"), ("pca", BLUE, "--"), ("kpca", TEAL, "-.")]:
        sl = df_lin_g[(df_lin_g["Ty_Le"] == "4:1") & (df_lin_g["Khong_Gian"] == space)]
        if space == "kpca":
            sl = sl[sl["KPCA_Kernel"] == preds_lin[("4:1", "kpca")]["best_params_dict"]["kpca_mode"]]
        sl = sl.sort_values("C")
        ax.plot(np.arange(len(sl)), sl["CV_ROC_AUC_Mean"], marker="o", linewidth=2.0, color=col_c, linestyle=ls, label=f"CV AUC — {SPACE_LABELS[space]}")
        ax.fill_between(np.arange(len(sl)), sl["CV_ROC_AUC_Mean"] - sl["CV_ROC_AUC_Std"], sl["CV_ROC_AUC_Mean"] + sl["CV_ROC_AUC_Std"], color=col_c, alpha=0.09)
    ax.set_xticks(np.arange(len(SVM_C_LIN)))
    ax.set_xticklabels([str(c) for c in SVM_C_LIN], fontsize=9.5)
    ax.set_xlabel("Hệ số phạt lề mềm C (kernel = 'linear')", fontsize=10, fontweight="bold")
    ax.set_ylabel("ROC-AUC trên CV 5×3 (Huấn luyện)", fontsize=10, fontweight="bold")
    ax.set_title("Ảnh hưởng hệ số phạt C tới SVM Tuyến tính trên 3 không gian (Tỷ lệ chính 4:1)", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_ylim(0.60, 0.96)
    ax.legend(fontsize=8.8, loc="lower right", frameon=True)
    ax.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=ax)
    fig.savefig(os.path.join(dir_out, "02_svm_linear_duong_cong_C_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Biểu đồ 3: Ranh giới hàm quyết định 2D của SVM trên mặt phẳng Kernel PCA (KPC1, KPC2) — Cosine, 4:1
    X_tr4, X_va4, y_tr4, y_va4, _, _ = load_raw_split("4:1")
    pre4 = build_preprocessor(scale_binary=False)
    Xtr4_s, Xva4_s = pre4.fit_transform(X_tr4), pre4.transform(X_va4)
    kp2 = build_kpca_transformer("cosine", n_components=2).fit(Xtr4_s)
    Ztr2, Zva2 = kp2.transform(Xtr4_s), kp2.transform(Xva4_s)

    clf_lin2 = SVC(kernel="linear", C=1.0, random_state=RANDOM_STATE).fit(Ztr2, y_tr4.values)
    clf_rbf2 = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=RANDOM_STATE).fit(Ztr2, y_tr4.values)

    x_min, x_max = min(Ztr2[:, 0].min(), Zva2[:, 0].min()) - 0.18, max(Ztr2[:, 0].max(), Zva2[:, 0].max()) + 0.18
    y_min, y_max = min(Ztr2[:, 1].min(), Zva2[:, 1].min()) - 0.18, max(Ztr2[:, 1].max(), Zva2[:, 1].max()) + 0.18
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 260), np.linspace(y_min, y_max, 260))
    grid_pts = np.c_[xx.ravel(), yy.ravel()]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.0), gridspec_kw={"wspace": 0.24})
    for ax, clf2, title in [
        (axL, clf_lin2, f"SVM Tuyến tính trên KPC1–KPC2 (Cosine, C = 1.0)\n(SV = {clf_lin2.n_support_.sum()}, ranh giới phẳng)"),
        (axR, clf_rbf2, f"SVM RBF trên KPC1–KPC2 (Cosine, C = 10.0, γ = scale)\n(SV = {clf_rbf2.n_support_.sum()}, ranh giới phi tuyến)"),
    ]:
        Z_dec = clf2.decision_function(grid_pts).reshape(xx.shape)
        ax.contourf(xx, yy, Z_dec, levels=20, cmap="RdBu_r", alpha=0.28, vmin=-2.0, vmax=2.0)
        cs = ax.contour(xx, yy, Z_dec, levels=[-1.0, 0.0, 1.0], colors=["#475569", NAVY, "#475569"],
                        linestyles=["--", "-", "--"], linewidths=[1.0, 2.0, 1.0])
        cl_texts = ax.clabel(cs, fmt={-1.0: "−1", 0.0: "0", 1.0: "+1"}, fontsize=8.0, inline=True, inline_spacing=4, manual=False)
        for _t in cl_texts:
            _tx, _ty = _t.get_position()
            if _tx < x_min + 0.10 or _tx > x_max - 0.10 or _ty < y_min + 0.10 or _ty > y_max - 0.10:
                _t.remove()
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        for cls_id, col_c, lab in [(0, TEAL, "Kiểm định — Mã 0 (Đối chứng)"), (1, RED, "Kiểm định — Mã 1 (Có sỏi)")]:
            m = y_va4.values == cls_id
            ax.scatter(Zva2[m, 0], Zva2[m, 1], c=col_c, s=42, edgecolors="white", linewidths=0.55, zorder=5, label=lab)
        ax.set_xlabel("KPC1 (Cosine)", fontsize=9.8, fontweight="bold")
        ax.set_ylabel("KPC2 (Cosine)", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=NAVY)
        ax.legend(fontsize=8.0, loc="upper right", frameon=True)
        ax.grid(linestyle=":", alpha=0.4)
        sns.despine(ax=ax)

    fig.suptitle("MINH HỌA RANH GIỚI 2D CỦA SVM HUẤN LUYỆN RIÊNG TRÊN KPC1–KPC2 (COSINE · 4:1)", fontsize=12.0, fontweight="bold", y=1.02, color=NAVY)
    fig.savefig(os.path.join(dir_out, "03_svm_ranh_gioi_quyet_dinh_KPCA2D_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Biểu đồ 4: So sánh SVM Linear vs RBF vs Dummy trên 9 kịch bản
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True, gridspec_kw={"wspace": 0.14})
    for idx, space in enumerate(SPACES):
        ax = axes[idx]
        xs = np.arange(3)
        w = 0.32
        a_lin = df_sum[(df_sum["Mo_Hinh"] == "SVM Linear") & (df_sum["Khong_Gian"] == space)]["ROC_AUC"].values
        a_rbf = df_sum[(df_sum["Mo_Hinh"] == "SVM RBF") & (df_sum["Khong_Gian"] == space)]["ROC_AUC"].values
        ax.bar(xs - w / 2, a_lin, w, color=NAVY, label="SVM Tuyến tính")
        ax.bar(xs + w / 2, a_rbf, w, color=TEAL, label="SVM RBF")
        ax.axhline(0.5, color=RED, linestyle="--", linewidth=1.2, label="Mốc lớp đa số (0.50)")
        for i in range(3):
            ax.text(xs[i] - w / 2, a_lin[i] + 0.012, f"{a_lin[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
            ax.text(xs[i] + w / 2, a_rbf[i] + 0.012, f"{a_rbf[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold", color=TEAL)
        ax.set_xticks(xs)
        ax.set_xticklabels(["4:1 (Chính)", "7:3", "6:4"], fontsize=9.5, fontweight="bold")
        ax.set_ylim(0.45, 1.03)
        ax.set_title(SPACE_LABELS[space], fontsize=11, fontweight="bold", color=NAVY)
        if idx == 0:
            ax.set_ylabel("ROC-AUC trên Kiểm định", fontsize=9.8, fontweight="bold")
        if idx == 2:
            ax.legend(fontsize=8.0, loc="lower right", frameon=True)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.suptitle("SO SÁNH SVM TUYẾN TÍNH, SVM RBF & MỐC LỚP ĐA SỐ TRÊN 9 KỊCH BẢN (ROC-AUC)", fontsize=12.5, fontweight="bold", y=1.02, color=NAVY)
    fig.savefig(os.path.join(dir_out, "04_svm_linear_vs_rbf_vs_baselines_9_kich_ban.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất 4 biểu đồ SVM vào: {dir_out}")


if __name__ == "__main__":
    main()
