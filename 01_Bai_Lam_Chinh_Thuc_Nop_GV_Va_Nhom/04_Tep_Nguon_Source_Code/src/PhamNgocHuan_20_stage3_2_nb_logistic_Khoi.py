# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 3.2 (Mục 2.4a — Mô hình 2 & 3):
  - Gaussian Naïve Bayes (mô hình SINH — Nhóm 1) + khảo sát Yeo-Johnson cho 6 xét nghiệm lệch phải
  - Hồi quy Logistic (mô hình PHÂN BIỆT, tuyến tính — Nhóm 2, trường hợp 2 lớp của Softmax)
Người thực hiện : Nguyễn Tuấn Khôi (MSV: 24002031)
Lưu ý sklearn 1.9.1:
  - LogisticRegression không truyền penalty=... (mặc định là L2 với l1_ratio=0.0).
  - Thí nghiệm không điều chuẩn dùng C=np.inf để minh họa hiện tượng quasi-separation
    do biến hiếm Hyperlipidemia (8 ca đều ở lớp 1).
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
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
    SKEWED_BLOOD_COLS,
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
BLUE = "#1d4ed8"
AMBER = "#b45309"

NB_VS_LIST = [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0]
LR_C_LIST = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0]
SPACES = ["raw", "pca", "kpca"]
SPACE_LABELS = {"raw": "Gốc (32D)", "pca": "PCA (10D)", "kpca": "Kernel PCA (10D)"}


def make_pipe(space, clf, kpca_mode="cosine", scale_binary=False, yeo_cols=None, impute_median=False):
    steps = [("pre", build_preprocessor(scale_binary=scale_binary, yeo_johnson_cols=yeo_cols, impute_median=impute_median))]
    if space == "pca":
        steps.append(("dim", PCA(n_components=0.85, svd_solver="full")))
    elif space == "kpca":
        steps.append(("dim", build_kpca_transformer(kpca_mode, n_components=KPCA_N_COMPONENTS)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def main():
    _, _, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage3_results")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_4b_phan_loai_nb_logistic")
    os.makedirs(dir_proc, exist_ok=True)
    os.makedirs(dir_out, exist_ok=True)

    print("=" * 84)
    print("GIAI ĐOẠN 3.2 (MỤC 2.4a): GAUSSIAN NAÏVE BAYES (SINH) & HỒI QUY LOGISTIC (TUYẾN TÍNH)")
    print("=" * 84)

    nb_grid_rows, lr_grid_rows = [], []
    summary_rows, extra_rows = [], []
    preds_nb, preds_lr, preds_nb_yj = {}, {}, {}

    for key, cfg in SPLIT_CONFIGS.items():
        ratio = cfg["ratio_str"]
        X_tr_raw, X_va_raw, y_tr, y_va, tr_idx, va_idx = load_raw_split(ratio=ratio)
        cv_splits = make_cv_splits(X_tr_raw, y_tr)

        # --------------------------------------------------------------
        # A. GAUSSIAN NAÏVE BAYES (CẤU HÌNH CHÍNH — 3 KHÔNG GIAN)
        # --------------------------------------------------------------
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

                for vs in NB_VS_LIST:
                    aucs, accs, f1s = [], [], []
                    for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache:
                        clf = GaussianNB(var_smoothing=vs).fit(Ztr_f, ytr_f)
                        yp_f = clf.predict(Zva_f)
                        aucs.append(roc_auc_score(yva_f, clf.predict_proba(Zva_f)[:, 1]))
                        accs.append(accuracy_score(yva_f, yp_f))
                        f1s.append(f1_score(yva_f, yp_f, average="macro", zero_division=0))
                    cv_auc, cv_acc, cv_f1 = np.asarray(aucs, dtype=float), np.asarray(accs, dtype=float), np.asarray(f1s, dtype=float)
                    assert np.all(np.isfinite(cv_auc))
                    pipe = make_pipe(space, GaussianNB(var_smoothing=vs), kpca_mode=kpca_mode)
                    pipe.fit(X_tr_raw, y_tr)
                    tr_acc = float((pipe.predict(X_tr_raw) == y_tr.values).mean())
                    rec = {
                        "Ty_Le": ratio, "Khong_Gian": space, "KPCA_Kernel": kpca_mode,
                        "Var_Smoothing": vs, "CV_ROC_AUC_Mean": float(cv_auc.mean()),
                        "CV_ROC_AUC_Std": float(cv_auc.std()),
                        "CV_F1_Macro_Mean": float(cv_f1.mean()), "CV_F1_Macro_Std": float(cv_f1.std()),
                        "CV_Acc_Mean": float(cv_acc.mean()), "Train_Acc": tr_acc,
                    }
                    nb_grid_rows.append(rec)
                    space_records.append(rec)

            best_row = select_best_cv_record(space_records)

            best_pipe = make_pipe(space, GaussianNB(var_smoothing=best_row["Var_Smoothing"]), kpca_mode=best_row["KPCA_Kernel"])
            best_pipe.fit(X_tr_raw, y_tr)
            yp_va, ys_va = best_pipe.predict(X_va_raw), get_continuous_score(best_pipe, X_va_raw)
            yp_tr, ys_tr = best_pipe.predict(X_tr_raw), get_continuous_score(best_pipe, X_tr_raw)
            m_va = evaluate_binary_predictions(y_va.values, yp_va, ys_va)
            m_tr = evaluate_binary_predictions(y_tr.values, yp_tr, ys_tr)
            n_dim = X_tr_raw.shape[1] if space == "raw" else int(best_pipe.named_steps["dim"].n_components_ if space == "pca" else KPCA_N_COMPONENTS)
            hp_str = f"vs={best_row['Var_Smoothing']:.0e}" + (f", kpca={best_row['KPCA_Kernel']}" if space == "kpca" else "")

            summary_rows.append({
                "Mo_Hinh": "GaussianNB", "Ty_Le": ratio, "Vai_Tro": cfg["role"],
                "Khong_Gian": space, "So_Chieu_Refit": n_dim, "Sieu_Tham_So_CV": hp_str,
                "CV_ROC_AUC_Mean": round(best_row["CV_ROC_AUC_Mean"], 4),
                "CV_ROC_AUC_Std": round(best_row["CV_ROC_AUC_Std"], 4),
                "CV_Acc_Mean (%)": round_hu(best_row["CV_Acc_Mean"] * 100, 2),
                "Train_Acc (%)": round_hu(m_tr["Acc"] * 100, 2),
                "Val_Acc (%)": round_hu(m_va["Acc"] * 100, 2),
                "Overfit_Gap (%)": round_hu((m_tr["Acc"] - m_va["Acc"]) * 100, 2),
                "Score_Type": "probability",
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_va.items()},
            })
            preds_nb[(ratio, space)] = {
                "model_name": "GaussianNB", "ratio": ratio, "space": space, "n_dim": n_dim,
                "best_params": hp_str,
                "best_params_dict": {"var_smoothing": best_row["Var_Smoothing"], "kpca_mode": best_row["KPCA_Kernel"]},
                "cv_roc_auc_mean": best_row["CV_ROC_AUC_Mean"], "cv_roc_auc_std": best_row["CV_ROC_AUC_Std"],
                "train_indices": tr_idx, "val_indices": va_idx,
                "y_true": y_va.values, "y_pred": yp_va, "y_score": ys_va,
                "score_type": "probability", "metrics_val": m_va, "metrics_train": m_tr,
            }
            print(f"  [NB] {ratio} | {space:3s} | {hp_str:20s} | CV_AUC={best_row['CV_ROC_AUC_Mean']:.4f} | "
                  f"Val_Acc={m_va['Acc']*100:5.2f}% | Val_AUC={m_va['ROC_AUC']:.4f} | Rec1={m_va['Recall_Pos']*100:5.1f}%")

        # Biến thể phụ: GaussianNB + Yeo-Johnson trên 6 xét nghiệm máu lệch phải (không gian raw)
        yj_records = []
        fold_cache_yj = []
        for f_tr, f_va in cv_splits:
            pre_yj = build_preprocessor(scale_binary=False, yeo_johnson_cols=SKEWED_BLOOD_COLS)
            Ztr_f = pre_yj.fit_transform(X_tr_raw.iloc[f_tr])
            Zva_f = pre_yj.transform(X_tr_raw.iloc[f_va])
            fold_cache_yj.append((Ztr_f, Zva_f, y_tr.iloc[f_tr].values, y_tr.iloc[f_va].values))
        for vs in NB_VS_LIST:
            aucs, accs, f1s = [], [], []
            for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache_yj:
                clf = GaussianNB(var_smoothing=vs).fit(Ztr_f, ytr_f)
                yp_f = clf.predict(Zva_f)
                aucs.append(roc_auc_score(yva_f, clf.predict_proba(Zva_f)[:, 1]))
                accs.append(accuracy_score(yva_f, yp_f))
                f1s.append(f1_score(yva_f, yp_f, average="macro", zero_division=0))
            yj_records.append({
                "Var_Smoothing": vs,
                "CV_ROC_AUC_Mean": float(np.mean(aucs)),
                "CV_ROC_AUC_Std": float(np.std(aucs)),
                "CV_F1_Macro_Mean": float(np.mean(f1s)),
                "CV_Acc_Mean": float(np.mean(accs)),
            })
        best_yj_rec = select_best_cv_record(yj_records)
        best_yj = (best_yj_rec["Var_Smoothing"], best_yj_rec["CV_ROC_AUC_Std"])
        best_yj_auc = best_yj_rec["CV_ROC_AUC_Mean"]
        pipe_yj = make_pipe("raw", GaussianNB(var_smoothing=best_yj[0]), yeo_cols=SKEWED_BLOOD_COLS).fit(X_tr_raw, y_tr)
        yp_yj, ys_yj = pipe_yj.predict(X_va_raw), get_continuous_score(pipe_yj, X_va_raw)
        m_yj = evaluate_binary_predictions(y_va.values, yp_yj, ys_yj)
        extra_rows.append({
            "Mo_Hinh": "GaussianNB (Yeo-Johnson 6 xét nghiệm)", "Ty_Le": ratio, "Khong_Gian": "raw_yj",
            "Sieu_Tham_So": f"vs={best_yj[0]:.0e}", "CV_ROC_AUC_Mean": round(best_yj_auc, 4),
            "CV_ROC_AUC_Std": round(best_yj[1], 4), "Norm_W": np.nan,
            "Val_Acc (%)": round_hu(m_yj["Acc"] * 100, 2), "Val_ROC_AUC": round(m_yj["ROC_AUC"], 4),
            "Val_F1_Macro (%)": round_hu(m_yj["F1_Macro"] * 100, 2),
            "Ghi_Chu": "Chỉ biến đổi 6 xét nghiệm lệch phải (giữ nguyên 5 biến nhị phân) trong Pipeline",
        })
        preds_nb_yj[ratio] = {"y_true": y_va.values, "y_pred": yp_yj, "y_score": ys_yj, "metrics_val": m_yj, "var_smoothing": best_yj[0]}
        print(f"  [NB-YJ] {ratio} | raw | vs={best_yj[0]:.0e} | CV_AUC={best_yj_auc:.4f} | Val_Acc={m_yj['Acc']*100:5.2f}% | Val_AUC={m_yj['ROC_AUC']:.4f}")

        # --------------------------------------------------------------
        # B. HỒI QUY LOGISTIC (L2 THEO C + MINH HỌA KHÔNG ĐIỀU CHUẨN)
        # --------------------------------------------------------------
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

                for c_val in LR_C_LIST:
                    aucs, accs, f1s = [], [], []
                    for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache:
                        clf = LogisticRegression(C=c_val, max_iter=2000).fit(Ztr_f, ytr_f)
                        yp_f = clf.predict(Zva_f)
                        aucs.append(roc_auc_score(yva_f, clf.predict_proba(Zva_f)[:, 1]))
                        accs.append(accuracy_score(yva_f, yp_f))
                        f1s.append(f1_score(yva_f, yp_f, average="macro", zero_division=0))
                    cv_auc, cv_acc, cv_f1 = np.asarray(aucs, dtype=float), np.asarray(accs, dtype=float), np.asarray(f1s, dtype=float)
                    assert np.all(np.isfinite(cv_auc))
                    pipe = make_pipe(space, LogisticRegression(C=c_val, max_iter=2000), kpca_mode=kpca_mode)
                    pipe.fit(X_tr_raw, y_tr)
                    tr_acc = float((pipe.predict(X_tr_raw) == y_tr.values).mean())
                    w_norm = float(np.linalg.norm(pipe.named_steps["clf"].coef_))
                    rec = {
                        "Ty_Le": ratio, "Khong_Gian": space, "KPCA_Kernel": kpca_mode,
                        "C": c_val, "CV_ROC_AUC_Mean": float(cv_auc.mean()),
                        "CV_ROC_AUC_Std": float(cv_auc.std()),
                        "CV_F1_Macro_Mean": float(cv_f1.mean()), "CV_F1_Macro_Std": float(cv_f1.std()),
                        "CV_Acc_Mean": float(cv_acc.mean()), "Train_Acc": tr_acc, "Weight_Norm_L2": w_norm,
                    }
                    lr_grid_rows.append(rec)
                    space_records.append(rec)

            best_row = select_best_cv_record(space_records)

            best_pipe = make_pipe(space, LogisticRegression(C=best_row["C"], max_iter=2000), kpca_mode=best_row["KPCA_Kernel"])
            best_pipe.fit(X_tr_raw, y_tr)
            yp_va, ys_va = best_pipe.predict(X_va_raw), get_continuous_score(best_pipe, X_va_raw)
            yp_tr, ys_tr = best_pipe.predict(X_tr_raw), get_continuous_score(best_pipe, X_tr_raw)
            m_va = evaluate_binary_predictions(y_va.values, yp_va, ys_va)
            m_tr = evaluate_binary_predictions(y_tr.values, yp_tr, ys_tr)
            n_dim = X_tr_raw.shape[1] if space == "raw" else int(best_pipe.named_steps["dim"].n_components_ if space == "pca" else KPCA_N_COMPONENTS)
            hp_str = f"L2 C={best_row['C']}" + (f", kpca={best_row['KPCA_Kernel']}" if space == "kpca" else "")

            summary_rows.append({
                "Mo_Hinh": "Logistic", "Ty_Le": ratio, "Vai_Tro": cfg["role"],
                "Khong_Gian": space, "So_Chieu_Refit": n_dim, "Sieu_Tham_So_CV": hp_str,
                "CV_ROC_AUC_Mean": round(best_row["CV_ROC_AUC_Mean"], 4),
                "CV_ROC_AUC_Std": round(best_row["CV_ROC_AUC_Std"], 4),
                "CV_Acc_Mean (%)": round_hu(best_row["CV_Acc_Mean"] * 100, 2),
                "Train_Acc (%)": round_hu(m_tr["Acc"] * 100, 2),
                "Val_Acc (%)": round_hu(m_va["Acc"] * 100, 2),
                "Overfit_Gap (%)": round_hu((m_tr["Acc"] - m_va["Acc"]) * 100, 2),
                "Score_Type": "probability",
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_va.items()},
            })
            preds_lr[(ratio, space)] = {
                "model_name": "Logistic", "ratio": ratio, "space": space, "n_dim": n_dim,
                "best_params": hp_str,
                "best_params_dict": {"C": best_row["C"], "kpca_mode": best_row["KPCA_Kernel"]},
                "cv_roc_auc_mean": best_row["CV_ROC_AUC_Mean"], "cv_roc_auc_std": best_row["CV_ROC_AUC_Std"],
                "train_indices": tr_idx, "val_indices": va_idx,
                "y_true": y_va.values, "y_pred": yp_va, "y_score": ys_va,
                "score_type": "probability", "metrics_val": m_va, "metrics_train": m_tr,
            }
            print(f"  [LR] {ratio} | {space:3s} | {hp_str:20s} | CV_AUC={best_row['CV_ROC_AUC_Mean']:.4f} | "
                  f"Val_Acc={m_va['Acc']*100:5.2f}% | Val_AUC={m_va['ROC_AUC']:.4f} | Rec1={m_va['Recall_Pos']*100:5.1f}%")

        # Minh họa Logistic không điều chuẩn (C=np.inf) trên raw — ghi nhận chuẩn trọng số & quasi-separation
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            pipe_unreg = make_pipe("raw", LogisticRegression(C=np.inf, max_iter=5000))
            pipe_unreg.fit(X_tr_raw, y_tr)
            warn_flag = len(wlist) > 0
        w_unreg = float(np.linalg.norm(pipe_unreg.named_steps["clf"].coef_))
        yp_u, ys_u = pipe_unreg.predict(X_va_raw), get_continuous_score(pipe_unreg, X_va_raw)
        m_u = evaluate_binary_predictions(y_va.values, yp_u, ys_u)
        m_u_tr = evaluate_binary_predictions(y_tr.values, pipe_unreg.predict(X_tr_raw))
        extra_rows.append({
            "Mo_Hinh": "Logistic (Không điều chuẩn C=inf)", "Ty_Le": ratio, "Khong_Gian": "raw",
            "Sieu_Tham_So": "C=inf", "CV_ROC_AUC_Mean": np.nan, "CV_ROC_AUC_Std": np.nan,
            "Norm_W": round(w_unreg, 2),
            "Val_Acc (%)": round_hu(m_u["Acc"] * 100, 2), "Val_ROC_AUC": round(m_u["ROC_AUC"], 4),
            "Val_F1_Macro (%)": round_hu(m_u["F1_Macro"] * 100, 2),
            "Ghi_Chu": f"Train={m_u_tr['Acc']*100:.1f}%, ||w||={w_unreg:.1f}, warning={warn_flag} (quasi-separation do Hyperlipidemia)",
        })

    df_nb_g = pd.DataFrame(nb_grid_rows)
    df_lr_g = pd.DataFrame(lr_grid_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_ext = pd.DataFrame(extra_rows)

    df_nb_g.to_csv(os.path.join(dir_out, "bang_01_luoi_var_smoothing_GaussianNB.csv"), index=False, encoding="utf-8-sig")
    df_lr_g.to_csv(os.path.join(dir_out, "bang_02_luoi_C_Logistic.csv"), index=False, encoding="utf-8-sig")
    df_sum.to_csv(os.path.join(dir_out, "bang_03_ket_qua_NB_va_Logistic_18_kich_ban.csv"), index=False, encoding="utf-8-sig")
    df_ext.to_csv(os.path.join(dir_out, "bang_04_khao_sat_YeoJohnson_va_Unreg_Logistic.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(dir_proc, "nb_logistic_results.pkl"), "wb") as f:
        pickle.dump({
            "predictions_nb": preds_nb, "predictions_lr": preds_lr,
            "predictions_nb_yj": preds_nb_yj, "summary": df_sum, "extra": df_ext,
        }, f)

    # ------------------------------------------------------------------
    # Biểu đồ 1: GaussianNB — ảnh hưởng var_smoothing & Yeo-Johnson (4:1)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.0, 5.0), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.25})
    for space, col_c, ls in [("raw", RED, "-"), ("pca", AMBER, "--"), ("kpca", TEAL, "-.")]:
        sg = df_nb_g[(df_nb_g["Ty_Le"] == "4:1") & (df_nb_g["Khong_Gian"] == space)]
        if space == "kpca":
            sg = sg[sg["KPCA_Kernel"] == preds_nb[("4:1", "kpca")]["best_params_dict"]["kpca_mode"]]
        sg = sg.sort_values("Var_Smoothing")
        axL.plot(np.arange(len(sg)), sg["CV_ROC_AUC_Mean"], marker="o", linewidth=2.0, color=col_c, linestyle=ls, label=SPACE_LABELS[space])
    axL.set_xticks(np.arange(len(NB_VS_LIST)))
    _nb_tick_labels = []
    for _v in NB_VS_LIST:
        _s = f"{_v:.0e}"
        _m = {
            "1e-09": r"$10^{-9}$", "1e-06": r"$10^{-6}$", "1e-04": r"$10^{-4}$",
            "1e-03": r"$10^{-3}$", "1e-02": r"$10^{-2}$", "5e-02": r"$5\!\times\!10^{-2}$",
            "1e-01": r"$10^{-1}$", "5e-01": r"$5\!\times\!10^{-1}$", "1e+00": r"$1$",
        }
        _nb_tick_labels.append(_m.get(_s, str(_v)))
    axL.set_xticklabels(_nb_tick_labels, rotation=15, fontsize=9.2)
    axL.set_xlabel(r"Hệ số làm mượt phương sai ($\alpha$)", fontsize=10.5, fontweight="bold")
    axL.set_ylabel("ROC-AUC trên CV 5×3 (Train)", fontsize=10.2, fontweight="bold")
    axL.set_title("Độ nhạy của GaussianNB theo hệ số làm mượt (4:1)", fontsize=11.6, fontweight="bold", color=NAVY)
    axL.legend(fontsize=8.5, frameon=True)
    axL.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    # So sánh Raw vs Yeo-Johnson vs PCA vs Kernel PCA cho GaussianNB trên Val 4:1
    nb4 = [
        ("Gốc 32D\n(Chuẩn hóa 27 số)", preds_nb[("4:1", "raw")]["metrics_val"]),
        ("Gốc 32D +\nYeo-Johnson (6 máu)", preds_nb_yj["4:1"]["metrics_val"]),
        ("PCA\n(≥85% phương sai)", preds_nb[("4:1", "pca")]["metrics_val"]),
        ("Kernel PCA\n(10D)", preds_nb[("4:1", "kpca")]["metrics_val"]),
    ]
    xr = np.arange(len(nb4))
    w = 0.34
    accs = [m["Acc"] * 100 for _, m in nb4]
    aucs = [m["ROC_AUC"] * 100 for _, m in nb4]
    axR.bar(xr - w / 2, accs, w, color=NAVY, label="Val Accuracy (%)")
    axR.bar(xr + w / 2, aucs, w, color=TEAL, label="Val ROC-AUC (×100)")
    for i in range(len(nb4)):
        axR.text(xr[i] - w / 2, accs[i] + 1.2, f"{accs[i]:.1f}", ha="center", fontsize=8.2, fontweight="bold", color=NAVY)
        axR.text(xr[i] + w / 2, aucs[i] + 1.2, f"{aucs[i]:.1f}", ha="center", fontsize=8.2, fontweight="bold", color=TEAL)
    axR.set_xticks(xr)
    axR.set_xticklabels([l for l, _ in nb4], fontsize=8.5, fontweight="bold")
    axR.set_ylim(45, 102)
    axR.set_ylabel("Điểm số (% / ×100)", fontsize=9.8, fontweight="bold")
    axR.set_title("Cải thiện GaussianNB nhờ Yeo–Johnson & Giảm chiều (Kiểm định 4:1)", fontsize=11.2, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.2, loc="lower right", frameon=True)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "01_gnb_var_smoothing_va_yeojohnson_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Hồi quy Logistic — Đường cong C (L2) vs chuẩn trọng số ||w||
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.0, 5.0), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.28})
    for space, col_c, ls in [("raw", NAVY, "-"), ("pca", AMBER, "--"), ("kpca", TEAL, "-.")]:
        sg = df_lr_g[(df_lr_g["Ty_Le"] == "4:1") & (df_lr_g["Khong_Gian"] == space)]
        if space == "kpca":
            sg = sg[sg["KPCA_Kernel"] == preds_lr[("4:1", "kpca")]["best_params_dict"]["kpca_mode"]]
        sg = sg.sort_values("C")
        axL.plot(np.arange(len(sg)), sg["CV_ROC_AUC_Mean"], marker="o", linewidth=2.0, color=col_c, linestyle=ls, label=f"CV AUC — {SPACE_LABELS[space]}")
        if space == "raw":
            axL.plot(np.arange(len(sg)), sg["Train_Acc"], marker="s", markersize=3.5, linewidth=1.3, color="#64748b", linestyle=":", label="Train Acc (Gốc 32D)")
    axL.set_xticks(np.arange(len(LR_C_LIST)))
    axL.set_xticklabels([str(c) for c in LR_C_LIST], fontsize=8.8)
    axL.set_xlabel("Hệ số phạt nghịch đảo L2 (C)", fontsize=9.8, fontweight="bold")
    axL.set_ylabel("ROC-AUC (CV) / Accuracy (Train)", fontsize=9.8, fontweight="bold")
    axL.set_title("Hiệu quả điều chuẩn L2 theo C — Hồi quy Logistic (4:1)", fontsize=11.2, fontweight="bold", color=NAVY)
    axL.set_ylim(0.70, 0.96)
    axL.legend(fontsize=8.2, loc="lower right", frameon=True)
    axL.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    sg_raw = df_lr_g[(df_lr_g["Ty_Le"] == "4:1") & (df_lr_g["Khong_Gian"] == "raw")].sort_values("C")
    unreg_4 = df_ext[(df_ext["Ty_Le"] == "4:1") & (df_ext["Khong_Gian"] == "raw")].iloc[0]
    labels_w = [str(c) for c in LR_C_LIST] + ["∞ (Không ĐC)"]
    norms_w = sg_raw["Weight_Norm_L2"].tolist() + [float(unreg_4["Norm_W"])]
    bar_c = [BLUE] * len(LR_C_LIST) + [RED]
    axR.bar(np.arange(len(labels_w)), norms_w, color=bar_c, edgecolor="white")
    axR.set_yscale("log")
    axR.set_xticks(np.arange(len(labels_w)))
    axR.set_xticklabels(labels_w, rotation=32, fontsize=8.2)
    axR.set_ylabel(r"Chuẩn trọng số $\|w\|_2$ (thang log)", fontsize=9.8, fontweight="bold")
    axR.set_title("Bùng nổ trọng số khi không điều chuẩn (quasi-separation)\n(Biến Hyperlipidemia có 8/8 ca dương tính ở lớp 1)", fontsize=10.5, fontweight="bold", color=NAVY)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "02_logistic_dieu_chuan_L2_va_quasi_separation_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 3: Ma trận nhầm lẫn GaussianNB & Logistic (3 không gian, 4:1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), gridspec_kw={"wspace": 0.28, "hspace": 0.42})
    for col_i, space in enumerate(SPACES):
        for row_i, (mname, pkg_d, cmap_n) in enumerate([("GaussianNB", preds_nb, "Oranges"), ("Logistic", preds_lr, "Greens")]):
            ax = axes[row_i, col_i]
            p = pkg_d[("4:1", space)]
            m = p["metrics_val"]
            cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
            sns.heatmap(
                cm, annot=True, fmt="d", cmap=cmap_n, cbar=False,
                xticklabels=["Mã 0 (Đối chứng)", "Mã 1 (Có sỏi)"],
                yticklabels=["Mã 0 (Đối chứng)", "Mã 1 (Có sỏi)"],
                annot_kws={"size": 12.5, "fontweight": "bold"}, linewidths=1.0, linecolor="white", ax=ax,
            )
            ax.set_title(f"{mname} • {SPACE_LABELS[space]} ({p['best_params']})\nAcc={m['Acc']*100:.1f}% | AUC={m['ROC_AUC']:.3f} | $\\mathrm{{Rec}}_1$={m['Recall_Pos']*100:.1f}%", fontsize=9.2, fontweight="bold", color=NAVY)
            if row_i == 1:
                ax.set_xlabel("Dự đoán", fontsize=9.2, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel("Thực tế", fontsize=9.2, fontweight="bold")

    fig.savefig(os.path.join(dir_out, "03_nb_logistic_confusion_matrix_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 4: Hiệu năng Validation ROC-AUC của NB vs Logistic trên 9 kịch bản
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), sharey=True, gridspec_kw={"wspace": 0.16})
    for ax, mname, col_main in [(axes[0], "GaussianNB", AMBER), (axes[1], "Logistic", TEAL)]:
        sub = df_sum[df_sum["Mo_Hinh"] == mname]
        xs = np.arange(3)
        w = 0.25
        for j, (sp, c_bar) in enumerate([("raw", NAVY), ("pca", BLUE), ("kpca", col_main)]):
            vals = sub[sub["Khong_Gian"] == sp]["ROC_AUC"].values
            ax.bar(xs + (j - 1) * w, vals, w, color=c_bar, label=SPACE_LABELS[sp])
            for xi, v in zip(xs + (j - 1) * w, vals):
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.6, fontweight="bold", color=c_bar)
        ax.set_xticks(xs)
        ax.set_xticklabels(["4:1 (Chính)", "7:3 (Độ nhạy)", "6:4 (Độ nhạy)"], fontsize=9.5, fontweight="bold")
        ax.set_ylim(0.50, 1.02)
        ax.set_title(f"{mname} — ROC-AUC trên tập Validation", fontsize=11.2, fontweight="bold", color=NAVY)
        if ax is axes[0]:
            ax.set_ylabel("ROC-AUC (Validation)", fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=8.2, loc="lower right", frameon=True)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.savefig(os.path.join(dir_out, "04_nb_vs_logistic_9_kich_ban_AUC.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất 4 biểu đồ NB & Logistic vào: {dir_out}")


if __name__ == "__main__":
    main()
