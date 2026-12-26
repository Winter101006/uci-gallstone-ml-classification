# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 3.4 (Mục 2.4b): Tổng hợp 45 cấu hình chính, Nested CV 5x5,
Kiểm định cỡ mẫu nhỏ (Wilson CI, Paired Stratified Bootstrap, Exact McNemar + Holm),
Phân tích độ nhạy (TBW 3-row imputation & chuẩn hóa 32 cột) và Phân tích lỗi FP/FN.
Người thực hiện : Nguyễn Tuấn Khôi (MSV: 24002031)
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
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
    RETAINED_COLS,
    TARGET_COL,
    build_kpca_transformer,
    build_preprocessor,
    evaluate_binary_predictions,
    find_raw_data_file,
    get_continuous_score,
    load_raw_dataframe,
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
PURPLE = "#6d28d9"

MODEL_ORDER = ["K-NN", "GaussianNB", "Logistic", "SVM Linear", "SVM RBF"]
MODEL_COLORS = {
    "K-NN": "#64748b",
    "GaussianNB": AMBER,
    "Logistic": TEAL,
    "SVM Linear": NAVY,
    "SVM RBF": BLUE,
}
SPACE_LABELS = {"raw": "Gốc (32D)", "pca": "PCA (10D)", "kpca": "Kernel PCA (10D)"}


def exact_mcnemar(y_true, pred_a, pred_b):
    """Exact binomial McNemar test trên cặp dự đoán nhị phân."""
    y_true = np.asarray(y_true, dtype=int)
    corr_a = (np.asarray(pred_a, dtype=int) == y_true)
    corr_b = (np.asarray(pred_b, dtype=int) == y_true)
    n01 = int((~corr_a & corr_b).sum())  # A sai, B đúng
    n10 = int((corr_a & ~corr_b).sum())  # A đúng, B sai
    n_disc = n01 + n10
    p_val = 1.0 if n_disc == 0 else float(binomtest(min(n01, n10), n_disc, 0.5).pvalue)
    return n10, n01, p_val


def holm_bonferroni(p_vals):
    """Hiệu chỉnh Holm-Bonferroni cho tập p-value kiểm định nhiều cặp."""
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_stratified_bootstrap(y_true, pred_a, score_a, pred_b, score_b, B=2000, seed=RANDOM_STATE):
    """Bootstrap ghép cặp phân tầng theo nhãn (có điều kiện trên hai mô hình đã fit)."""
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true, dtype=int)
    idx0 = np.where(y_true == 0)[0]
    idx1 = np.where(y_true == 1)[0]
    d_auc, d_f1 = [], []
    for _ in range(B):
        s_idx = np.concatenate([rng.choice(idx0, len(idx0), replace=True), rng.choice(idx1, len(idx1), replace=True)])
        yt = y_true[s_idx]
        d_auc.append(roc_auc_score(yt, score_a[s_idx]) - roc_auc_score(yt, score_b[s_idx]))
        d_f1.append(f1_score(yt, pred_a[s_idx], average="macro") - f1_score(yt, pred_b[s_idx], average="macro"))
    d_auc = np.asarray(d_auc)
    d_f1 = np.asarray(d_f1)
    return (
        float(d_auc.mean()), float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5)),
        float(d_f1.mean()), float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5)),
    )


def _make_clf(mname, params):
    if mname == "K-NN":
        return KNeighborsClassifier(n_neighbors=params["K"], weights=params["weights"])
    if mname == "GaussianNB":
        return GaussianNB(var_smoothing=params["var_smoothing"])
    if mname == "Logistic":
        return LogisticRegression(C=params["C"], max_iter=2000)
    if mname == "SVM Linear":
        return SVC(kernel="linear", C=params["C"], random_state=RANDOM_STATE)
    if mname == "SVM RBF":
        return SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], random_state=RANDOM_STATE)
    raise ValueError(mname)


def _get_param_list(mname, full=False):
    if mname == "K-NN":
        ks = list(range(1, 26)) if full else [3, 5, 7, 11, 15, 21]
        return [{"K": k, "weights": w} for w in ("uniform", "distance") for k in ks]
    if mname == "GaussianNB":
        vs = [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0] if full else [1e-9, 1e-4, 1e-2, 1e-1, 5e-1, 1.0]
        return [{"var_smoothing": v} for v in vs]
    if mname == "Logistic":
        cs = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0] if full else [0.01, 0.1, 0.5, 1.0, 10.0]
        return [{"C": c} for c in cs]
    if mname == "SVM Linear":
        cs = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0] if full else [0.01, 0.1, 1.0, 10.0]
        return [{"C": c} for c in cs]
    if mname == "SVM RBF":
        cs = [0.01, 0.1, 1.0, 10.0, 100.0] if full else [0.1, 1.0, 10.0, 100.0]
        gs = [0.001, 0.01, "scale", 0.1, 0.5, 1.0] if full else [0.001, 0.01, "scale", 0.1]
        return [{"C": c, "gamma": g} for c in cs for g in gs]
    raise ValueError(mname)


def _select_and_fit_cached(X_tr, y_tr, cv_splits, mname, space, scale_binary=False, impute_median=False, full_grid=False):
    """Dùng fold_cache (100% chống rò rỉ, tốc độ nhanh) + quy tắc phá hòa CV."""
    kpca_modes = ["cosine", "rbf"] if space == "kpca" else ["none"]
    param_list = _get_param_list(mname, full=full_grid)
    all_recs = []

    for km in kpca_modes:
        cache = []
        for f_tr, f_va in cv_splits:
            pre = build_preprocessor(scale_binary=scale_binary, impute_median=impute_median)
            Ztr = pre.fit_transform(X_tr.iloc[f_tr])
            Zva = pre.transform(X_tr.iloc[f_va])
            if space == "pca":
                dim = PCA(n_components=0.85, svd_solver="full")
                Ztr, Zva = dim.fit_transform(Ztr), dim.transform(Zva)
            elif space == "kpca":
                dim = build_kpca_transformer(km, n_components=KPCA_N_COMPONENTS)
                Ztr, Zva = dim.fit_transform(Ztr), dim.transform(Zva)
            cache.append((Ztr, Zva, y_tr.iloc[f_tr].values, y_tr.iloc[f_va].values))

        for params in param_list:
            aucs, f1s, accs = [], [], []
            for Ztr, Zva, yf_tr, yf_va in cache:
                clf = _make_clf(mname, params).fit(Ztr, yf_tr)
                yp = clf.predict(Zva)
                ys = get_continuous_score(clf, Zva)
                aucs.append(roc_auc_score(yf_va, ys))
                f1s.append(f1_score(yf_va, yp, average="macro", zero_division=0))
                accs.append(accuracy_score(yf_va, yp))
            all_recs.append({
                "kpca_mode": km,
                "params": params,
                "CV_ROC_AUC_Mean": float(np.mean(aucs)),
                "CV_F1_Macro_Mean": float(np.mean(f1s)),
                "CV_Acc_Mean": float(np.mean(accs)),
            })

    best = select_best_cv_record(all_recs)
    steps = [("pre", build_preprocessor(scale_binary=scale_binary, impute_median=impute_median))]
    if space == "pca":
        steps.append(("dim", PCA(n_components=0.85, svd_solver="full")))
    elif space == "kpca":
        steps.append(("dim", build_kpca_transformer(best["kpca_mode"], n_components=KPCA_N_COMPONENTS)))
    steps.append(("clf", _make_clf(mname, best["params"])))
    pipe = Pipeline(steps).fit(X_tr, y_tr)
    return pipe, best


def build_nested_cv_table(X_all, y_all, dir_out):
    """Nested Stratified 5x5 CV trên toàn tập 319 mẫu (chọn nhân Kernel PCA & siêu tham số trong inner CV)."""
    print("\n[+] Đang chạy Nested Stratified 5×5 CV (319 mẫu, 5 nhánh × 3 không gian, có tie-breaking CV)...")
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(X_all, y_all))

    rows = []
    fold_logs = []
    for mname in MODEL_ORDER:
        for sp in ("raw", "pca", "kpca"):
            auc_scores, acc_scores, f1_scores = [], [], []
            for fi, (tr_i, va_i) in enumerate(outer_splits, start=1):
                X_tr_o, y_tr_o = X_all.iloc[tr_i], y_all.iloc[tr_i]
                X_va_o, y_va_o = X_all.iloc[va_i], y_all.iloc[va_i]
                in_splits = list(inner_cv.split(X_tr_o, y_tr_o))
                pipe, best = _select_and_fit_cached(X_tr_o, y_tr_o, in_splits, mname, sp, full_grid=False)
                yp = pipe.predict(X_va_o)
                ys = get_continuous_score(pipe, X_va_o)
                f_auc = roc_auc_score(y_va_o, ys)
                f_acc = accuracy_score(y_va_o, yp)
                f_f1 = f1_score(y_va_o, yp, average="macro", zero_division=0)
                auc_scores.append(f_auc)
                acc_scores.append(f_acc)
                f1_scores.append(f_f1)
                pca_dim = int(pipe.named_steps["dim"].n_components_) if sp == "pca" else (KPCA_N_COMPONENTS if sp == "kpca" else 32)
                kp_sel = best["kpca_mode"] if sp == "kpca" else "none"
                fold_logs.append({
                    "Mo_Hinh": mname, "Khong_Gian": sp, "Outer_Fold": fi,
                    "So_Chieu_Chon": pca_dim, "KPCA_Kernel_Chon": kp_sel,
                    "Sieu_Tham_So_Inner": str(best["params"]),
                    "Outer_AUC": round(float(f_auc), 4),
                    "Outer_Acc (%)": round_hu(f_acc * 100, 2),
                })
            rows.append({
                "Mo_Hinh": mname,
                "Khong_Gian": sp,
                "NestedCV_AUC_Mean": round(float(np.mean(auc_scores)), 4),
                "NestedCV_AUC_Std": round(float(np.std(auc_scores)), 4),
                "NestedCV_Acc_Mean (%)": round_hu(float(np.mean(acc_scores) * 100), 2),
                "NestedCV_Acc_Std (%)": round_hu(float(np.std(acc_scores) * 100), 2),
                "NestedCV_F1Macro_Mean (%)": round_hu(float(np.mean(f1_scores) * 100), 2),
            })
            print(f"    - {mname:10s} | {sp:3s}: AUC={np.mean(auc_scores):.4f}±{np.std(auc_scores):.4f} | Acc={np.mean(acc_scores)*100:5.2f}%±{np.std(acc_scores)*100:4.2f}%")
    df_ncv = pd.DataFrame(rows)
    df_ncv.to_csv(os.path.join(dir_out, "bang_03_nested_cv_5x5.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_logs).to_csv(os.path.join(dir_out, "bang_07_nhat_ky_outer_fold_nested_cv_phan_loai.csv"), index=False, encoding="utf-8-sig")
    return df_ncv


def run_sensitivity_checks(dir_out):
    """
    2 phân tích độ nhạy đã khóa trước tại tỷ lệ chính 4:1 (không gian raw):
      1. TBW 3-row imputation: gán NaN 4 cột nước ở chỉ số [168, 178, 300], điền median trong fold Train.
      2. Chuẩn hóa cả 32 cột (scale_binary=True) thay vì chỉ 27 cột số.
    """
    print("\n[+] Đang chạy 2 phân tích độ nhạy khóa trước (tỷ lệ chính 4:1, raw, có tie-breaking CV)...")
    configs = [
        ("Chính (27num, TBW gốc)", False, False, False),
        ("Độ nhạy 1 (TBW 3 dòng -> median Train)", True, False, True),
        ("Độ nhạy 2 (Chuẩn hóa cả 32 cột)", False, True, False),
    ]
    rows = []
    for cfg_name, mask_tbw, scale_bin, imp_med in configs:
        X_tr, X_va, y_tr, y_va, _, _ = load_raw_split("4:1", impute_tbw_mask=mask_tbw)
        cv_splits = make_cv_splits(X_tr, y_tr)
        for mname in MODEL_ORDER:
            pipe, best = _select_and_fit_cached(
                X_tr, y_tr, cv_splits, mname, "raw",
                scale_binary=scale_bin, impute_median=imp_med, full_grid=True,
            )
            yp = pipe.predict(X_va)
            ys = get_continuous_score(pipe, X_va)
            m = evaluate_binary_predictions(y_va.values, yp, ys)
            rows.append({
                "Cau_Hinh": cfg_name,
                "Mo_Hinh": mname,
                "CV_ROC_AUC_Mean": round(float(best["CV_ROC_AUC_Mean"]), 4),
                "Val_Acc (%)": round_hu(m["Acc"] * 100, 2),
                "Val_F1_Macro (%)": round_hu(m["F1_Macro"] * 100, 2),
                "Val_ROC_AUC": round(m["ROC_AUC"], 4),
                "Val_Recall_Pos (%)": round_hu(m["Recall_Pos"] * 100, 2),
                "Val_TP_FP_TN_FN": f"{m['TP']}/{m['FP']}/{m['TN']}/{m['FN']}",
            })
    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(os.path.join(dir_out, "bang_05_phan_tich_do_nhay_TBW_va_32scale.csv"), index=False, encoding="utf-8-sig")
    print(df_sens.pivot(index="Mo_Hinh", columns="Cau_Hinh", values="Val_ROC_AUC").to_string())
    return df_sens


def main():
    _, code_root, work_dir = resolve_project_dirs()
    dir_res = os.path.join(work_dir, "data_processed", "stage3_results")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_4d_tong_hop_4_mo_hinh")
    os.makedirs(dir_out, exist_ok=True)

    print("=" * 84)
    print("GIAI ĐOẠN 3.4 (MỤC 2.4b): TỔNG HỢP 45 CẤU HÌNH, KIỂM ĐỊNH & PHÂN TÍCH LỖI FP/FN")
    print("=" * 84)

    with open(os.path.join(dir_res, "knn_results.pkl"), "rb") as f:
        knn_pkg = pickle.load(f)
    with open(os.path.join(dir_res, "nb_logistic_results.pkl"), "rb") as f:
        nbl_pkg = pickle.load(f)
    with open(os.path.join(dir_res, "svm_baselines_results.pkl"), "rb") as f:
        svm_pkg = pickle.load(f)

    # Hợp nhất 45 cấu hình chính (5 nhánh x 3 không gian x 3 tỷ lệ)
    all_preds = {}
    all_preds.update({("K-NN",) + k: v for k, v in knn_pkg["predictions"].items()})
    all_preds.update({("GaussianNB",) + k: v for k, v in nbl_pkg["predictions_nb"].items()})
    all_preds.update({("Logistic",) + k: v for k, v in nbl_pkg["predictions_lr"].items()})
    all_preds.update({("SVM Linear",) + k: v for k, v in svm_pkg["predictions_svm_lin"].items()})
    all_preds.update({("SVM RBF",) + k: v for k, v in svm_pkg["predictions_svm_rbf"].items()})
    assert len(all_preds) == 45, f"Phải đủ đúng 45 cấu hình chính, hiện có {len(all_preds)}"

    common_cols = [
        "Mo_Hinh", "Ty_Le", "Vai_Tro", "Khong_Gian", "So_Chieu_Refit", "Sieu_Tham_So_CV",
        "CV_ROC_AUC_Mean", "CV_ROC_AUC_Std", "CV_Acc_Mean (%)",
        "Train_Acc (%)", "Val_Acc (%)", "Overfit_Gap (%)",
        "N", "TP", "FP", "TN", "FN",
        "Acc", "Acc_CI_Low", "Acc_CI_High",
        "Recall_Pos", "Recall_CI_Low", "Recall_CI_High",
        "Specificity", "Spec_CI_Low", "Spec_CI_High",
        "Precision_Pos", "F1_Pos", "F1_Macro", "Balanced_Acc",
        "ROC_AUC", "AP", "MCC", "Score_Type",
    ]
    df_45 = pd.concat([
        knn_pkg["summary"][common_cols],
        nbl_pkg["summary"][common_cols],
        svm_pkg["summary"][common_cols],
    ], ignore_index=True)
    assert len(df_45) == 45
    df_45.to_csv(os.path.join(dir_out, "bang_01_tong_hop_45_cau_hinh_day_du.csv"), index=False, encoding="utf-8-sig")

    # Bảng tóm tắt kịch bản chính 4:1 kèm khoảng tin cậy Wilson 95%
    df_41 = df_45[df_45["Ty_Le"] == "4:1"].copy()
    df_41["Acc_CI_95 (%)"] = df_41.apply(lambda r: f"[{r['Acc_CI_Low']*100:.1f}–{r['Acc_CI_High']*100:.1f}]", axis=1)
    df_41["Rec1_CI_95 (%)"] = df_41.apply(lambda r: f"[{r['Recall_CI_Low']*100:.1f}–{r['Recall_CI_High']*100:.1f}]", axis=1)
    df_41["Spec_CI_95 (%)"] = df_41.apply(lambda r: f"[{r['Spec_CI_Low']*100:.1f}–{r['Spec_CI_High']*100:.1f}]", axis=1)
    df_41.to_csv(os.path.join(dir_out, "bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv"), index=False, encoding="utf-8-sig")

    # Kiểm định Bootstrap ghép cặp phân tầng & Exact McNemar + Holm cho 6 cặp định trước tại 4:1
    pairs = [
        ("Logistic", "raw", "K-NN", "raw", "Logistic vs K-NN (Raw 32D)"),
        ("Logistic", "raw", "GaussianNB", "raw", "Logistic vs GaussianNB (Raw 32D)"),
        ("SVM Linear", "raw", "SVM RBF", "raw", "SVM Linear vs SVM RBF (Raw 32D)"),
        ("Logistic", "raw", "Logistic", "pca", "Logistic: Raw vs PCA"),
        ("Logistic", "raw", "Logistic", "kpca", "Logistic: Raw vs Kernel PCA"),
        ("SVM RBF", "kpca", "SVM RBF", "pca", "SVM RBF: Kernel PCA vs PCA"),
    ]
    stat_rows = []
    raw_ps = []
    for mA, sA, mB, sB, desc in pairs:
        pA = all_preds[(mA, "4:1", sA)]
        pB = all_preds[(mB, "4:1", sB)]
        n10, n01, p_mc = exact_mcnemar(pA["y_true"], pA["y_pred"], pB["y_pred"])
        d_auc, a_lo, a_hi, d_f1, f_lo, f_hi = paired_stratified_bootstrap(
            pA["y_true"], pA["y_pred"], pA["y_score"], pB["y_pred"], pB["y_score"], B=2000, seed=RANDOM_STATE
        )
        raw_ps.append(p_mc)
        stat_rows.append({
            "Cap_So_Sanh": desc,
            "A_Dung_B_Sai_n10": n10,
            "A_Sai_B_Dung_n01": n01,
            "McNemar_p_raw": round(p_mc, 5),
            "Delta_AUC_Mean": round(d_auc, 4),
            "Delta_AUC_CI95": f"[{a_lo:+.4f}, {a_hi:+.4f}]",
            "Delta_F1Macro_Mean": round(d_f1, 4),
            "Delta_F1Macro_CI95": f"[{f_lo:+.4f}, {f_hi:+.4f}]",
        })
    adj_ps = holm_bonferroni(raw_ps)
    for i in range(len(stat_rows)):
        stat_rows[i]["McNemar_p_Holm"] = round(float(adj_ps[i]), 5)
    df_stat = pd.DataFrame(stat_rows)
    df_stat.to_csv(os.path.join(dir_out, "bang_04_kiem_dinh_bootstrap_va_mcnemar.csv"), index=False, encoding="utf-8-sig")
    print("\n[+] Kiểm định 6 cặp định trước tại tỷ lệ chính 4:1 (Exact McNemar + Holm & Bootstrap 2000):")
    print(df_stat[["Cap_So_Sanh", "A_Dung_B_Sai_n10", "A_Sai_B_Dung_n01", "McNemar_p_Holm", "Delta_AUC_Mean", "Delta_AUC_CI95"]].to_string(index=False))

    # Nested CV 5x5 & Phân tích độ nhạy TBW / 32-scale
    df_full, _ = load_raw_dataframe(find_raw_data_file(code_root, work_dir))
    df_ncv = build_nested_cv_table(df_full[RETAINED_COLS].copy(), df_full[TARGET_COL].astype(int).copy(), dir_out)

    # Đối chiếu 3 tỷ lệ chia lồng nhau (4:1 ⊂ 7:3 ⊂ 6:4) + Nested CV 5×5 trên không gian gốc 32D
    raw32_rows = []
    for mname in MODEL_ORDER:
        sub_m = df_45[(df_45["Mo_Hinh"] == mname) & (df_45["Khong_Gian"] == "raw")].set_index("Ty_Le")
        ncv_m = df_ncv[(df_ncv["Mo_Hinh"] == mname) & (df_ncv["Khong_Gian"] == "raw")].iloc[0]
        raw32_rows.append({
            "Mo_Hinh": mname,
            "Acc_4_1 (%)": sub_m.loc["4:1", "Val_Acc (%)"],
            "AUC_4_1": round(float(sub_m.loc["4:1", "ROC_AUC"]), 4),
            "Acc_7_3 (%)": sub_m.loc["7:3", "Val_Acc (%)"],
            "AUC_7_3": round(float(sub_m.loc["7:3", "ROC_AUC"]), 4),
            "Acc_6_4 (%)": sub_m.loc["6:4", "Val_Acc (%)"],
            "AUC_6_4": round(float(sub_m.loc["6:4", "ROC_AUC"]), 4),
            "NestedCV_Acc_Mean (%)": ncv_m["NestedCV_Acc_Mean (%)"],
            "NestedCV_Acc_Std (%)": ncv_m["NestedCV_Acc_Std (%)"],
            "NestedCV_AUC_Mean": ncv_m["NestedCV_AUC_Mean"],
            "NestedCV_AUC_Std": ncv_m["NestedCV_AUC_Std"],
            "Ghi_Chu": "4:1 ⊂ 7:3 ⊂ 6:4 (lồng nhau, độ nhạy chia dữ liệu)",
        })
    df_raw32 = pd.DataFrame(raw32_rows)
    df_raw32.to_csv(os.path.join(dir_out, "bang_08_doi_chieu_3_ty_le_va_nested_cv_32D.csv"), index=False, encoding="utf-8-sig")

    # Kiểm chứng hoán đổi lớp dương (Mã 1 theo Methods vs. Mã 0 theo UCI/Abstract) trên SVM RBF 32D (4:1)
    p_sr41 = all_preds[("SVM RBF", "4:1", "raw")]
    swap_rows = []
    for pos_label, yt_s, yp_s, ys_s in [
        ("Mã 1 (Có sỏi theo Methods)", p_sr41["y_true"], p_sr41["y_pred"], p_sr41["y_score"]),
        ("Mã 0 (Có sỏi theo UCI/Abstract)", 1 - p_sr41["y_true"], 1 - p_sr41["y_pred"], -p_sr41["y_score"]),
    ]:
        ms = evaluate_binary_predictions(yt_s, yp_s, ys_s)
        swap_rows.append({
            "Lop_Duong": pos_label,
            "N_Duong": int(np.sum(yt_s)),
            "TP": ms["TP"], "FP": ms["FP"], "TN": ms["TN"], "FN": ms["FN"],
            "Acc (%)": round_hu(ms["Acc"] * 100, 2),
            "Recall_Lop_Duong (%)": round_hu(ms["Recall_Pos"] * 100, 2),
            "Specificity (%)": round_hu(ms["Specificity"] * 100, 2),
            "Precision (%)": round_hu(ms["Precision_Pos"] * 100, 2),
            "F1_Lop_Duong": round(ms["F1_Pos"], 4),
            "F1_Macro": round(ms["F1_Macro"], 4),
            "ROC_AUC": round(ms["ROC_AUC"], 4),
            "AP": round(ms["AP"], 4),
            "MCC": round(ms["MCC"], 4),
        })
    df_swap = pd.DataFrame(swap_rows)
    df_swap.to_csv(os.path.join(dir_out, "bang_09_hoan_doi_lop_duong_0_vs_1_4_1.csv"), index=False, encoding="utf-8-sig")

    df_sens = run_sensitivity_checks(dir_out)

    # Phân tích lỗi FP/FN trên 64 mẫu Validation 4:1 của mô hình tốt nhất theo CV trên Raw (Logistic vs SVM Linear)
    p_lr_raw = all_preds[("Logistic", "4:1", "raw")]
    p_sv_raw = all_preds[("SVM Linear", "4:1", "raw")]
    # Chọn mô hình đại diện có CV_ROC_AUC_Mean cao nhất trên Raw 4:1
    best_raw_name = max(["Logistic", "SVM Linear", "SVM RBF"], key=lambda m: all_preds[(m, "4:1", "raw")]["cv_roc_auc_mean"])
    p_best = all_preds[(best_raw_name, "4:1", "raw")]
    val_df = df_full.iloc[p_best["val_indices"]].copy()
    val_df["Chi_So_Python"] = p_best["val_indices"]
    val_df["Dong_Excel"] = val_df["Chi_So_Python"] + 2
    val_df["Du_Doan_BestRaw"] = p_best["y_pred"]
    val_df["Diem_Score"] = np.round(p_best["y_score"], 4)
    val_df["Loai_Ket_Qua"] = np.where(
        (val_df[TARGET_COL] == 1) & (val_df["Du_Doan_BestRaw"] == 1), "TP",
        np.where((val_df[TARGET_COL] == 0) & (val_df["Du_Doan_BestRaw"] == 0), "TN",
                 np.where((val_df[TARGET_COL] == 0) & (val_df["Du_Doan_BestRaw"] == 1), "FP", "FN"))
    )
    err_cols = [
        "Chi_So_Python", "Dong_Excel", TARGET_COL, "Du_Doan_BestRaw", "Loai_Ket_Qua", "Diem_Score",
        "Gender", "Age", "C-Reactive Protein (CRP)", "Vitamin D", "Total Body Fat Ratio (TBFR) (%)",
        "Aspartat Aminotransferaz (AST)", "Bone Mass (BM)", "Extracellular Water (ECW)",
    ]
    df_err = val_df[err_cols].sort_values("Diem_Score", ascending=False)
    df_err.to_csv(os.path.join(dir_out, "bang_06_phan_tich_ca_nham_FP_FN.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Biểu đồ 1: Ma trận nhầm lẫn chung 5 nhánh × 3 không gian (4:1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 5, figsize=(18.5, 9.6), gridspec_kw={"wspace": 0.24, "hspace": 0.44})
    for r_i, sp in enumerate(("raw", "pca", "kpca")):
        for c_i, mname in enumerate(MODEL_ORDER):
            ax = axes[r_i, c_i]
            p = all_preds[(mname, "4:1", sp)]
            m = p["metrics_val"]
            cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
            sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues" if c_i % 2 == 0 else "PuBu",
            cbar=False, xticklabels=["0", "1"], yticklabels=["0", "1"],
                annot_kws={"size": 11.5, "fontweight": "bold"}, linewidths=1.0, linecolor="white", ax=ax,
            )
            ax.set_title(f"{mname} • {SPACE_LABELS[sp]}\nAcc={m['Acc']*100:.1f}% | AUC={m['ROC_AUC']:.3f}", fontsize=8.8, fontweight="bold", color=NAVY)
            if r_i == 2:
                ax.set_xlabel("Dự đoán", fontsize=8.5, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel("Thực tế", fontsize=8.5, fontweight="bold")

    fig.suptitle("MA TRẬN NHẦM LẪN ĐỐI CHIẾU 5 NHÁNH PHÂN LOẠI × 3 KHÔNG GIAN (KIỂM ĐỊNH 4:1 · N = 64: 32/32)", fontsize=13, fontweight="bold", y=1.01, color=NAVY)
    fig.savefig(os.path.join(dir_out, "01_ma_tran_nham_lan_chung_4_mo_hinh_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Đường cong ROC và Precision-Recall (AP) trên Raw 32D (4:1)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"wspace": 0.24})
    for mname in MODEL_ORDER:
        p = all_preds[(mname, "4:1", "raw")]
        fpr, tpr, _ = roc_curve(p["y_true"], p["y_score"])
        prec, rec, _ = precision_recall_curve(p["y_true"], p["y_score"])
        auc_v = p["metrics_val"]["ROC_AUC"]
        ap_v = p["metrics_val"]["AP"]
        s_tag = "prob" if p["score_type"] == "probability" else "score"
        axL.plot(fpr, tpr, color=MODEL_COLORS[mname], linewidth=2.1, label=f"{mname} ({s_tag}, AUC = {auc_v:.3f})")
        axR.plot(rec, prec, color=MODEL_COLORS[mname], linewidth=2.1, label=f"{mname} (AP = {ap_v:.3f})")

    axL.plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", linewidth=1.2, label="Ngẫu nhiên (0.50)")
    axL.set_xlabel("Tỷ lệ dương tính giả (1 − Specificity)", fontsize=10, fontweight="bold")
    axL.set_ylabel("Độ nhạy / Recall Mã 1 (Có sỏi theo Methods)", fontsize=10, fontweight="bold")
    axL.set_title("Đường cong ROC — Không gian gốc 32D (Kiểm định 4:1)", fontsize=11.5, fontweight="bold", color=NAVY)
    axL.legend(fontsize=8.0, loc="lower right", frameon=True)
    axL.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    axR.axhline(0.50, color="#94a3b8", linestyle=":", linewidth=1.2, label="Đường cơ sở ngẫu nhiên (0.50)")
    axR.set_xlabel("Recall (Độ nhạy Mã 1 — theo Methods)", fontsize=10, fontweight="bold")
    axR.set_ylabel("Precision (Độ chuẩn xác dương tính)", fontsize=10, fontweight="bold")
    axR.set_title("Đường cong Precision–Recall & AP — Gốc 32D (Kiểm định 4:1)", fontsize=11.5, fontweight="bold", color=NAVY)
    axR.set_ylim(0.40, 1.04)
    axR.legend(fontsize=8.0, loc="lower left", frameon=True)
    axR.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "02_duong_cong_ROC_va_PR_4_mo_hinh_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 3: Đối chiếu Dự đoán – Thực tế & Phân tích lỗi FP/FN (Mục 2.4b)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.28})

    prob_df = pd.DataFrame({
        "Xác suất P(Mã 1 | x)": p_lr_raw["y_score"],
        "Nhãn thật": pd.Series(p_lr_raw["y_true"]).map({0: "Mã 0 (Đối chứng)", 1: "Mã 1 (Có sỏi)"}),
    })
    sns.kdeplot(data=prob_df, x="Xác suất P(Mã 1 | x)", hue="Nhãn thật",
                palette={"Mã 0 (Đối chứng)": TEAL, "Mã 1 (Có sỏi)": RED},
                clip=(0.0, 1.0), bw_adjust=0.75,
                fill=True, alpha=0.30, linewidth=2.0, common_norm=False, ax=axL)
    axL.axvline(0.5, color=NAVY, linestyle="--", linewidth=1.4, label="Ngưỡng mặc định 0.50")
    axL.set_xlim(-0.02, 1.02)
    axL.set_ylabel("Mật độ xác suất", fontsize=9.8, fontweight="bold")
    axL.set_title(f"Phân bố xác suất Hồi quy Logistic (Gốc 32D, Kiểm định 4:1)\nAUC = {p_lr_raw['metrics_val']['ROC_AUC']:.3f} | Đúng {p_lr_raw['metrics_val']['TP']+p_lr_raw['metrics_val']['TN']}/64 mẫu", fontsize=10.8, fontweight="bold", color=NAVY)
    axL.legend(fontsize=8.3, frameon=True)
    axL.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    grp = df_err.groupby("Loai_Ket_Qua")[["C-Reactive Protein (CRP)", "Vitamin D", "Total Body Fat Ratio (TBFR) (%)"]].median()
    grp = grp.reindex(["TN", "FP", "FN", "TP"])
    xg = np.arange(len(grp))
    wg = 0.26
    axR.bar(xg - wg, grp["C-Reactive Protein (CRP)"], wg, color=RED, label="CRP trung vị (mg/L)")
    axR.bar(xg, grp["Vitamin D"], wg, color=AMBER, label="Vitamin D trung vị (ng/mL)")
    axR.bar(xg + wg, grp["Total Body Fat Ratio (TBFR) (%)"], wg, color=TEAL, label="TBFR trung vị (%)")
    for i, cat_l in enumerate(grp.index):
        n_c = int((df_err["Loai_Ket_Qua"] == cat_l).sum())
        axR.text(xg[i], max(grp.loc[cat_l].values) + 1.5, f"n={n_c}", ha="center", fontsize=8.8, fontweight="bold", color=NAVY)
    axR.set_xticks(xg)
    axR.set_xticklabels(["TN\n(Đúng âm)", "FP\n(Báo nhầm có)", "FN\n(Bỏ sót bệnh)", "TP\n(Đúng dương)"], fontsize=9.2, fontweight="bold")
    axR.set_ylabel("Giá trị trung vị gốc", fontsize=9.8, fontweight="bold")
    axR.set_ylim(0, float(np.nanmax(grp.values)) * 1.22)
    best_raw_vn = best_raw_name.replace("SVM Linear", "SVM Tuyến tính")
    axR.set_title(f"Giải mã sinh học các ca đúng / nhầm (FP, FN) — {best_raw_vn} (Gốc 32D, 4:1)\n(Ca FN thường có CRP thấp hơn & Vitamin D cao hơn TP)", fontsize=10.4, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.2, loc="upper left", frameon=True)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "03_doi_chieu_du_doan_thuc_te_va_phan_tich_loi_FP_FN.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 4: Val Accuracy + Wilson CI 95% vs Nested CV 5x5 (ROC-AUC)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"wspace": 0.25})
    sub_41_raw = df_41[df_41["Khong_Gian"] == "raw"].set_index("Mo_Hinh").reindex(MODEL_ORDER)
    ym = np.arange(len(MODEL_ORDER))
    accs = sub_41_raw["Acc"].values * 100
    lo_e = accs - sub_41_raw["Acc_CI_Low"].values * 100
    hi_e = sub_41_raw["Acc_CI_High"].values * 100 - accs
    axL.errorbar(accs, ym, xerr=[lo_e, hi_e], fmt="o", markersize=9, color=NAVY, ecolor=BLUE, elinewidth=2.2, capsize=5, label="Kiểm định 4:1 + Wilson CI 95%")
    axL.axvline(50.0, color=RED, linestyle="--", linewidth=1.2, label="Mốc lớp đa số (50.0%)")
    for i, mname in enumerate(MODEL_ORDER):
        axL.text(accs[i], ym[i] - 0.28, f"{accs[i]:.1f}% [{sub_41_raw.loc[mname,'Acc_CI_Low']*100:.1f}–{sub_41_raw.loc[mname,'Acc_CI_High']*100:.1f}]",
                 ha="center", fontsize=8.0, fontweight="bold", color=NAVY)
    axL.set_yticks(ym)
    axL.set_yticklabels(MODEL_ORDER, fontsize=9.8, fontweight="bold")
    axL.invert_yaxis()
    axL.set_ylim(len(MODEL_ORDER) + 0.35, -0.75)
    axL.set_xlim(35, 100)
    axL.set_xlabel("Độ chính xác Kiểm định 4:1 (%) kèm Wilson CI 95%", fontsize=9.8, fontweight="bold")
    axL.set_title("Độ bất định cỡ mẫu nhỏ (64 mẫu kiểm định)\nKhông gian gốc 32D", fontsize=11.2, fontweight="bold", color=NAVY)
    axL.legend(fontsize=8.0, loc="lower left", frameon=True)
    axL.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    w = 0.25
    xm = np.arange(len(MODEL_ORDER))
    for j, (sp, c_bar) in enumerate([("raw", NAVY), ("pca", BLUE), ("kpca", TEAL)]):
        s_n = df_ncv[df_ncv["Khong_Gian"] == sp].set_index("Mo_Hinh").reindex(MODEL_ORDER)
        axR.bar(xm + (j - 1) * w, s_n["NestedCV_AUC_Mean"], w, yerr=s_n["NestedCV_AUC_Std"],
                capsize=2.5, color=c_bar, alpha=0.92, label=SPACE_LABELS[sp])
    axR.axhline(0.50, color=RED, linestyle="--", linewidth=1.1, label="Ngẫu nhiên (0.50)")
    axR.set_xticks(xm)
    axR.set_xticklabels(MODEL_ORDER, fontsize=9.2, fontweight="bold")
    axR.set_ylim(0.45, 1.02)
    axR.set_ylabel("ROC-AUC (TB ± ĐLC qua 5 outer folds)", fontsize=9.8, fontweight="bold")
    axR.set_title("Ước lượng tổng quát hóa bằng Nested CV 5×5\n(Toàn tập 319 mẫu, tuning lồng bên trong)", fontsize=11.2, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.2, loc="lower left", frameon=True)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "04_tong_hop_hieu_nang_Val_CI_va_NestedCV.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    with open(os.path.join(dir_res, "tonghop_2_4b_results.pkl"), "wb") as f:
        pickle.dump({
            "df_45": df_45, "df_41": df_41, "df_ncv": df_ncv,
            "df_stat": df_stat, "df_sens": df_sens, "df_err": df_err,
            "df_raw32": df_raw32, "df_swap": df_swap,
            "best_raw_model_name": best_raw_name,
        }, f)
    print("\n[+] ĐÃ XUẤT ĐẦY ĐỦ 9 BẢNG CSV & 4 BIỂU ĐỒ MỤC 2.4(b) VÀO:", dir_out)


if __name__ == "__main__":
    main()
