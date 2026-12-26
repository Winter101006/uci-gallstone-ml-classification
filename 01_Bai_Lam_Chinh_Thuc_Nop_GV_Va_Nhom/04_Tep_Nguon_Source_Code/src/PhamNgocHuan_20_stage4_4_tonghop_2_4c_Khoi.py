# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 4.4 (Mục 2.4c — Tổng hợp, Nested CV 5x5 Gói B & Phân tích phần dư)
Người thực hiện : Nguyễn Tuấn Khôi (MSV: 24002031)
Nội dung chính:
  - Hợp nhất đủ 18 cấu hình hồi quy chính (3 nhánh × 2 không gian × 3 tỷ lệ) + 3 Dummy.
  - Bootstrap CI 95% (B=2000) cho R², RMSE và kiểm định 6 cặp định trước tại tỷ lệ 4:1
    (bổ sung kiểm chứng B=100000 cho cặp cận biên SVR Linear vs SVR RBF trên 32D).
  - Nested Stratified 5x5 CV (Gói B): sinh lại điểm mục tiêu OOF Logistic (kèm chọn C kín)
    trong TỪNG fold inner CV (5 outer × 5 inner = 25 tập mục tiêu hoàn toàn cách ly nhãn kiểm tra).
  - Đối chiếu thang Xác suất vs. Log-odds & Kernel PCA 11D.
  - Phân tích phần dư (mô tả trên SVR Linear + ghi rõ mô hình thắng CV), tương quan với 32 thuộc tính,
    Top 10 ca sai số lớn nhất (p_Logistic_Refit_Test) và độ nhạy bỏ dòng chỉ số 278 (64 vs 63 dòng).
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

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
    RANDOM_STATE,
    RETAINED_COLS,
    SHORT_VN_NAMES,
    TARGET_COL,
    build_preprocessor,
    evaluate_regression_predictions,
    find_raw_data_file,
    load_raw_dataframe,
    resolve_project_dirs,
)
from PhamNgocHuan_20_stage4_1_oof_target_Khoi import generate_oof_and_test_targets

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

MODEL_ORDER = ["K-NN Reg", "SVR Linear", "SVR RBF"]
SPACE_LABELS = {"raw": "Gốc (32D)", "pca11": "PCA (11D)", "kpca11": "Kernel PCA (11D)"}


def bootstrap_r2_rmse(y_true, y_pred, B=2000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    r2s, rmses = [], []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        if np.std(yt[idx]) < 1e-12:
            continue
        r2s.append(r2_score(yt[idx], yp[idx]))
        rmses.append(root_mean_squared_error(yt[idx], yp[idx]))
    return (
        float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5)),
        float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5)),
    )


def paired_bootstrap_reg(y_true, yp_a, yp_b, B=2000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=float)
    ya = np.asarray(yp_a, dtype=float)
    yb = np.asarray(yp_b, dtype=float)
    n = len(yt)
    dr2, drmse = [], []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        if np.std(yt[idx]) < 1e-12:
            continue
        dr2.append(r2_score(yt[idx], ya[idx]) - r2_score(yt[idx], yb[idx]))
        drmse.append(root_mean_squared_error(yt[idx], ya[idx]) - root_mean_squared_error(yt[idx], yb[idx]))
    return (
        float(np.mean(dr2)), float(np.percentile(dr2, 2.5)), float(np.percentile(dr2, 97.5)),
        float(np.mean(drmse)), float(np.percentile(drmse, 2.5)), float(np.percentile(drmse, 97.5)),
    )


def _select_and_fit_reg_inner(X_tr, yreg_tr, inner_cache, mname, space):
    """Chọn siêu tham số bằng inner_cache (Gói B: OOF mục tiêu tạo riêng trong từng fold inner)."""
    best = None
    key_tr, key_va = ("Ztr_raw", "Zva_raw") if space == "raw" else ("Ztr_pca11", "Zva_pca11")
    if mname == "K-NN Reg":
        for p_m in (1, 2):
            for w_m in ("uniform", "distance"):
                for k in (3, 5, 7, 9, 11, 13, 15, 19, 23):
                    r = float(np.mean([
                        root_mean_squared_error(c["yreg_va"], KNeighborsRegressor(n_neighbors=k, weights=w_m, p=p_m).fit(c[key_tr], c["yreg_tr"]).predict(c[key_va]))
                        for c in inner_cache
                    ]))
                    if best is None or r < best[0]:
                        best = (r, {"p": p_m, "weights": w_m, "K": k}, KNeighborsRegressor(n_neighbors=k, weights=w_m, p=p_m))
    elif mname == "SVR Linear":
        for c_v in (0.01, 0.1, 1.0, 10.0):
            for eps in (0.01, 0.05, 0.1, 0.2):
                r = float(np.mean([
                    root_mean_squared_error(c["yreg_va"], SVR(kernel="linear", C=c_v, epsilon=eps, max_iter=100000).fit(c[key_tr], c["yreg_tr"]).predict(c[key_va]))
                    for c in inner_cache
                ]))
                if best is None or r < best[0]:
                    best = (r, {"C": c_v, "epsilon": eps}, SVR(kernel="linear", C=c_v, epsilon=eps, max_iter=100000))
    else:
        for c_v in (0.1, 1.0, 10.0, 100.0):
            for g_v in (0.001, 0.01, "scale", 0.1):
                for eps in (0.05, 0.1):
                    r = float(np.mean([
                        root_mean_squared_error(c["yreg_va"], SVR(kernel="rbf", C=c_v, gamma=g_v, epsilon=eps, max_iter=100000).fit(c[key_tr], c["yreg_tr"]).predict(c[key_va]))
                        for c in inner_cache
                    ]))
                    if best is None or r < best[0]:
                        best = (r, {"C": c_v, "gamma": g_v, "epsilon": eps}, SVR(kernel="rbf", C=c_v, gamma=g_v, epsilon=eps, max_iter=100000))

    steps = [("pre", build_preprocessor(scale_binary=False))]
    if space == "pca11":
        steps.append(("dim", PCA(n_components=PCA_REG_COMPONENTS, svd_solver="full")))
    steps.append(("reg", best[2]))
    pipe = Pipeline(steps).fit(X_tr, yreg_tr)
    fit_status = getattr(pipe.named_steps["reg"], "fit_status_", 0)
    return pipe, best[0], best[1], int(fit_status)


def run_nested_cv_regression(X_all, y_cls_all, dir_out):
    print("\n[+] Đang chạy Nested Stratified 5×5 CV hồi quy — Gói B (319 mẫu, 5 outer × 5 inner = 25 tập OOF kín)...")
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer.split(X_all, y_cls_all))

    # Tiền tính mục tiêu outer VÀ 25 tập mục tiêu inner hoàn toàn cách ly nhãn kiểm tra
    outer_bundles = []
    for fi, (o_tr, o_te) in enumerate(outer_splits, start=1):
        Xtr_o, Xte_o = X_all.iloc[o_tr], X_all.iloc[o_te]
        ytr_o, yte_o = y_cls_all.iloc[o_tr], y_cls_all.iloc[o_te]
        t_out = generate_oof_and_test_targets(
            Xtr_o, ytr_o, Xte_o, seed=RANDOM_STATE,
            oof_splits=5, c_splits=5, c_repeats=1, refit_c_repeats=3,
        )
        inner_cache = []
        for f_tr, f_va in inner.split(Xtr_o, ytr_o):
            # Không truyền ytr_o.iloc[f_va] vào hàm sinh mục tiêu inner
            ti = generate_oof_and_test_targets(
                Xtr_o.iloc[f_tr], ytr_o.iloc[f_tr], Xtr_o.iloc[f_va],
                seed=RANDOM_STATE, oof_splits=5, c_splits=3, c_repeats=1, refit_c_repeats=1,
            )
            pre = build_preprocessor(scale_binary=False)
            Ztr_raw = pre.fit_transform(Xtr_o.iloc[f_tr])
            Zva_raw = pre.transform(Xtr_o.iloc[f_va])
            pca_d = PCA(n_components=PCA_REG_COMPONENTS, svd_solver="full")
            Ztr_p = pca_d.fit_transform(Ztr_raw)
            Zva_p = pca_d.transform(Zva_raw)
            inner_cache.append({
                "Ztr_raw": Ztr_raw, "Zva_raw": Zva_raw,
                "Ztr_pca11": Ztr_p, "Zva_pca11": Zva_p,
                "yreg_tr": ti["y_prob_tr"], "yreg_va": ti["y_prob_te"],
            })
        outer_bundles.append((fi, Xtr_o, Xte_o, t_out, yte_o.values, inner_cache))
        print(f"    * Chuẩn bị xong outer fold {fi}/5 (C_refit={t_out['best_C']}, C_OOF={t_out['oof_fold_Cs']}, 5 inner OOF sets).")

    rows = []
    fold_logs = []
    for mname in MODEL_ORDER:
        for space in ("raw", "pca11"):
            r2s, rmses, maes, rhos, rtaucs = [], [], [], [], []
            for fi, Xtr_o, Xte_o, t_out, ycls_te, inner_cache in outer_bundles:
                pipe, inner_rmse, best_params, fit_status = _select_and_fit_reg_inner(
                    Xtr_o, t_out["y_prob_tr"], inner_cache, mname, space
                )
                yp = pipe.predict(Xte_o)
                m = evaluate_regression_predictions(t_out["y_prob_te"], yp, y_cls_true=ycls_te, threshold=0.5)
                r2s.append(m["R2"])
                rmses.append(m["RMSE"])
                maes.append(m["MAE"])
                rhos.append(m["Spearman_Rho"])
                rtaucs.append(m["RT_ROC_AUC"])
                fold_logs.append({
                    "Outer_Fold": fi, "Mo_Hinh": mname, "Khong_Gian": space,
                    "Outer_C_Refit": t_out["best_C"],
                    "Outer_OOF_Fold_Cs": str(t_out["oof_fold_Cs"]),
                    "Best_Inner_Params": str(best_params),
                    "Inner_RMSE_Mean": round(float(inner_rmse), 4),
                    "Outer_R2": round(float(m["R2"]), 4),
                    "Outer_RMSE": round(float(m["RMSE"]), 4),
                    "Outer_RT_AUC": round(float(m["RT_ROC_AUC"]), 4),
                    "Outer_Fit_Status": fit_status,
                })
            rows.append({
                "Mo_Hinh": mname, "Khong_Gian": space,
                "NestedCV_R2_Mean": round(float(np.mean(r2s)), 4),
                "NestedCV_R2_Std": round(float(np.std(r2s)), 4),
                "NestedCV_RMSE_Mean": round(float(np.mean(rmses)), 4),
                "NestedCV_RMSE_Std": round(float(np.std(rmses)), 4),
                "NestedCV_MAE_Mean": round(float(np.mean(maes)), 4),
                "NestedCV_Spearman_Mean": round(float(np.mean(rhos)), 4),
                "NestedCV_RT_AUC_Mean": round(float(np.mean(rtaucs)), 4),
            })
            print(f"    - {mname:10s} | {space:5s}: R²={np.mean(r2s):+.4f}±{np.std(r2s):.4f} | "
                  f"RMSE={np.mean(rmses):.4f}±{np.std(rmses):.4f} | RT_AUC={np.mean(rtaucs):.4f}")
    df_ncv = pd.DataFrame(rows)
    df_ncv.to_csv(os.path.join(dir_out, "bang_03_nested_cv_5x5_hoi_quy.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_logs).to_csv(os.path.join(dir_out, "bang_09_nhat_ky_outer_fold_nested_cv_hoi_quy_goiB.csv"), index=False, encoding="utf-8-sig")
    return df_ncv


def main():
    _, code_root, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage4_regression")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_4c_tong_hop_hoi_quy")
    os.makedirs(dir_out, exist_ok=True)

    print("=" * 84)
    print("GIAI ĐOẠN 4.4 (MỤC 2.4c): TỔNG HỢP 18 CẤU HÌNH, NESTED CV 5x5 & PHÂN TÍCH PHẦN DƯ")
    print("=" * 84)

    with open(os.path.join(dir_proc, "oof_targets.pkl"), "rb") as f:
        targets_pkg = pickle.load(f)
    with open(os.path.join(dir_proc, "knn_reg_results.pkl"), "rb") as f:
        knn_pkg = pickle.load(f)
    with open(os.path.join(dir_proc, "svr_reg_results.pkl"), "rb") as f:
        svr_pkg = pickle.load(f)

    # 1. Hợp nhất 18 cấu hình hồi quy chính
    common_cols = [
        "Mo_Hinh", "Ty_Le", "Vai_Tro", "Khong_Gian", "So_Chieu", "Thang_Muc_Tieu",
        "Sieu_Tham_So_CV", "CV_RMSE_Mean", "CV_RMSE_Std",
        "Train_R2", "Train_RMSE", "Test_R2", "Test_RMSE", "Test_MAE", "Overfit_Gap_R2",
        "Spearman_Rho", "Pearson_r", "OOB_Count", "Clipped_R2", "Clipped_RMSE",
        "RT_Acc (%)", "RT_F1_Macro", "RT_ROC_AUC",
    ]
    df_18 = pd.concat([
        knn_pkg["summary_main"][common_cols],
        svr_pkg["summary_main"][common_cols],
    ], ignore_index=True)
    assert len(df_18) == 18, f"Phải đủ 18 cấu hình chính, hiện có {len(df_18)}"
    df_18.to_csv(os.path.join(dir_out, "bang_01_tong_hop_18_cau_hinh_hoi_quy.csv"), index=False, encoding="utf-8-sig")

    all_preds = {}
    for k, v in knn_pkg["predictions_main"].items():
        all_preds[("K-NN Reg",) + k] = v
    for k, v in svr_pkg["predictions_main"].items():
        all_preds[k] = v

    # 2. Tóm tắt 6 cấu hình chính tỷ lệ 4:1 kèm Bootstrap CI 95%
    rows_41 = []
    for mname in MODEL_ORDER:
        for sp in ("raw", "pca11"):
            r = df_18[(df_18["Mo_Hinh"] == mname) & (df_18["Ty_Le"] == "4:1") & (df_18["Khong_Gian"] == sp)].iloc[0].to_dict()
            p = all_preds[(mname, "4:1", sp)]
            r2_lo, r2_hi, rm_lo, rm_hi = bootstrap_r2_rmse(p["y_true"], p["y_pred"], B=2000, seed=RANDOM_STATE)
            r["R2_CI_Low"], r["R2_CI_High"] = round(r2_lo, 4), round(r2_hi, 4)
            r["R2_CI_95"] = f"[{r2_lo:.3f}, {r2_hi:.3f}]"
            r["RMSE_CI_95"] = f"[{rm_lo:.3f}, {rm_hi:.3f}]"
            rows_41.append(r)
    df_41 = pd.DataFrame(rows_41)
    df_41.to_csv(os.path.join(dir_out, "bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv"), index=False, encoding="utf-8-sig")

    # 3. Đối chiếu phụ Logit & Kernel PCA 11D
    df_ext = pd.concat([
        knn_pkg["summary_extra"][common_cols],
        svr_pkg["summary_extra"][common_cols],
    ], ignore_index=True)
    df_ext.to_csv(os.path.join(dir_out, "bang_05_doi_chieu_thang_prob_vs_logit_va_kpca11.csv"), index=False, encoding="utf-8-sig")

    # 4. Kiểm định Bootstrap ghép cặp (6 cặp định trước tại tỷ lệ 4:1 + kiểm chứng B=100000 cho cặp cận biên)
    pairs = [
        ("SVR Linear", "raw", "K-NN Reg", "raw", "SVR Linear vs K-NN Reg (Gốc 32D)"),
        ("SVR RBF", "raw", "K-NN Reg", "raw", "SVR RBF vs K-NN Reg (Gốc 32D)"),
        ("SVR Linear", "raw", "SVR RBF", "raw", "SVR Linear vs SVR RBF (Gốc 32D)"),
        ("SVR RBF", "pca11", "SVR Linear", "pca11", "SVR RBF vs SVR Linear (PCA 11D)"),
        ("SVR Linear", "raw", "SVR Linear", "pca11", "SVR Linear: Gốc 32D vs PCA 11D"),
        ("K-NN Reg", "raw", "K-NN Reg", "pca11", "K-NN Reg: Gốc 32D vs PCA 11D"),
    ]
    stat_rows = []
    for mA, sA, mB, sB, desc in pairs:
        pA = all_preds[(mA, "4:1", sA)]
        pB = all_preds[(mB, "4:1", sB)]
        dr2, r2_lo, r2_hi, drm, rm_lo, rm_hi = paired_bootstrap_reg(pA["y_true"], pA["y_pred"], pB["y_pred"], B=2000, seed=RANDOM_STATE)
        b100_r2, b100_rm = "—", "—"
        if desc == "SVR Linear vs SVR RBF (Gốc 32D)":
            _, lo2, hi2, _, rlo2, rhi2 = paired_bootstrap_reg(pA["y_true"], pA["y_pred"], pB["y_pred"], B=100000, seed=RANDOM_STATE)
            b100_r2 = f"[{lo2:+.6f}, {hi2:+.6f}]"
            b100_rm = f"[{rlo2:+.6f}, {rhi2:+.6f}]"
        stat_rows.append({
            "Cap_So_Sanh": desc,
            "Delta_R2_Mean": round(dr2, 4),
            "Delta_R2_CI95": f"[{r2_lo:+.4f}, {r2_hi:+.4f}]",
            "Delta_RMSE_Mean": round(drm, 4),
            "Delta_RMSE_CI95": f"[{rm_lo:+.4f}, {rm_hi:+.4f}]",
            "B100k_Delta_R2_CI95": b100_r2,
            "B100k_Delta_RMSE_CI95": b100_rm,
        })
    df_stat = pd.DataFrame(stat_rows)
    df_stat.to_csv(os.path.join(dir_out, "bang_04_kiem_dinh_bootstrap_6_cap_hoi_quy.csv"), index=False, encoding="utf-8-sig")
    print("\n[+] Kiểm định ghép cặp Bootstrap (B=2000, kèm B=100000 cho SVR Lin vs RBF 32D) tại 4:1:")
    print(df_stat.to_string(index=False))

    # 5. Nested CV 5x5 hồi quy (Gói B) trên 319 mẫu
    df_full, _ = load_raw_dataframe(find_raw_data_file(code_root, work_dir))
    df_ncv = run_nested_cv_regression(df_full[RETAINED_COLS].copy(), df_full[TARGET_COL].astype(int).copy(), dir_out)

    # 6. Phân tích phần dư: chọn mô hình thắng theo CV_RMSE_Mean (không chọn theo Test RMSE!)
    df_41_raw = df_18[(df_18["Ty_Le"] == "4:1") & (df_18["Khong_Gian"] == "raw")]
    best_cv_raw_m = df_41_raw.sort_values("CV_RMSE_Mean", ascending=True)["Mo_Hinh"].iloc[0]
    residual_demo_m = "SVR Linear"
    print(f"[+] Mô hình thắng theo CV_RMSE_Mean (4:1 Raw): {best_cv_raw_m} | Phân tích phần dư minh họa trên: {residual_demo_m}")
    p_sl = all_preds[("SVR Linear", "4:1", "raw")]
    p_sr = all_preds[("SVR RBF", "4:1", "raw")]
    p_kn = all_preds[("K-NN Reg", "4:1", "raw")]
    t4 = targets_pkg["4:1"]
    te_idx = t4["val_indices"]
    X_te_full = df_full.iloc[te_idx].copy()

    res_sl = p_sl["y_pred"] - p_sl["y_true"]
    corr_res_rows = []
    for col in RETAINED_COLS:
        xv = X_te_full[col].values.astype(float)
        if np.std(xv) == 0.0:
            r_e, p_e, r_ae, p_ae = 0.0, 1.0, 0.0, 1.0
        else:
            r_e, p_e = spearmanr(xv, res_sl)
            r_ae, p_ae = spearmanr(xv, np.abs(res_sl))
        corr_res_rows.append({
            "Thuoc_Tinh_Goc": col, "Ten_Viet": SHORT_VN_NAMES.get(col, col),
            "Rho_vs_Residual_SVR_Lin": round(float(r_e), 4),
            "p_Residual": round(float(p_e), 4),
            "Rho_vs_AbsResidual_SVR_Lin": round(float(r_ae), 4),
            "p_AbsResidual": round(float(p_ae), 4),
        })
    df_res_corr = pd.DataFrame(corr_res_rows).sort_values("Rho_vs_AbsResidual_SVR_Lin", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    df_res_corr.to_csv(os.path.join(dir_out, "bang_06_phan_tich_phan_du_va_tuong_quan_dau_vao.csv"), index=False, encoding="utf-8-sig")

    err_df = pd.DataFrame({
        "Chi_So_Python": te_idx,
        "Dong_Excel": te_idx + 2,
        "Nhan_Goc": t4["y_cls_te"],
        "p_Logistic_Refit_Test": np.round(p_sl["y_true"], 4),
        "Y_DuDoan_SVR_Lin": np.round(p_sl["y_pred"], 4),
        "Phan_Du_SVR_Lin": np.round(res_sl, 4),
        "Abs_Phan_Du": np.round(np.abs(res_sl), 4),
        "Y_DuDoan_SVR_RBF": np.round(p_sr["y_pred"], 4),
        "CRP": X_te_full["C-Reactive Protein (CRP)"].values,
        "Vitamin_D": X_te_full["Vitamin D"].values,
        "TBFR": X_te_full["Total Body Fat Ratio (TBFR) (%)"].values,
        "AST": X_te_full["Aspartat Aminotransferaz (AST)"].values,
    }).sort_values("Abs_Phan_Du", ascending=False).head(10).reset_index(drop=True)
    err_df.to_csv(os.path.join(dir_out, "bang_07_top_ca_sai_so_lon_nhat.csv"), index=False, encoding="utf-8-sig")

    # Độ nhạy bỏ dòng chỉ số 278 (kiểm định 4:1: 64 dòng vs 63 dòng)
    mask_keep = (te_idx != 278)
    sens278_rows = []
    for subset_lbl, msk in [("Đầy đủ 64 dòng (4:1)", np.ones(len(te_idx), dtype=bool)), ("Bỏ chỉ số 278 (63 dòng)", mask_keep)]:
        n_sub = int(msk.sum())
        y_cls_s = t4["y_cls_te"][msk]
        p_ref_s = t4["y_prob_te"][msk]
        m_lr = evaluate_regression_predictions(p_ref_s, p_ref_s, y_cls_true=y_cls_s, threshold=0.5)
        sens278_rows.append({
            "Tap_Kiem_Tra": subset_lbl, "N": n_sub, "Mo_Hinh": "Logistic refit (nguồn)",
            "R2": "—", "RMSE": "—", "MAE": "—",
            "RT_Acc (%)": round(m_lr["RT_Acc"] * 100, 2),
            "RT_ROC_AUC": round(m_lr["RT_ROC_AUC"], 4),
        })
        for mn, p_obj in [("SVR Linear (32D)", p_sl), ("SVR RBF (32D)", p_sr)]:
            ms = evaluate_regression_predictions(p_ref_s, p_obj["y_pred"][msk], y_cls_true=y_cls_s, threshold=0.5)
            sens278_rows.append({
                "Tap_Kiem_Tra": subset_lbl, "N": n_sub, "Mo_Hinh": mn,
                "R2": round(ms["R2"], 4), "RMSE": round(ms["RMSE"], 4), "MAE": round(ms["MAE"], 4),
                "RT_Acc (%)": round(ms["RT_Acc"] * 100, 2),
                "RT_ROC_AUC": round(ms["RT_ROC_AUC"], 4),
            })
    df_s278 = pd.DataFrame(sens278_rows)
    df_s278.to_csv(os.path.join(dir_out, "bang_08_do_nhay_bo_dong_278_4_1.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Biểu đồ 1: Test R² (4:1 + Bootstrap CI 95%) & Nested CV 5×5
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.0, 5.0), gridspec_kw={"wspace": 0.25})
    xm = np.arange(len(MODEL_ORDER))
    w = 0.34
    for j, (sp, col_c) in enumerate([("raw", NAVY), ("pca11", TEAL)]):
        sub = df_41[df_41["Khong_Gian"] == sp].set_index("Mo_Hinh").reindex(MODEL_ORDER)
        vals = sub["Test_R2"].values
        lo = vals - sub["R2_CI_Low"].values
        hi = sub["R2_CI_High"].values - vals
        axL.bar(xm + (j - 0.5) * w, vals, w, color=col_c, alpha=0.92, yerr=[lo, hi], capsize=4, label=SPACE_LABELS[sp])
        for xi, v, h_e in zip(xm + (j - 0.5) * w, vals, hi):
            axL.text(xi, v + h_e + 0.02, f"{v:.3f}", ha="center", fontsize=7.9, fontweight="bold", color=col_c)
    axL.axhline(0.0, color=RED, linestyle="--", linewidth=1.1, label="Dummy (R² ≈ 0)")
    axL.set_xticks(xm)
    axL.set_xticklabels(MODEL_ORDER, fontsize=9.6, fontweight="bold")
    axL.set_ylim(0.0, 1.08)
    axL.set_ylabel("Hệ số xác định R² kèm Bootstrap CI 95%", fontsize=9.6, fontweight="bold")
    axL.set_title("Hiệu năng kiểm tra tỷ lệ chính 4:1 (N = 64)\n(Đầu ra điểm phân loại Logistic refit)", fontsize=10.9, fontweight="bold", color=NAVY)
    axL.legend(fontsize=8.1, loc="upper left", frameon=True)
    axL.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    for j, (sp, col_c) in enumerate([("raw", NAVY), ("pca11", TEAL)]):
        sub = df_ncv[df_ncv["Khong_Gian"] == sp].set_index("Mo_Hinh").reindex(MODEL_ORDER)
        vals = sub["NestedCV_R2_Mean"].values
        stds = sub["NestedCV_R2_Std"].values
        axR.bar(xm + (j - 0.5) * w, vals, w, color=col_c, alpha=0.92, yerr=stds, capsize=4, label=SPACE_LABELS[sp])
        for xi, v, sd in zip(xm + (j - 0.5) * w, vals, stds):
            axR.text(xi, v + sd + 0.02, f"{v:.3f}", ha="center", fontsize=7.9, fontweight="bold", color=col_c)
    axR.axhline(0.0, color=RED, linestyle="--", linewidth=1.1, label="Dummy (R² ≈ 0)")
    axR.set_xticks(xm)
    axR.set_xticklabels(MODEL_ORDER, fontsize=9.6, fontweight="bold")
    axR.set_ylim(0.0, 1.05)
    axR.set_ylabel("Nested CV R² (TB ± ĐLC qua 5 outer folds)", fontsize=9.6, fontweight="bold")
    axR.set_title("Tổng quát hóa bằng Nested Stratified 5×5 CV\n(Gói B: 319 mẫu, OOF & C lồng kín 2 cấp)", fontsize=10.9, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.1, loc="upper left", frameon=True)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "01_tong_hop_R2_RMSE_va_NestedCV_2_4c.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Đối chiếu thang Prob vs. Log-odds & Kernel PCA 11D
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.0, 4.9), gridspec_kw={"wspace": 0.24})
    r2_prob = [df_18[(df_18["Mo_Hinh"] == m) & (df_18["Ty_Le"] == "4:1") & (df_18["Khong_Gian"] == "raw")]["Test_R2"].iloc[0] for m in MODEL_ORDER]
    r2_logit = [df_ext[(df_ext["Mo_Hinh"] == m) & (df_ext["Ty_Le"] == "4:1") & (df_ext["Khong_Gian"] == "raw") & (df_ext["Thang_Muc_Tieu"] == "logit")]["Test_R2"].iloc[0] for m in MODEL_ORDER]
    b1 = axL.bar(xm - w / 2, r2_prob, w, color=TEAL, label=r"Thang xác suất $p = \sigma(z) \in (0, 1)$")
    b2 = axL.bar(xm + w / 2, r2_logit, w, color=NAVY, label=r"Thang Log-odds $z = w^\top x + b \in \mathbb{R}$")
    for bx, v in zip(b1, r2_prob):
        axL.text(bx.get_x() + bx.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.0, fontweight="bold", color=TEAL)
    for bx, v in zip(b2, r2_logit):
        axL.text(bx.get_x() + bx.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.0, fontweight="bold", color=NAVY)
    axL.set_xticks(xm)
    axL.set_xticklabels(MODEL_ORDER, fontsize=9.6, fontweight="bold")
    axL.set_ylim(0.0, 1.24)
    axL.set_ylabel("Test R² (tỷ lệ 4:1 · Gốc 32D)", fontsize=9.6, fontweight="bold")
    axL.set_title("Giải thích bản chất: Xác suất Sigmoid vs. Log-odds\n(SVR Tuyến tính chạm R² gần 1.0 trên thang tuyến tính z)", fontsize=10.5, fontweight="bold", color=NAVY)
    axL.legend(fontsize=8.2, loc="upper left", frameon=True)
    axL.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    w3 = 0.25
    for j, (sp, col_c, lab) in enumerate([("raw", NAVY, "Gốc 32D"), ("pca11", TEAL, "PCA 11D"), ("kpca11", BLUE, "KPCA 11D (Cosine)")]):
        src_df = df_18 if sp != "kpca11" else df_ext[df_ext["Thang_Muc_Tieu"] == "prob"]
        vals = [src_df[(src_df["Mo_Hinh"] == m) & (src_df["Ty_Le"] == "4:1") & (src_df["Khong_Gian"] == sp)]["Test_R2"].iloc[0] for m in MODEL_ORDER]
        bx_s = axR.bar(xm + (j - 1) * w3, vals, w3, color=col_c, label=lab)
        for bx, v in zip(bx_s, vals):
            axR.text(bx.get_x() + bx.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.6, fontweight="bold", color=col_c)
    axR.set_xticks(xm)
    axR.set_xticklabels(MODEL_ORDER, fontsize=9.6, fontweight="bold")
    axR.set_ylim(0.0, 1.02)
    axR.set_ylabel("Test R² (tỷ lệ 4:1 · Xác suất OOF)", fontsize=9.6, fontweight="bold")
    axR.set_title("Đối chiếu mở rộng: Gốc 32D vs. PCA 11D vs. KPCA 11D\n(Cùng mức giảm 1/3 số chiều · tỷ lệ chính 4:1)", fontsize=10.5, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.0, loc="upper left", frameon=True)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "02_doi_chieu_prob_vs_logit_va_kpca11.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 3: Actual vs Predicted & Residual vs Predicted (SVR Linear / RBF, 4:1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.9), gridspec_kw={"wspace": 0.24, "hspace": 0.34})
    for col_i, (lbl, p_obj) in enumerate([("SVR Tuyến tính (Gốc 32D)", p_sl), ("SVR RBF (Gốc 32D)", p_sr)]):
        m = p_obj["metrics_test"]
        res = p_obj["y_pred"] - p_obj["y_true"]
        axT, axB = axes[0, col_i], axes[1, col_i]
        for cls_id, col_c, lab in [(0, TEAL, "Mã 0 (Đối chứng)"), (1, RED, "Mã 1 (Có sỏi)")]:
            msk = p_obj["y_cls_true"] == cls_id
            axT.scatter(p_obj["y_true"][msk], p_obj["y_pred"][msk], c=col_c, s=40, alpha=0.82, edgecolors="white", linewidths=0.4, label=lab)
            axB.scatter(p_obj["y_pred"][msk], res[msk], c=col_c, s=40, alpha=0.82, edgecolors="white", linewidths=0.4, label=lab)
        axT.plot([0, 1], [0, 1], color=NAVY, linestyle="--", linewidth=1.4, label="Lý tưởng y = ŷ")
        axT.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=0.9)
        axT.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=0.9)
        axT.set_xlabel("Điểm phân loại Logistic refit (p_test)", fontsize=9.3, fontweight="bold")
        axT.set_ylabel("Dự đoán (ŷ)", fontsize=9.3, fontweight="bold")
        axT.set_title(f"{lbl}\nR² = {m['R2']:.3f} | RMSE = {m['RMSE']:.3f} | OOB = {m['OOB_Count']}", fontsize=10.3, fontweight="bold", color=NAVY)
        axT.legend(fontsize=7.9, loc="upper left", frameon=True)
        axT.grid(linestyle=":", alpha=0.5)
        sns.despine(ax=axT)

        axB.axhline(0.0, color=NAVY, linestyle="--", linewidth=1.3)
        axB.axhline(0.2, color=AMBER, linestyle=":", linewidth=1.0, label="±0.20")
        axB.axhline(-0.2, color=AMBER, linestyle=":", linewidth=1.0)
        axB.set_xlabel("Giá trị dự đoán (ŷ)", fontsize=9.3, fontweight="bold")
        axB.set_ylabel("Phần dư e = ŷ − y", fontsize=9.3, fontweight="bold")
        axB.set_title(f"Phần dư theo giá trị dự đoán — {lbl}\n(Chênh lệch tập trung ở 2 đầu bão hòa Sigmoid)", fontsize=10.1, fontweight="bold", color=NAVY)
        axB.legend(fontsize=7.9, loc="upper right", frameon=True)
        axB.grid(linestyle=":", alpha=0.5)
        sns.despine(ax=axB)

    fig.savefig(os.path.join(dir_out, "03_phan_tich_phan_du_actual_vs_pred_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 4: Tương quan phần dư với đầu vào & Kiểm chứng ngược RT-AUC (4:1)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.0, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28})
    top10 = df_res_corr.head(10).iloc[::-1]
    cols_r = [RED if abs(v) >= 0.25 else "#64748b" for v in top10["Rho_vs_AbsResidual_SVR_Lin"]]
    axL.barh(top10["Ten_Viet"], top10["Rho_vs_AbsResidual_SVR_Lin"], color=cols_r, alpha=0.90)
    axL.axvline(0.0, color="#334155", linewidth=0.9)
    for i, (_, r) in enumerate(top10.iterrows()):
        v = r["Rho_vs_AbsResidual_SVR_Lin"]
        axL.text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.3f}", va="center", ha=("left" if v >= 0 else "right"), fontsize=7.8, fontweight="bold", color=NAVY)
    axL.set_xlim(-0.55, 0.55)
    axL.set_xlabel("Tương quan Spearman (ρ) với độ lớn phần dư |ŷ − y|", fontsize=9.4, fontweight="bold")
    axL.set_title("Top 10 thuộc tính liên quan tới sai số dự đoán\n(SVR Tuyến tính · Gốc 32D · 4:1)", fontsize=10.6, fontweight="bold", color=NAVY)
    axL.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    rt_items = [
        ("Logistic\nnguồn\n(Gốc 32D)", float(roc_auc_score(t4["y_cls_te"], t4["y_prob_te"])), "#475569"),
        ("SVR RBF\n(32D)", p_sr["metrics_test"]["RT_ROC_AUC"], BLUE),
        ("SVR\nTuyến tính\n(32D)", p_sl["metrics_test"]["RT_ROC_AUC"], NAVY),
        ("SVR RBF\n(PCA 11D)", all_preds[("SVR RBF", "4:1", "pca11")]["metrics_test"]["RT_ROC_AUC"], TEAL),
        ("SVR\nTuyến tính\n(PCA 11D)", all_preds[("SVR Linear", "4:1", "pca11")]["metrics_test"]["RT_ROC_AUC"], "#0ea5e9"),
        ("K-NN Reg\n(32D)", p_kn["metrics_test"]["RT_ROC_AUC"], AMBER),
        ("K-NN Reg\n(PCA 11D)", all_preds[("K-NN Reg", "4:1", "pca11")]["metrics_test"]["RT_ROC_AUC"], "#d97706"),
    ]
    xr = np.arange(len(rt_items))
    vals_rt = [x[1] for x in rt_items]
    ref_auc = rt_items[0][1]
    bars = axR.bar(xr, vals_rt, width=0.58, color=[x[2] for x in rt_items], alpha=0.92, zorder=3)
    axR.axhline(ref_auc, color=RED, linestyle="--", linewidth=1.2, zorder=2, label=f"Mốc Logistic nguồn ({ref_auc:.3f})")
    for b, v in zip(bars, vals_rt):
        cx = b.get_x() + b.get_width() / 2
        if 0 < (ref_auc - v) < 0.038:
            axR.text(cx, v - 0.020, f"{v:.3f}", ha="center", va="top", fontsize=7.9, fontweight="bold", color="white", zorder=6)
        else:
            axR.text(cx, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=NAVY, zorder=6)
    axR.set_xticks(xr)
    axR.set_xticklabels([x[0] for x in rt_items], fontsize=7.5, fontweight="bold")
    axR.set_ylim(0.50, 1.03)
    axR.set_ylabel("ROC-AUC theo nhãn thật Gallstone Status", fontsize=9.5, fontweight="bold")
    axR.set_title("Kiểm chứng ngược phân loại (Round-trip ROC-AUC)\n(Tỷ lệ chính 4:1 · 64 mẫu kiểm tra)", fontsize=10.6, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.0, loc="lower left", frameon=True)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "04_tuong_quan_phan_du_va_kiem_chung_nguoc_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    with open(os.path.join(dir_proc, "tonghop_2_4c_results.pkl"), "wb") as f:
        pickle.dump({
            "df_18": df_18, "df_41": df_41, "df_ncv": df_ncv,
            "df_stat": df_stat, "df_ext": df_ext, "df_res_corr": df_res_corr, "err_df": err_df,
            "df_s278": df_s278,
            "best_raw_model_name": best_cv_raw_m,
            "best_cv_raw_model_name": best_cv_raw_m,
            "residual_demo_model_name": residual_demo_m,
        }, f)
    print(f"\n[+] ĐÃ XUẤT ĐẦY ĐỦ 9 BẢNG CSV & 4 BIỂU ĐỒ MỤC 2.4(c) VÀO: {dir_out}")


if __name__ == "__main__":
    main()
