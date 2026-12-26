# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 4.3 (Mục 2.4c — Mô hình hồi quy 2): SVR Tuyến tính, SVR RBF & DummyRegressor
Người thực hiện : Lê Phú Bình (MSV: 24001978)
Lưu ý hội tụ & an toàn tính toán:
  - Đặt trần lặp max_iter=100000 (và giữ C <= 10.0 cho SVR tuyến tính), đồng thời kiểm toán tỷ lệ hội tụ tại bang_04_kiem_toan_hoi_tu_SVR.csv.
  - Khảo sát số Support Vectors (N_SV), tác động ống epsilon và hiện tượng dự đoán vượt biên [0, 1].
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.metrics import root_mean_squared_error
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

SVR_LIN_C = [0.01, 0.1, 1.0, 10.0]
SVR_RBF_C = [0.1, 1.0, 10.0, 100.0]
SVR_RBF_GAMMA = [0.001, 0.01, "scale", 0.1]
EPS_PROB_LIN = [0.01, 0.05, 0.1, 0.2]
EPS_PROB_RBF = [0.01, 0.05, 0.1]
EPS_LOGIT = [0.05, 0.1, 0.2, 0.5]
SPACE_LABELS = {"raw": "Gốc (32D)", "pca11": "PCA (11D)", "kpca11": "Kernel PCA (11D)"}


def make_svr_pipe(space, model):
    steps = [("pre", build_preprocessor(scale_binary=False))]
    if space == "pca11":
        steps.append(("dim", PCA(n_components=PCA_REG_COMPONENTS, svd_solver="full")))
    elif space == "kpca11":
        steps.append(("dim", build_kpca_transformer("cosine", n_components=PCA_REG_COMPONENTS)))
    steps.append(("reg", model))
    return Pipeline(steps)


def build_fold_cache(X_tr, yreg_tr, space, cv_splits):
    cache = []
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
        cache.append((Ztr_f, Zva_f, yreg_tr[f_tr], yreg_tr[f_va]))
    return cache


def tune_svr(X_tr, yreg_tr, X_te, yreg_te, y_cls_te, ratio, role, space, kernel_name, target_mode, fold_cache, conv_log=None):
    g_rows = []
    best_rec = None
    eps_grid = EPS_LOGIT if target_mode == "logit" else (EPS_PROB_LIN if kernel_name == "linear" else EPS_PROB_RBF)
    c_grid = SVR_LIN_C if kernel_name == "linear" else SVR_RBF_C
    g_grid = ["none"] if kernel_name == "linear" else SVR_RBF_GAMMA
    max_iter_svr = 100000

    for c_val in c_grid:
        for g_val in g_grid:
            for eps in eps_grid:
                rmses, tr_rmses = [], []
                cv_nonconv_this = 0
                for Ztr_f, Zva_f, ytr_f, yva_f in fold_cache:
                    kw = dict(kernel=kernel_name, C=c_val, epsilon=eps, max_iter=max_iter_svr)
                    if kernel_name == "rbf":
                        kw["gamma"] = g_val
                    mdl = SVR(**kw).fit(Ztr_f, ytr_f)
                    if int(getattr(mdl, "fit_status_", 0)) != 0:
                        cv_nonconv_this += 1
                    rmses.append(root_mean_squared_error(yva_f, mdl.predict(Zva_f)))
                    tr_rmses.append(root_mean_squared_error(ytr_f, mdl.predict(Ztr_f)))
                if conv_log is not None:
                    kw_full = dict(kernel=kernel_name, C=c_val, epsilon=eps, max_iter=max_iter_svr)
                    if kernel_name == "rbf":
                        kw_full["gamma"] = g_val
                    mdl_full = make_svr_pipe(space, SVR(**kw_full)).fit(X_tr, yreg_tr)
                    fs_full = int(getattr(mdl_full.named_steps["reg"], "fit_status_", 0))
                    conv_log.append({
                        "Mo_Hinh": "SVR Linear" if kernel_name == "linear" else "SVR RBF",
                        "Ty_Le": ratio, "Khong_Gian": space, "Thang_Muc_Tieu": target_mode,
                        "C": c_val, "Gamma": str(g_val), "Epsilon": eps,
                        "CV_Total_Fits": len(fold_cache),
                        "CV_NonConv_Fits": cv_nonconv_this,
                        "Full_Fit_NonConv": int(fs_full != 0),
                    })
                arr = np.asarray(rmses, dtype=float)
                rec = {
                    "Mo_Hinh": "SVR Linear" if kernel_name == "linear" else "SVR RBF",
                    "Ty_Le": ratio, "Khong_Gian": space, "Thang_Muc_Tieu": target_mode,
                    "C": c_val, "Gamma": str(g_val), "Epsilon": eps,
                    "CV_RMSE_Mean": float(arr.mean()), "CV_RMSE_Std": float(arr.std()),
                    "Train_CV_Gap_RMSE": float(arr.mean() - np.mean(tr_rmses)),
                }
                g_rows.append(rec)
                if best_rec is None or rec["CV_RMSE_Mean"] < best_rec["CV_RMSE_Mean"]:
                    best_rec = rec

    kw_best = dict(kernel=kernel_name, C=best_rec["C"], epsilon=best_rec["Epsilon"], max_iter=max_iter_svr)
    if kernel_name == "rbf":
        kw_best["gamma"] = (best_rec["Gamma"] if best_rec["Gamma"] == "scale" else float(best_rec["Gamma"]))
    pipe = make_svr_pipe(space, SVR(**kw_best)).fit(X_tr, yreg_tr)
    best_fit_status = int(getattr(pipe.named_steps["reg"], "fit_status_", 0))
    yp_tr = pipe.predict(X_tr)
    yp_te = pipe.predict(X_te)
    n_sv = int(pipe.named_steps["reg"].n_support_[0] if hasattr(pipe.named_steps["reg"], "n_support_") else len(pipe.named_steps["reg"].support_))
    sv_ratio = float(n_sv / len(X_tr) * 100.0)

    clip_b = (0.0, 1.0) if target_mode == "prob" else None
    thr = 0.5 if target_mode == "prob" else 0.0
    m_tr = evaluate_regression_predictions(yreg_tr, yp_tr, clip_bounds=clip_b)
    m_te = evaluate_regression_predictions(yreg_te, yp_te, y_cls_true=y_cls_te, threshold=thr, clip_bounds=clip_b)

    mname = "SVR Linear" if kernel_name == "linear" else "SVR RBF"
    hp_str = (f"C={best_rec['C']}, ε={best_rec['Epsilon']}"
              if kernel_name == "linear"
              else f"C={best_rec['C']}, γ={best_rec['Gamma']}, ε={best_rec['Epsilon']}")
    n_dim = 32 if space == "raw" else PCA_REG_COMPONENTS
    summary = {
        "Mo_Hinh": mname, "Ty_Le": ratio, "Vai_Tro": role, "Khong_Gian": space,
        "So_Chieu": n_dim, "Thang_Muc_Tieu": target_mode, "Sieu_Tham_So_CV": hp_str,
        "N_SV": n_sv, "SV_Ratio (%)": round(sv_ratio, 1),
        "CV_RMSE_Mean": round(best_rec["CV_RMSE_Mean"], 4),
        "CV_RMSE_Std": round(best_rec["CV_RMSE_Std"], 4),
        "Train_R2": round(m_tr["R2"], 4), "Train_RMSE": round(m_tr["RMSE"], 4),
        "Test_R2": round(m_te["R2"], 4), "Test_RMSE": round(m_te["RMSE"], 4),
        "Test_MAE": round(m_te["MAE"], 4),
        "Overfit_Gap_R2": round(m_tr["R2"] - m_te["R2"], 4),
        "Spearman_Rho": round(m_te["Spearman_Rho"], 4), "Pearson_r": round(m_te["Pearson_r"], 4),
        "OOB_Count": (int(m_te["OOB_Count"]) if m_te["OOB_Count"] is not None else "N/A"),
        "Clipped_R2": round(m_te["Clipped_R2"], 4), "Clipped_RMSE": round(m_te["Clipped_RMSE"], 4),
        "RT_Acc (%)": round_hu(m_te["RT_Acc"] * 100, 2),
        "RT_F1_Macro": round(m_te["RT_F1_Macro"], 4),
        "RT_ROC_AUC": round(m_te["RT_ROC_AUC"], 4),
        "Fit_Status": best_fit_status,
    }
    pred_obj = {
        "model_name": mname, "ratio": ratio, "space": space, "target_mode": target_mode,
        "best_params": hp_str, "best_params_dict": dict(kw_best), "n_sv": n_sv,
        "cv_rmse_mean": best_rec["CV_RMSE_Mean"], "y_true": yreg_te, "y_pred": yp_te,
        "y_cls_true": y_cls_te, "metrics_test": m_te, "metrics_train": m_tr,
    }
    return summary, g_rows, pred_obj


def main():
    _, _, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage4_regression")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_4c_hoi_quy_svr")
    os.makedirs(dir_out, exist_ok=True)

    with open(os.path.join(dir_proc, "oof_targets.pkl"), "rb") as f:
        targets_pkg = pickle.load(f)

    print("=" * 84)
    print("GIAI ĐOẠN 4.3 (MỤC 2.4c): SVR TUYẾN TÍNH, SVR RBF & DUMMY REGRESSOR")
    print("=" * 84)

    main_rows, dummy_rows, extra_rows, grid_rbf_41, conv_log = [], [], [], [], []
    preds_main, preds_extra, preds_dummy = {}, {}, {}

    for key, cfg in SPLIT_CONFIGS.items():
        ratio = cfg["ratio_str"]
        X_tr, X_te, y_tr, y_te, _, _ = load_raw_split(ratio=ratio)
        tgt = targets_pkg[ratio]
        cv_splits = make_reg_cv_splits(X_tr, n_splits=5, n_repeats=3)

        # Dummy baseline (prob)
        dum = DummyRegressor(strategy="mean").fit(X_tr, tgt["y_prob_tr"])
        yp_d = dum.predict(X_te)
        md = evaluate_regression_predictions(tgt["y_prob_te"], yp_d, y_cls_true=tgt["y_cls_te"], threshold=0.5)
        dummy_rows.append({
            "Mo_Hinh": "Dummy (mean)", "Ty_Le": ratio, "Vai_Tro": cfg["role"], "Thang_Muc_Tieu": "prob",
            "Test_R2": round(md["R2"], 4), "Test_RMSE": round(md["RMSE"], 4), "Test_MAE": round(md["MAE"], 4),
            "RT_Acc (%)": round(md["RT_Acc"] * 100, 2), "RT_ROC_AUC": round(md["RT_ROC_AUC"], 4),
        })
        preds_dummy[ratio] = {"y_true": tgt["y_prob_te"], "y_pred": yp_d, "metrics_test": md}
        print(f"  [BASE] {ratio} | Dummy(mean) prob  | R2={md['R2']:+.4f} | RMSE={md['RMSE']:.4f}")

        if ratio == "4:1":
            dum_l = DummyRegressor(strategy="mean").fit(X_tr, tgt["y_logit_tr"])
            mdl_l = evaluate_regression_predictions(tgt["y_logit_te"], dum_l.predict(X_te), y_cls_true=tgt["y_cls_te"], threshold=0.0, clip_bounds=None)
            dummy_rows.append({
                "Mo_Hinh": "Dummy (mean)", "Ty_Le": ratio, "Vai_Tro": cfg["role"], "Thang_Muc_Tieu": "logit",
                "Test_R2": round(mdl_l["R2"], 4), "Test_RMSE": round(mdl_l["RMSE"], 4), "Test_MAE": round(mdl_l["MAE"], 4),
                "RT_Acc (%)": round(mdl_l["RT_Acc"] * 100, 2), "RT_ROC_AUC": round(mdl_l["RT_ROC_AUC"], 4),
            })

        for space in ["raw", "pca11", "kpca11"]:
            fcache = build_fold_cache(X_tr, tgt["y_prob_tr"], space, cv_splits)
            for kname in ["linear", "rbf"]:
                s_row, g_r, p_obj = tune_svr(
                    X_tr, tgt["y_prob_tr"], X_te, tgt["y_prob_te"], tgt["y_cls_te"],
                    ratio, cfg["role"], space, kname, "prob", fcache,
                    conv_log=(conv_log if space in ("raw", "pca11") else None),
                )
                if space in ("raw", "pca11"):
                    main_rows.append(s_row)
                    preds_main[(s_row["Mo_Hinh"], ratio, space)] = p_obj
                    if ratio == "4:1" and kname == "rbf":
                        grid_rbf_41.extend(g_r)
                    tag = "[MAIN]"
                else:
                    extra_rows.append(s_row)
                    preds_extra[(s_row["Mo_Hinh"], ratio, space, "prob")] = p_obj
                    tag = "[AUX] "
                print(f"  {tag} {ratio} | {space:6s} | {s_row['Mo_Hinh']:10s} | {s_row['Sieu_Tham_So_CV']:24s} | "
                      f"SV={s_row['N_SV']:3d} | R2={s_row['Test_R2']:+.4f} | RMSE={s_row['Test_RMSE']:.4f} | "
                      f"OOB={str(s_row['OOB_Count']):>3s} | RT_AUC={s_row['RT_ROC_AUC']:.4f}")

            if ratio == "4:1":
                fcache_l = build_fold_cache(X_tr, tgt["y_logit_tr"], space, cv_splits)
                for kname in ["linear", "rbf"]:
                    s_row, _, p_obj = tune_svr(
                        X_tr, tgt["y_logit_tr"], X_te, tgt["y_logit_te"], tgt["y_cls_te"],
                        ratio, cfg["role"], space, kname, "logit", fcache_l
                    )
                    extra_rows.append(s_row)
                    preds_extra[(s_row["Mo_Hinh"], ratio, space, "logit")] = p_obj
                    print(f"  [LOGIT] {ratio} | {space:6s} | {s_row['Mo_Hinh']:10s} | {s_row['Sieu_Tham_So_CV']:24s} | "
                          f"R2={s_row['Test_R2']:+.4f} | RMSE={s_row['Test_RMSE']:.4f} | rho={s_row['Spearman_Rho']:.4f}")

    df_main = pd.DataFrame(main_rows)
    df_dum = pd.DataFrame(dummy_rows)
    df_ext = pd.DataFrame(extra_rows)
    df_grbf = pd.DataFrame(grid_rbf_41)

    df_main.to_csv(os.path.join(dir_out, "bang_01_ket_qua_SVR_12_kich_ban_chinh.csv"), index=False, encoding="utf-8-sig")
    df_dum.to_csv(os.path.join(dir_out, "bang_02_doi_chung_Dummy_Regressor.csv"), index=False, encoding="utf-8-sig")
    df_ext.to_csv(os.path.join(dir_out, "bang_03_doi_chieu_phu_KPCA11_va_Logit_SVR.csv"), index=False, encoding="utf-8-sig")
    df_conv = pd.DataFrame(conv_log)
    df_conv_sum = pd.DataFrame([{
        "Max_Iter": 100000,
        "Full_Configs_Total": int(len(df_conv)),
        "Full_Configs_NonConv": int(df_conv["Full_Fit_NonConv"].sum()),
        "CV_Configs_With_Any_NonConv": int((df_conv["CV_NonConv_Fits"] > 0).sum()),
        "CV_Fits_Total": int(df_conv["CV_Total_Fits"].sum()),
        "CV_Fits_NonConv": int(df_conv["CV_NonConv_Fits"].sum()),
        "Selected_12_Total": int(len(df_main)),
        "Selected_12_NonConv": int((df_main["Fit_Status"] != 0).sum()),
    }])
    df_conv_sum.to_csv(os.path.join(dir_out, "bang_04_kiem_toan_hoi_tu_SVR.csv"), index=False, encoding="utf-8-sig")
    print("[+] Kiểm toán hội tụ SVR (max_iter=100000):", df_conv_sum.iloc[0].to_dict())

    with open(os.path.join(dir_proc, "svr_reg_results.pkl"), "wb") as f:
        pickle.dump({
            "predictions_main": preds_main, "predictions_extra": preds_extra,
            "predictions_dummy": preds_dummy, "summary_main": df_main,
            "summary_dummy": df_dum, "summary_extra": df_ext,
        }, f)

    # ------------------------------------------------------------------
    # Biểu đồ 1: Bản đồ nhiệt (C, γ) của SVR RBF (4:1, 32D vs PCA 11D)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), gridspec_kw={"wspace": 0.25, "hspace": 0.36})
    for col_i, space in enumerate(["raw", "pca11"]):
        p_best = preds_main[("SVR RBF", "4:1", space)]
        eps_star = p_best["best_params_dict"]["epsilon"]
        sub = df_grbf[(df_grbf["Khong_Gian"] == space) & (df_grbf["Epsilon"] == eps_star)]
        piv_cv = sub.pivot(index="C", columns="Gamma", values="CV_RMSE_Mean").reindex(index=SVR_RBF_C, columns=[str(g) for g in SVR_RBF_GAMMA])
        piv_gap = sub.pivot(index="C", columns="Gamma", values="Train_CV_Gap_RMSE").reindex(index=SVR_RBF_C, columns=[str(g) for g in SVR_RBF_GAMMA])

        sns.heatmap(piv_cv, annot=True, fmt=".3f", cmap="YlGnBu_r", linewidths=0.6, ax=axes[0, col_i],
                    annot_kws={"size": 9.2, "fontweight": "bold"})
        axes[0, col_i].set_title(f"CV RMSE — SVR RBF ({SPACE_LABELS[space]}, ε = {eps_star})", fontsize=10.6, fontweight="bold", color=NAVY)
        axes[0, col_i].set_xlabel("Hệ số gamma (γ)", fontsize=9.2, fontweight="bold")
        axes[0, col_i].set_ylabel("Hệ số phạt C", fontsize=9.2, fontweight="bold")

        sns.heatmap(piv_gap, annot=True, fmt=".3f", cmap="YlOrRd", linewidths=0.6, ax=axes[1, col_i],
                    annot_kws={"size": 9.2, "fontweight": "bold"})
        axes[1, col_i].set_title(f"Chênh lệch CV − Train RMSE ({SPACE_LABELS[space]})", fontsize=10.6, fontweight="bold", color=NAVY)
        axes[1, col_i].set_xlabel("Hệ số gamma (γ)", fontsize=9.2, fontweight="bold")
        axes[1, col_i].set_ylabel("Hệ số phạt C", fontsize=9.2, fontweight="bold")

    fig.suptitle("LƯỚI NHIỆT TINH CHỈNH (C, γ) CỦA SVR RBF (4:1 · ĐẦU RA XÁC SUẤT OOF)", fontsize=12.4, fontweight="bold", y=1.01, color=NAVY)
    fig.savefig(os.path.join(dir_out, "01_svr_rbf_heatmap_C_gamma_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Khảo sát ống epsilon vs N_SV/RMSE & Dự đoán vượt biên [0, 1]
    # ------------------------------------------------------------------
    X_tr4, X_te4, _, _, _, _ = load_raw_split("4:1")
    tgt4 = targets_pkg["4:1"]
    eps_scan = [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25]
    nsv_lin, rmse_lin, nsv_rbf, rmse_rbf = [], [], [], []
    p_sl4 = preds_main[("SVR Linear", "4:1", "raw")]
    p_sr4 = preds_main[("SVR RBF", "4:1", "raw")]
    for e_v in eps_scan:
        m_l = make_svr_pipe("raw", SVR(kernel="linear", C=p_sl4["best_params_dict"]["C"], epsilon=e_v, max_iter=100000)).fit(X_tr4, tgt4["y_prob_tr"])
        nsv_lin.append(int(len(m_l.named_steps["reg"].support_)))
        rmse_lin.append(root_mean_squared_error(tgt4["y_prob_te"], m_l.predict(X_te4)))
        m_r = make_svr_pipe("raw", SVR(kernel="rbf", C=p_sr4["best_params_dict"]["C"], gamma=p_sr4["best_params_dict"]["gamma"], epsilon=e_v, max_iter=100000)).fit(X_tr4, tgt4["y_prob_tr"])
        nsv_rbf.append(int(len(m_r.named_steps["reg"].support_)))
        rmse_rbf.append(root_mean_squared_error(tgt4["y_prob_te"], m_r.predict(X_te4)))

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.0, 4.9), gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.28})
    axL.plot(eps_scan, nsv_lin, color=NAVY, marker="o", linewidth=2.0, label=r"$N_{\mathrm{SV}}$ — SVR Tuyến tính")
    axL.plot(eps_scan, nsv_rbf, color=BLUE, marker="s", linestyle="--", linewidth=2.0, label=r"$N_{\mathrm{SV}}$ — SVR RBF")
    axL.set_xlabel("Độ rộng ống không nhạy cảm epsilon (ε)", fontsize=9.8, fontweight="bold")
    axL.set_ylabel(r"Số véc-tơ hỗ trợ ($N_{\mathrm{SV}}$ / 255)", fontsize=9.8, fontweight="bold", color=NAVY)
    axL2 = axL.twinx()
    axL2.plot(eps_scan, rmse_lin, color=RED, marker="^", linewidth=1.6, linestyle=":", label="Test RMSE — SVR Tuyến tính")
    axL2.plot(eps_scan, rmse_rbf, color=TEAL, marker="d", linewidth=1.6, linestyle="-.", label="Test RMSE — SVR RBF")
    axL2.set_ylabel("Test RMSE (trên 64 mẫu)", fontsize=9.8, fontweight="bold", color=RED)
    l1, lb1 = axL.get_legend_handles_labels()
    l2, lb2 = axL2.get_legend_handles_labels()
    axL.legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
    axL.set_title("Đánh đổi ống ε, số véc-tơ hỗ trợ và Test RMSE\n(Không gian gốc 32D · tỷ lệ 4:1)", fontsize=10.6, fontweight="bold", color=NAVY)
    axL.grid(linestyle=":", alpha=0.5)

    # Panel phải: Phân bố dự đoán vượt biên [0, 1] và hiệu quả clip
    sl_pred = p_sl4["y_pred"]
    sr_pred = p_sr4["y_pred"]
    axR.boxplot([sl_pred, sr_pred], tick_labels=[
        f"SVR Tuyến tính\n(OOB = {p_sl4['metrics_test']['OOB_Count']}/64 | R²={p_sl4['metrics_test']['R2']:.3f}→{p_sl4['metrics_test']['Clipped_R2']:.3f})",
        f"SVR RBF\n(OOB = {p_sr4['metrics_test']['OOB_Count']}/64 | R²={p_sr4['metrics_test']['R2']:.3f}→{p_sr4['metrics_test']['Clipped_R2']:.3f})",
    ], widths=0.45, patch_artist=True, boxprops=dict(facecolor="#dbeafe", edgecolor=NAVY), medianprops=dict(color=RED, linewidth=2.0))
    axR.axhspan(0.0, 1.0, color="#f0fdfa", alpha=0.75, zorder=0, label="Miền xác suất hợp lệ [0, 1]")
    axR.axhline(0.0, color=RED, linestyle="--", linewidth=1.2)
    axR.axhline(1.0, color=RED, linestyle="--", linewidth=1.2)
    for xi, arr in [(1, sl_pred), (2, sr_pred)]:
        oob_m = (arr < 0) | (arr > 1)
        axR.scatter(np.full(oob_m.sum(), xi) + np.linspace(-0.08, 0.08, max(oob_m.sum(), 1))[:oob_m.sum()], arr[oob_m], color=RED, s=36, zorder=5, label=("Điểm vượt biên [0, 1]" if xi == 1 else ""))
    axR.set_ylabel("Giá trị dự đoán thô (ŷ)", fontsize=9.8, fontweight="bold")
    axR.set_title("Hiện tượng dự đoán vượt biên [0, 1] và hiệu quả cắt biên [0, 1]\n(Do hàm hồi quy không bị chặn bởi Sigmoid)", fontsize=10.6, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.0, loc="lower left", frameon=True)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "02_svr_epsilon_NSV_va_vuot_bien_01_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 3: So sánh R² và RMSE của SVR trên 32D vs PCA 11D qua 3 tỷ lệ
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.8, 4.9), gridspec_kw={"wspace": 0.22})
    xs = np.arange(3)
    w = 0.19
    series_cfg = [
        ("SVR Linear", "raw", NAVY, "SVR Linear (32D)"),
        ("SVR Linear", "pca11", "#64748b", "SVR Linear (PCA 11D)"),
        ("SVR RBF", "raw", TEAL, "SVR RBF (32D)"),
        ("SVR RBF", "pca11", BLUE, "SVR RBF (PCA 11D)"),
    ]
    ratios = ["4:1", "7:3", "6:4"]
    for j, (mn, sp, col_c, lab) in enumerate(series_cfg):
        r2s = [df_main[(df_main["Mo_Hinh"] == mn) & (df_main["Khong_Gian"] == sp) & (df_main["Ty_Le"] == rt)]["Test_R2"].iloc[0] for rt in ratios]
        rmses = [df_main[(df_main["Mo_Hinh"] == mn) & (df_main["Khong_Gian"] == sp) & (df_main["Ty_Le"] == rt)]["Test_RMSE"].iloc[0] for rt in ratios]
        b1 = axL.bar(xs + (j - 1.5) * w, r2s, w, color=col_c, label=lab)
        b2 = axR.bar(xs + (j - 1.5) * w, rmses, w, color=col_c, label=lab)
        for bx, v in zip(b1, r2s):
            axL.text(bx.get_x() + bx.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.9, fontweight="bold", color=NAVY)
        for bx, v in zip(b2, rmses):
            axR.text(bx.get_x() + bx.get_width() / 2, v + 0.006, f"{v:.2f}", ha="center", fontsize=6.9, fontweight="bold", color=NAVY)

    dum_rmses = [df_dum[(df_dum["Ty_Le"] == rt) & (df_dum["Thang_Muc_Tieu"] == "prob")]["Test_RMSE"].iloc[0] for rt in ratios]
    axR.plot(xs, dum_rmses, color=RED, linestyle="--", marker="X", markersize=8, linewidth=1.6, label="Dummy (mean)")
    axL.axhline(0.0, color=RED, linestyle="--", linewidth=1.1, label="Dummy (R² ≈ 0)")
    for ax, ttl, ylab, yl in [
        (axL, "Test R² — SVR trên 32D vs. PCA 11D", "Hệ số xác định R² (↑ tốt hơn)", (-0.06, 0.98)),
        (axR, "Test RMSE — SVR trên 32D vs. PCA 11D", "Sai số RMSE (↓ tốt hơn)", (0.0, 0.56)),
    ]:
        ax.set_xticks(xs)
        ax.set_xticklabels(["4:1 (Chính)", "7:3 (Độ nhạy)", "6:4 (Độ nhạy)"], fontsize=9.4, fontweight="bold")
        ax.set_ylim(*yl)
        ax.set_ylabel(ylab, fontsize=9.8, fontweight="bold")
        ax.set_title(ttl, fontsize=11.0, fontweight="bold", color=NAVY)
        ax.legend(fontsize=7.6, loc="upper right" if "R²" in ttl else "upper left", frameon=True)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.savefig(os.path.join(dir_out, "03_svr_so_sanh_32D_vs_PCA11D_3_ty_le.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất 3 bảng CSV & 3 biểu đồ SVR vào: {dir_out}")


if __name__ == "__main__":
    main()
