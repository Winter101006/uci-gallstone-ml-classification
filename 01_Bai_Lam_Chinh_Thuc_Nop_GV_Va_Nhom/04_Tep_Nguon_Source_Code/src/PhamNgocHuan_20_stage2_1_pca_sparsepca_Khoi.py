# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 2.1 (Mục 2.2 - Phần 1): Giảm chiều không giám sát PCA & SparsePCA
Người thực hiện : Nguyễn Tuấn Khôi (MSV: 24002031)
Lưu ý chống rò rỉ:
  - Mọi bộ chuẩn hóa, PCA và SparsePCA đều chỉ fit trên tập Train.
  - Kết quả xuất ra ở đây phục vụ trực quan hóa và phân tích cấu trúc; sang Giai đoạn 3
    mọi bước giảm chiều đều được đặt động trong Pipeline của từng fold CV.
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, SparsePCA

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
    SHORT_VN_NAMES,
    SPLIT_CONFIGS,
    build_preprocessor,
    get_feature_names_for_preprocessor,
    load_raw_split,
    resolve_project_dirs,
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


def reconstruction_explained_ratio(X, Z, B, mean_train):
    """
    Tỷ lệ biến thiên được tái tạo theo chuẩn Frobenius (dùng chung cho PCA & SparsePCA):
        V_recon = 1 - ||X - X_hat||_F^2 / ||X - mean_train||_F^2
    trong đó X_hat = Z @ B + mean_train (với SparsePCA, B là ma trận components_ và
    Z là tọa độ biểu diễn giải bình phương tối thiểu hoặc transform — tính bằng ls để đo
    chính xác năng lực tái tạo của không gian con spanned by B).
    """
    Xc = X - mean_train
    denom = float(np.sum(Xc ** 2))
    if denom == 0.0:
        return np.nan
    X_hat = Z @ B
    num = float(np.sum((Xc - X_hat) ** 2))
    return float(1.0 - num / denom)


def main():
    _, _, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage2_dimred")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_2_giam_chieu_pca_kpca")
    os.makedirs(dir_proc, exist_ok=True)
    os.makedirs(dir_out, exist_ok=True)

    feat_names = get_feature_names_for_preprocessor(scale_binary=False)

    print("=" * 84)
    print("GIAI ĐOẠN 2.1 (MỤC 2.2): GIẢM CHIỀU KHÔNG GIÁM SÁT PCA & SPARSEPCA")
    print("=" * 84)

    pca_summary_rows = []
    spca_rows = []
    dimred_pkg = {"pca": {}, "sparse_pca": {}, "feature_names": feat_names}

    for key, cfg in SPLIT_CONFIGS.items():
        ratio = cfg["ratio_str"]
        X_tr_raw, X_va_raw, y_tr, y_va, _, _ = load_raw_split(ratio=ratio)

        # Cấu hình chính: chỉ chuẩn hóa 27 cột số, giữ nguyên 5 cột nhị phân 0/1
        pre_27 = build_preprocessor(scale_binary=False)
        Xtr_27 = pre_27.fit_transform(X_tr_raw)
        Xva_27 = pre_27.transform(X_va_raw)

        pca_full = PCA(svd_solver="full").fit(Xtr_27)
        pca_85 = PCA(n_components=0.85, svd_solver="full").fit(Xtr_27)
        assert pca_85.explained_variance_ratio_.sum() >= 0.85

        Ztr_pca = pca_85.transform(Xtr_27)
        Zva_pca = pca_85.transform(Xva_27)
        evr_cum = np.cumsum(pca_full.explained_variance_ratio_) * 100.0
        n_pc_85 = int(pca_85.n_components_)
        n_pc_90 = int(np.searchsorted(evr_cum, 90.0) + 1)

        # Kiểm chứng độ nhạy: chuẩn hóa cả 32 cột
        pre_32 = build_preprocessor(scale_binary=True)
        Xtr_32 = pre_32.fit_transform(X_tr_raw)
        pca_32_85 = PCA(n_components=0.85, svd_solver="full").fit(Xtr_32)

        # SparsePCA (5 thành phần, alpha=1.0) — phân tích thưa bổ trợ Mục 2.2
        spca = SparsePCA(n_components=5, alpha=1.0, random_state=RANDOM_STATE, max_iter=500)
        Ztr_spca_raw = spca.fit_transform(Xtr_27)
        Zva_spca_raw = spca.transform(Xva_27)
        mu_tr = Xtr_27.mean(axis=0, keepdims=True)
        B = spca.components_  # shape (5, 32)
        # Tính Z theo bình phương tối thiểu trên span(B) để đo V_recon công bằng với PCA 5D
        Ztr_ls = np.linalg.lstsq(B.T, (Xtr_27 - mu_tr).T, rcond=None)[0].T
        Zva_ls = np.linalg.lstsq(B.T, (Xva_27 - mu_tr).T, rcond=None)[0].T
        v_recon_spca_tr = reconstruction_explained_ratio(Xtr_27, Ztr_ls, B, mu_tr)
        v_recon_spca_va = reconstruction_explained_ratio(Xva_27, Zva_ls, B, mu_tr)
        v_recon_spca_reg_tr = reconstruction_explained_ratio(Xtr_27, Ztr_spca_raw, B, mu_tr)
        v_recon_spca_reg_va = reconstruction_explained_ratio(Xva_27, Zva_spca_raw, B, mu_tr)

        pca_5 = PCA(n_components=5, svd_solver="full").fit(Xtr_27)
        v_recon_pca5_tr = reconstruction_explained_ratio(Xtr_27, pca_5.transform(Xtr_27), pca_5.components_, mu_tr)
        v_recon_pca5_va = reconstruction_explained_ratio(Xva_27, pca_5.transform(Xva_27), pca_5.components_, mu_tr)

        sparsity_pct = float((np.abs(B) < 1e-8).mean() * 100.0)
        nonzero_per_comp = [int((np.abs(B[i]) >= 1e-8).sum()) for i in range(5)]

        pca_summary_rows.append({
            "Ty_Le": ratio,
            "Vai_Tro": cfg["role"],
            "PC_85pct_Chinh_27num": n_pc_85,
            "Phuong_Sai_85pct_Train (%)": round(float(pca_85.explained_variance_ratio_.sum() * 100.0), 2),
            "PC_90pct_Chinh_27num": n_pc_90,
            "PC_1_2_Cum (%)": round(float(evr_cum[1]), 2),
            "PC_1_5_Cum (%)": round(float(evr_cum[4]), 2),
            "PC_11_Cum_HoiQuy (%)": round(float(evr_cum[10]), 2),
            "Do_Nhay_PC_85pct_32scale": int(pca_32_85.n_components_),
            "Do_Nhay_PhuongSai_32scale (%)": round(float(pca_32_85.explained_variance_ratio_.sum() * 100.0), 2),
        })

        spca_rows.append({
            "Ty_Le": ratio,
            "Alpha": 1.0,
            "So_Thanh_Phan": 5,
            "Do_Thua_SparsePCA (%)": round(sparsity_pct, 2),
            "So_Bien_Khac0_Moi_Truc": str(nonzero_per_comp),
            "V_recon_PCA5_Train (%)": round(v_recon_pca5_tr * 100.0, 2),
            "V_recon_PCA5_Val (%)": round(v_recon_pca5_va * 100.0, 2),
            "V_recon_SparsePCA_Subspace_Train (%)": round(v_recon_spca_tr * 100.0, 2),
            "V_recon_SparsePCA_Subspace_Val (%)": round(v_recon_spca_va * 100.0, 2),
            "V_recon_SparsePCA_Transform_Train (%)": round(v_recon_spca_reg_tr * 100.0, 2),
            "V_recon_SparsePCA_Transform_Val (%)": round(v_recon_spca_reg_va * 100.0, 2),
        })

        dimred_pkg["pca"][key] = {
            "ratio_str": ratio,
            "n_pc_85": n_pc_85,
            "evr_full": pca_full.explained_variance_ratio_,
            "evr_85": pca_85.explained_variance_ratio_,
            "components_full": pca_full.components_,
            "Z_train_85": Ztr_pca,
            "Z_val_85": Zva_pca,
            "Z_train_full": pca_full.transform(Xtr_27),
            "Z_val_full": pca_full.transform(Xva_27),
            "y_train": y_tr.values,
            "y_val": y_va.values,
        }
        dimred_pkg["sparse_pca"][key] = {
            "ratio_str": ratio,
            "components": B,
            "Z_train": Ztr_spca_raw,
            "Z_val": Zva_spca_raw,
            "v_recon_subspace_val": v_recon_spca_va,
            "v_recon_transform_val": v_recon_spca_reg_va,
            "sparsity_pct": sparsity_pct,
            "nonzero_per_comp": nonzero_per_comp,
            "y_train": y_tr.values,
            "y_val": y_va.values,
        }

        print(f"  - {ratio}: PCA(>=85%)={n_pc_85} PC ({pca_85.explained_variance_ratio_.sum()*100:.2f}%) | "
              f"32-scale={pca_32_85.n_components_} PC | PC1-2={evr_cum[1]:.2f}%, PC1-5={evr_cum[4]:.2f}%, PC11={evr_cum[10]:.2f}% | "
              f"SparsePCA(5D) sparsity={sparsity_pct:.1f}%, V_recon_Val(span/LS)={v_recon_spca_va*100:.2f}%, V_recon_Val(transform)={v_recon_spca_reg_va*100:.2f}% (PCA5={v_recon_pca5_va*100:.2f}%)")

    # Lưu bảng CSV & pickle
    df_pca_sum = pd.DataFrame(pca_summary_rows)
    df_spca_sum = pd.DataFrame(spca_rows)
    df_pca_sum.to_csv(os.path.join(dir_out, "bang_01_tong_hop_pca_va_do_nhay_32scale.csv"), index=False, encoding="utf-8-sig")
    df_spca_sum.to_csv(os.path.join(dir_out, "bang_02_so_sanh_pca5_vs_sparsepca5.csv"), index=False, encoding="utf-8-sig")

    # Xuất loadings PC1-PC5 cho tỷ lệ chính 4:1
    comp4 = dimred_pkg["pca"]["4_1"]["components_full"][:5]
    df_load = pd.DataFrame(comp4.T, index=feat_names, columns=[f"PC{i+1}" for i in range(5)])
    df_load.insert(0, "Ten_Tieng_Viet", [SHORT_VN_NAMES.get(c, c) for c in feat_names])
    df_load.to_csv(os.path.join(dir_out, "bang_03_loadings_pc1_pc5_ty_le_4_1.csv"), encoding="utf-8-sig")

    # Xuất tương quan giữa 6 PC đầu và nhãn bệnh trên Train & Val (4:1)
    Ztr_f = dimred_pkg["pca"]["4_1"]["Z_train_full"][:, :6]
    Zva_f = dimred_pkg["pca"]["4_1"]["Z_val_full"][:, :6]
    yt4 = dimred_pkg["pca"]["4_1"]["y_train"]
    yv4 = dimred_pkg["pca"]["4_1"]["y_val"]
    corr_rows = []
    for i in range(6):
        corr_rows.append({
            "Thanh_Phan": f"PC{i+1}",
            "Phuong_Sai_Rieng (%)": round(float(dimred_pkg["pca"]["4_1"]["evr_full"][i] * 100), 2),
            "r_Pearson_Train_vs_y": round(float(np.corrcoef(Ztr_f[:, i], yt4)[0, 1]), 4),
            "r_Pearson_Val_vs_y": round(float(np.corrcoef(Zva_f[:, i], yv4)[0, 1]), 4),
        })
    pd.DataFrame(corr_rows).to_csv(os.path.join(dir_out, "bang_04_tuong_quan_pc1_pc6_voi_nhan_4_1.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(dir_proc, "pca_sparsepca_results.pkl"), "wb") as f:
        pickle.dump(dimred_pkg, f)

    # ------------------------------------------------------------------
    # Biểu đồ 1: Scree Plot PCA trên cả 3 tỷ lệ chia
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.25})
    p4 = dimred_pkg["pca"]["4_1"]
    xs = np.arange(1, len(p4["evr_full"]) + 1)
    cum4 = np.cumsum(p4["evr_full"]) * 100.0
    axL.bar(xs, p4["evr_full"] * 100.0, color="#93c5fd", edgecolor="#3b82f6", alpha=0.85, label="Phương sai riêng từng PC (%)")
    axL.plot(xs, cum4, color=NAVY, marker="o", markersize=4.5, linewidth=2.0, label="Tích lũy — cấu hình chính (27 cột số)")
    axL.axhline(85.0, color=RED, linestyle="--", linewidth=1.3, label="Ngưỡng 85%")
    axL.axvline(p4["n_pc_85"], color=TEAL, linestyle=":", linewidth=1.5)
    axL.scatter([p4["n_pc_85"]], [cum4[p4["n_pc_85"] - 1]], color=TEAL, s=80, zorder=5)
    axL.annotate(
        f"k = {p4['n_pc_85']} PC\nGiữ {cum4[p4['n_pc_85']-1]:.2f}%",
        xy=(p4["n_pc_85"], cum4[p4["n_pc_85"] - 1]),
        xytext=(p4["n_pc_85"] + 3.0, cum4[p4["n_pc_85"] - 1] - 16),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=9.2, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=TEAL),
    )
    axL.annotate(
        f"PC1–PC2: {cum4[1]:.2f}%\nPC1–PC5: {cum4[4]:.2f}%",
        xy=(2, cum4[1]), xytext=(4.0, 26),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
        fontsize=8.6, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#94a3b8"),
    )
    axL.set_xlim(0.3, 32.7)
    axL.set_ylim(0, 106)
    axL.set_xlabel("Số thành phần chính (PC)", fontsize=10, fontweight="bold")
    axL.set_ylabel("Phương sai giải thích (%)", fontsize=10, fontweight="bold")
    axL.set_title("Biểu đồ Scree Plot PCA — Tỷ lệ chính 4:1 (Tập Train)", fontsize=11.5, fontweight="bold", color=NAVY)
    axL.legend(loc="center right", fontsize=8.4, frameon=True)
    axL.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    for key, col_c, ls in [("4_1", NAVY, "-"), ("7_3", TEAL, "--"), ("6_4", AMBER, ":")]:
        pk = dimred_pkg["pca"][key]
        axR.plot(np.arange(1, 33), np.cumsum(pk["evr_full"]) * 100.0, color=col_c, linestyle=ls, linewidth=2.0,
                 label=f"{pk['ratio_str']}: {pk['n_pc_85']} PC ({pk['evr_85'].sum()*100:.2f}%)")
    axR.axhline(85.0, color=RED, linestyle="--", linewidth=1.1, label="Ngưỡng 85%")
    axR.axvline(11, color=BLUE, linestyle="-.", linewidth=1.1, label="11 PC (1/3 chiều cho hồi quy)")
    axR.set_xlim(1, 20)
    axR.set_ylim(25, 103)
    axR.set_xlabel("Số thành phần chính (PC1..PC20)", fontsize=10, fontweight="bold")
    axR.set_ylabel("Phương sai tích lũy (%)", fontsize=10, fontweight="bold")
    axR.set_title("Tính ổn định của PCA qua 3 tỷ lệ chia", fontsize=11.5, fontweight="bold", color=NAVY)
    axR.legend(loc="lower right", fontsize=8.5, frameon=True)
    axR.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "01_pca_scree_plot_3_ty_le.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Ma trận phân tán cặp 5 PC đầu tiên (đáp ứng yêu cầu 4-6 PC)
    # ------------------------------------------------------------------
    df_pair = pd.DataFrame(Ztr_f[:, :5], columns=[f"PC{i+1}\n({p4['evr_full'][i]*100:.1f}%)" for i in range(5)])
    df_pair["Nhãn"] = pd.Series(yt4).map({0: "Mã 0 (Đối chứng)", 1: "Mã 1 (Có sỏi)"})
    g = sns.pairplot(
        df_pair, hue="Nhãn",
        palette={"Mã 0 (Đối chứng)": TEAL, "Mã 1 (Có sỏi)": RED},
        diag_kind="kde",
        plot_kws={"alpha": 0.58, "s": 22, "edgecolor": "none"},
        diag_kws={"fill": True, "alpha": 0.35, "linewidth": 1.3},
        height=2.0,
    )
    g.fig.suptitle("Lưới phân tán cặp 5 thành phần chính đầu tiên (PCA — Tập Train 4:1)", fontsize=12.5, fontweight="bold", y=1.02, color=NAVY)
    g.fig.savefig(os.path.join(dir_out, "02_pca_pairplot_5_thanh_phan_4_1.png"), bbox_inches="tight", dpi=300)
    plt.close(g.fig)

    # ------------------------------------------------------------------
    # Biểu đồ 3: Loadings PC1, PC2 & Tương quan PC1..PC6 với nhãn bệnh
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.1, 1.1, 0.9], "wspace": 0.48})
    for idx, pc_i in enumerate([0, 1]):
        ax = axes[idx]
        s_load = pd.Series(comp4[pc_i], index=[SHORT_VN_NAMES.get(c, c) for c in feat_names])
        top_idx = s_load.abs().sort_values(ascending=False).head(10).index
        sub_l = s_load.loc[top_idx].sort_values()
        bar_c = [RED if v > 0 else TEAL for v in sub_l.values]
        ax.barh(sub_l.index, sub_l.values, color=bar_c, height=0.65)
        ax.axvline(0, color="#334155", linewidth=0.9)
        ax.set_title(f"Top 10 hệ số tải — PC{pc_i+1}\n({p4['evr_full'][pc_i]*100:.2f}% phương sai)", fontsize=11, fontweight="bold", color=NAVY)
        ax.set_xlabel("Trọng số chiếu (Loading)", fontsize=9.5)
        ax.tick_params(axis="y", labelsize=8.4)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    axC = axes[2]
    df_cr = pd.DataFrame(corr_rows)
    xc = np.arange(len(df_cr))
    axC.bar(xc - 0.18, df_cr["r_Pearson_Train_vs_y"], 0.34, color=NAVY, label="Train (255 mẫu)")
    axC.bar(xc + 0.18, df_cr["r_Pearson_Val_vs_y"], 0.34, color=AMBER, label="Validation (64 mẫu)")
    axC.axhline(0, color="#334155", linewidth=0.9)
    axC.set_xticks(xc)
    axC.set_xticklabels(df_cr["Thanh_Phan"], fontsize=9.2, fontweight="bold")
    axC.set_ylabel("Tương quan Pearson với nhãn sỏi mật", fontsize=9.5)
    axC.set_title("Tương quan PC1–PC6 với nhãn\n(PC1 mạnh thể trạng nhưng yếu bệnh)", fontsize=11, fontweight="bold", color=NAVY)
    axC.legend(fontsize=8.2, frameon=True)
    axC.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axC)

    fig.savefig(os.path.join(dir_out, "03_pca_loadings_pc1_pc2_va_tuong_quan_nhan.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 4: SparsePCA (5 thành phần) — Độ thưa & So sánh V_recon với PCA
    # ------------------------------------------------------------------
    sp4 = dimred_pkg["sparse_pca"]["4_1"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0], "wspace": 0.30})

    ax0 = axes[0]
    for cls_id, col_c, lab in [(0, TEAL, "Mã 0 (Đối chứng)"), (1, RED, "Mã 1 (Có sỏi)")]:
        m = sp4["y_train"] == cls_id
        ax0.scatter(sp4["Z_train"][m, 0], sp4["Z_train"][m, 1], c=col_c, alpha=0.65, s=26, edgecolors="white", linewidths=0.3, label=lab)
    ax0.set_xlabel("SparsePC 1", fontsize=9.8, fontweight="bold")
    ax0.set_ylabel("SparsePC 2", fontsize=9.8, fontweight="bold")
    ax0.set_title("Không gian SparsePC1–SparsePC2\n(Tập Train 4:1, α = 1.0)", fontsize=11, fontweight="bold", color=NAVY)
    ax0.legend(fontsize=8.4, frameon=True)
    ax0.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=ax0)

    ax1 = axes[1]
    nz_mat = (np.abs(sp4["components"]) >= 1e-8).astype(float)
    top_var_idx = np.argsort(nz_mat.sum(axis=0))[::-1][:12]
    sns.heatmap(
        sp4["components"][:, top_var_idx].T,
        annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.6, vmax=0.6,
        xticklabels=[f"SPC{i+1}" for i in range(5)],
        yticklabels=[SHORT_VN_NAMES.get(feat_names[j], feat_names[j]) for j in top_var_idx],
        cbar=False, annot_kws={"size": 7.8}, ax=ax1,
    )
    ax1.set_title(f"Hệ số thưa SparsePCA (độ thưa {sp4['sparsity_pct']:.1f}%)\nTop 12 biến hoạt động nhiều nhất", fontsize=11, fontweight="bold", color=NAVY)
    ax1.tick_params(axis="y", labelsize=8.2)

    ax2 = axes[2]
    ratios_lbl = df_spca_sum["Ty_Le"].tolist()
    xr = np.arange(len(ratios_lbl))
    wr = 0.25
    ax2.bar(xr - wr, df_spca_sum["V_recon_PCA5_Val (%)"], wr, color=NAVY, label="PCA 5D (Val)")
    ax2.bar(xr, df_spca_sum["V_recon_SparsePCA_Subspace_Val (%)"], wr, color=TEAL, label="SparsePCA span (Val)")
    ax2.bar(xr + wr, df_spca_sum["V_recon_SparsePCA_Transform_Val (%)"], wr, color=AMBER, label="SparsePCA reg (Val)")
    for i in range(len(ratios_lbl)):
        ax2.text(xr[i] - wr, df_spca_sum.loc[i, "V_recon_PCA5_Val (%)"] + 1.0, f"{df_spca_sum.loc[i, 'V_recon_PCA5_Val (%)']:.1f}", ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
        ax2.text(xr[i], df_spca_sum.loc[i, "V_recon_SparsePCA_Subspace_Val (%)"] + 1.0, f"{df_spca_sum.loc[i, 'V_recon_SparsePCA_Subspace_Val (%)']:.1f}", ha="center", fontsize=7.8, fontweight="bold", color=TEAL)
        ax2.text(xr[i] + wr, df_spca_sum.loc[i, "V_recon_SparsePCA_Transform_Val (%)"] + 1.0, f"{df_spca_sum.loc[i, 'V_recon_SparsePCA_Transform_Val (%)']:.1f}", ha="center", fontsize=7.5, color=AMBER)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(ratios_lbl, fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Tỷ lệ biến thiên tái tạo V_recon (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("So sánh V_recon (Frobenius) ngoài mẫu\nPCA 5D vs. SparsePCA 5D", fontsize=11, fontweight="bold", color=NAVY)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=ax2)

    fig.savefig(os.path.join(dir_out, "04_sparsepca_5_thanh_phan_va_tai_tao.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Ghi chú: V_recon SparsePCA (span/LS) chiếu bình phương tối thiểu lên không gian con sinh bởi components_; "
          f"khác với V_recon (transform) dùng tọa độ có điều chuẩn.")
    print(f"[+] Đã xuất 4 biểu đồ PCA & SparsePCA vào: {dir_out}")


if __name__ == "__main__":
    main()
