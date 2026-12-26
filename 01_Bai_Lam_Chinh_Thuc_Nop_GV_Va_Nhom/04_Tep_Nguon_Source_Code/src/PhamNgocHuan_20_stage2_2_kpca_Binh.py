# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 2.2 (Mục 2.2 - Phần 2): Giảm chiều phi tuyến Kernel PCA & So sánh định lượng
Người thực hiện : Lê Phú Bình (MSV: 24001978)
Điểm nổi bật:
  - Không gian chiếu hoàn toàn KHÔNG GIÁM SÁT, đối lập trực tiếp với PCA tuyến tính
    (Nguyễn Tuấn Khôi) và đồng bộ về mặt lý thuyết nhân với SVM RBF (Lê Phú Bình).
  - Khảo sát 4 cấu hình nhân nửa xác định dương (PSD) ở mốc 10 chiều (công bằng với
    PCA >= 85% = 10D): Cosine, RBF (γ = 0.01), RBF (γ = 1/32), Poly bậc 2.
  - Ghi nhận trung thực: nhân sigmoid bị loại vì ma trận nhân không PSD (có trị riêng âm).
  - Xuất Pairplot 5×5 (KPC1..KPC5, nhân Cosine) đáp ứng đầy đủ yêu cầu Mục 2.2.
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import KernelPCA, PCA, SparsePCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import sigmoid_kernel
from sklearn.preprocessing import KernelCenterer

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

KERNEL_SPECS = [
    ("cosine", "Kernel PCA (Cosine)", dict(kernel="cosine"), 0.01),
    ("rbf", "Kernel PCA (RBF, γ = 0.01)", dict(kernel="rbf", gamma=0.01), 0.01),
    ("rbf_auto", "Kernel PCA (RBF, γ = 1/32)", dict(kernel="rbf", gamma=1.0 / 32.0), 0.01),
    ("poly", "Kernel PCA (Poly bậc 2)", dict(kernel="poly", degree=2, gamma=1.0 / 32.0, coef0=1.0), 0.1),
]


def fisher_ratio(Z, y):
    Z = np.asarray(Z, dtype=float)
    y = np.asarray(y, dtype=int)
    Z0, Z1 = Z[y == 0], Z[y == 1]
    m0, m1 = Z0.mean(axis=0), Z1.mean(axis=0)
    mu = Z.mean(axis=0)
    sb = len(Z0) * np.sum((m0 - mu) ** 2) + len(Z1) * np.sum((m1 - mu) ** 2)
    sw = np.sum((Z0 - m0) ** 2) + np.sum((Z1 - m1) ** 2)
    return float(sb / max(sw, 1e-12))


def sep_metrics(Z, y):
    return {
        "Silhouette_TheoNhan": round(float(silhouette_score(Z, y)), 4),
        "Davies_Bouldin_TheoNhan": round(float(davies_bouldin_score(Z, y)), 4),
        "Calinski_Harabasz_TheoNhan": round(float(calinski_harabasz_score(Z, y)), 2),
        "Fisher_Ratio_TheoNhan": round(fisher_ratio(Z, y), 4),
    }


def ridge_vrecon(Zva_orig, Xva_rec, mean_train):
    """Dùng chung mẫu số (lệch quanh trung bình tập Train) với PCA/SparsePCA để so sánh công bằng."""
    num = float(np.sum((Zva_orig - Xva_rec) ** 2))
    den = float(np.sum((Zva_orig - mean_train) ** 2))
    return float(1.0 - num / max(den, 1e-12)) * 100.0


def audit_sigmoid_kernel_spectrum(Xtr_s, out_csv):
    """Kiểm chứng phổ trị riêng của ma trận Gram định tâm cho nhân Sigmoid (không PSD)."""
    rows = []
    for cfg_name, g_val, c0 in [
        ("Sigmoid (γ = 0.01, coef0 = 0)", 0.01, 0.0),
        ("Sigmoid mặc định (γ = 1/32, coef0 = 1)", 1.0 / 32.0, 1.0),
    ]:
        K = sigmoid_kernel(Xtr_s, gamma=g_val, coef0=c0)
        Kc = KernelCenterer().fit_transform(K)
        eigs = np.linalg.eigvalsh(Kc)
        max_pos = float(eigs.max())
        min_neg = float(eigs.min())
        n_neg = int((eigs < -1e-10).sum())
        ratio_pct = abs(min_neg) / max(max_pos, 1e-12) * 100.0
        rows.append({
            "Cau_Hinh": cfg_name,
            "Gamma": round(g_val, 5),
            "Coef0": c0,
            "So_Tri_Rieng_Am": n_neg,
            "Tri_Rieng_Am_Nho_Nhat": round(min_neg, 4),
            "Tri_Rieng_Duong_Lon_Nhat": round(max_pos, 4),
            "Ty_Le_Am_Tren_Duong (%)": round(ratio_pct, 4),
        })
        print(f"  [SIGMOID] {cfg_name}: min_eig={min_neg:.4f}, max_eig={max_pos:.4f}, ratio={ratio_pct:.4f}%, n_neg={n_neg}")
    df_sig = pd.DataFrame(rows)
    df_sig.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df_sig


def main():
    _, _, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage2_dimred")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_2_giam_chieu_pca_kpca")
    os.makedirs(dir_proc, exist_ok=True)
    os.makedirs(dir_out, exist_ok=True)

    print("=" * 84)
    print("GIAI ĐOẠN 2.2 (MỤC 2.2): GIẢM CHIỀU PHI TUYẾN KERNEL PCA & SO SÁNH ĐỊNH LƯỢNG")
    print("Khảo sát 4 cấu hình thuộc 3 họ nhân PSD (Cosine, 2 RBF, Poly bậc 2).")
    print("Kiểm chứng phổ nhân Sigmoid (bị loại do không PSD):")
    print("=" * 84)

    kernel_rows = []
    compare_rows = []
    kpca_pkg = {"splits": {}, "n_components": KPCA_N_COMPONENTS}

    for key, cfg in SPLIT_CONFIGS.items():
        ratio = cfg["ratio_str"]
        X_tr_raw, X_va_raw, y_tr, y_va, _, _ = load_raw_split(ratio=ratio)

        pre = build_preprocessor(scale_binary=False)
        Xtr_s = pre.fit_transform(X_tr_raw)
        Xva_s = pre.transform(X_va_raw)
        mean_tr = Xtr_s.mean(axis=0)
        if ratio == "4:1":
            audit_sigmoid_kernel_spectrum(Xtr_s, os.path.join(dir_out, "bang_07_kiem_chung_pho_kernel_sigmoid.csv"))

        # PCA & SparsePCA tham chiếu (chỉ fit trên Train)
        pca_full = PCA(svd_solver="full").fit(Xtr_s)
        pca_85 = PCA(n_components=0.85, svd_solver="full").fit(Xtr_s)
        pca_2 = PCA(n_components=2, svd_solver="full").fit(Xtr_s)
        spca_5 = SparsePCA(n_components=5, alpha=1.0, random_state=RANDOM_STATE, max_iter=500).fit(Xtr_s)

        # Kiểm chứng 4 nhân PSD của Kernel PCA
        split_store = {
            "ratio_str": ratio,
            "pca_cum_evr": np.cumsum(pca_full.explained_variance_ratio_) * 100.0,
            "Z_val_pca2": pca_2.transform(Xva_s),
            "Z_val_spca5": spca_5.transform(Xva_s),
            "y_train": y_tr.values,
            "y_val": y_va.values,
            "cum_evr_kernels": {},
            "vrecon_kernels": {},
        }

        spaces_val = [
            ("Dữ liệu gốc (32 thuộc tính)", Xva_s),
            (f"PCA ({pca_85.n_components_} chiều, ≥ 85%)", pca_85.transform(Xva_s)),
            ("PCA 2 thành phần đầu (2D)", pca_2.transform(Xva_s)),
            ("SparsePCA (5 chiều, α = 1.0)", spca_5.transform(Xva_s)),
        ]

        for kmode, klabel, kw, alpha_inv in KERNEL_SPECS:
            kp_full = KernelPCA(n_components=None, remove_zero_eig=True, random_state=RANDOM_STATE, **kw).fit(Xtr_s)
            pos_eigs = kp_full.eigenvalues_[kp_full.eigenvalues_ > 1e-10]
            evr = pos_eigs / pos_eigs.sum()
            cum = np.cumsum(evr) * 100.0
            k85 = int(np.searchsorted(cum, 85.0) + 1)
            evr_10 = float(cum[KPCA_N_COMPONENTS - 1])

            kp10 = build_kpca_transformer(kmode, n_components=KPCA_N_COMPONENTS, fit_inverse_transform=True, alpha=alpha_inv).fit(Xtr_s)
            Ztr_k = kp10.transform(Xtr_s)
            Zva_k = kp10.transform(Xva_s)
            assert Ztr_k.shape[1] == KPCA_N_COMPONENTS and Zva_k.shape[1] == KPCA_N_COMPONENTS
            assert np.all(np.isfinite(Ztr_k)) and np.all(np.isfinite(Zva_k))

            Xva_rec = kp10.inverse_transform(Zva_k)
            vrec_10 = ridge_vrecon(Xva_s, Xva_rec, mean_tr)
            m = sep_metrics(Zva_k, y_va.values)

            kernel_rows.append({
                "Ty_Le": ratio,
                "Vai_Tro": cfg["role"],
                "Ma_Nhan": kmode,
                "Cau_Hinh_Nhan": klabel,
                "So_Tri_Rieng_Duong": int(len(pos_eigs)),
                "K_85pct_KhongGianNhan": k85,
                "EVR_10D (%)": round(evr_10, 2),
                "V_recon_Val_10D (%)": round(vrec_10, 2),
                "Silhouette_Val": m["Silhouette_TheoNhan"],
                "Davies_Bouldin_Val": m["Davies_Bouldin_TheoNhan"],
                "Calinski_Harabasz_Val": m["Calinski_Harabasz_TheoNhan"],
                "Fisher_Ratio_Val": m["Fisher_Ratio_TheoNhan"],
            })

            split_store["cum_evr_kernels"][kmode] = cum[:30]
            split_store["vrecon_kernels"][kmode] = vrec_10
            if kmode in ("cosine", "rbf", "poly"):
                split_store[f"Z_train_{kmode}"] = Ztr_k
                split_store[f"Z_val_{kmode}"] = Zva_k
                short_name = {
                    "cosine": "Kernel PCA — Cosine (10 chiều)",
                    "rbf": "Kernel PCA — RBF γ = 0.01 (10 chiều)",
                    "poly": "Kernel PCA — Poly bậc 2 (10 chiều)",
                }[kmode]
                spaces_val.append((short_name, Zva_k))

            if kmode == "cosine":
                split_store["k85_cosine"] = k85
                split_store["evr10_cosine"] = evr_10

            print(f"  - {ratio} | {klabel:28s} | pos={len(pos_eigs):3d} | k85={k85:2d} | EVR10={evr_10:5.2f}% | Vrec10={vrec_10:5.2f}% | Sil={m['Silhouette_TheoNhan']:.4f} | Fisher={m['Fisher_Ratio_TheoNhan']:.4f}")

        for sp_name, Zv in spaces_val:
            compare_rows.append({
                "Ty_Le": ratio,
                "Vai_Tro": cfg["role"],
                "Khong_Gian": sp_name,
                "So_Chieu": int(Zv.shape[1]),
                **sep_metrics(Zv, y_va.values),
            })

        kpca_pkg["splits"][key] = split_store

    df_ker = pd.DataFrame(kernel_rows)
    df_cmp = pd.DataFrame(compare_rows)
    df_ker.to_csv(os.path.join(dir_out, "bang_05_so_sanh_nhan_kernel_pca.csv"), index=False, encoding="utf-8-sig")
    df_cmp.to_csv(os.path.join(dir_out, "bang_06_so_sanh_dinh_luong_pca_sparsepca_kpca_val.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(dir_proc, "kpca_results.pkl"), "wb") as f:
        pickle.dump(kpca_pkg, f)

    s4 = kpca_pkg["splits"]["4_1"]

    # ------------------------------------------------------------------
    # Biểu đồ 5: Scree plot tích lũy không gian nhân & V_recon 10D qua 3 tỷ lệ
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25})
    ks = np.arange(1, 31)
    axL.plot(ks, s4["pca_cum_evr"][:30], color="#475569", linestyle="--", linewidth=2.0, marker="s", markersize=3.2, label="PCA tuyến tính (Gốc 32D)")
    for kmode, klabel, col_c, mk in [
        ("cosine", "Kernel PCA (Cosine)", TEAL, "o"),
        ("rbf", "Kernel PCA (RBF, γ = 0.01)", BLUE, "^"),
        ("poly", "Kernel PCA (Poly bậc 2)", AMBER, "d"),
    ]:
        arr = s4["cum_evr_kernels"][kmode]
        axL.plot(np.arange(1, len(arr) + 1), arr, color=col_c, linewidth=2.1, marker=mk, markersize=3.5, label=klabel)
    axL.axhline(85.0, color=RED, linestyle=":", linewidth=1.3, label="Ngưỡng 85%")
    axL.axvline(10, color=NAVY, linestyle=":", linewidth=1.2, label="Mốc 10 chiều")
    axL.set_xlim(1, 30)
    axL.set_ylim(20, 102)
    axL.set_xlabel("Số thành phần (k)", fontsize=10, fontweight="bold")
    axL.set_ylabel("Phương sai tích lũy trong không gian đặc trưng (%)", fontsize=9.8, fontweight="bold")
    axL.set_title("So sánh tốc độ hội tụ phương sai tích lũy\n(Tập huấn luyện 4:1 · 255 mẫu)", fontsize=11.2, fontweight="bold", color=NAVY)
    axL.legend(fontsize=8.1, loc="lower right", frameon=True)
    axL.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    ratios = ["4:1", "7:3", "6:4"]
    xr = np.arange(3)
    w = 0.25
    for j, (kmode, klab, col_c) in enumerate([
        ("cosine", "Cosine (α = 0.01)", TEAL),
        ("rbf", "RBF γ = 0.01 (α = 0.01)", BLUE),
        ("poly", "Poly bậc 2 (α = 0.1)", AMBER),
    ]):
        vals = [df_ker[(df_ker["Ty_Le"] == rt) & (df_ker["Ma_Nhan"] == kmode)]["V_recon_Val_10D (%)"].values[0] for rt in ratios]
        bars = axR.bar(xr + (j - 1) * w, vals, w, color=col_c, alpha=0.92, label=klab)
        for b, v in zip(bars, vals):
            axR.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
    axR.set_xticks(xr)
    axR.set_xticklabels(["4:1 (Chính)", "7:3 (Độ nhạy)", "6:4 (Độ nhạy)"], fontsize=9.4, fontweight="bold")
    axR.set_ylim(0, 92)
    axR.set_ylabel("Tỷ lệ tái tạo ngoài mẫu tại 10D (%)", fontsize=9.8, fontweight="bold")
    axR.set_title("Khả năng tái tạo tiền ảnh Ridge ngoài mẫu\n(Mốc 10 chiều · qua 3 tỷ lệ chia)", fontsize=11.2, fontweight="bold", color=NAVY)
    axR.legend(fontsize=8.0, loc="lower right", frameon=True)
    axR.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.savefig(os.path.join(dir_out, "05_kpca_scree_va_tai_tao_4_nhan_4_1.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 6: Pairplot 5x5 của 5 thành phần Kernel PCA (Cosine, Train 4:1)
    # ------------------------------------------------------------------
    df_pp = pd.DataFrame(s4["Z_train_cosine"][:, :5], columns=[f"KPC{i}" for i in range(1, 6)])
    df_pp["Nhãn"] = pd.Series(s4["y_train"]).map({0: "Mã 0 (Đối chứng)", 1: "Mã 1 (Có sỏi)"})
    g = sns.pairplot(
        df_pp, hue="Nhãn", palette={"Mã 0 (Đối chứng)": TEAL, "Mã 1 (Có sỏi)": RED},
        diag_kind="kde", plot_kws={"s": 20, "alpha": 0.72, "edgecolor": "white", "linewidth": 0.3},
        diag_kws={"alpha": 0.35, "linewidth": 1.4},
        height=1.95, aspect=1.05,
    )
    g.fig.suptitle("MA TRẬN PHÂN TÁN 5 THÀNH PHẦN ĐẦU — KERNEL PCA (COSINE · HUẤN LUYỆN 4:1)", fontsize=12.0, fontweight="bold", y=1.02, color=NAVY)
    g.savefig(os.path.join(dir_out, "06_kpca_pairplot_5_thanh_phan_4_1.png"), bbox_inches="tight", pad_inches=0.2, dpi=240)
    plt.close(g.fig)

    # ------------------------------------------------------------------
    # Biểu đồ 7: So sánh trực quan 2D ngoài mẫu (Kiểm định 4:1 · 64 mẫu)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), gridspec_kw={"wspace": 0.28})
    sub4 = df_cmp[df_cmp["Ty_Le"] == "4:1"]

    panels = [
        (axes[0], s4["Z_val_pca2"][:, 0], s4["Z_val_pca2"][:, 1], "PC1", "PC2",
         "PCA 2D (Tuyến tính)", "PCA 2 thành phần đầu", False),
        (axes[1], s4["Z_val_spca5"][:, 0], s4["Z_val_spca5"][:, 1], "SparsePC 1", "SparsePC 2",
         "SparsePCA 2 trục đầu", "SparsePCA", True),
        (axes[2], s4["Z_val_cosine"][:, 0], s4["Z_val_cosine"][:, 1], "KPC1 (Cosine)", "KPC2 (Cosine)",
         "Kernel PCA 2 trục đầu (Cosine)", "Kernel PCA — Cosine", True),
    ]
    for ax, vx, vy, xl, yl, ttl, match_key, is_high_d in panels:
        for cls_id, col_c, lab in [(0, TEAL, "Mã 0 (Đối chứng)"), (1, RED, "Mã 1 (Có sỏi)")]:
            m = s4["y_val"] == cls_id
            ax.scatter(vx[m], vy[m], c=col_c, s=40, alpha=0.82, edgecolors="white", linewidths=0.45, label=lab)
        row_m = sub4[sub4["Khong_Gian"].str.contains(match_key, regex=False)].iloc[0]
        tag = f"Sil({int(row_m['So_Chieu'])}D)" if is_high_d else "Sil"
        ftag = f"Fisher({int(row_m['So_Chieu'])}D)" if is_high_d else "Fisher"
        ax.set_title(f"{ttl} — Kiểm định 4:1\n{tag} = {row_m['Silhouette_TheoNhan']:.3f} | {ftag} = {row_m['Fisher_Ratio_TheoNhan']:.3f}",
                     fontsize=10.3, fontweight="bold", color=NAVY)
        ax.set_xlabel(xl, fontsize=9.5, fontweight="bold")
        ax.set_ylabel(yl, fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=8.2, frameon=True)
        ax.grid(linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.suptitle(
        "ĐỐI CHIẾU TRỰC QUAN BA KHÔNG GIAN GIẢM CHIỀU TRÊN TẬP KIỂM ĐỊNH (4:1 · 64 MẪU)",
        fontsize=12.4, fontweight="bold", y=1.03, color=NAVY,
    )
    fig.savefig(os.path.join(dir_out, "07_so_sanh_truc_quan_pca_sparsepca_kpca.png"), bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất 2 bảng CSV & 3 biểu đồ Kernel PCA vào: {dir_out}")


if __name__ == "__main__":
    main()
