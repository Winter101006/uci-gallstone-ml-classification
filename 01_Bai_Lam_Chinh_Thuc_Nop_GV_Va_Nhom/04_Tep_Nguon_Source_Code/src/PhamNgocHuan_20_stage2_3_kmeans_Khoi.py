# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 2.3 (Mục 2.3): Phân cụm không giám sát K-Means (đường ống ĐỘC LẬP)
Người thực hiện : Nguyễn Tuấn Khôi (MSV: 24002031)
Nguyên tắc chống rò rỉ:
  - Phân tích mô tả không giám sát độc lập trên toàn bộ 319 mẫu (ẩn hoàn toàn nhãn y).
  - KHÔNG tái sử dụng bộ StandardScaler / PCA của nhánh này cho Giai đoạn 3 (phân loại).
  - Chọn k dựa trên tiêu chí nội tại & độ ổn định đa seed; chỉ mở nhãn sau khi khóa cụm
    để tính ARI, NMI và bảng chéo. Phân biệt rõ: (A) K-Means trên 32D chiếu lên 2D để vẽ
    và (B) K-Means chạy trực tiếp trên PCA 2D.
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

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
    TARGET_COL,
    build_preprocessor,
    find_raw_data_file,
    get_feature_names_for_preprocessor,
    load_raw_dataframe,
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


def stability_ari(X, k, seeds):
    """Đo độ ổn định phân cụm qua trung bình ARI giữa các cặp seed khác nhau."""
    label_sets = [KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X) for s in seeds]
    aris = []
    for i in range(len(label_sets)):
        for j in range(i + 1, len(label_sets)):
            aris.append(adjusted_rand_score(label_sets[i], label_sets[j]))
    return float(np.mean(aris))


def main():
    _, code_root, work_dir = resolve_project_dirs()
    dir_proc = os.path.join(work_dir, "data_processed", "stage2_kmeans")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_3_phan_cum_kmeans")
    os.makedirs(dir_proc, exist_ok=True)
    os.makedirs(dir_out, exist_ok=True)

    print("=" * 84)
    print("GIAI ĐOẠN 2.3 (MỤC 2.3): PHÂN CỤM KHÔNG GIÁM SÁT K-MEANS (ĐỘC LẬP, 319 MẪU)")
    print("=" * 84)

    # Nạp độc lập 319 mẫu, tách nhãn y sang biến riêng và KHÔNG dùng trong bước fit K-Means
    df, _ = load_raw_dataframe(find_raw_data_file(code_root, work_dir))
    X_raw = df[RETAINED_COLS].copy()
    y_hidden = df[TARGET_COL].astype(int).values

    pre = build_preprocessor(scale_binary=False)
    X_32 = pre.fit_transform(X_raw)
    feat_names = get_feature_names_for_preprocessor(scale_binary=False)

    # Phép chiếu PCA 2D chỉ phục vụ trực quan & nhánh đối chiếu riêng (B)
    pca_2d = PCA(n_components=2, svd_solver="full").fit(X_32)
    X_pca2 = pca_2d.transform(X_32)
    evr_pca2 = float(pca_2d.explained_variance_ratio_.sum() * 100.0)

    seeds_stab = [101, 202, 303, 404, 505, 606, 707, 808, 909, 2006]
    scan_rows = []
    # Bổ sung k = 1 cho đường cong Elbow (Inertia) để khảo sát đầy đủ từ k = 1..8
    km32_k1 = KMeans(n_clusters=1, n_init=30, random_state=RANDOM_STATE).fit(X_32)
    km2_k1 = KMeans(n_clusters=1, n_init=30, random_state=RANDOM_STATE).fit(X_pca2)
    scan_rows.append({
        "k": 1,
        "Inertia_32D": round(float(km32_k1.inertia_), 2),
        "Silhouette_32D": np.nan, "DBI_32D": np.nan, "CH_32D": np.nan, "Stability_ARI_32D": np.nan,
        "Inertia_PCA2D": round(float(km2_k1.inertia_), 2),
        "Silhouette_PCA2D": np.nan, "DBI_PCA2D": np.nan, "Stability_ARI_PCA2D": np.nan,
    })
    for k in range(2, 9):
        km32 = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE).fit(X_32)
        km2 = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE).fit(X_pca2)
        scan_rows.append({
            "k": k,
            "Inertia_32D": round(float(km32.inertia_), 2),
            "Silhouette_32D": round(float(silhouette_score(X_32, km32.labels_)), 4),
            "DBI_32D": round(float(davies_bouldin_score(X_32, km32.labels_)), 4),
            "CH_32D": round(float(calinski_harabasz_score(X_32, km32.labels_)), 2),
            "Stability_ARI_32D": round(stability_ari(X_32, k, seeds_stab), 4),
            "Inertia_PCA2D": round(float(km2.inertia_), 2),
            "Silhouette_PCA2D": round(float(silhouette_score(X_pca2, km2.labels_)), 4),
            "DBI_PCA2D": round(float(davies_bouldin_score(X_pca2, km2.labels_)), 4),
            "Stability_ARI_PCA2D": round(stability_ari(X_pca2, k, seeds_stab), 4),
        })
    df_scan = pd.DataFrame(scan_rows)
    df_scan.to_csv(os.path.join(dir_out, "bang_01_khao_sat_k_2_den_8_kmeans.csv"), index=False, encoding="utf-8-sig")

    # Chọn k tối ưu nội tại trên không gian 32D theo Silhouette (k = 2..8)
    df_scan_sil = df_scan[df_scan["k"] >= 2]
    k_opt_32 = int(df_scan_sil.loc[df_scan_sil["Silhouette_32D"].idxmax(), "k"])
    print(f"[+] k tối ưu nội tại trên 32D theo Silhouette = {k_opt_32} "
          f"(Sil={df_scan.loc[df_scan['k']==k_opt_32, 'Silhouette_32D'].values[0]:.4f}, "
          f"Ổn định ARI={df_scan.loc[df_scan['k']==k_opt_32, 'Stability_ARI_32D'].values[0]:.4f})")

    # Fit theo k_opt_32 (thực nghiệm đạt 2) cho cả hai nhánh + đối chiếu bỏ Gender (31D)
    km32_k2 = KMeans(n_clusters=k_opt_32, n_init=30, random_state=RANDOM_STATE).fit(X_32)
    km2_k2 = KMeans(n_clusters=k_opt_32, n_init=30, random_state=RANDOM_STATE).fit(X_pca2)
    g_col_idx = feat_names.index("Gender")
    X_31_nogender = np.delete(X_32, g_col_idx, axis=1)
    gender_vec = X_raw["Gender"].values.astype(int)
    km31_ng = KMeans(n_clusters=k_opt_32, n_init=30, random_state=RANDOM_STATE).fit(X_31_nogender)

    # CHỈ MỞ NHÃN SAU KHI ĐÃ KHÓA CỤM ĐỂ ĐỐI CHIẾU NGOẠI TẠI
    eval_rows = []
    for branch_name, X_space, labels, inertia in [
        ("Nhánh A: K-Means trên 32D (chính)", X_32, km32_k2.labels_, km32_k2.inertia_),
        ("Nhánh B: K-Means trực tiếp trên PCA 2D (đối chiếu)", X_pca2, km2_k2.labels_, km2_k2.inertia_),
        ("Nhánh C: K-Means trên 31D (bỏ Gender, đối chiếu)", X_31_nogender, km31_ng.labels_, km31_ng.inertia_),
    ]:
        eval_rows.append({
            "Nhanh_Phan_Cum": branch_name,
            "So_Cum_k": k_opt_32,
            "Inertia": round(float(inertia), 2),
            "Silhouette_NoiTai": round(float(silhouette_score(X_space, labels)), 4),
            "Davies_Bouldin_NoiTai": round(float(davies_bouldin_score(X_space, labels)), 4),
            "Calinski_Harabasz_NoiTai": round(float(calinski_harabasz_score(X_space, labels)), 2),
            "ARI_vs_Gender": round(float(adjusted_rand_score(gender_vec, labels)), 4),
            "ARI_vs_NhanThat": round(float(adjusted_rand_score(y_hidden, labels)), 4),
            "NMI_vs_NhanThat": round(float(normalized_mutual_info_score(y_hidden, labels)), 4),
        })
    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(os.path.join(dir_out, "bang_02_danh_gia_kmeans_k2_doi_chieu_nhan.csv"), index=False, encoding="utf-8-sig")
    print(df_eval[["Nhanh_Phan_Cum", "Silhouette_NoiTai", "Davies_Bouldin_NoiTai", "ARI_vs_Gender", "ARI_vs_NhanThat", "NMI_vs_NhanThat"]].to_string(index=False))

    # Bảng chéo Cụm (32D, k=2) × Nhãn thật
    ct_rows = []
    for c_id in (0, 1):
        sub_y = y_hidden[km32_k2.labels_ == c_id]
        n_c = len(sub_y)
        n0 = int((sub_y == 0).sum())
        n1 = int((sub_y == 1).sum())
        ct_rows.append({
            "Cum_KMeans_32D": f"Cụm {c_id}",
            "Tong_Mau": n_c,
            "Khong_Soi_0": n0,
            "Ty_Le_0 (%)": round(n0 / n_c * 100, 2),
            "Co_Soi_1": n1,
            "Ty_Le_1 (%)": round(n1 / n_c * 100, 2),
            "Ty_Le_Nu_Gender1 (%)": round(float(X_raw.loc[km32_k2.labels_ == c_id, "Gender"].mean() * 100), 1),
            "Can_Nang_TB (kg)": round(float(X_raw.loc[km32_k2.labels_ == c_id, "Weight"].mean()), 1),
            "TBFR_TB (%)": round(float(X_raw.loc[km32_k2.labels_ == c_id, "Total Body Fat Ratio (TBFR) (%)"].mean()), 1),
            "CRP_TB (mg/L)": round(float(X_raw.loc[km32_k2.labels_ == c_id, "C-Reactive Protein (CRP)"].mean()), 2),
            "VitaminD_TB (ng/mL)": round(float(X_raw.loc[km32_k2.labels_ == c_id, "Vitamin D"].mean()), 2),
        })
    df_ct = pd.DataFrame(ct_rows)
    df_ct.to_csv(os.path.join(dir_out, "bang_03_bang_cheo_cum_32D_vs_nhan_va_ho_so_cum.csv"), index=False, encoding="utf-8-sig")

    # Top đặc trưng phân biệt 2 tâm cụm trên không gian chuẩn hóa
    diff_centers = np.abs(km32_k2.cluster_centers_[0] - km32_k2.cluster_centers_[1])
    df_prof = pd.DataFrame({
        "Ten_Cot_Goc": feat_names,
        "Ten_Tieng_Viet": [SHORT_VN_NAMES.get(c, c) for c in feat_names],
        "Tam_Cum_0": np.round(km32_k2.cluster_centers_[0], 3),
        "Tam_Cum_1": np.round(km32_k2.cluster_centers_[1], 3),
        "Chenh_Lech_Tuyet_Doi": np.round(diff_centers, 3),
    }).sort_values("Chenh_Lech_Tuyet_Doi", ascending=False)
    df_prof.to_csv(os.path.join(dir_out, "bang_04_dac_trung_tach_2_cum_kmeans_32D.csv"), index=False, encoding="utf-8-sig")

    pkg = {
        "labels_32d_k2": km32_k2.labels_,
        "labels_pca2_k2": km2_k2.labels_,
        "X_pca2": X_pca2,
        "evr_pca2_pct": evr_pca2,
        "y_hidden": y_hidden,
        "k_opt_32d": k_opt_32,
    }
    with open(os.path.join(dir_proc, "kmeans_results.pkl"), "wb") as f:
        pickle.dump(pkg, f)

    # ------------------------------------------------------------------
    # Biểu đồ 1: Elbow (Inertia), Silhouette và Độ ổn định ARI theo k = 2..8
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), gridspec_kw={"wspace": 0.28})
    ks_all = df_scan["k"].values
    df_sil = df_scan[df_scan["k"] >= 2]
    ks = df_sil["k"].values

    axes[0].plot(ks_all, df_scan["Inertia_32D"], marker="o", linewidth=2.0, color=NAVY, label="Không gian 32D (k = 1..8)")
    axes[0].axvline(k_opt_32, color=RED, linestyle="--", linewidth=1.2, label=f"k = {k_opt_32} (cực đại Silhouette)")
    axes[0].set_title("Phương pháp Khuỷu tay (Elbow — 32D, k = 1..8)", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Số cụm k", fontsize=9.8, fontweight="bold")
    axes[0].set_ylabel("Inertia (WCSS)", fontsize=9.8, fontweight="bold")
    axes[0].set_xticks(list(range(1, 9)))
    axes[0].legend(fontsize=8.3, frameon=True)
    axes[0].grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axes[0])

    axes[1].plot(ks, df_sil["Silhouette_32D"], marker="o", linewidth=2.0, color=TEAL, label="K-Means 32D")
    axes[1].plot(ks, df_sil["Silhouette_PCA2D"], marker="s", linestyle="--", linewidth=1.8, color=AMBER, label="K-Means PCA 2D (tham khảo)*")
    axes[1].scatter([k_opt_32], [df_sil.loc[df_sil["k"] == k_opt_32, "Silhouette_32D"].values[0]], s=90, color=RED, zorder=5)
    axes[1].set_title("Hệ số Silhouette nội tại (k = 2..8)", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("Số cụm k", fontsize=9.8, fontweight="bold")
    axes[1].set_ylabel("Silhouette Score", fontsize=9.8, fontweight="bold")
    axes[1].legend(fontsize=8.0, frameon=True)
    axes[1].grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axes[1])

    axes[2].plot(ks, df_sil["Stability_ARI_32D"], marker="o", linewidth=2.0, color=BLUE, label="Ổn định ARI (32D, 10 seeds)")
    axes[2].plot(ks, df_sil["Stability_ARI_PCA2D"], marker="s", linestyle="--", linewidth=1.8, color=AMBER, label="Ổn định ARI (PCA 2D)")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Độ ổn định phân cụm qua 10 seeds", fontsize=11, fontweight="bold", color=NAVY)
    axes[2].set_xlabel("Số cụm k", fontsize=9.8, fontweight="bold")
    axes[2].set_ylabel("ARI trung bình giữa các seed", fontsize=9.8, fontweight="bold")
    axes[2].legend(fontsize=8.0, frameon=True)
    axes[2].grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axes[2])

    fig.text(0.5, -0.04, "*Lưu ý: Không so sánh trực tiếp độ lớn Silhouette 2D với 32D vì phép chiếu PCA đã thay đổi hình học khoảng cách.",
             ha="center", fontsize=8.8, style="italic", color="#475569")
    fig.savefig(os.path.join(dir_out, "01_kmeans_elbow_silhouette_on_dinh_k2_8.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Biểu đồ 2: Màu = Cụm K-Means, Hình dạng = Nhãn thật + Cơ cấu nhãn trong cụm
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.05, 0.95], "wspace": 0.30})
    markers = {0: "o", 1: "^"}
    cluster_colors = {0: BLUE, 1: AMBER}

    def plot_cluster_panel(ax, labs, centers_2d, title):
        for c_id in (0, 1):
            for y_id in (0, 1):
                m = (labs == c_id) & (y_hidden == y_id)
                ax.scatter(
                    X_pca2[m, 0], X_pca2[m, 1],
                    c=cluster_colors[c_id], marker=markers[y_id],
                    s=38, alpha=0.78, edgecolors="white", linewidths=0.35,
                    label=f"Cụm {c_id} • {'Mã 0' if y_id == 0 else 'Mã 1'}",
                )
        ax.scatter(centers_2d[:, 0], centers_2d[:, 1], c=NAVY, marker="X", s=160, edgecolors="white", linewidths=1.2, zorder=6, label="Tâm cụm")
        ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% phương sai)", fontsize=9.5)
        ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% phương sai)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=NAVY)
        ax.grid(linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    centers32_proj = pca_2d.transform(km32_k2.cluster_centers_)
    ari32 = df_eval.loc[0, "ARI_vs_NhanThat"]
    ari2 = df_eval.loc[1, "ARI_vs_NhanThat"]
    plot_cluster_panel(axes[0], km32_k2.labels_, centers32_proj, f"Nhánh A: K-Means 32D chiếu lên PCA 2D\n(Sil 32D = {df_eval.loc[0,'Silhouette_NoiTai']:.3f} | ARI = {ari32:.4f})")
    plot_cluster_panel(axes[1], km2_k2.labels_, km2_k2.cluster_centers_, f"Nhánh B: K-Means trực tiếp trên PCA 2D\n(Sil 2D = {df_eval.loc[1,'Silhouette_NoiTai']:.3f} | ARI = {ari2:.4f})")
    axes[0].legend(fontsize=7.6, loc="upper right", frameon=True)

    axR = axes[2]
    top_p = df_prof.head(8).iloc[::-1]
    axR.barh(top_p["Ten_Tieng_Viet"], top_p["Chenh_Lech_Tuyet_Doi"], color=TEAL, height=0.62)
    axR.set_title("Top 8 đặc trưng phân biệt 2 cụm 32D\n(Thể trạng / BIA áp đảo CRP & Vitamin D)", fontsize=10.5, fontweight="bold", color=NAVY)
    axR.set_xlabel("|Tâm Cụm 0 − Tâm Cụm 1| (độ lệch chuẩn)", fontsize=9.0, fontweight="bold")
    axR.tick_params(axis="y", labelsize=8.3)
    axR.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    fig.suptitle(
        "PHÂN CỤM K-MEANS (k = 2, ẨN NHÃN): MÀU SẮC = CỤM DỰ ĐOÁN · HÌNH DẠNG = NHÃN BỆNH THỰC TẾ",
        fontsize=12.5, fontweight="bold", y=1.03, color=NAVY,
    )
    fig.savefig(os.path.join(dir_out, "02_kmeans_truc_quan_mau_cum_hinh_nhan.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất 2 biểu đồ K-Means vào: {dir_out}")


if __name__ == "__main__":
    main()
