# -*- coding: utf-8 -*-
# ==============================================================================
# SINH BỘ SLIDE THUYẾT TRÌNH 26 SLIDE (MỤC 2.1 – 2.4c · NHÓM 20, VNU-HUS)
# Thiết kế Executive / Học thuật:
#   - 6 biểu đồ vẽ riêng cho slide (font 11–15pt, tỷ lệ rộng khớp canvas 16:9)
#   - Tự động cắt lề trắng thừa các ảnh còn lại để tối ưu diện tích 40–55% slide
#   - PPTX: 100% đoạn văn đặt line_spacing = 1.28 (body) / 1.20 (header/table),
#     cỡ chữ body 11.0–12.0 pt, chân trang >= 9.5 pt, KHÔNG khoảng trống thừa trong thẻ
#   - PDF (Typst): leading 0.66–0.70em, chữ lớn thoáng, khớp tuyệt đối 26/26 trang
# ==============================================================================

import os
import pickle
import re
import sys
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
import seaborn as sns
import typst
from PIL import Image, ImageChops
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PY_DIR = os.path.join(ROOT, "01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom", "04_Tep_Nguon_Source_Code", "src")
VAULT = os.path.join(ROOT, "02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu")
OUT_TAB = os.path.join(VAULT, "outputs_tables_figures")
DATA_PROC = os.path.join(VAULT, "data_processed")
ASSETS_DIR = os.path.join(ROOT, "03_Tai_Lieu_Tao_Bao_Cao_Va_Slide", "assets")
SLIDE_CHARTS = os.path.join(ASSETS_DIR, "slide_charts")
LOGO = os.path.join(ASSETS_DIR, "hus_logo.png")
OUT_DIR = os.path.join(ROOT, "01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom", "02_Ban_Trinh_Chieu_Slide")
OUT_PPTX = os.path.join(OUT_DIR, "PhamNgocHuan_20_presentation.pptx")
OUT_PDF = os.path.join(OUT_DIR, "PhamNgocHuan_20_presentation.pdf")
TEMP_TYP = os.path.join(ROOT, "03_Tai_Lieu_Tao_Bao_Cao_Va_Slide", "_slides_exec_ck_build.typ")

plt.rcParams["font.sans-serif"] = ["Arial", "Segoe UI", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 260

HEX_NAVY = "#0F2A4A"
HEX_TEAL = "#0F766E"
HEX_BLUE = "#1D4ED8"
HEX_GOLD = "#C69214"
HEX_RED = "#B91C1C"
HEX_AMBER = "#C96A0A"
HEX_INK = "#111827"
HEX_SLATE = "#475569"
HEX_MUTED = "#64748B"
HEX_PANEL = "#F8FAFC"
HEX_LINE = "#E2E8F0"
HEX_TEAL_SOFT = "#F0FDFA"

C_NAVY = RGBColor(0x0F, 0x2A, 0x4A)
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
C_GOLD = RGBColor(0xC6, 0x92, 0x14)
C_RED = RGBColor(0xB9, 0x1C, 0x1C)
C_AMBER = RGBColor(0xC9, 0x6A, 0x0A)
C_INK = RGBColor(0x11, 0x18, 0x27)
C_SLATE = RGBColor(0x47, 0x55, 0x69)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_PANEL = RGBColor(0xF8, 0xFA, 0xFC)
C_LINE = RGBColor(0xE2, 0xE8, 0xF0)
C_TEAL_SOFT = RGBColor(0xF0, 0xFD, 0xFA)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SPEAKER_COLOR = {
    "Phạm Ngọc Huân": (C_NAVY, HEX_NAVY),
    "Nguyễn Tuấn Khôi": (C_TEAL, HEX_TEAL),
    "Lê Phú Bình": (C_BLUE, HEX_BLUE),
    "Cả nhóm": (C_NAVY, HEX_NAVY),
}

RGB_MAP = {
    "navy": (C_NAVY, HEX_NAVY),
    "teal": (C_TEAL, HEX_TEAL),
    "blue": (C_BLUE, HEX_BLUE),
    "red": (C_RED, HEX_RED),
    "amber": (C_AMBER, HEX_AMBER),
    "gold": (C_GOLD, HEX_GOLD),
}


def rcsv(rel):
    return pd.read_csv(os.path.join(OUT_TAB, rel))


def fnum(v, d=4):
    try:
        x = float(v)
        if pd.isna(x):
            return "—"
        q = Decimal("1").scaleb(-d)
        return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))
    except Exception:
        return str(v)


def fnum_s(v, d=4):
    s = fnum(v, d)
    if s == "—":
        return s
    try:
        x = float(v)
        if x > 0 and not s.startswith("+"):
            return "+" + s
        if x < 0:
            return s.replace("-", "−", 1)
    except Exception:
        pass
    return s


def fmt_sci_plain(v, d=1):
    try:
        x = float(v)
        if x == 0:
            return "0"
        s = f"{x:.{d}e}"
        mant, exp = s.split("e")
        sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        return f"{mant} × 10{str(int(exp)).translate(sup_map)}"
    except Exception:
        return str(v)


def fpct(v, d=2):
    try:
        x = float(v)
        return "—" if pd.isna(x) else f"{fnum(x, d)}%"
    except Exception:
        return str(v)


def fmt_space_reg(sp):
    return {"raw": "Gốc 32D", "pca11": "PCA 11D", "kpca11": "KPCA 11D"}.get(sp, sp)


def fmt_model_cls(m):
    return {
        "K-NN": "K-NN",
        "GaussianNB": "Gaussian Naïve Bayes",
        "Logistic": "Hồi quy Logistic L2",
        "SVM Linear": "SVM Tuyến tính",
        "SVM RBF": "SVM RBF",
    }.get(m, m)


def fmt_model_reg(m):
    return {
        "K-NN Reg": "K-NN Reg",
        "SVR Linear": "SVR Tuyến tính",
        "SVR RBF": "SVR RBF",
    }.get(m, m)


def fmt_hp_vn(hp):
    s = str(hp)
    s = s.replace("distance", "trọng số k/c").replace("uniform", "đồng đều")
    s = s.replace("kpca=cosine", "Cosine").replace("linear ", "Tuyến tính, ")
    s = s.replace("rbf ", "RBF, ").replace("L2 C=", "C = ")
    s = s.replace("C=100.0", "C = 100").replace("C=10.0", "C = 10")
    s = s.replace("C=1.0", "C = 1").replace("C=5.0", "C = 5")
    s = s.replace("C=0.1", "C = 0.1").replace("C=0.01", "C = 0.01")
    s = s.replace("γ=0.001", "γ = 0.001").replace("γ=0.01", "γ = 0.01").replace("γ=0.1", "γ = 0.1")
    s = s.replace("ε=0.25", "ε = 0.25").replace("ε=0.2", "ε = 0.2").replace("ε=0.15", "ε = 0.15")
    s = s.replace("ε=0.1", "ε = 0.1").replace("ε=0.05", "ε = 0.05").replace("ε=0.01", "ε = 0.01")
    s = s.replace("K=", "K = ").replace("p=", "p = ")
    return s


def fmt_ci_vn(ci):
    return str(ci).replace("-", "−").replace(",", ", ").replace(",  ", ", ")


def get_src_mib():
    src_root = os.path.join(ROOT, "01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom", "04_Tep_Nguon_Source_Code")
    total = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, dns, fns in os.walk(src_root)
        if "__pycache__" not in dp
        for fn in fns
    )
    return total / (1024 * 1024)


def esc(val):
    s = str(val)
    if s in ("nan", "None"):
        return "—"
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    for a, b in [
        ("\\", "\\\\"), ("#", "\\#"), ("$", "\\$"), ("@", "\\@"),
        ("*", "\\*"), ("_", "\\_"), ("<", "\\<"), (">", "\\>"),
        ("[", "\\["), ("]", "\\]"), ("`", "\\`"), ("~", "\\~"),
    ]:
        s = s.replace(a, b)
    return s


# ==============================================================================
# TẠO 6 BIỂU ĐỒ CHUYÊN DỤNG CHO SLIDE (CHỮ TO, ÍT LỀ THỪA, TỶ LỆ KHỚP 16:9)
# ==============================================================================
def trim_white(src_path, dst_path, pad=12):
    im = Image.open(src_path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg).convert("L")
    bbox = diff.point(lambda x: 255 if x > 14 else 0).getbbox()
    if bbox:
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(im.width, bbox[2] + pad)
        y1 = min(im.height, bbox[3] + pad)
        im = im.crop((x0, y0, x1, y1))
    im.save(dst_path, format="PNG", optimize=True)
    return dst_path


def generate_slide_charts():
    os.makedirs(SLIDE_CHARTS, exist_ok=True)
    if SRC_PY_DIR not in sys.path:
        sys.path.insert(0, SRC_PY_DIR)
    from PhamNgocHuan_20_data_loader_unified import (
        SHORT_VN_NAMES, TARGET_COL, build_preprocessor, find_raw_data_file, load_raw_dataframe,
    )

    # 1. S04: Heatmap Top 10 tương quan + Top 10 AUC đơn biến (chữ to, tỷ lệ rộng)
    raw_path = find_raw_data_file(SRC_PY_DIR, VAULT)
    df_raw, _ = load_raw_dataframe(raw_path)
    b01 = rcsv("muc_2_1_tien_xu_ly/bang_01_kiem_toan_39_cot_va_quyet_dinh_loc.csv")
    b01_kept = b01[b01["Quyet_Dinh"] == "GIỮ"].sort_values("Sym_ROC_AUC_DonBien", ascending=False)
    top10_cols = b01_kept["Ten_Cot_Goc"].head(10).tolist()
    top10_names = [SHORT_VN_NAMES.get(c, c).replace(" (%)", "").replace(" (kg)", "") for c in top10_cols]
    corr = df_raw[top10_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.4, 4.75), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30})
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
        xticklabels=top10_names, yticklabels=top10_names, annot_kws={"size": 8.6, "fontweight": "bold"},
        cbar_kws={"shrink": 0.88}, linewidths=0.4, ax=axL,
    )
    axL.set_xticklabels(axL.get_xticklabels(), rotation=32, ha="right", fontsize=9.2, fontweight="bold")
    axL.set_yticklabels(axL.get_yticklabels(), rotation=0, fontsize=9.2, fontweight="bold")
    axL.set_title("Tương quan Pearson (Top 10 biến phân tách mạnh)", fontsize=12.2, fontweight="bold", color=HEX_NAVY, pad=8)

    t10_auc = b01_kept.head(10).iloc[::-1]
    y_lbls = [SHORT_VN_NAMES.get(c, c).replace(" (%)", "") for c in t10_auc["Ten_Cot_Goc"]]
    aucs = t10_auc["Sym_ROC_AUC_DonBien"].values
    bcols = [HEX_RED if a >= 0.65 else (HEX_TEAL if a >= 0.60 else "#64748B") for a in aucs]
    axR.barh(y_lbls, aucs, color=bcols, height=0.68)
    axR.axvline(0.50, color="#334155", linestyle="--", linewidth=1.2, label="Ngẫu nhiên (0.50)")
    for i, v in enumerate(aucs):
        axR.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=9.6, fontweight="bold", color=HEX_NAVY)
    axR.set_xlim(0.45, 0.86)
    axR.tick_params(axis="y", labelsize=9.8)
    axR.tick_params(axis="x", labelsize=9.8)
    axR.set_xlabel("ROC-AUC đơn biến đối xứng max(AUC, 1 − AUC)", fontsize=10.4, fontweight="bold")
    axR.set_title("Top 10 AUC đơn biến (CRP cao nhất = 0.791)", fontsize=12.2, fontweight="bold", color=HEX_NAVY, pad=8)
    axR.legend(fontsize=9.4, loc="lower right", frameon=True)
    axR.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)
    fig.savefig(os.path.join(SLIDE_CHARTS, "s04_corr_top15.png"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # 2. S05: PCA vs KPCA Cosine phương sai tích lũy + Scatter KPCA 2D
    kp_pkl = pickle.load(open(os.path.join(DATA_PROC, "stage2_dimred", "kpca_results.pkl"), "rb"))
    kp4 = kp_pkl["splits"]["4_1"]
    pca_cum = np.asarray(kp4["pca_cum_evr"], dtype=float)
    if pca_cum.max() <= 1.5:
        pca_cum = pca_cum * 100.0
    cos_cum = np.asarray(kp4["cum_evr_kernels"]["cosine"], dtype=float)
    if cos_cum.max() <= 1.5:
        cos_cum = cos_cum * 100.0
    rbf_cum = np.asarray(kp4["cum_evr_kernels"]["rbf"], dtype=float)
    if rbf_cum.max() <= 1.5:
        rbf_cum = rbf_cum * 100.0
    Zva_c = kp4["Z_val_cosine"]
    yva = np.asarray(kp4["y_val"])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.4, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24})
    k_p = np.arange(1, len(pca_cum) + 1)
    k_c = np.arange(1, len(cos_cum) + 1)
    k_r = np.arange(1, len(rbf_cum) + 1)
    axL.plot(k_p[:20], pca_cum[:20], color=HEX_NAVY, marker="o", markersize=4.5, linewidth=2.3, label="PCA tuyến tính (10D: 85.7%, 11D: 88.2%)")
    axL.plot(k_c[:20], cos_cum[:20], color=HEX_BLUE, marker="s", markersize=4.5, linewidth=2.3, label="Kernel PCA Cosine (10D: 86.6%)")
    axL.plot(k_r[:20], rbf_cum[:20], color=HEX_AMBER, linestyle="--", linewidth=2.0, label="Kernel PCA RBF (γ = 0.01)")
    axL.axhline(85, color=HEX_RED, linestyle="--", linewidth=1.4, label="Ngưỡng 85% phương sai")
    axL.axvline(10, color=HEX_TEAL, linestyle=":", linewidth=1.6)
    axL.axvline(11, color=HEX_GOLD, linestyle=":", linewidth=1.6)
    axL.annotate("10 PC\n(Phân loại)", xy=(10, 85.7), xytext=(4.0, 88.5), arrowprops=dict(arrowstyle="->", color=HEX_TEAL, lw=1.3), fontsize=9.8, fontweight="bold", color=HEX_TEAL)
    axL.annotate("11 PC\n(Hồi quy)", xy=(11, 88.2), xytext=(13.0, 77.5), arrowprops=dict(arrowstyle="->", color=HEX_GOLD, lw=1.3), fontsize=9.8, fontweight="bold", color="#9A6B00")
    axL.set_xlim(0.5, 20.5)
    axL.set_ylim(25, 102)
    axL.tick_params(labelsize=10.2)
    axL.set_xlabel("Số thành phần chính / nhân (k)", fontsize=11.2, fontweight="bold")
    axL.set_ylabel("Phương sai tích lũy (%)", fontsize=11.2, fontweight="bold")
    axL.set_title("Hội tụ phương sai tích lũy (Tập huấn luyện 4:1)", fontsize=12.6, fontweight="bold", color=HEX_NAVY, pad=8)
    axL.legend(fontsize=9.6, loc="lower right", frameon=True)
    axL.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    for cid, col_c, lab in [(0, HEX_TEAL, "Mã 0 (Đối chứng)"), (1, HEX_RED, "Mã 1 (Có sỏi)")]:
        m = yva == cid
        axR.scatter(Zva_c[m, 0], Zva_c[m, 1], c=col_c, s=66, alpha=0.88, edgecolors="white", linewidths=0.7, label=lab)
    axR.tick_params(labelsize=10.2)
    axR.set_xlabel("KPC1 (Cosine)", fontsize=11.2, fontweight="bold")
    axR.set_ylabel("KPC2 (Cosine)", fontsize=11.2, fontweight="bold")
    axR.set_title("Phân bố 64 mẫu kiểm tra trên Kernel PCA 2D (Cosine)", fontsize=12.6, fontweight="bold", color=HEX_NAVY, pad=8)
    axR.legend(fontsize=10.0, loc="upper right", frameon=True)
    axR.grid(linestyle=":", alpha=0.45)
    sns.despine(ax=axR)
    fig.savefig(os.path.join(SLIDE_CHARTS, "s05_dim_reduction.png"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # 3. S06: K-Means 32D chiếu lên PCA 2D + Top 6 biến phân tách cụm
    km_pkl = pickle.load(open(os.path.join(DATA_PROC, "stage2_kmeans", "kmeans_results.pkl"), "rb"))
    Xp2 = km_pkl["X_pca2"]
    c_lbl = km_pkl["labels_32d_k2"]
    y_hid = km_pkl["y_hidden"]
    b04_km = rcsv("muc_2_3_phan_cum_kmeans/bang_04_dac_trung_tach_2_cum_kmeans_32D.csv").head(6).iloc[::-1]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.4, 4.9), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.42})
    for cid, col_c, cname in [(0, HEX_BLUE, "Cụm 0 (96.2% nam)"), (1, HEX_AMBER, "Cụm 1 (93.8% nữ)")]:
        for yid, mk, yname in [(0, "o", "Mã 0"), (1, "^", "Mã 1")]:
            m = (c_lbl == cid) & (y_hid == yid)
            axL.scatter(Xp2[m, 0], Xp2[m, 1], c=col_c, marker=mk, s=46, alpha=0.80, edgecolors="white", linewidths=0.35, label=f"{cname} · {yname}")
    axL.tick_params(labelsize=10.2)
    axL.set_xlabel("PC1 (31.1% phương sai)", fontsize=11.0, fontweight="bold")
    axL.set_ylabel("PC2 (16.7% phương sai)", fontsize=11.0, fontweight="bold")
    axL.set_title("K-Means 32D (màu = cụm, hình = nhãn thật, ARI = 0.025)", fontsize=12.0, fontweight="bold", color=HEX_NAVY, pad=8)
    axL.legend(fontsize=8.8, loc="upper right", frameon=True)
    axL.grid(linestyle=":", alpha=0.45)
    sns.despine(ax=axL)

    axR.barh(b04_km["Ten_Tieng_Viet"], b04_km["Chenh_Lech_Tuyet_Doi"], color=HEX_TEAL, height=0.62)
    for i, v in enumerate(b04_km["Chenh_Lech_Tuyet_Doi"].values):
        axR.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=10.2, fontweight="bold", color=HEX_NAVY)
    axR.set_xlim(0, 1.92)
    axR.tick_params(axis="y", labelsize=10.6)
    axR.tick_params(axis="x", labelsize=10.2)
    axR.set_xlabel("|Tâm Cụm 0 − Tâm Cụm 1| (độ lệch chuẩn)", fontsize=10.8, fontweight="bold")
    axR.set_title("Top 6 đặc trưng tách mạnh 2 cụm K-Means", fontsize=12.2, fontweight="bold", color=HEX_NAVY, pad=8)
    axR.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)
    fig.savefig(os.path.join(SLIDE_CHARTS, "s06_kmeans.png"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # 4. S10: 5 ma trận nhầm lẫn tốt nhất (chữ & số RẤT TO, dễ đọc từ xa!)
    b41 = rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv")
    top5_specs = [
        ("SVM RBF", "raw", "SVM RBF · Gốc 32D"),
        ("SVM Linear", "raw", "SVM Tuyến tính · Gốc 32D"),
        ("Logistic", "raw", "Logistic L2 · Gốc 32D"),
        ("GaussianNB", "kpca", "GaussianNB · KPCA 10D"),
        ("K-NN", "raw", "K-NN · Gốc 32D"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4), gridspec_kw={"wspace": 0.24, "hspace": 0.42})
    for idx, (m, sp, lbl) in enumerate(top5_specs):
        ax = axes[idx // 3, idx % 3]
        rr = b41[(b41["Mo_Hinh"] == m) & (b41["Khong_Gian"] == sp)].iloc[0]
        cm = np.array([[int(rr["TN"]), int(rr["FP"])], [int(rr["FN"]), int(rr["TP"])]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, vmin=0, vmax=32,
                    annot_kws={"size": 16.5, "fontweight": "bold"}, linewidths=1.0, linecolor="white",
                    xticklabels=["Dự đoán 0", "Dự đoán 1"], yticklabels=["Thật 0", "Thật 1"], ax=ax)
        ax.set_title(f"{lbl}\nAcc = {rr['Val_Acc (%)']:.1f}% | AUC = {rr['ROC_AUC']:.3f}", fontsize=10.6, fontweight="bold", color=HEX_NAVY, pad=6)
        ax.tick_params(labelsize=9.4)
    ax_note = axes[1, 2]
    ax_note.axis("off")
    ax_note.text(
        0.5, 0.5,
        "Lớp dương: Mã 1 (Methods)\n(N = 64: 32 Mã 0 / 32 Mã 1)\n\n• 1 ca lệch = 1.56% Acc\n• SVM RBF 32D (4:1):\n  – Mã 1 dương: Rec 84.4%, Spec 93.8%\n  – Mã 0 dương: Rec 93.8%, Spec 84.4%\n  – Acc 89.06% & AUC 0.9307 bất biến\n    (khi đảo đồng thời dấu điểm).",
        ha="center", va="center", fontsize=10.6, color=HEX_NAVY,
        bbox=dict(boxstyle="round,pad=0.65", facecolor="#F0FDFA", edgecolor=HEX_TEAL, linewidth=1.4),
    )
    fig.savefig(os.path.join(SLIDE_CHARTS, "s10_cm_top5.png"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # 5. S15: 1×2 lưới nhiệt lớn SVR RBF (Gốc 32D, ε = 0.1)
    dl = pickle.load(open(os.path.join(DATA_PROC, "stage1_splits", "data_locked.pkl"), "rb"))
    oof_p = pickle.load(open(os.path.join(DATA_PROC, "stage4_regression", "oof_targets.pkl"), "rb"))
    X_tr4 = dl["splits"]["4_1"]["X_train_raw"]
    y_tr4 = np.asarray(oof_p["4:1"]["y_prob_tr"], dtype=float)
    Cs = [0.1, 1.0, 10.0, 100.0]
    gammas = [0.001, 0.01, "scale", 0.1]
    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=2006)
    cv_mat = np.zeros((len(Cs), len(gammas)))
    gap_mat = np.zeros((len(Cs), len(gammas)))
    fold_data = []
    for tri, vai in rkf.split(X_tr4):
        pre = build_preprocessor(scale_binary=False)
        Xtr_s = pre.fit_transform(X_tr4.iloc[tri])
        Xva_s = pre.transform(X_tr4.iloc[vai])
        fold_data.append((Xtr_s, Xva_s, y_tr4[tri], y_tr4[vai]))
    for ci, C in enumerate(Cs):
        for gi, g in enumerate(gammas):
            va_scores, tr_scores = [], []
            for Xtr_s, Xva_s, yt, yv in fold_data:
                m = SVR(kernel="rbf", C=C, gamma=g, epsilon=0.1, max_iter=100000).fit(Xtr_s, yt)
                va_scores.append(root_mean_squared_error(yv, m.predict(Xva_s)))
                tr_scores.append(root_mean_squared_error(yt, m.predict(Xtr_s)))
            cvm, trm = float(np.mean(va_scores)), float(np.mean(tr_scores))
            cv_mat[ci, gi] = cvm
            gap_mat[ci, gi] = cvm - trm

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.6, 5.2), gridspec_kw={"wspace": 0.30})
    g_lbls = [str(g) for g in gammas]
    sns.heatmap(cv_mat, annot=True, fmt=".3f", cmap="YlGnBu_r", linewidths=0.8,
                xticklabels=g_lbls, yticklabels=Cs, annot_kws={"size": 13.0, "fontweight": "bold"}, ax=axL)
    axL.set_title("CV RMSE — SVR RBF (32D, ε = 0.1)", fontsize=12.2, fontweight="bold", color=HEX_NAVY, pad=8)
    axL.set_xlabel("Hệ số gamma (γ)", fontsize=11.0, fontweight="bold")
    axL.set_ylabel("Hệ số phạt C", fontsize=11.0, fontweight="bold")
    axL.tick_params(labelsize=10.5)

    sns.heatmap(gap_mat, annot=True, fmt=".3f", cmap="YlOrRd", linewidths=0.8,
                xticklabels=g_lbls, yticklabels=Cs, annot_kws={"size": 13.0, "fontweight": "bold"}, ax=axR)
    axR.set_title("Chênh lệch CV − Train RMSE (32D)", fontsize=12.2, fontweight="bold", color=HEX_NAVY, pad=8)
    axR.set_xlabel("Hệ số gamma (γ)", fontsize=11.0, fontweight="bold")
    axR.set_ylabel("Hệ số phạt C", fontsize=11.0, fontweight="bold")
    axR.tick_params(labelsize=10.5)
    fig.savefig(os.path.join(SLIDE_CHARTS, "s15_svr_heatmap.png"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # 6. S22: 1×2 lớn Thực tế vs Dự đoán & Phần dư SVR Tuyến tính 32D
    sv_pkl = pickle.load(open(os.path.join(DATA_PROC, "stage4_regression", "svr_reg_results.pkl"), "rb"))
    p_sl = sv_pkl["predictions_main"][("SVR Linear", "4:1", "raw")]
    yt = np.asarray(p_sl["y_true"])
    yp = np.asarray(p_sl["y_pred"])
    yc = np.asarray(p_sl["y_cls_true"])
    res = yp - yt
    err_df = rcsv("muc_2_4c_tong_hop_hoi_quy/bang_07_top_ca_sai_so_lon_nhat.csv")
    e1 = err_df[err_df["Chi_So_Python"] == 278].iloc[0]
    e2 = err_df[err_df["Chi_So_Python"] == 231].iloc[0]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.8, 5.2), gridspec_kw={"wspace": 0.25})
    for cid, col_c, lab in [(0, HEX_TEAL, "Mã 0 (Đối chứng)"), (1, HEX_RED, "Mã 1 (Có sỏi)")]:
        m = yc == cid
        axL.scatter(yt[m], yp[m], c=col_c, s=62, alpha=0.86, edgecolors="white", linewidths=0.5, label=lab)
        axR.scatter(yp[m], res[m], c=col_c, s=62, alpha=0.86, edgecolors="white", linewidths=0.5, label=lab)
    axL.plot([0, 1], [0, 1], color=HEX_NAVY, linestyle="--", linewidth=1.7, label="Lý tưởng y = ŷ")
    axL.axhline(1.0, color="#94A3B8", linestyle=":", linewidth=1.1)
    axL.annotate("Chỉ số 278\n(AST=195)", xy=(e1["p_Logistic_Refit_Test"], e1["Y_DuDoan_SVR_Lin"]),
                 xytext=(0.14, 0.78), arrowprops=dict(arrowstyle="->", color=HEX_RED, lw=1.2), fontsize=9.0, fontweight="bold", color=HEX_RED)
    axL.annotate("Chỉ số 231\n(CRP=36.1)", xy=(e2["p_Logistic_Refit_Test"], e2["Y_DuDoan_SVR_Lin"]),
                 xytext=(0.48, 1.38), arrowprops=dict(arrowstyle="->", color=HEX_NAVY, lw=1.2), fontsize=9.0, fontweight="bold", color=HEX_NAVY)
    axL.set_xlabel("Điểm phân loại Logistic refit (p_test)", fontsize=10.8, fontweight="bold")
    axL.set_ylabel("Giá trị dự đoán (ŷ)", fontsize=11.0, fontweight="bold")
    axL.set_title("SVR Tuyến tính (32D): Thực tế vs. Dự đoán", fontsize=12.0, fontweight="bold", color=HEX_NAVY, pad=8)
    axL.legend(fontsize=9.4, loc="lower right", frameon=True)
    axL.tick_params(labelsize=10.2)
    axL.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    axR.axhline(0.0, color=HEX_NAVY, linestyle="--", linewidth=1.5)
    axR.axhline(0.20, color=HEX_AMBER, linestyle=":", linewidth=1.2, label="Biên ±0.20")
    axR.axhline(-0.20, color=HEX_AMBER, linestyle=":", linewidth=1.2)
    axR.annotate(f"Chỉ số 278\n({e1['Phan_Du_SVR_Lin']:+.3f})", xy=(e1["Y_DuDoan_SVR_Lin"], e1["Phan_Du_SVR_Lin"]),
                 xytext=(0.68, 0.45), arrowprops=dict(arrowstyle="->", color=HEX_RED, lw=1.2), fontsize=9.0, fontweight="bold", color=HEX_RED)
    axR.set_xlabel("Giá trị dự đoán (ŷ)", fontsize=11.0, fontweight="bold")
    axR.set_ylabel("Phần dư e = ŷ − y", fontsize=11.0, fontweight="bold")
    axR.set_title("Phân bố phần dư theo giá trị dự đoán", fontsize=12.0, fontweight="bold", color=HEX_NAVY, pad=8)
    axR.legend(fontsize=9.4, loc="lower left", frameon=True)
    axR.tick_params(labelsize=10.2)
    axR.grid(linestyle=":", alpha=0.5)
    sns.despine(ax=axR)
    fig.savefig(os.path.join(SLIDE_CHARTS, "s22_residuals.png"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # 7. Cắt lề trắng thừa các PNG tái sử dụng
    reuse_map = {
        "s07_gnb.png": "muc_2_4b_phan_loai_nb_logistic/01_gnb_var_smoothing_va_yeojohnson_4_1.png",
        "s08_svm2d.png": "muc_2_4c_phan_loai_svm/03_svm_ranh_gioi_quyet_dinh_KPCA2D_4_1.png",
        "s11_oof.png": "muc_2_4c_tao_dau_ra_oof/01_oof_target_phan_bo_train_vs_test_4_1.png",
        "s12_bio.png": "muc_2_4c_tao_dau_ra_oof/02_oof_target_tuong_quan_sinh_hoc_4_1.png",
        "s13_knn_ov.png": "muc_2_4c_hoi_quy_knn/02_knn_reg_qua_khop_K1_vs_Ktoi_uu_3_ty_le.png",
        "s14_knn_avp.png": "muc_2_4c_hoi_quy_knn/03_knn_reg_actual_vs_pred_4_1.png",
        "s16_svr_eps.png": "muc_2_4c_hoi_quy_svr/02_svr_epsilon_NSV_va_vuot_bien_01_4_1.png",
        "s17_svr_32_pca.png": "muc_2_4c_hoi_quy_svr/03_svr_so_sanh_32D_vs_PCA11D_3_ty_le.png",
        "s19_ncv_reg.png": "muc_2_4c_tong_hop_hoi_quy/01_tong_hop_R2_RMSE_va_NestedCV_2_4c.png",
        "s20_logit_kpca.png": "muc_2_4c_tong_hop_hoi_quy/02_doi_chieu_prob_vs_logit_va_kpca11.png",
        "s23_rt_auc.png": "muc_2_4c_tong_hop_hoi_quy/04_tuong_quan_phan_du_va_kiem_chung_nguoc_4_1.png",
        "s25_pca_pp.png": "muc_2_2_giam_chieu_pca_kpca/02_pca_pairplot_5_thanh_phan_4_1.png",
        "s25_kpca_pp.png": "muc_2_2_giam_chieu_pca_kpca/06_kpca_pairplot_5_thanh_phan_4_1.png",
    }
    for dst_name, rel_src in reuse_map.items():
        trim_white(os.path.join(OUT_TAB, rel_src), os.path.join(SLIDE_CHARTS, dst_name), pad=10)
    print(f"[OK] Generated 6 custom slide charts + 13 trimmed charts in {SLIDE_CHARTS}")


def load_data():
    return {
        "scale_chk": rcsv("muc_2_1_tien_xu_ly/bang_04_kiem_chung_chuan_hoa_3_ty_le.csv"),
        "pca_sum": rcsv("muc_2_2_giam_chieu_pca_kpca/bang_01_tong_hop_pca_va_do_nhay_32scale.csv"),
        "kpca_ker": rcsv("muc_2_2_giam_chieu_pca_kpca/bang_05_so_sanh_nhan_kernel_pca.csv"),
        "km_eval": rcsv("muc_2_3_phan_cum_kmeans/bang_02_danh_gia_kmeans_k2_doi_chieu_nhan.csv"),
        "cls15": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv"),
        "cls_ncv": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_03_nested_cv_5x5.csv"),
        "cls_stat": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_04_kiem_dinh_bootstrap_va_mcnemar.csv"),
        "cls_3sp": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_08_doi_chieu_3_ty_le_va_nested_cv_32D.csv"),
        "cls_folds": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_07_nhat_ky_outer_fold_nested_cv_phan_loai.csv"),
        "nblr_ext": rcsv("muc_2_4b_phan_loai_nb_logistic/bang_04_khao_sat_YeoJohnson_va_Unreg_Logistic.csv"),
        "sig_chk": rcsv("muc_2_2_giam_chieu_pca_kpca/bang_07_kiem_chung_pho_kernel_sigmoid.csv"),
        "oof_sum": rcsv("muc_2_4c_tao_dau_ra_oof/bang_01_kiem_toan_dau_ra_oof_logistic_3_ty_le.csv"),
        "oof_bio": rcsv("muc_2_4c_tao_dau_ra_oof/bang_02_tuong_quan_dau_ra_oof_voi_dac_trung_sinh_hoc.csv"),
        "knn6": rcsv("muc_2_4c_hoi_quy_knn/bang_02_ket_qua_KNN_Regression_6_kich_ban_chinh.csv"),
        "svr12": rcsv("muc_2_4c_hoi_quy_svr/bang_01_ket_qua_SVR_12_kich_ban_chinh.csv"),
        "dummy_reg": rcsv("muc_2_4c_hoi_quy_svr/bang_02_doi_chung_Dummy_Regressor.csv"),
        "svr_conv": rcsv("muc_2_4c_hoi_quy_svr/bang_04_kiem_toan_hoi_tu_SVR.csv"),
        "reg18": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_01_tong_hop_18_cau_hinh_hoi_quy.csv"),
        "reg6": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv"),
        "reg_ncv": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_03_nested_cv_5x5_hoi_quy.csv"),
        "reg_boot": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_04_kiem_dinh_bootstrap_6_cap_hoi_quy.csv"),
        "reg_aux": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_05_doi_chieu_thang_prob_vs_logit_va_kpca11.csv"),
        "res_corr": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_06_phan_tich_phan_du_va_tuong_quan_dau_vao.csv"),
        "res_top": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_07_top_ca_sai_so_lon_nhat.csv"),
        "reg_278": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_08_do_nhay_bo_dong_278_4_1.csv"),
        "reg_folds": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_09_nhat_ky_outer_fold_nested_cv_hoi_quy_goiB.csv"),
    }


def build_slides(d):
    pca_sum = d["pca_sum"]
    p11_col = "PC_11_Cum_HoiQuy (%)" if "PC_11_Cum_HoiQuy (%)" in pca_sum.columns else "PC_11_Cum_ChoCK (%)"
    p41 = pca_sum[pca_sum["Ty_Le"] == "4:1"].iloc[0]
    kp_cos41 = d["kpca_ker"][(d["kpca_ker"]["Ty_Le"] == "4:1") & (d["kpca_ker"]["Ma_Nhan"] == "cosine")].iloc[0]
    km_a = d["km_eval"].iloc[0]
    cls15, cls_ncv, cls_stat, cls_3sp, cls_folds = d["cls15"], d["cls_ncv"], d["cls_stat"], d["cls_3sp"], d["cls_folds"]
    reg6, reg18, reg_ncv, reg_boot, reg_aux = d["reg6"], d["reg18"], d["reg_ncv"], d["reg_boot"], d["reg_aux"]
    oof_sum, oof_bio, knn6, svr12, dummy_reg = d["oof_sum"], d["oof_bio"], d["knn6"], d["svr12"], d["dummy_reg"]
    res_corr, res_top, reg_278, reg_folds = d["res_corr"], d["res_top"], d["reg_278"], d["reg_folds"]
    sig0, sig1 = d["sig_chk"].iloc[0], d["sig_chk"].iloc[1]
    conv = d["svr_conv"].iloc[0]
    n_outer_tot = len(reg_folds)
    n_outer_conv = int((reg_folds["Outer_Fit_Status"] == 0).sum())
    mc_lin_rbf = cls_stat[cls_stat["Cap_So_Sanh"].str.contains("SVM Linear vs SVM RBF")].iloc[0]
    mc_rbf_kp = cls_stat[cls_stat["Cap_So_Sanh"].str.contains("Kernel PCA vs PCA")].iloc[0]
    n_mc_sig = int((cls_stat["McNemar_p_Holm"] < 0.05).sum())
    cls_n_pca10 = int((cls_folds[cls_folds["Khong_Gian"] == "pca"]["So_Chieu_Chon"] == 10).sum())
    cls_n_pca_tot = int((cls_folds["Khong_Gian"] == "pca").sum())
    gnb_cos_n = int((cls_folds[(cls_folds["Mo_Hinh"] == "GaussianNB") & (cls_folds["Khong_Gian"] == "kpca")]["KPCA_Kernel_Chon"] == "cosine").sum())

    def g_c15(m, sp):
        return cls15[(cls15["Mo_Hinh"] == m) & (cls15["Khong_Gian"] == sp)].iloc[0]

    def g_cncv(m, sp):
        return cls_ncv[(cls_ncv["Mo_Hinh"] == m) & (cls_ncv["Khong_Gian"] == sp)].iloc[0]

    def g_r6(m, sp):
        return reg6[(reg6["Mo_Hinh"] == m) & (reg6["Khong_Gian"] == sp)].iloc[0]

    def g_r18(m, sp, ratio):
        return reg18[(reg18["Mo_Hinh"] == m) & (reg18["Khong_Gian"] == sp) & (reg18["Ty_Le"] == ratio)].iloc[0]

    def g_rncv(m, sp):
        return reg_ncv[(reg_ncv["Mo_Hinh"] == m) & (reg_ncv["Khong_Gian"] == sp)].iloc[0]

    def g_s12(m, sp, ratio):
        return svr12[(svr12["Mo_Hinh"] == m) & (svr12["Khong_Gian"] == sp) & (svr12["Ty_Le"] == ratio)].iloc[0]

    def g_k6(sp, ratio):
        return knn6[(knn6["Khong_Gian"] == sp) & (knn6["Ty_Le"] == ratio)].iloc[0]

    def g_aux(m, sp, scale, ratio="4:1"):
        return reg_aux[(reg_aux["Mo_Hinh"] == m) & (reg_aux["Khong_Gian"] == sp)
                       & (reg_aux["Thang_Muc_Tieu"] == scale) & (reg_aux["Ty_Le"] == ratio)].iloc[0]

    def g_oof(ratio):
        return oof_sum[oof_sum["Ty_Le"] == ratio].iloc[0]

    oof41, oof73, oof64 = g_oof("4:1"), g_oof("7:3"), g_oof("6:4")
    r_knn_raw, r_svl_raw, r_svr_raw = g_r6("K-NN Reg", "raw"), g_r6("SVR Linear", "raw"), g_r6("SVR RBF", "raw")
    s12_lin_raw, s12_rbf_raw = g_s12("SVR Linear", "raw", "4:1"), g_s12("SVR RBF", "raw", "4:1")
    gnb_raw, gnb_kpca = g_c15("GaussianNB", "raw"), g_c15("GaussianNB", "kpca")
    gnb_yj = d["nblr_ext"].iloc[0]
    dum41 = dummy_reg[(dummy_reg["Ty_Le"] == "4:1") & (dummy_reg["Thang_Muc_Tieu"] == "prob")].iloc[0]
    top1_err = res_top[res_top["Chi_So_Python"] == 278].iloc[0]
    top2_err = res_top[res_top["Chi_So_Python"] == 231].iloc[0]
    bio1, bio2, bio3 = oof_bio.iloc[0], oof_bio.iloc[1], oof_bio.iloc[2]
    rc1, rc2 = res_corr.iloc[0], res_corr.iloc[1]
    src_mib = get_src_mib()

    def g_s278(n_val, model_substr):
        return reg_278[(reg_278["N"] == n_val) & (reg_278["Mo_Hinh"].str.contains(model_substr))].iloc[0]

    def fmt_oob_s(v):
        return "N/A" if (pd.isna(v) or str(v).strip() in ("", "N/A", "nan")) else str(int(float(v)))

    members = [
        ("Phạm Ngọc Huân", "MSV: 24002015 · Trưởng nhóm · Đại diện nộp bài", "navy"),
        ("Nguyễn Tuấn Khôi", "MSV: 24002031 · Thành viên thực hiện", "teal"),
        ("Lê Phú Bình", "MSV: 24001978 · Thành viên thực hiện", "blue"),
    ]

    boot_concl = [
        "SVR Tuyến tính hơn rõ", "Chưa tách biệt rõ (chứa 0)", "Chưa tách biệt (B=100k cũng chứa 0)",
        "Chưa tách biệt rõ (chứa 0)", "32D hơn PCA 11D rõ", "Chưa thấy khác biệt rõ",
    ]
    boot_rows = []
    for i, r in reg_boot.iterrows():
        lbl = str(r["Cap_So_Sanh"]).replace("SVR Linear", "SVR Tuyến tính").replace("Gốc 32D", "32D")
        boot_rows.append([
            lbl, fnum_s(r["Delta_R2_Mean"], 4), fmt_ci_vn(r["Delta_R2_CI95"]),
            fnum_s(r["Delta_RMSE_Mean"], 4), fmt_ci_vn(r["Delta_RMSE_CI95"]), boot_concl[i],
        ])

    sens_rows = []
    for ratio in ["7:3", "6:4"]:
        for m in ["K-NN Reg", "SVR Linear", "SVR RBF"]:
            for sp in ["raw", "pca11"]:
                rr = g_r18(m, sp, ratio)
                sens_rows.append([
                    fmt_model_reg(m), fmt_space_reg(sp), ratio, fmt_hp_vn(rr["Sieu_Tham_So_CV"]),
                    fnum_s(rr["Test_R2"], 4), fnum(rr["Test_RMSE"], 4), fnum(rr["Spearman_Rho"], 4),
                    fmt_oob_s(rr["OOB_Count"]), fnum_s(rr["Clipped_R2"], 4), fnum(rr["RT_ROC_AUC"], 4),
                ])

    cls_3sp_rows = [
        [fmt_model_cls(r["Mo_Hinh"]),
         f"{fpct(r['Acc_4_1 (%)'],2)} / {fnum(r['AUC_4_1'])}",
         f"{fpct(r['Acc_7_3 (%)'],2)} / {fnum(r['AUC_7_3'])}",
         f"{fpct(r['Acc_6_4 (%)'],2)} / {fnum(r['AUC_6_4'])}",
         f"{fpct(r['NestedCV_Acc_Mean (%)'],2)} ± {fnum(r['NestedCV_Acc_Std (%)'],2)}%",
         f"{fnum(r['NestedCV_AUC_Mean'])} ± {fnum(r['NestedCV_AUC_Std'])}"]
        for _, r in cls_3sp.iterrows()
    ]

    slides = [
        # 01. Cover
        {
            "kind": "hero",
            "kicker": "Báo cáo Bài tập lớn · Nhóm 20 · Đề tài Mục 2",
            "title": "Phân loại tình trạng\nsỏi túi mật",
            "subtitle": "32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone (319 bản ghi cắt ngang) · Mục 2.1 – 2.4(c)",
            "members": members,
            "footer_note": "",
        },
        # 02. Team
        {
            "kind": "team",
            "section": "Tổ chức thực hiện",
            "speaker": "Cả nhóm",
            "title": "Phân công nhiệm vụ theo 4 giai đoạn thực hiện",
            "footer": "Phân công 3 thành viên",
            "num": "02 / 26",
            "cards": [
                ("Phạm Ngọc Huân", "MSV: 24002015 · Trưởng nhóm", "navy", [
                    ("Mục 2.1 Tiền xử lý:", "Kiểm toán Strict OOXML, SHA-256, lọc 39 → 32 biến ngoài siêu âm, khóa 3 tỷ lệ."),
                    ("Bộ nạp dùng chung:", "Pipeline chuẩn hóa Z-score 27 biến số thống nhất cho mọi mô hình."),
                    ("Mục 2.4(a) & 2.4(c):", "Phân loại K-NN (9 kịch bản) và K-NN Regression (32D vs. PCA 11D)."),
                    ("Hoàn thiện bài nộp:", "Báo cáo PDF/XeLaTeX, bộ 26 Slide, README và đại diện nộp phần 01."),
                ]),
                ("Nguyễn Tuấn Khôi", "MSV: 24002031 · Thành viên", "teal", [
                    ("Mục 2.2 & 2.3:", "PCA/SparsePCA (10D/11D) và K-Means ẩn nhãn (k = 1..8, thêm nhánh 31D)."),
                    ("Mục 2.4(a) Phân loại:", "Gaussian Naïve Bayes (Yeo-Johnson, KPCA) và Hồi quy Logistic L2."),
                    ("Mục 2.4(c) Gói B:", "Điểm phân loại OOF Logistic lồng 2 cấp (chọn C kín trong 25 inner folds)."),
                    ("Tổng hợp & Kiểm định:", "45 cấu hình phân loại, 18 hồi quy, McNemar/Holm, Bootstrap & độ nhạy 278."),
                ]),
                ("Lê Phú Bình", "MSV: 24001978 · Thành viên", "blue", [
                    ("Mục 2.2 Kernel PCA:", "4 cấu hình / 3 họ nhân PSD tại 10D, kiểm chứng phổ sigmoid & so sánh PCA."),
                    ("Mục 2.4(a) SVM:", "SVM Tuyến tính & RBF (18 kịch bản), minh họa 2D & DummyClassifier."),
                    ("Mục 2.4(c) SVR:", "SVR Tuyến tính & RBF trên 32D vs. PCA 11D kèm DummyRegressor."),
                    ("Kiểm toán chuyên sâu:", "Ống ε, số véc-tơ hỗ trợ, kiểm toán hội tụ 100k lặp & cắt ngưỡng [0, 1]."),
                ]),
            ],
            "stages": [
                ("Giai đoạn 1 · Tiền xử lý", "Huân", "Strict OOXML · 32 biến · 3 tỷ lệ", "navy"),
                ("Giai đoạn 2 · Giảm chiều & Cụm", "Khôi & Bình", "PCA 10D/11D · KPCA · K-Means", "teal"),
                ("Giai đoạn 3 · Phân loại 2.4(a–b)", "Cả nhóm", "4 họ mô hình · 45 cấu hình", "blue"),
                ("Giai đoạn 4 · Hồi quy 2.4(c)", "Cả nhóm", "Gói B OOF · K-NN Reg · SVR", "gold"),
            ],
        },
        # 03. Overview & Label Disclosure
        {
            "kind": "overview",
            "section": "Chương 1 · Đặt vấn đề và mâu thuẫn nhãn gốc",
            "speaker": "Phạm Ngọc Huân",
            "title": "Dữ liệu cắt ngang UCI Gallstone, quy ước nhãn và giao thức Gói B",
            "footer": "Bài toán, quy ước nhãn & Gói B",
            "num": "03 / 26",
            "cols": [
                ("01  Dữ liệu cắt ngang (39 → 32 cột)", "navy", [
                    ("319 bản ghi (web UCI ghi 320):", "161 dòng Mã 0 (50.5%), 158 dòng Mã 1 (49.5%), xếp liên tiếp."),
                    ("Loại 6 cột theo vai trò:", "HFA (siêu âm), BMI/GFR (dẫn xuất), Comorbidity, Obesity, LM."),
                    ("Phạm vi học thuật:", "Không dự báo tương lai, không thay thế siêu âm chẩn đoán."),
                ]),
                ("02  Công khai mâu thuẫn nhãn gốc", "red", [
                    ("Quy ước giữ nguyên (Methods):", "Mã 1 = có sỏi (90 nữ + 68 nam = 158); Mã 0 = đối chứng (161)."),
                    ("Mâu thuẫn tài liệu:", "Cùng đoạn Methods ghi tổng 161; Abstract/UCI/PLOS ghi 0 = có sỏi."),
                    ("Cách xử lý minh bạch:", "Không đảo dữ liệu thô; kèm bảng hoán đổi lớp dương ở Slide 11."),
                ]),
                ("03  Giao thức chống rò rỉ (Gói B)", "teal", [
                    ("3 tỷ lệ lồng nhau (seed 2006):", "4:1 ⊂ 7:3 ⊂ 6:4 (độ nhạy kích thước mẫu, không độc lập)."),
                    ("Pipeline khép kín:", "Z-score chỉ trên 27 biến số; giữ 5 cờ nhị phân 0/1."),
                    ("Gói B lồng 2 cấp (2.4c):", "Chọn C kín trong từng fold tạo OOF và trong cả 25 fold inner."),
                ]),
            ],
            "pipeline_title": "Quy trình thực nghiệm 4 giai đoạn (thu thập 2022–2023 · Esen et al. 2024 · UCI 2025)",
            "pipeline": [
                ("01 · Tiền xử lý", "Huân", "navy", [
                    "Kiểm toán 39 → 32 cột",
                    "SHA-256 khóa ngay khi nạp",
                    "Gắn cờ MM, Trig, HDL, CRP=0",
                ]),
                ("02 · Giảm chiều & Cụm", "Khôi & Bình", "teal", [
                    "PCA 10D/11D & SparsePCA",
                    "4 cấu hình / 3 họ nhân PSD",
                    "K-Means k = 1..8 & 31D",
                ]),
                ("03 · Phân loại 2.4(a–b)", "Cả nhóm", "blue", [
                    "4 họ · 45 cấu hình chính",
                    "So sánh 3 tỷ lệ lồng nhau",
                    "McNemar + Holm & đổi lớp",
                ]),
                ("04 · Hồi quy Gói B", "Cả nhóm", "gold", [
                    "25 tập OOF Logistic lồng kín",
                    "K-NN Reg & SVR (100k lặp)",
                    "Bootstrap 100k & dòng 278",
                ]),
            ],
        },
        # 04. Mục 2.1
        {
            "kind": "top_table_bottom_chart",
            "section": "Mục 2.1 · Tiền xử lý và khám phá dữ liệu",
            "speaker": "Phạm Ngọc Huân",
            "title": "Chuẩn hóa Z-score khép kín trên tập huấn luyện và thống kê mô tả",
            "footer": "Mục 2.1: Chuẩn hóa & EDA",
            "num": "04 / 26",
            "callout_title": "Điểm kiểm toán chính",
            "callout_items": [
                ("1. Chỉ chuẩn hóa 27 số:", "Giữ 5 cờ nhị phân; trung bình HL cỡ 10⁻¹⁵."),
                ("2. Fisher chính xác:", "Mỡ máu cao (0/161 vs 8/158) cho p = 0.00330."),
                ("3. Cực trị gắn cờ:", "MM 4.7, Trig 1.39, HDL 273; CRP=0 (94 vs 31)."),
            ],
            "headers": ["Tỷ lệ chia", "Mẫu (HL / KĐ)", "Max |TB| (HL)", "TB |TB| (KĐ)", "Mỡ máu (HL/KĐ)"],
            "col_widths": [1.02, 1.32, 1.36, 1.06, 1.15],
            "rows": [
                [str(r["Ty_Le"]), f"{int(r['Train_N'])} / {int(r['Val_N'])}",
                 fmt_sci_plain(r["Train_MaxAbsMean_27num"], 1), fnum(r["Val_MeanAbsMean_27num"], 4),
                 str(r["Hyperlipidemia_Train_Val"])]
                for _, r in d["scale_chk"].iterrows()
            ],
            "fig": "s04_corr_top15.png",
            "fig_cap": "AUC đơn biến mô tả toàn mẫu: CRP = 0.791, Vitamin D thô = 0.281 (đảo chiều = 0.719), AST = 0.667",
        },
        # 05. Mục 2.2
        {
            "kind": "kpi4_chart_banner",
            "section": "Mục 2.2 · Giảm chiều tuyến tính và phi tuyến",
            "speaker": "Lê Phú Bình",
            "title": "PCA 10D/11D và 4 cấu hình Kernel PCA (3 họ nhân PSD)",
            "footer": "Mục 2.2: Giảm chiều dữ liệu",
            "num": "05 / 26",
            "kpis": [
                ("85.70%", "PCA 10D (Euclid · Phân loại)", "navy"),
                (fpct(p41[p11_col]), "PCA 11D (1/3 chiều · Hồi quy)", "teal"),
                (fpct(kp_cos41["EVR_10D (%)"]), "KPCA Cosine 10D (không gian nhân)", "blue"),
                ("0.0486", "Fisher RBF (γ = 0.01)", "amber"),
            ],
            "fig": "s05_dim_reduction.png",
            "banner_prefix": "Kiểm chứng:",
            "banner": f"Sigmoid bị loại do không PSD: (γ=0.01, coef0=0) trị âm {fpct(sig0['Ty_Le_Am_Tren_Duong (%)'])}; mặc định {fpct(sig1['Ty_Le_Am_Tren_Duong (%)'])}. Xem lưới cặp 5 thành phần ở Slide 25.",
        },
        # 06. Mục 2.3
        {
            "kind": "kpi4_chart_banner",
            "section": "Mục 2.3 · Phân cụm không giám sát",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "K-Means (k = 2) phản ánh giới/thể hình, mức đồng thuận nhãn thấp",
            "footer": "Mục 2.3: Phân cụm K-Means",
            "num": "06 / 26",
            "kpis": [
                ("k = 2", "Elbow k = 1..8 · Sil. 2..8", "teal"),
                (fnum(km_a["Silhouette_NoiTai"]), "Silhouette 32D (còn chồng lấn)", "navy"),
                (fnum(km_a["ARI_vs_Gender"]), "ARI với Giới (31D bỏ: 0.7102)", "blue"),
                (fnum(km_a["ARI_vs_NhanThat"]), "ARI với mã sỏi (31D: 0.0267)", "red"),
            ],
            "fig": "s06_kmeans.png",
            "banner_prefix": "Nhận xét:",
            "banner": "Cụm 0 gồm 96.2% nam, Cụm 1 gồm 93.8% nữ. Bỏ riêng Gender vẫn giữ ARI với giới = 0.7102 do thể hình áp đảo; ổn định ARI = 1.0 đo thay đổi khởi tạo trên cùng mẫu.",
        },
        # 07. K-NN & GaussianNB
        {
            "kind": "hero_top_3cards",
            "section": "Mục 2.4(a) · Mô hình Nhóm 1 (K-NN & Gaussian Naïve Bayes)",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Gaussian Naïve Bayes tăng rõ nhờ Yeo-Johnson & KPCA Cosine",
            "footer": "Mục 2.4(a): K-NN & GaussianNB",
            "num": "07 / 26",
            "fig": "s07_gnb.png",
            "cards": [
                ("K-NN (Huân · 9 kịch bản)", "navy",
                 "Tại 4:1, K = 14 trên 32D đạt 71.88% (AUC 0.8047). Train Acc 100% ở trọng số k/c do khoảng cách 0 tới chính mình → đánh giá theo CV."),
                ("Yeo-Johnson & xấp xỉ nhị phân", "blue",
                 f"GaussianNB xấp xỉ 5 cờ 0/1 bằng Gaussian (làm mượt ổn định phương sai). Khử lệch 6 XN nâng AUC từ {fnum(gnb_raw['ROC_AUC'])} → {fnum(gnb_yj['Val_ROC_AUC'])}."),
                ("Bứt phá trên KPCA Cosine 10D", "teal",
                 f"Tại 4:1 đạt AUC = {fnum(gnb_kpca['ROC_AUC'])} (Acc {fpct(gnb_kpca['Val_Acc (%)'])}). Nested CV 5×5 đạt {fnum(g_cncv('GaussianNB','kpca')['NestedCV_AUC_Mean'])} (chọn Cosine 5/5 fold)."),
            ],
        },
        # 08. Logistic L2 & SVM
        {
            "kind": "hero_top_3cards",
            "section": "Mục 2.4(a) · Mô hình Nhóm 2 & 3 (Logistic L2 & SVM)",
            "speaker": "Lê Phú Bình",
            "title": "Logistic L2 và SVM tạo biên mượt; minh họa ranh giới 2D trên KPC1–KPC2",
            "footer": "Mục 2.4(a): Logistic L2 & SVM",
            "num": "08 / 26",
            "fig": "s08_svm2d.png",
            "cards": [
                ("Hồi quy Logistic L2 (Khôi)", "teal",
                 "4:1 đạt 81.25% (AUC 0.8818, C* = 5). Trên cùng 4:1, bỏ phạt (C = ∞) làm ||w||₂ tăng 6.77 → 15.20 (AUC giảm còn 0.8574)."),
                ("SVM Tuyến tính & RBF (Bình)", "blue",
                 "Hình trên là minh họa 2D huấn luyện riêng trên KPC1–KPC2. Mô hình đầy đủ 32D đạt 89.06% (AUC 0.9307); KPCA 10D đạt 0.9072."),
                ("Mốc đối chứng DummyClassifier", "navy",
                 "Đoán lớp đa số đạt 50.00% (4:1, 7:3) và 50.78% (6:4), AUC = 0.5000. Mọi họ mô hình đều vượt xa đường nền."),
            ],
        },
        # 09. NEW: 3-split nested vs Nested CV on 32D
        {
            "kind": "booktabs_3cards",
            "section": "Mục 2.4(b) · Đối chiếu 3 tỷ lệ lồng nhau (Gốc 32D)",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "So sánh đủ 3 tỷ lệ chia (4:1 ⊂ 7:3 ⊂ 6:4) và Nested CV 5×5 trên 32D",
            "footer": "Phân loại 32D qua 3 tỷ lệ & Nested CV",
            "num": "09 / 26",
            "headers": ["Mô hình (32D)", "4:1 Acc / AUC", "7:3 Acc / AUC", "6:4 Acc / AUC", "Nested CV Acc", "Nested CV AUC"],
            "col_widths": [1.80, 1.38, 1.38, 1.38, 1.48, 1.56],
            "rows": cls_3sp_rows,
            "highlight_rows": [2, 3, 4],
            "cards": [
                ("Thứ hạng phụ thuộc cách chia", "navy",
                 "4:1: SVM RBF dẫn đầu (57/64 đúng, AUC 0.9307). 7:3: Logistic dẫn AUC (0.9180). Nested CV 5×5: SVM Tuyến tính cao nhất (0.8910)."),
                ("Độ lệch chuẩn thấp nhất", "teal",
                 "Logistic L2 đạt AUC Nested CV 0.8854 với độ lệch chuẩn nhỏ nhất (±0.0320) → được chọn làm nguồn điểm phân loại Mục 2.4(c)."),
                ("Lưu ý 3 tập lồng nhau", "amber",
                 "Toàn bộ 64 mẫu 4:1 nằm trong 96 mẫu 7:3 và 128 mẫu 6:4 — dùng quét độ nhạy kích thước mẫu, không phải 3 kiểm định độc lập."),
            ],
        },
        # 10. Dim-reduction contrast & McNemar+Holm
        {
            "kind": "booktabs_3cards",
            "section": "Mục 2.4(b) · Ảnh hưởng giảm chiều & Kiểm định thống kê",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Tác động trái chiều của giảm chiều và kiểm định Exact McNemar + Holm",
            "footer": "Giảm chiều & McNemar + Holm",
            "num": "10 / 26",
            "headers": ["Mô hình (Họ)", "4:1 Acc (32D)", "Nested 32D AUC", "PCA 10D AUC", "KPCA 10D AUC", "KPCA Acc"],
            "col_widths": [1.90, 1.15, 1.55, 1.15, 1.55, 1.00],
            "rows": [
                [fmt_model_cls(m),
                 fpct(g_c15(m, "raw")["Val_Acc (%)"], 2),
                 f"{fnum(g_cncv(m, 'raw')['NestedCV_AUC_Mean'], 4)} ± {fnum(g_cncv(m, 'raw')['NestedCV_AUC_Std'], 3)}",
                 fnum(g_cncv(m, "pca")["NestedCV_AUC_Mean"], 4),
                 f"{fnum(g_cncv(m, 'kpca')['NestedCV_AUC_Mean'], 4)} ± {fnum(g_cncv(m, 'kpca')['NestedCV_AUC_Std'], 3)}",
                 fpct(g_cncv(m, "kpca")["NestedCV_Acc_Mean (%)"], 2)]
                for m in ["SVM Linear", "Logistic", "SVM RBF", "K-NN", "GaussianNB"]
            ],
            "highlight_rows": [0, 1, 4],
            "cards": [
                ("Giảm chiều trái chiều giữa các họ", "teal",
                 "GaussianNB tăng đều: 0.7236 → 0.7653 → 0.7796 (KPCA 4:1: 0.8613). Ngược lại SVM Tuyến tính giảm: 0.8910 → 0.8230 → 0.7899."),
                ("Exact McNemar + Holm (4:1)", "red",
                 f"{n_mc_sig}/6 cặp đạt p Holm < 0.05. SVM Tuyến tính vs RBF: n10={int(mc_lin_rbf['A_Dung_B_Sai_n10'])}, n01={int(mc_lin_rbf['A_Sai_B_Dung_n01'])}, p Holm = {fnum(mc_lin_rbf['McNemar_p_Holm'], 3)} (ΔAUC CI {fmt_ci_vn(mc_lin_rbf['Delta_AUC_CI95'])})."),
                ("Nhật ký outer fold & làm tròn", "navy",
                 f"PCA(0.85) chọn đúng 10D ở {cls_n_pca10}/{cls_n_pca_tot} lượt; NB chọn Cosine {gnb_cos_n}/5. Thống nhất ROUND_HALF_UP (50/64 = 78.13%)."),
            ],
        },
        # 11. Confusion matrices & Swap box
        {
            "kind": "chart_kpi",
            "section": "Mục 2.4(b) · Ma trận nhầm lẫn & Hoán đổi lớp dương",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Ma trận nhầm lẫn 5 nhánh (4:1) và bất biến khi đổi lớp dương",
            "footer": "Ma trận nhầm lẫn & hoán đổi lớp 0/1",
            "num": "11 / 26",
            "fig": "s10_cm_top5.png",
            "fig_cap": "Lớp dương mặc định theo Methods: Mã 1 (32 Mã 0 / 32 Mã 1). Đổi chiều điểm → AUC bất biến.",
            "kpi": "89.06%",
            "kpi_color": "blue",
            "kpi_label": "Cao nhất 4:1: SVM RBF (32D)",
            "kpi_sub": "Mã 1 dương: 27 TP / 30 TN / 2 FP / 5 FN (7 ca lệch / 64).",
            "sub_kpis": [
                ("93.75%", "Đặc hiệu (Mã 1 dương)", "teal"),
                ("84.38%", "Độ nhạy (Mã 1 dương)", "navy"),
            ],
            "panel_title": "Đối chiếu đổi lớp dương & lỗi",
            "bullets": [
                ("Nếu chọn Mã 0 dương (UCI):", "30 TP / 27 TN / 5 FP / 2 FN → Độ nhạy 93.75%, Đặc hiệu 84.38%."),
                ("Chỉ số bất biến (đổi −score):", "Acc = 89.06%, F1-Macro = 0.8904, ROC-AUC = 0.9307, MCC = 0.7847."),
                ("Logistic L2 (32D):", "25 TP / 27 TN (FP = 5, FN = 7), cân bằng nhạy/đặc hiệu."),
                ("Chỉ số 278 (AST = 195):", "Mẫu nhạy nhất tập 4:1 (xem độ nhạy 63 dòng ở Slide 21 & 26)."),
            ],
        },
        # 12. OOF Target design (Gói B)
        {
            "kind": "kpi4_chart_banner",
            "section": "Mục 2.4(c) · Điểm phân loại Logistic OOF (Gói B)",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Xây dựng đích hồi quy bằng điểm Logistic OOF (chọn C kín từng fold)",
            "footer": "Mục 2.4(c): Điểm phân loại OOF (Gói B)",
            "num": "12 / 26",
            "kpis": [
                ("C = 5.0", "Refit toàn Train (cả 3 tỷ lệ)", "navy"),
                (fnum(oof41["OOF_Train_AUC"], 4), "OOF Train AUC (Gói B · 255 mẫu)", "teal"),
                (fnum(oof41["Test_Refit_AUC"], 4), "Test Refit AUC (p_Logistic_Refit_Test)", "blue"),
                (f"p = {fnum(oof41['KS_p_value'], 3)}", f"KS 4:1 (7:3: {fnum(oof73['KS_p_value'], 2)} · 6:4: {fnum(oof64['KS_p_value'], 2)})", "amber"),
            ],
            "fig": "s11_oof.png",
            "banner_prefix": "Gói B:",
            "banner": f"C theo 5 fold OOF (4:1): {str(oof41['C_Theo_5Fold_OOF']).replace('.0','')}. Đích là đầu ra Logistic (không phải thang lâm sàng); KS p > 0.05 chỉ mang tính mô tả.",
        },
        # 13. Descriptive Correlations (non-causal)
        {
            "kind": "hero_top_3cards",
            "section": "Mục 2.4(c) · Tương quan mô tả với đích mới",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Tương quan mô tả giữa đặc trưng và điểm phân loại Logistic OOF",
            "footer": "Tương quan mô tả điểm OOF",
            "num": "13 / 26",
            "fig": "s12_bio.png",
            "cards": [
                (f"Vitamin D (ρ = {fnum_s(bio1['Spearman_vs_OOF_Prob'], 3)})", "navy",
                 "Tương quan âm mạnh nhất với điểm OOF (mô tả, không xác lập tác dụng bảo vệ hay quan hệ nhân quả)."),
                (f"CRP ({fnum_s(bio2['Spearman_vs_OOF_Prob'], 3)}) & TBFR ({fnum_s(bio3['Spearman_vs_OOF_Prob'], 3)})", "red",
                 "Hai đặc trưng tương quan thuận mạnh nhất với điểm do chính mô hình Logistic sử dụng chúng tạo ra."),
                ("Dải Log-odds rộng", "teal",
                 f"Train 4:1 trải rộng {str(oof41['Logit_Tr_MinMax']).replace('-', '−')} làm Sigmoid ép phẳng 2 đầu — giải thích dự đoán SVR vượt biên."),
            ],
        },
        # 14. K-NN Reg overfitting
        {
            "kind": "hero_top_3cards",
            "section": "Mục 2.4(c) · Hồi quy K-NN Regression (Gói B)",
            "speaker": "Phạm Ngọc Huân",
            "title": "K-NN Regression: quá khớp tại K = 1, cải thiện khi chọn K* theo CV",
            "footer": "K-NN Regression: 32D vs. PCA 11D",
            "num": "14 / 26",
            "fig": "s13_knn_ov.png",
            "cards": [
                (f"4:1: Test R² = {fnum_s(r_knn_raw['Test_R2'], 4)}", "teal",
                 f"32D chọn {fmt_hp_vn(r_knn_raw['Sieu_Tham_So_CV'])} (RMSE {fnum(r_knn_raw['Test_RMSE'])}); PCA 11D đạt {fnum_s(g_r6('K-NN Reg','pca11')['Test_R2'], 4)}."),
                ("Sụp đổ tại K = 1 (đồng đều)", "red",
                 f"Tại 6:4 trên PCA 11D, K = 1 rơi xuống R² = {fnum_s(g_k6('pca11','6:4')['K1_Uniform_Test_R2'], 4)}. Chọn K = 11 kéo phục hồi lên {fnum_s(g_k6('pca11','6:4')['Test_R2'], 4)}."),
                ("PCA 11D nhỉnh hơn ở 7:3", "blue",
                 f"Tại 7:3, PCA 11D ({fnum_s(g_k6('pca11','7:3')['Test_R2'], 4)}) vượt nhẹ 32D ({fnum_s(g_k6('raw','7:3')['Test_R2'], 4)}); luôn an toàn trong [0, 1] (OOB = 0)."),
            ],
        },
        # 15. SVR RBF Heatmap & Convergence audit
        {
            "kind": "chart_kpi",
            "section": "Mục 2.4(c) · Hồi quy ε-SVR (1/3)",
            "speaker": "Lê Phú Bình",
            "title": "SVR RBF: bản đồ nhiệt (C, γ) và kiểm toán hội tụ (100000 vòng lặp)",
            "footer": "SVR RBF: Tinh chỉnh & hội tụ",
            "num": "15 / 26",
            "fig": "s15_svr_heatmap.png",
            "fig_cap": "CV RMSE và khoảng chênh CV − Train trên Gốc 32D (ε = 0.1, tỷ lệ chính 4:1, Gói B).",
            "kpi": fnum(r_svr_raw["CV_RMSE_Mean"], 4),
            "kpi_color": "blue",
            "kpi_label": "Thắng CV tại 4:1 Raw: SVR RBF",
            "kpi_sub": f"Tốt hơn K-NN (−{fnum(float(r_knn_raw['CV_RMSE_Mean']) - float(r_svr_raw['CV_RMSE_Mean']), 4)}) và SVR-L ({fnum(r_svl_raw['CV_RMSE_Mean'])}).",
            "sub_kpis": [
                ("C = 100", "γ = 0.001, ε = 0.1", "navy"),
                (fnum_s(r_svr_raw["Test_R2"], 4), "Test R² (4:1 · 32D)", "teal"),
            ],
            "panel_title": "Kiểm toán hội tụ thực tế",
            "bullets": [
                ("12/12 cấu hình chính:", f"Đạt mã hội tụ 0 (Fit_Status = 0) ở trần {int(conv['Max_Iter'])} vòng lặp."),
                ("Toàn lưới 384 điểm:", f"{int(conv['Full_Configs_NonConv'])}/{int(conv['Full_Configs_Total'])} fit toàn Train chạm trần lặp."),
                ("Lượt CV 5×3:", f"{int(conv['CV_Fits_NonConv'])}/{int(conv['CV_Fits_Total'])} lượt ({int(conv['CV_Configs_With_Any_NonConv'])} cấu hình) chạm trần."),
                ("Chọn mô hình rõ ràng:", "Dùng CV RMSE chọn đại diện (RBF thắng 4:1 Raw); tránh rò rỉ Test."),
            ],
        },
        # 16. SVR epsilon & OOB clipping projection
        {
            "kind": "kpi4_chart_banner",
            "section": "Mục 2.4(c) · Hồi quy ε-SVR (2/3)",
            "speaker": "Lê Phú Bình",
            "title": "Ống ε quyết định số véc-tơ hỗ trợ; phép chiếu [0, 1] giảm sai số",
            "footer": "SVR: Ống ε & Cắt biên [0, 1]",
            "num": "16 / 26",
            "kpis": [
                (fpct(s12_lin_raw["SV_Ratio (%)"], 1), f"Tỷ lệ SV SVR-L ({int(s12_lin_raw['N_SV'])}/255)", "navy"),
                (f"{int(r_svl_raw['OOB_Count'])} / 64", f"OOB SVR-L (RBF: {int(r_svr_raw['OOB_Count'])}/64)", "red"),
                (fnum_s(r_svl_raw["Clipped_R2"], 4), f"R² cắt SVR-L (từ {fnum_s(r_svl_raw['Test_R2'], 4)})", "teal"),
                (fnum_s(r_svr_raw["Clipped_R2"], 4), f"R² cắt SVR RBF (từ {fnum_s(r_svr_raw['Test_R2'], 4)})", "blue"),
            ],
            "fig": "s16_svr_eps.png",
            "banner_prefix": "Bản chất:",
            "banner": "Phép chiếu về [0, 1] không thể làm tăng sai số bình phương với đích nằm trong [0, 1]; điều này không đồng nghĩa mô hình đã được hiệu chuẩn xác suất.",
        },
        # 17. SVR 32D vs PCA 11D & Dummy
        {
            "kind": "hero_top_3cards",
            "section": "Mục 2.4(c) · Hồi quy ε-SVR (3/3)",
            "speaker": "Lê Phú Bình",
            "title": "SVR 32D vượt xa DummyRegressor và PCA 11D trên cả 3 tỷ lệ chia",
            "footer": "SVR: 32D vs. PCA 11D & Dummy",
            "num": "17 / 26",
            "fig": "s17_svr_32_pca.png",
            "cards": [
                ("Vượt xa Dummy (trung bình)", "navy",
                 f"Dummy 4:1 chỉ đạt R² = {fnum_s(dum41['Test_R2'], 4)} (RMSE {fnum(dum41['Test_RMSE'])}). SVR-L giảm RMSE còn {fnum(r_svl_raw['Test_RMSE'])}, RBF còn {fnum(r_svr_raw['Test_RMSE'])}."),
                ("Thứ bậc qua 3 tỷ lệ (Gói B)", "teal",
                 f"4:1 Test R²: SVR-L ({fnum_s(r_svl_raw['Test_R2'], 4)}) > RBF ({fnum_s(r_svr_raw['Test_R2'], 4)}). Ở 7:3 và 6:4, RBF vượt lên ({fnum_s(g_s12('SVR RBF','raw','7:3')['Test_R2'], 4)}, {fnum_s(g_s12('SVR RBF','raw','6:4')['Test_R2'], 4)})."),
                ("Diễn giải thận trọng về PCA 11D", "amber",
                 "Tái tạo Train từ PCA 11D vẫn giữ CRP 96.3%, Vit.D 89.2%, nhưng Hyperlipidemia chỉ 7.4%. Chưa xác định riêng lẻ biến nào gây giảm R²."),
            ],
        },
        # 18. Summary 4:1 regression table (Gói B)
        {
            "kind": "booktabs_3cards",
            "section": "Mục 2.4(c) · Tổng hợp 18 cấu hình hồi quy (Gói B)",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Tổng hợp 6 cấu hình chính tỷ lệ 4:1 (Gói B — kèm CV RMSE)",
            "footer": "Bảng tổng hợp hồi quy 4:1 (Gói B)",
            "num": "18 / 26",
            "headers": ["Mô hình", "Không gian", "CV RMSE", "Test R² [KTC 95%]", "RMSE", "OOB", "R² cắt", "RT-AUC"],
            "col_widths": [1.35, 0.96, 0.85, 1.85, 0.78, 0.56, 0.82, 0.80],
            "rows": [
                [fmt_model_reg(m), fmt_space_reg(sp), fnum(g_r6(m, sp)["CV_RMSE_Mean"], 4),
                 f"{fnum_s(g_r6(m, sp)['Test_R2'], 4)} {fmt_ci_vn(g_r6(m, sp)['R2_CI_95'])}",
                 fnum(g_r6(m, sp)["Test_RMSE"], 4), fmt_oob_s(g_r6(m, sp)["OOB_Count"]),
                 fnum_s(g_r6(m, sp)["Clipped_R2"], 4), fnum(g_r6(m, sp)["RT_ROC_AUC"], 4)]
                for m in ["K-NN Reg", "SVR Linear", "SVR RBF"] for sp in ["raw", "pca11"]
            ],
            "highlight_rows": [2, 4],
            "cards": [
                ("Thước đo chính vs. bổ sung", "navy",
                 "R² và RMSE so với điểm Logistic refit là thước đo chính; RT-AUC so với mã nhãn gốc là phân tích bổ sung (thứ hạng có thể khác)."),
                ("Tách bạch chọn mô hình & minh họa", "teal",
                 f"Theo CV RMSE (4:1 Raw), SVR RBF thắng ({fnum(r_svr_raw['CV_RMSE_Mean'])} < {fnum(r_svl_raw['CV_RMSE_Mean'])}). Bảng 7:3 và 6:4 xem Slide 24."),
                ("Minh bạch hai cột R²", "blue",
                 "Công bố Test R² thô làm chỉ số chính, kèm R² sau phép chiếu [0, 1] và số ca OOB vượt biên."),
            ],
        },
        # 19. Nested CV 5x5 regression — Gói B
        {
            "kind": "kpi4_chart_banner",
            "section": "Mục 2.4(c) · Đánh giá Gói B trên 319 bản ghi",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Nested Stratified 5×5 CV (Gói B): 25 tập OOF lồng kín 2 cấp",
            "footer": "Nested CV 5×5 Hồi quy (Gói B)",
            "num": "19 / 26",
            "kpis": [
                (fnum_s(g_rncv("SVR RBF", "raw")["NestedCV_R2_Mean"], 4), f"SVR RBF 32D (±{fnum(g_rncv('SVR RBF','raw')['NestedCV_R2_Std'], 3)})", "teal"),
                (fnum_s(g_rncv("SVR Linear", "raw")["NestedCV_R2_Mean"], 4), f"SVR-L 32D (±{fnum(g_rncv('SVR Linear','raw')['NestedCV_R2_Std'], 3)})", "navy"),
                (fnum_s(g_rncv("SVR RBF", "pca11")["NestedCV_R2_Mean"], 4), f"SVR RBF PCA 11D (RT {fnum(g_rncv('SVR RBF','pca11')['NestedCV_RT_AUC_Mean'], 3)})", "blue"),
                (fnum_s(g_rncv("K-NN Reg", "raw")["NestedCV_R2_Mean"], 4), f"K-NN 32D (PCA 11D: {fnum_s(g_rncv('K-NN Reg','pca11')['NestedCV_R2_Mean'], 3)})", "amber"),
            ],
            "fig": "s19_ncv_reg.png",
            "banner_prefix": "Gói B:",
            "banner": f"Mỗi fold inner tự tạo lại điểm OOF Logistic kèm chọn C kín (5×5 = 25 tập, cách ly nhãn inner-val và outer-test). Hội tụ outer refit: {n_outer_conv}/{n_outer_tot} đạt mã 0.",
        },
        # 20. Prob vs Log-odds & KPCA 11D
        {
            "kind": "hero_top_3cards",
            "section": "Mục 2.4(c) · Đối chiếu thang Log-odds & KPCA 11D",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Hồi quy Log-odds: SVR RBF đạt R² = +0.9138, SVR-L đạt +0.8903",
            "footer": "Đối chiếu Prob vs. Log-odds & KPCA 11D",
            "num": "20 / 26",
            "fig": "s20_logit_kpca.png",
            "cards": [
                (f"SVR RBF Log-odds: {fnum_s(g_aux('SVR RBF','raw','logit')['Test_R2'], 4)}", "navy",
                 f"OOB = N/A (logit không có biên [0, 1]; không so trực tiếp RMSE với thang xác suất). Spearman ρ = {fnum(g_aux('SVR RBF','raw','logit')['Spearman_Rho'], 4)}."),
                (f"SVR-L Log-odds: {fnum_s(g_aux('SVR Linear','raw','logit')['Test_R2'], 4)}", "teal",
                 f"Tái tạo tốt điểm tuyến tính (ρ = {fnum(g_aux('SVR Linear','raw','logit')['Spearman_Rho'], 4)}); K-NN 32D Log-odds chỉ đạt {fnum_s(g_aux('K-NN Reg','raw','logit')['Test_R2'], 4)}."),
                ("Mở rộng KPCA 11D (Cosine, prob)", "blue",
                 f"SVR-L đạt R² = {fnum_s(g_aux('SVR Linear','kpca11','prob')['Test_R2'], 4)} (RT-AUC {fnum(g_aux('SVR Linear','kpca11','prob')['RT_ROC_AUC'], 4)} > PCA 11D); SVR RBF đạt {fnum_s(g_aux('SVR RBF','kpca11','prob')['Test_R2'], 4)}."),
            ],
        },
        # 21. Paired Bootstrap 6 pairs + B=100k + Row 278 sensitivity
        {
            "kind": "booktabs_3cards",
            "section": "Mục 2.4(c) · Kiểm định Bootstrap & Độ nhạy dòng 278",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Bootstrap 6 cặp (B = 2000; B = 100k) và độ nhạy bỏ dòng 278 (4:1)",
            "footer": "Bootstrap 6 cặp & độ nhạy dòng 278",
            "num": "21 / 26",
            "headers": ["Cặp so sánh", "ΔR² TB", "KTC 95% (ΔR²)", "ΔRMSE TB", "KTC 95% (ΔRMSE)", "Kết luận"],
            "col_widths": [2.25, 0.80, 1.50, 0.85, 1.50, 1.95],
            "rows": boot_rows,
            "highlight_rows": [0, 4],
            "cards": [
                ("2 cặp nằm hẳn ngoài 0 (chưa hiệu chỉnh)", "teal",
                 "SVR-L hơn K-NN 32D (+0.2976) và 32D hơn PCA 11D (+0.2573). Các khoảng Bootstrap chưa hiệu chỉnh nhiều cặp."),
                ("Cặp cận biên kiểm chứng B = 100000", "blue",
                 f"SVR-L vs RBF (32D) chứa 0 ở cả B = 2000 lẫn B = 100000 ({fmt_ci_vn(reg_boot.iloc[2]['B100k_Delta_R2_CI95'])}) → chưa tách biệt rõ."),
                ("Độ nhạy tạm bỏ dòng 278 (63 dòng)", "amber",
                 f"AUC Logistic nguồn nhảy {fnum(g_s278(64,'Logistic')['RT_ROC_AUC'])} → {fnum(g_s278(63,'Logistic')['RT_ROC_AUC'])}, sát SVR-L ({fnum(g_s278(63,'SVR Linear')['RT_ROC_AUC'])}) & RBF ({fnum(g_s278(63,'SVR RBF')['RT_ROC_AUC'])})."),
            ],
        },
        # 22. Synthesis & Conclusions (dynamic src_mib!)
        {
            "kind": "qa_cards",
            "section": "Chương 4 · Biện luận, kết luận và hạn chế",
            "speaker": "Cả nhóm",
            "title": "Tổng kết thực nghiệm, hạn chế chính và hướng phát triển",
            "footer": "Biện luận, kết luận & hạn chế",
            "num": "22 / 26",
            "cards": [
                ("1. Phát hiện cốt lõi (2.1–2.4b)", "navy", [
                    ("Tiền xử lý & Cụm:", "32 biến sạch; PCA 10D 85.7%, KPCA 86.6%; K-Means ARI giới = 0.8088 vs mã sỏi 0.0245."),
                    ("Phân loại (32D Nested CV):", "SVM Tuyến tính (0.8910) & Logistic (0.8854 ± 0.0320); 0/6 McNemar p Holm < 0.05."),
                    ("Giảm chiều trái chiều:", "GaussianNB tăng (0.7236 → 0.7796 Nested CV; 4:1: 0.8613); SVM Tuyến tính giảm."),
                    ("Diễn giải thận trọng:", "Khác biệt thứ hạng phụ thuộc cách chia; không khẳng định một mô hình thắng tuyệt đối."),
                ]),
                ("2. Hồi quy Gói B (2.4c)", "teal", [
                    ("Thiết kế lồng 2 cấp:", "25 tập OOF nội bộ cách ly inner-val và outer-test; đích là điểm Logistic."),
                    ("Nested CV 5×5 (319 mẫu):", f"SVR RBF 32D ({fnum_s(g_rncv('SVR RBF','raw')['NestedCV_R2_Mean'])}) > SVR-L ({fnum_s(g_rncv('SVR Linear','raw')['NestedCV_R2_Mean'])}) >> K-NN ({fnum_s(g_rncv('K-NN Reg','raw')['NestedCV_R2_Mean'])})."),
                    ("PCA 11D & Log-odds:", f"PCA 11D giữ CRP 96.3%, Hyperlip. 7.4%; trên Log-odds, RBF đạt {fnum_s(g_aux('SVR RBF','raw','logit')['Test_R2'])}."),
                    ("Độ nhạy dòng 278:", "Chênh AUC với Logistic thu hẹp khi bỏ 1 dòng → chưa quy riêng cho ống ε."),
                ]),
                ("3. Hạn chế & hướng mở rộng", "amber", [
                    ("Xác minh nhãn gốc:", "Mâu thuẫn Methods (158 vs 161) và Abstract/UCI/PLOS (0 = có sỏi)."),
                    ("Cỡ mẫu & hội tụ:", f"N = 319; {int(conv['Full_Configs_NonConv'])}/384 cấu hình lưới SVR & {n_outer_tot - n_outer_conv}/30 outer refit chạm trần lặp."),
                    ("Ranh giới ứng dụng:", "Dữ liệu cắt ngang, chỉ phục vụ học thuật, không thay thế siêu âm."),
                    ("Hướng phát triển:", "Tách riêng nhóm BIA (32D vs 20D), BernoulliNB và hồi quy Beta/Sigmoid."),
                ]),
            ],
            "bottom_note": f"Gói nộp phần 01 sạch: 13 tệp .py + 12 notebook + requirements.txt ({src_mib:.2f} MiB < 5.0 MiB) · 0 dữ liệu cấm · 10/10 kiểm định PASS.",
        },
        # 23. Closing Hero (no duplicate semester!)
        {
            "kind": "hero",
            "kicker": "Kết thúc phần trình bày · Nhóm 20",
            "title": "Trân trọng cảm ơn\nThầy và các bạn đã lắng nghe",
            "subtitle": "Phụ lục kỹ thuật: Slide 24 (độ nhạy 7:3 & 6:4) · Slide 25 (cặp 5 thành phần) · Slide 26 (phần dư & RT-AUC)",
            "members": members,
            "footer_note": "VNU-HUS · Học phần Học máy · Nhóm 20",
        },
        # 24. Appendix 1: 7:3 & 6:4 sensitivity table (Gói B)
        {
            "kind": "booktabs",
            "section": "Phụ lục 1 · Độ nhạy hồi quy Gói B (Mục 2.4c)",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Bảng phụ lục: 12 cấu hình hồi quy Gói B tại hai tỷ lệ 7:3 và 6:4",
            "footer": "Phụ lục 1: Bảng độ nhạy 7:3 & 6:4",
            "num": "24 / 26",
            "headers": ["Mô hình", "Không gian", "Tỷ lệ", "Siêu tham số CV", "Test R²", "RMSE", "Spearman ρ", "OOB", "R² cắt", "RT-AUC"],
            "col_widths": [1.30, 0.90, 0.56, 2.22, 0.80, 0.72, 0.88, 0.50, 0.78, 0.74],
            "rows": sens_rows,
            "highlight_rows": [2, 4, 8, 10],
            "bottom_note": f"Trên cả 7:3 và 6:4, SVR 32D vượt xa K-NN Reg và Dummy (7:3: {fnum_s(dummy_reg[(dummy_reg['Ty_Le']=='7:3')&(dummy_reg['Thang_Muc_Tieu']=='prob')].iloc[0]['Test_R2'])}; 6:4: {fnum_s(dummy_reg[(dummy_reg['Ty_Le']=='6:4')&(dummy_reg['Thang_Muc_Tieu']=='prob')].iloc[0]['Test_R2'])}). Riêng K-NN 7:3: PCA 11D (+0.3796) > 32D (+0.3641).",
        },
        # 25. Appendix 2: Dual 5×5 pairplots (Mục 2.2)
        {
            "kind": "dual_img",
            "section": "Phụ lục 2 · Trực quan hóa cặp 5 thành phần (Mục 2.2)",
            "speaker": "Lê Phú Bình",
            "title": "Ma trận phân tán cặp 5 thành phần chính (PCA vs. Kernel PCA Cosine)",
            "footer": "Phụ lục 2: Cặp 5 thành phần PCA & KPCA",
            "num": "25 / 26",
            "left_fig": "s25_pca_pp.png",
            "left_cap": "PCA tuyến tính — 5 thành phần đầu tiên (Train 4:1, 255 bản ghi)",
            "right_fig": "s25_kpca_pp.png",
            "right_cap": "Kernel PCA nhân Cosine — 5 thành phần đầu tiên (Train 4:1)",
            "bottom_note": "Hai mã nhãn chồng lấn mạnh trên hầu hết các mặt phẳng 2D (đặc biệt PC1–PC2), khẳng định cần mô hình học có giám sát đa biến thay vì tách ngưỡng 2 trục.",
        },
        # 26. Appendix 3: Residuals & RT-AUC
        {
            "kind": "chart_kpi",
            "section": "Phụ lục 3 · Phân tích phần dư & RT-AUC (Mục 2.4c)",
            "speaker": "Nguyễn Tuấn Khôi",
            "title": "Minh họa phần dư SVR Tuyến tính và tương quan với đặc trưng (4:1)",
            "footer": "Phụ lục 3: Phần dư SVR Tuyến tính",
            "num": "26 / 26",
            "fig": "s22_residuals.png",
            "fig_cap": "SVR Tuyến tính (Gốc 32D · 4:1 · Gói B): p Logistic refit test vs. dự đoán và phần dư.",
            "kpi": f"#{int(top1_err['Chi_So_Python'])}",
            "kpi_color": "red",
            "kpi_label": f"Sai số lớn nhất (Excel {int(top1_err['Dong_Excel'])})",
            "kpi_sub": f"Mã = {int(top1_err['Nhan_Goc'])} · AST = {fnum(top1_err['AST'], 1)}, Vit.D = {fnum(top1_err['Vitamin_D'], 1)}, CRP = {fnum(top1_err['CRP'], 2)}.",
            "sub_kpis": [
                (fnum_s(top1_err["Phan_Du_SVR_Lin"], 4), "Phần dư SVR-L", "amber"),
                (fnum_s(rc1["Rho_vs_AbsResidual_SVR_Lin"], 3), "|e| vs. AST (p=0.001)", "teal"),
            ],
            "panel_title": "Chẩn đoán nhanh phần dư",
            "bullets": [
                ("Chỉ số 278:", f"p_test = {fnum(top1_err['p_Logistic_Refit_Test'])}, SVR-L = {fnum(top1_err['Y_DuDoan_SVR_Lin'])}, RBF = {fnum(top1_err['Y_DuDoan_SVR_RBF'])}."),
                ("Chỉ số 231:", f"CRP = {fnum(top2_err['CRP'], 2)} → p_test = {fnum(top2_err['p_Logistic_Refit_Test'])}, SVR-L = {fnum(top2_err['Y_DuDoan_SVR_Lin'])}."),
                ("Tương quan |e|:", f"AST ({fnum_s(rc1['Rho_vs_AbsResidual_SVR_Lin'],3)}), ECW ({fnum_s(rc2['Rho_vs_AbsResidual_SVR_Lin'],3)})."),
                ("Diễn giải:", "Minh họa tuyến tính; mô hình thắng CV ở 4:1 Raw là SVR RBF (0.2040)."),
            ],
        },
    ]
    assert len(slides) == 26, f"Expected 26 slides, got {len(slides)}"
    return slides


# ==============================================================================
# PPTX HELPERS (100% đặt line_spacing tường minh, cỡ chữ lớn >= 9.5–12pt)
# ==============================================================================
def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag, spec in [("lnL", left), ("lnR", right), ("lnT", top), ("lnB", bottom)]:
        old = tcPr.find(qn(f"a:{tag}"))
        if old is not None:
            tcPr.remove(old)
        ln = OxmlElement(f"a:{tag}")
        if spec is None:
            ln.set("w", "0")
            ln.append(OxmlElement("a:noFill"))
        else:
            col_hex, w_pt = spec
            ln.set("w", str(int(w_pt * 12700)))
            ln.set("cap", "flat")
            ln.set("cmpd", "sng")
            sf = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", col_hex.lstrip("#"))
            sf.append(srgb)
            ln.append(sf)
        tcPr.append(ln)


def rect(sl, x, y, w, h, fill, line_rgb=None, line_pt=0.5):
    sh = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_rgb
        sh.line.width = Pt(line_pt)
    return sh


def txt(sl, x, y, w, h, s, size=11.5, font="Segoe UI", color=C_INK, bold=False, italic=False,
        align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.28):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    for li, line in enumerate(str(s).split("\n")):
        p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def rich_bullets(sl, x, y, w, h, items, size=11.2, space_after=8.5, line_spacing=1.28, color=C_INK, show_dot=True):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if show_dot:
            rb = p.add_run()
            rb.text = "• "
            rb.font.name = "Segoe UI"
            rb.font.size = Pt(size)
            rb.font.bold = True
            rb.font.color.rgb = C_NAVY
        if isinstance(item, tuple):
            rp = p.add_run()
            rp.text = item[0] + " "
            rp.font.name = "Segoe UI Semibold"
            rp.font.size = Pt(size)
            rp.font.bold = True
            rp.font.color.rgb = C_INK
            rt = p.add_run()
            rt.text = item[1]
            rt.font.name = "Segoe UI"
            rt.font.size = Pt(size)
            rt.font.color.rgb = C_SLATE
        else:
            rt = p.add_run()
            rt.text = item
            rt.font.name = "Segoe UI"
            rt.font.size = Pt(size)
            rt.font.color.rgb = color


def pic_fit(sl, path, x, y, w, h):
    with Image.open(path) as im:
        iw, ih = im.size
    rat = iw / ih
    if w / h > rat:
        nh = h
        nw = nh * rat
    else:
        nw = w
        nh = nw / rat
    py = y + (h - nh) / 2
    sl.shapes.add_picture(path, Inches(x + (w - nw) / 2), Inches(py), Inches(nw), Inches(nh))
    return py + nh


def typ_fit_img(fname, max_w_cm, max_h_cm):
    full_p = os.path.join(SLIDE_CHARTS, fname)
    with Image.open(full_p) as im:
        iw, ih = im.size
    ar = iw / ih
    if max_w_cm / max_h_cm > ar:
        dh = max_h_cm
        dw = dh * ar
    else:
        dw = max_w_cm
        dh = dw / ar
    return dw, dh


def booktabs_pptx(sl, x, y, w, h, headers, rows, font_size=10.3, col_widths=None, highlight_rows=None):
    highlight_rows = set(highlight_rows or [])
    nrows, ncols = len(rows) + 1, len(headers)
    tbl = sl.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h)).table
    if col_widths:
        tot = sum(col_widths)
        for ci, cw in enumerate(col_widths):
            tbl.columns[ci].width = Inches(w * cw / tot)
    for ci, ht in enumerate(headers):
        c = tbl.cell(0, ci)
        c.fill.solid()
        c.fill.fore_color.rgb = C_WHITE
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.margin_left = c.margin_right = Inches(0.05)
        c.margin_top = c.margin_bottom = Inches(0.03)
        set_cell_borders(c, top=(HEX_NAVY, 1.5), bottom=(HEX_NAVY, 0.9))
        p = c.text_frame.paragraphs[0]
        p.line_spacing = 1.20
        p.alignment = PP_ALIGN.LEFT if ci == 0 and ncols <= 6 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(ht)
        r.font.name = "Segoe UI Semibold"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_NAVY
    for ri, row in enumerate(rows):
        is_hl = ri in highlight_rows
        is_last = ri == len(rows) - 1
        bg = C_TEAL_SOFT if is_hl else C_WHITE
        for ci, val in enumerate(row):
            c = tbl.cell(ri + 1, ci)
            c.fill.solid()
            c.fill.fore_color.rgb = bg
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.05)
            c.margin_top = c.margin_bottom = Inches(0.03)
            set_cell_borders(c, bottom=(HEX_NAVY, 1.3) if is_last else (HEX_LINE, 0.5))
            p = c.text_frame.paragraphs[0]
            p.line_spacing = 1.20
            p.alignment = PP_ALIGN.LEFT if ci == 0 and ncols <= 6 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Segoe UI"
            r.font.size = Pt(font_size)
            r.font.bold = is_hl and ci == 0
            r.font.color.rgb = C_TEAL if (is_hl and ci == 0) else (C_INK if ci == 0 else C_SLATE)


def chrome_content(sl, s):
    sp_rgb, _ = SPEAKER_COLOR[s["speaker"]]
    rect(sl, 0, 0, 0.09, 7.5, C_NAVY)
    txt(sl, 0.56, 0.20, 8.6, 0.26, s["section"], size=10.5, color=C_MUTED, line_spacing=1.18)
    txt(sl, 9.6, 0.20, 2.95, 0.26, s["speaker"], size=10.5, color=C_SLATE, bold=True, align=PP_ALIGN.RIGHT, line_spacing=1.18)
    dot = sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(12.63), Inches(0.27), Inches(0.12), Inches(0.12))
    dot.fill.solid()
    dot.fill.fore_color.rgb = sp_rgb
    dot.line.fill.background()
    txt(sl, 0.56, 0.46, 12.2, 0.46, s["title"], size=20.0, color=C_NAVY, bold=True, line_spacing=1.18)
    rect(sl, 0.56, 0.99, 12.22, 0.015, C_LINE)
    rect(sl, 0.56, 0.982, 1.25, 0.032, sp_rgb)
    rect(sl, 0.56, 7.02, 12.22, 0.012, C_LINE)
    txt(sl, 0.56, 7.09, 9.8, 0.28, f"Nhóm 20 · Phân loại tình trạng sỏi túi mật (UCI Gallstone) · {s['footer']}", size=9.5, color=C_MUTED, line_spacing=1.15)
    txt(sl, 11.2, 7.09, 1.58, 0.28, s["num"], size=9.6, color=C_NAVY, bold=True, align=PP_ALIGN.RIGHT, line_spacing=1.15)


def make_pptx(slides):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    for s in slides:
        sl = prs.slides.add_slide(blank)
        k = s["kind"]

        if k == "hero":
            rect(sl, 0, 0, 0.14, 7.5, C_NAVY)
            rect(sl, 0.14, 0, 0.035, 7.5, C_GOLD)
            pic_fit(sl, LOGO, 0.80, 0.46, 0.62, 0.82)
            txt(sl, 1.56, 0.54, 6.0, 0.26, "ĐẠI HỌC QUỐC GIA HÀ NỘI", size=11.0, color=C_SLATE, line_spacing=1.2)
            txt(sl, 1.56, 0.82, 6.0, 0.30, "Trường Đại học Khoa học Tự nhiên", size=13.0, color=C_NAVY, bold=True, line_spacing=1.2)
            txt(sl, 8.2, 0.68, 4.4, 0.28, "Học phần Học máy · Học kỳ 1, 2026–2027", size=10.5, color=C_MUTED, align=PP_ALIGN.RIGHT, line_spacing=1.2)
            rect(sl, 0.80, 1.50, 11.78, 0.014, C_LINE)
            txt(sl, 0.80, 2.08, 10.5, 0.32, s["kicker"], size=12.0, color=C_TEAL, bold=True, line_spacing=1.2)
            txt(sl, 0.80, 2.50, 11.4, 1.75, s["title"], size=40, font="Times New Roman", color=C_NAVY, bold=True, line_spacing=1.18)
            rect(sl, 0.80, 4.38, 1.05, 0.055, C_GOLD)
            txt(sl, 0.80, 4.62, 11.6, 0.55, s["subtitle"], size=13.5, color=C_SLATE, line_spacing=1.28)
            rect(sl, 0.80, 5.65, 11.78, 0.014, C_LINE)
            cw = 3.92
            for mi, (name, role, colk) in enumerate(s["members"]):
                mx = 0.80 + mi * cw
                crgb, _ = RGB_MAP[colk]
                if mi > 0:
                    rect(sl, mx - 0.14, 5.88, 0.012, 0.68, C_LINE)
                dot = sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(mx), Inches(6.00), Inches(0.11), Inches(0.11))
                dot.fill.solid()
                dot.fill.fore_color.rgb = crgb
                dot.line.fill.background()
                txt(sl, mx + 0.19, 5.91, cw - 0.36, 0.32, name, size=13.2, color=C_NAVY, bold=True, line_spacing=1.2)
                txt(sl, mx + 0.19, 6.26, cw - 0.36, 0.34, role, size=10.2, color=C_SLATE, line_spacing=1.2)
            if s.get("footer_note"):
                txt(sl, 6.5, 6.84, 6.08, 0.36, s["footer_note"], size=9.8, color=C_MUTED, align=PP_ALIGN.RIGHT, line_spacing=1.2)
            continue

        chrome_content(sl, s)

        if k == "team":
            cw, gap = 3.90, 0.26
            for ci, (nm, sub, ck, items) in enumerate(s["cards"]):
                cx = 0.56 + ci * (cw + gap)
                crgb, _ = RGB_MAP[ck]
                rect(sl, cx, 1.24, cw, 3.88, C_PANEL)
                rect(sl, cx, 1.24, cw, 0.045, crgb)
                txt(sl, cx + 0.22, 1.42, cw - 0.44, 0.34, nm, size=15.5, color=C_NAVY, bold=True, line_spacing=1.2)
                txt(sl, cx + 0.22, 1.78, cw - 0.44, 0.26, sub, size=10.6, color=crgb, bold=True, line_spacing=1.2)
                rect(sl, cx + 0.22, 2.12, cw - 0.44, 0.012, C_LINE)
                rich_bullets(sl, cx + 0.22, 2.26, cw - 0.44, 2.74, items, size=11.0, space_after=9, line_spacing=1.28)
            txt(sl, 0.56, 5.36, 8.0, 0.28, "Tiến trình phối hợp theo 4 giai đoạn", size=11.6, color=C_NAVY, bold=True, line_spacing=1.2)
            sw, sgap = 2.86, 0.26
            for si, (st, who, desc, ck) in enumerate(s["stages"]):
                sx = 0.56 + si * (sw + sgap)
                crgb, _ = RGB_MAP[ck]
                rect(sl, sx, 5.72, sw, 1.12, C_PANEL)
                rect(sl, sx, 5.72, sw, 0.04, crgb)
                txt(sl, sx + 0.14, 5.84, sw - 0.28, 0.28, st, size=10.6, color=C_NAVY, bold=True, line_spacing=1.2)
                txt(sl, sx + 0.14, 6.16, sw - 0.28, 0.25, who, size=10.2, color=crgb, bold=True, line_spacing=1.2)
                txt(sl, sx + 0.14, 6.45, sw - 0.28, 0.28, desc, size=9.8, color=C_SLATE, line_spacing=1.2)
                if si < 3:
                    txt(sl, sx + sw + 0.03, 6.12, 0.20, 0.30, "▸", size=14, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.1)

        elif k == "overview":
            cw, gap = 3.90, 0.26
            for ci, (ct, ck, items) in enumerate(s["cols"]):
                cx = 0.56 + ci * (cw + gap)
                crgb, _ = RGB_MAP[ck]
                txt(sl, cx, 1.24, cw, 0.32, ct, size=13.2, color=crgb, bold=True, line_spacing=1.2)
                rect(sl, cx, 1.60, cw, 0.02, crgb)
                if ci > 0:
                    rect(sl, cx - 0.13, 1.24, 0.01, 2.52, C_LINE)
                rich_bullets(sl, cx, 1.78, cw, 2.15, items, size=11.3, space_after=10, line_spacing=1.28)
            txt(sl, 0.56, 4.18, 10.5, 0.28, s["pipeline_title"], size=11.8, color=C_NAVY, bold=True, line_spacing=1.2)
            rect(sl, 0.56, 4.50, 12.22, 0.012, C_LINE)
            sw, sgap = 2.86, 0.26
            for si, (st, who, ck, bts) in enumerate(s["pipeline"]):
                sx = 0.56 + si * (sw + sgap)
                crgb, _ = RGB_MAP[ck]
                rect(sl, sx, 4.68, sw, 2.08, C_PANEL, C_LINE, 0.6)
                rect(sl, sx, 4.68, sw, 0.04, crgb)
                txt(sl, sx + 0.14, 4.82, 1.85, 0.28, st, size=10.8, color=C_NAVY, bold=True, line_spacing=1.2)
                txt(sl, sx + 1.86, 4.84, 0.88, 0.25, who, size=9.8, color=crgb, bold=True, align=PP_ALIGN.RIGHT, line_spacing=1.2)
                rect(sl, sx + 0.14, 5.16, sw - 0.28, 0.01, C_LINE)
                rich_bullets(sl, sx + 0.14, 5.32, sw - 0.28, 1.32, bts, size=10.4, space_after=8, line_spacing=1.26)
                if si < 3:
                    txt(sl, sx + sw + 0.02, 5.56, 0.22, 0.30, "→", size=15, color=C_NAVY, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.1)

        elif k == "top_table_bottom_chart":
            rect(sl, 0.56, 1.16, 4.45, 1.56, C_PANEL)
            rect(sl, 0.56, 1.16, 0.045, 1.56, C_NAVY)
            txt(sl, 0.78, 1.26, 4.05, 0.26, s["callout_title"], size=11.4, color=C_NAVY, bold=True, line_spacing=1.2)
            rich_bullets(sl, 0.78, 1.56, 4.05, 1.08, s["callout_items"], size=10.0, space_after=5.0, line_spacing=1.22, show_dot=False)
            booktabs_pptx(sl, 5.24, 1.16, 7.54, 1.56, s["headers"], s["rows"], font_size=10.5, col_widths=s["col_widths"])
            img_bot = pic_fit(sl, os.path.join(SLIDE_CHARTS, s["fig"]), 0.56, 2.86, 12.22, 3.74)
            txt(sl, 0.56, min(img_bot + 0.06, 6.66), 12.22, 0.26, s["fig_cap"], size=9.6, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.15)

        elif k == "kpi4_chart_banner":
            kw, gap = 2.86, 0.26
            for ki, (val, lbl, ck) in enumerate(s["kpis"]):
                kx = 0.56 + ki * (kw + gap)
                krgb, _ = RGB_MAP[ck]
                rect(sl, kx, 1.14, kw, 0.84, C_PANEL)
                rect(sl, kx, 1.14, kw, 0.045, krgb)
                txt(sl, kx + 0.16, 1.22, kw - 0.32, 0.40, val, size=21.5, color=krgb, bold=True, line_spacing=1.12)
                txt(sl, kx + 0.16, 1.64, kw - 0.32, 0.28, lbl, size=9.8, color=C_SLATE, bold=True, line_spacing=1.16)
            pic_fit(sl, os.path.join(SLIDE_CHARTS, s["fig"]), 0.56, 2.08, 12.22, 4.18)
            rect(sl, 0.56, 6.34, 12.22, 0.56, C_TEAL_SOFT)
            rect(sl, 0.56, 6.34, 0.05, 0.56, C_TEAL)
            tb = sl.shapes.add_textbox(Inches(0.76), Inches(6.39), Inches(11.84), Inches(0.46))
            tf = tb.text_frame
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.line_spacing = 1.22
            r1 = p.add_run()
            r1.text = s["banner_prefix"] + " "
            r1.font.name = "Segoe UI Semibold"
            r1.font.size = Pt(10.6)
            r1.font.bold = True
            r1.font.color.rgb = C_TEAL
            r2 = p.add_run()
            r2.text = s["banner"]
            r2.font.name = "Segoe UI"
            r2.font.size = Pt(10.6)
            r2.font.color.rgb = C_INK

        elif k == "hero_top_3cards":
            pic_fit(sl, os.path.join(SLIDE_CHARTS, s["fig"]), 0.56, 1.12, 12.22, 4.14)
            cw, gap = 3.90, 0.26
            for ci, (ct, ck, body) in enumerate(s["cards"]):
                cx = 0.56 + ci * (cw + gap)
                crgb, _ = RGB_MAP[ck]
                rect(sl, cx, 5.38, cw, 1.50, C_PANEL)
                rect(sl, cx, 5.38, cw, 0.04, crgb)
                txt(sl, cx + 0.20, 5.50, cw - 0.40, 0.30, ct, size=12.2, color=crgb, bold=True, line_spacing=1.2)
                txt(sl, cx + 0.20, 5.84, cw - 0.40, 0.94, body, size=11.1, color=C_SLATE, line_spacing=1.26)

        elif k == "chart_kpi":
            img_bot = pic_fit(sl, os.path.join(SLIDE_CHARTS, s["fig"]), 0.56, 1.16, 7.82, 5.36)
            txt(sl, 0.56, min(img_bot + 0.06, 6.62), 7.82, 0.28, s["fig_cap"], size=9.6, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.18)
            px, pw = 8.62, 4.16
            krgb, _ = RGB_MAP[s["kpi_color"]]
            rect(sl, px, 1.16, pw, 5.64, C_PANEL)
            rect(sl, px, 1.16, pw, 0.045, krgb)
            txt(sl, px + 0.24, 1.32, pw - 0.48, 0.56, s["kpi"], size=30, color=krgb, bold=True, line_spacing=1.15)
            txt(sl, px + 0.24, 1.94, pw - 0.48, 0.28, s["kpi_label"], size=11.6, color=C_NAVY, bold=True, line_spacing=1.2)
            txt(sl, px + 0.24, 2.26, pw - 0.48, 0.50, s["kpi_sub"], size=10.4, color=C_SLATE, line_spacing=1.25)
            rect(sl, px + 0.24, 2.86, pw - 0.48, 0.012, C_LINE)
            for si, (sv, slbl, sck) in enumerate(s["sub_kpis"]):
                scrgb, _ = RGB_MAP[sck]
                sx = px + 0.24 + si * ((pw - 0.48) / 2)
                if si == 1:
                    rect(sl, sx - 0.10, 3.00, 0.012, 0.70, C_LINE)
                txt(sl, sx, 2.98, (pw - 0.60) / 2, 0.38, sv, size=18.0, color=scrgb, bold=True, line_spacing=1.15)
                txt(sl, sx, 3.40, (pw - 0.60) / 2, 0.30, slbl, size=9.8, color=C_SLATE, line_spacing=1.18)
            rect(sl, px + 0.24, 3.80, pw - 0.48, 0.012, C_LINE)
            txt(sl, px + 0.24, 3.96, pw - 0.48, 0.28, s["panel_title"], size=11.4, color=C_NAVY, bold=True, line_spacing=1.2)
            rich_bullets(sl, px + 0.24, 4.30, pw - 0.48, 2.38, s["bullets"], size=10.6, space_after=8.0, line_spacing=1.26)

        elif k == "booktabs_3cards":
            booktabs_pptx(sl, 0.56, 1.28, 12.22, 3.20, s["headers"], s["rows"], font_size=10.5,
                          col_widths=s.get("col_widths"), highlight_rows=s.get("highlight_rows"))
            cw, gap = 3.90, 0.26
            for ci, (ct, ck, body) in enumerate(s["cards"]):
                cx = 0.56 + ci * (cw + gap)
                crgb, _ = RGB_MAP[ck]
                rect(sl, cx, 4.92, cw, 1.84, C_PANEL)
                rect(sl, cx, 4.92, cw, 0.04, crgb)
                txt(sl, cx + 0.22, 5.10, cw - 0.44, 0.32, ct, size=12.4, color=crgb, bold=True, line_spacing=1.2)
                txt(sl, cx + 0.22, 5.48, cw - 0.44, 1.14, body, size=11.0, color=C_SLATE, line_spacing=1.28)

        elif k == "qa_cards":
            cw, gap = 3.90, 0.26
            for ci, (ct, ck, items) in enumerate(s["cards"]):
                cx = 0.56 + ci * (cw + gap)
                crgb, _ = RGB_MAP[ck]
                rect(sl, cx, 1.28, cw, 4.60, C_PANEL)
                rect(sl, cx, 1.28, cw, 0.045, crgb)
                txt(sl, cx + 0.22, 1.48, cw - 0.44, 0.38, ct, size=13.2, color=crgb, bold=True, line_spacing=1.2)
                rect(sl, cx + 0.22, 1.94, cw - 0.44, 0.012, C_LINE)
                rich_bullets(sl, cx + 0.22, 2.12, cw - 0.44, 3.60, items, size=11.2, space_after=11, line_spacing=1.28)
            rect(sl, 0.56, 6.14, 12.22, 0.64, C_TEAL_SOFT)
            rect(sl, 0.56, 6.14, 0.05, 0.64, C_TEAL)
            txt(sl, 0.76, 6.20, 11.84, 0.52, s["bottom_note"], size=10.6, color=C_NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22)

        elif k == "dual_img":
            lw = 5.95
            lb = pic_fit(sl, os.path.join(SLIDE_CHARTS, s["left_fig"]), 0.56, 1.18, lw, 4.76)
            rb = pic_fit(sl, os.path.join(SLIDE_CHARTS, s["right_fig"]), 6.82, 1.18, lw, 4.76)
            txt(sl, 0.56, min(lb + 0.05, 6.00), lw, 0.24, s["left_cap"], size=9.6, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.16)
            txt(sl, 6.82, min(rb + 0.05, 6.00), lw, 0.24, s["right_cap"], size=9.6, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.16)
            rect(sl, 0.56, 6.32, 12.22, 0.56, C_TEAL_SOFT)
            rect(sl, 0.56, 6.32, 0.05, 0.56, C_TEAL)
            txt(sl, 0.76, 6.36, 11.82, 0.48, s["bottom_note"], size=10.4, color=C_INK, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20)

        elif k == "booktabs":
            booktabs_pptx(sl, 0.56, 1.26, 12.22, 4.86, s["headers"], s["rows"], font_size=10.1,
                          col_widths=s.get("col_widths"), highlight_rows=s.get("highlight_rows"))
            if s.get("bottom_note"):
                rect(sl, 0.56, 6.32, 12.22, 0.54, C_TEAL_SOFT)
                rect(sl, 0.56, 6.32, 0.05, 0.54, C_TEAL)
                txt(sl, 0.76, 6.36, 11.82, 0.46, s["bottom_note"], size=10.4, color=C_INK, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22)

    os.makedirs(OUT_DIR, exist_ok=True)
    prs.save(OUT_PPTX)
    print(f"[OK] Executive PPTX: {OUT_PPTX} ({len(prs.slides)} slides, {os.path.getsize(OUT_PPTX)/(1024*1024):.2f} MiB)")


# ==============================================================================
# TYPST PDF TWIN (leading 0.66–0.70em thoáng, ảnh 40–55% diện tích, exact 26p)
# ==============================================================================
def typ_booktabs(headers, rows, font_size="8.9pt", inset_y="5.2pt", highlight_rows=None, col_widths=None):
    hl = set(highlight_rows or [])
    n = len(headers)
    cols_spec = ", ".join(f"{w}fr" for w in col_widths) if col_widths else ", ".join(["1fr"] * n)
    al = ", ".join(["left" if i == 0 and n <= 6 else "center" for i in range(n)])
    hc = ", ".join(f"[#text(weight: \"semibold\", fill: rgb(\"{HEX_NAVY}\"))[{esc(h)}]]" for h in headers)
    r_cells = []
    for ri, row in enumerate(rows):
        for ci, v in enumerate(row):
            if ri in hl and ci == 0:
                r_cells.append(f"[#text(weight: \"bold\", fill: rgb(\"{HEX_TEAL}\"))[{esc(v)}]]")
            elif ci == 0:
                r_cells.append(f"[#text(fill: rgb(\"{HEX_INK}\"))[{esc(v)}]]")
            else:
                r_cells.append(f"[#text(fill: rgb(\"{HEX_SLATE}\"))[{esc(v)}]]")
    last_y = len(rows)
    hl_cond = " or ".join(f"y == {r+1}" for r in sorted(hl)) if hl else "false"
    return f"""#block(width: 100%)[
  #set text(font: "Segoe UI", size: {font_size})
  #set par(justify: false, leading: 0.56em)
  #table(
    columns: ({cols_spec}),
    align: ({al}),
    inset: (x: 5pt, y: {inset_y}),
    stroke: (x, y) => (
      top: if y == 0 {{ 1.4pt + rgb("{HEX_NAVY}") }} else {{ none }},
      bottom: if y == 0 {{ 0.85pt + rgb("{HEX_NAVY}") }} else if y == {last_y} {{ 1.2pt + rgb("{HEX_NAVY}") }} else {{ 0.45pt + rgb("{HEX_LINE}") }},
      left: none, right: none,
    ),
    fill: (x, y) => if {hl_cond} {{ rgb("{HEX_TEAL_SOFT}") }} else {{ white }},
    table.header({hc}),
    {', '.join(r_cells)}
  )
]"""


def typ_bullets(items, size="9.6pt", space="0.72em", leading="0.66em", show_dot=True):
    lines = []
    prefix = "- " if show_dot else ""
    for it in items:
        if isinstance(it, tuple):
            lines.append(f"{prefix}#text(weight: \"semibold\", fill: rgb(\"{HEX_INK}\"))[{esc(it[0])}] #text(fill: rgb(\"{HEX_SLATE}\"))[{esc(it[1])}]")
        else:
            lines.append(f"{prefix}#text(fill: rgb(\"{HEX_SLATE}\"))[{esc(it)}]")
    sep = "\n" if show_dot else "\n\n"
    return f"""#set text(font: "Segoe UI", size: {size})
#set par(justify: false, leading: {leading}, spacing: {space})
""" + sep.join(lines)


def make_pdf(slides):
    pages = []
    for s in slides:
        k = s["kind"]
        if k == "hero":
            mcols = []
            for mi, (name, role, ck) in enumerate(s["members"]):
                _, hcol = RGB_MAP[ck]
                left_b = f"0.6pt + rgb(\"{HEX_LINE}\")" if mi > 0 else "none"
                pad_l = "14pt" if mi > 0 else "0pt"
                mcols.append(f"""block(width: 100%, stroke: (left: {left_b}), inset: (left: {pad_l}, y: 3pt))[
  #box(baseline: 0pt, circle(radius: 3pt, fill: rgb("{hcol}"))) #h(5pt) #text(font: "Segoe UI", size: 11.8pt, weight: "semibold", fill: rgb("{HEX_NAVY}"))[{esc(name)}] \\
  #v(3pt)
  #pad(left: 11pt)[#text(font: "Segoe UI", size: 9.0pt, fill: rgb("{HEX_SLATE}"))[{esc(role)}]]
]""")
            fnote = f"#align(right)[#text(font: \"Segoe UI\", size: 8.8pt, fill: rgb(\"{HEX_MUTED}\"))[{esc(s['footer_note'])}]]" if s.get("footer_note") else ""
            pages.append(f"""
#grid(columns: (0.31cm, 0.08cm, 1fr), column-gutter: 0pt,
  rect(width: 0.31cm, height: 100%, fill: rgb("{HEX_NAVY}")),
  rect(width: 0.08cm, height: 100%, fill: rgb("{HEX_GOLD}")),
  pad(left: 1.7cm, right: 1.7cm, top: 0.85cm, bottom: 0.60cm)[
    #grid(columns: (1.7cm, 1fr, 7.5cm), column-gutter: 0.3cm, align: horizon,
      image("/03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/assets/hus_logo.png", width: 1.35cm),
      [
        #text(font: "Segoe UI", size: 9.8pt, fill: rgb("{HEX_SLATE}"))[ĐẠI HỌC QUỐC GIA HÀ NỘI] \\
        #v(2pt)
        #text(font: "Segoe UI", size: 11.5pt, weight: "bold", fill: rgb("{HEX_NAVY}"))[Trường Đại học Khoa học Tự nhiên]
      ],
      align(right)[#text(font: "Segoe UI", size: 9.5pt, fill: rgb("{HEX_MUTED}"))[Học phần Học máy · Học kỳ 1, 2026–2027]]
    )
    #v(0.35cm)
    #line(length: 100%, stroke: 0.6pt + rgb("{HEX_LINE}"))
    #v(1.0cm)
    #text(font: "Segoe UI", size: 11.0pt, weight: "semibold", fill: rgb("{HEX_TEAL}"))[{esc(s['kicker'])}]
    #v(0.36cm)
    #set par(leading: 0.56em)
    #text(font: "Times New Roman", size: 34pt, weight: "bold", fill: rgb("{HEX_NAVY}"))[{esc(s['title']).replace(chr(10), ' \\ ')}]
    #v(0.40cm)
    #rect(width: 2.3cm, height: 0.12cm, fill: rgb("{HEX_GOLD}"))
    #v(0.44cm)
    #text(font: "Segoe UI", size: 11.6pt, fill: rgb("{HEX_SLATE}"))[{esc(s['subtitle'])}]
    #v(1fr)
    #line(length: 100%, stroke: 0.6pt + rgb("{HEX_LINE}"))
    #v(0.28cm)
    #grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.35cm, {', '.join(mcols)})
    #v(0.14cm)
    {fnote}
  ]
)""")
            continue

        _, sp_hex = SPEAKER_COLOR[s["speaker"]]
        if k == "team":
            c_blks = []
            for nm, sub, ck, items in s["cards"]:
                _, hc = RGB_MAP[ck]
                c_blks.append(f"""block(width: 100%, height: 8.55cm, fill: rgb("{HEX_PANEL}"), stroke: (top: 2.4pt + rgb("{hc}")), inset: 12pt)[
  #text(font: "Segoe UI", size: 13.8pt, weight: "bold", fill: rgb("{HEX_NAVY}"))[{esc(nm)}] \\
  #v(2pt)
  #text(font: "Segoe UI", size: 9.2pt, weight: "semibold", fill: rgb("{hc}"))[{esc(sub)}]
  #v(5pt)
  #line(length: 100%, stroke: 0.5pt + rgb("{HEX_LINE}"))
  #v(7pt)
  {typ_bullets(items, size="9.5pt", space="0.74em", leading="0.64em")}
]""")
            st_blks = []
            for st, who, desc, ck in s["stages"]:
                _, hc = RGB_MAP[ck]
                st_blks.append(f"""block(width: 100%, height: 2.15cm, fill: rgb("{HEX_PANEL}"), stroke: (top: 2.2pt + rgb("{hc}")), inset: 8pt)[
  #text(font: "Segoe UI", size: 9.3pt, weight: "bold", fill: rgb("{HEX_NAVY}"))[{esc(st)}] \\
  #v(2pt)
  #text(font: "Segoe UI", size: 8.8pt, weight: "semibold", fill: rgb("{hc}"))[{esc(who)}] \\
  #v(2pt)
  #text(font: "Segoe UI", size: 8.4pt, fill: rgb("{HEX_SLATE}"))[{esc(desc)}]
]""")
            arr = f"align(center + horizon)[#text(size: 13pt, fill: rgb(\"{HEX_MUTED}\"))[▸]]"
            body = f"""#grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.55cm, {', '.join(c_blks)})
#v(0.32cm)
#text(font: "Segoe UI", size: 10.0pt, weight: "semibold", fill: rgb("{HEX_NAVY}"))[Tiến trình phối hợp theo 4 giai đoạn]
#v(0.16cm)
#grid(columns: (1fr, 0.45cm, 1fr, 0.45cm, 1fr, 0.45cm, 1fr), column-gutter: 0pt,
  {st_blks[0]}, {arr}, {st_blks[1]}, {arr}, {st_blks[2]}, {arr}, {st_blks[3]}
)"""

        elif k == "overview":
            c_blks = []
            for ci, (ct, ck, items) in enumerate(s["cols"]):
                _, hc = RGB_MAP[ck]
                lb = f"0.5pt + rgb(\"{HEX_LINE}\")" if ci > 0 else "none"
                pl = "12pt" if ci > 0 else "0pt"
                c_blks.append(f"""block(width: 100%, stroke: (left: {lb}), inset: (left: {pl}, top: 2pt, bottom: 4pt))[
  #text(font: "Segoe UI", size: 11.6pt, weight: "semibold", fill: rgb("{hc}"))[{esc(ct)}]
  #v(4pt)
  #line(length: 100%, stroke: 0.9pt + rgb("{hc}"))
  #v(7pt)
  {typ_bullets(items, size="9.7pt", space="0.76em", leading="0.64em")}
]""")
            p_blks = []
            for st, who, ck, bts in s["pipeline"]:
                _, hc = RGB_MAP[ck]
                p_blks.append(f"""block(width: 100%, height: 4.35cm, fill: rgb("{HEX_PANEL}"), stroke: (top: 2.2pt + rgb("{hc}"), rest: 0.45pt + rgb("{HEX_LINE}")), inset: 10pt)[
  #text(font: "Segoe UI", size: 9.4pt, weight: "bold", fill: rgb("{HEX_NAVY}"))[{esc(st)}] #h(1fr) #text(font: "Segoe UI", size: 8.5pt, weight: "semibold", fill: rgb("{hc}"))[{esc(who)}]
  #v(4pt)
  #line(length: 100%, stroke: 0.45pt + rgb("{HEX_LINE}"))
  #v(6pt)
  {typ_bullets(bts, size="9.0pt", space="0.68em", leading="0.60em")}
]""")
            arr = f"align(center + horizon)[#text(size: 13pt, weight: \"bold\", fill: rgb(\"{HEX_NAVY}\"))[→]]"
            body = f"""#grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.5cm, {', '.join(c_blks)})
#v(0.50cm)
#text(font: "Segoe UI", size: 10.4pt, weight: "semibold", fill: rgb("{HEX_NAVY}"))[{esc(s['pipeline_title'])}]
#v(0.14cm)
#line(length: 100%, stroke: 0.5pt + rgb("{HEX_LINE}"))
#v(0.26cm)
#grid(columns: (1fr, 0.48cm, 1fr, 0.48cm, 1fr, 0.48cm, 1fr), column-gutter: 0pt,
  {p_blks[0]}, {arr}, {p_blks[1]}, {arr}, {p_blks[2]}, {arr}, {p_blks[3]}
)"""

        elif k == "top_table_bottom_chart":
            dw, dh = typ_fit_img(s["fig"], 27.1, 7.60)
            body = f"""#grid(columns: (1.02fr, 1.72fr), column-gutter: 0.52cm, align: top,
  block(width: 100%, height: 3.20cm, fill: rgb("{HEX_PANEL}"), stroke: (left: 2.5pt + rgb("{HEX_NAVY}")), inset: (x: 11pt, y: 6pt))[
    #text(font: "Segoe UI", size: 9.8pt, weight: "bold", fill: rgb("{HEX_NAVY}"))[{esc(s['callout_title'])}]
    #v(3pt)
    {typ_bullets(s['callout_items'], size="8.6pt", space="0.50em", leading="0.52em", show_dot=False)}
  ],
  [
    {typ_booktabs(s['headers'], s['rows'], font_size="8.7pt", inset_y="4.4pt", col_widths=s['col_widths'])}
  ]
)
#v(0.14cm)
#align(center)[
  #image("/03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/assets/slide_charts/{s['fig']}", width: {dw:.2f}cm, height: {dh:.2f}cm)
  #v(2pt)
  #text(font: "Segoe UI", size: 8.5pt, fill: rgb("{HEX_MUTED}"))[{esc(s['fig_cap'])}]
]"""

        elif k == "kpi4_chart_banner":
            k_blks = []
            for val, lbl, ck in s["kpis"]:
                _, hc = RGB_MAP[ck]
                k_blks.append(f"""block(width: 100%, height: 1.62cm, fill: rgb("{HEX_PANEL}"), stroke: (top: 2.4pt + rgb("{hc}")), inset: (x: 10pt, y: 4pt))[
  #text(font: "Segoe UI", size: 18.0pt, weight: "bold", fill: rgb("{hc}"))[{esc(val)}] \\
  #v(1pt)
  #text(font: "Segoe UI", size: 8.4pt, weight: "semibold", fill: rgb("{HEX_SLATE}"))[{esc(lbl)}]
]""")
            dw, dh = typ_fit_img(s["fig"], 27.1, 8.35)
            body = f"""#grid(columns: (1fr, 1fr, 1fr, 1fr), column-gutter: 0.50cm, {', '.join(k_blks)})
#v(0.14cm)
#align(center)[#image("/03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/assets/slide_charts/{s['fig']}", width: {dw:.2f}cm, height: {dh:.2f}cm)]
#v(0.14cm)
#block(width: 100%, height: 1.12cm, fill: rgb("{HEX_TEAL_SOFT}"), stroke: (left: 2.6pt + rgb("{HEX_TEAL}")), inset: (x: 12pt, y: 4pt))[
  #align(horizon)[#set par(leading: 0.54em)
    #text(font: "Segoe UI", size: 9.1pt)[#text(weight: "semibold", fill: rgb("{HEX_TEAL}"))[{esc(s['banner_prefix'])}] #h(3pt) #text(fill: rgb("{HEX_INK}"))[{esc(s['banner'])}]]]
]"""

        elif k == "hero_top_3cards":
            dw, dh = typ_fit_img(s["fig"], 27.1, 8.20)
            c_blks = []
            for ct, ck, btxt in s["cards"]:
                _, hc = RGB_MAP[ck]
                c_blks.append(f"""block(width: 100%, height: 3.05cm, fill: rgb("{HEX_PANEL}"), stroke: (top: 2.2pt + rgb("{hc}")), inset: 9pt)[
  #text(font: "Segoe UI", size: 10.5pt, weight: "bold", fill: rgb("{hc}"))[{esc(ct)}] \\
  #v(4pt)
  #set par(leading: 0.62em)
  #text(font: "Segoe UI", size: 9.3pt, fill: rgb("{HEX_SLATE}"))[{esc(btxt)}]
]""")
            body = f"""#align(center)[#image("/03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/assets/slide_charts/{s['fig']}", width: {dw:.2f}cm, height: {dh:.2f}cm)]
#v(0.18cm)
#grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.55cm, {', '.join(c_blks)})"""

        elif k == "chart_kpi":
            _, hc = RGB_MAP[s["kpi_color"]]
            _, sc0 = RGB_MAP[s["sub_kpis"][0][2]]
            _, sc1 = RGB_MAP[s["sub_kpis"][1][2]]
            dw, dh = typ_fit_img(s["fig"], 17.3, 11.45)
            body = f"""#grid(columns: (1.76fr, 1fr), column-gutter: 0.55cm, align: (center + horizon, top),
  [
    #image("/03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/assets/slide_charts/{s['fig']}", width: {dw:.2f}cm, height: {dh:.2f}cm)
    #v(4pt)
    #text(font: "Segoe UI", size: 8.5pt, fill: rgb("{HEX_MUTED}"))[{esc(s['fig_cap'])}]
  ],
  block(width: 100%, height: 12.15cm, fill: rgb("{HEX_PANEL}"), stroke: (top: 2.4pt + rgb("{hc}")), inset: 12pt)[
    #text(font: "Segoe UI", size: 25pt, weight: "bold", fill: rgb("{hc}"))[{esc(s['kpi'])}] \\
    #v(3pt)
    #text(font: "Segoe UI", size: 10.2pt, weight: "semibold", fill: rgb("{HEX_NAVY}"))[{esc(s['kpi_label'])}] \\
    #v(2pt)
    #set par(leading: 0.58em)
    #text(font: "Segoe UI", size: 9.0pt, fill: rgb("{HEX_SLATE}"))[{esc(s['kpi_sub'])}]
    #v(7pt)
    #line(length: 100%, stroke: 0.5pt + rgb("{HEX_LINE}"))
    #v(7pt)
    #grid(columns: (1fr, 1fr), column-gutter: 0.25cm,
      [#text(font: "Segoe UI", size: 15.5pt, weight: "bold", fill: rgb("{sc0}"))[{esc(s['sub_kpis'][0][0])}] \\ #v(1pt) #text(font: "Segoe UI", size: 8.5pt, fill: rgb("{HEX_SLATE}"))[{esc(s['sub_kpis'][0][1])}]],
      block(stroke: (left: 0.5pt + rgb("{HEX_LINE}")), inset: (left: 8pt))[#text(font: "Segoe UI", size: 15.5pt, weight: "bold", fill: rgb("{sc1}"))[{esc(s['sub_kpis'][1][0])}] \\ #v(1pt) #text(font: "Segoe UI", size: 8.5pt, fill: rgb("{HEX_SLATE}"))[{esc(s['sub_kpis'][1][1])}]],
    )
    #v(7pt)
    #line(length: 100%, stroke: 0.5pt + rgb("{HEX_LINE}"))
    #v(7pt)
    #text(font: "Segoe UI", size: 10.0pt, weight: "semibold", fill: rgb("{HEX_NAVY}"))[{esc(s['panel_title'])}]
    #v(6pt)
    {typ_bullets(s['bullets'], size="9.0pt", space="0.72em", leading="0.62em")}
  ]
)"""

        elif k == "booktabs_3cards":
            c_blks = []
            for ct, ck, btxt in s["cards"]:
                _, hc = RGB_MAP[ck]
                c_blks.append(f"""block(width: 100%, height: 4.15cm, fill: rgb("{HEX_PANEL}"), stroke: (top: 2.2pt + rgb("{hc}")), inset: 12pt)[
  #text(font: "Segoe UI", size: 11.2pt, weight: "bold", fill: rgb("{hc}"))[{esc(ct)}] \\
  #v(6pt)
  #set par(leading: 0.68em)
  #text(font: "Segoe UI", size: 9.8pt, fill: rgb("{HEX_SLATE}"))[{esc(btxt)}]
]""")
            body = f"""{typ_booktabs(s['headers'], s['rows'], font_size="9.0pt", inset_y="6.2pt", highlight_rows=s.get('highlight_rows'), col_widths=s.get('col_widths'))}
#v(0.85cm)
#grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.55cm, {', '.join(c_blks)})"""

        elif k == "qa_cards":
            c_blks = []
            for ct, ck, items in s["cards"]:
                _, hc = RGB_MAP[ck]
                c_blks.append(f"""block(width: 100%, height: 10.10cm, fill: rgb("{HEX_PANEL}"), stroke: (top: 2.4pt + rgb("{hc}")), inset: 13pt)[
  #text(font: "Segoe UI", size: 11.8pt, weight: "bold", fill: rgb("{hc}"))[{esc(ct)}]
  #v(5pt)
  #line(length: 100%, stroke: 0.5pt + rgb("{HEX_LINE}"))
  #v(8pt)
  {typ_bullets(items, size="9.8pt", space="0.82em", leading="0.68em")}
]""")
            body = f"""#grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.55cm, {', '.join(c_blks)})
#v(0.42cm)
#block(width: 100%, height: 1.28cm, fill: rgb("{HEX_TEAL_SOFT}"), stroke: (left: 2.6pt + rgb("{HEX_TEAL}")), inset: (x: 12pt, y: 6pt))[
  #align(horizon)[#text(font: "Segoe UI", size: 9.6pt, weight: "semibold", fill: rgb("{HEX_NAVY}"))[{esc(s['bottom_note'])}]]
]"""

        elif k == "dual_img":
            ldw, ldh = typ_fit_img(s["left_fig"], 13.0, 9.65)
            rdw, rdh = typ_fit_img(s["right_fig"], 13.0, 9.65)
            body = f"""#grid(columns: (1fr, 1fr), column-gutter: 0.55cm, align: center + horizon,
  [
    #image("/03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/assets/slide_charts/{s['left_fig']}", width: {ldw:.2f}cm, height: {ldh:.2f}cm)
    #v(3pt)
    #text(font: "Segoe UI", size: 8.5pt, fill: rgb("{HEX_MUTED}"))[{esc(s['left_cap'])}]
  ],
  [
    #image("/03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/assets/slide_charts/{s['right_fig']}", width: {rdw:.2f}cm, height: {rdh:.2f}cm)
    #v(3pt)
    #text(font: "Segoe UI", size: 8.5pt, fill: rgb("{HEX_MUTED}"))[{esc(s['right_cap'])}]
  ]
)
#v(0.16cm)
#block(width: 100%, height: 1.08cm, fill: rgb("{HEX_TEAL_SOFT}"), stroke: (left: 2.6pt + rgb("{HEX_TEAL}")), inset: (x: 11pt, y: 4pt))[
  #align(horizon)[#set par(leading: 0.54em)
    #text(font: "Segoe UI", size: 9.2pt, fill: rgb("{HEX_INK}"))[{esc(s['bottom_note'])}]]
]"""

        elif k == "booktabs":
            tail = ""
            if s.get("bottom_note"):
                tail = f"""#v(0.42cm)
#block(width: 100%, fill: rgb("{HEX_TEAL_SOFT}"), stroke: (left: 2.6pt + rgb("{HEX_TEAL}")), inset: (x: 11pt, y: 8pt))[
  #set par(leading: 0.58em)
  #text(font: "Segoe UI", size: 9.4pt, fill: rgb("{HEX_INK}"))[{esc(s['bottom_note'])}]
]"""
            body = typ_booktabs(s["headers"], s["rows"], font_size="8.6pt", inset_y="6.8pt",
                                highlight_rows=s.get("highlight_rows"), col_widths=s.get("col_widths")) + tail

        pages.append(f"""
#grid(columns: (0.20cm, 1fr), column-gutter: 0pt,
  rect(width: 0.20cm, height: 100%, fill: rgb("{HEX_NAVY}")),
  pad(left: 1.05cm, right: 1.05cm, top: 0.36cm, bottom: 0.28cm)[
    #grid(columns: (1fr, auto), align: horizon,
      text(font: "Segoe UI", size: 9.0pt, fill: rgb("{HEX_MUTED}"))[{esc(s['section'])}],
      [#text(font: "Segoe UI", size: 9.0pt, weight: "semibold", fill: rgb("{HEX_SLATE}"))[{esc(s['speaker'])}] #h(5pt) #box(baseline: 0pt, circle(radius: 2.8pt, fill: rgb("{sp_hex}")))]
    )
    #v(0.08cm)
    #text(font: "Segoe UI", size: 17.2pt, weight: "bold", fill: rgb("{HEX_NAVY}"))[{esc(s['title'])}]
    #v(0.10cm)
    #place(line(length: 100%, stroke: 0.6pt + rgb("{HEX_LINE}")))
    #place(line(length: 2.8cm, stroke: 2.0pt + rgb("{sp_hex}")))
    #v(0.24cm)
    {body}
    #v(1fr)
    #line(length: 100%, stroke: 0.45pt + rgb("{HEX_LINE}"))
    #v(3pt)
    #text(font: "Segoe UI", size: 8.5pt, fill: rgb("{HEX_MUTED}"))[
      Nhóm 20 · Phân loại tình trạng sỏi túi mật (UCI Gallstone) · {esc(s['footer'])} #h(1fr) #text(weight: "semibold", fill: rgb("{HEX_NAVY}"))[{esc(s['num'])}]
    ]
  ]
)""")

    src = """#set document(title: "Slide thuyết trình — Nhóm 20 (UCI Gallstone)", author: "Nhóm 20 — VNU-HUS")
#set page(width: 29.7cm, height: 16.7cm, margin: 0pt, fill: white)
#set text(font: "Segoe UI", lang: "vi")
#set par(justify: false)
""" + "\n#pagebreak()\n".join(pages)

    with open(TEMP_TYP, "w", encoding="utf-8") as f:
        f.write(src)
    typst.compile(TEMP_TYP, output=OUT_PDF, root=ROOT)
    # Dọn tệp trung gian .typ sau khi biên dịch thành công
    if os.path.exists(TEMP_TYP):
        os.remove(TEMP_TYP)
    doc = pymupdf.open(OUT_PDF)
    print(f"[OK] Executive PDF Slides: {OUT_PDF} ({len(doc)} pages, {os.path.getsize(OUT_PDF)/(1024*1024):.2f} MiB)")


def main():
    generate_slide_charts()
    d = load_data()
    slides = build_slides(d)
    make_pptx(slides)
    make_pdf(slides)


if __name__ == "__main__":
    main()
