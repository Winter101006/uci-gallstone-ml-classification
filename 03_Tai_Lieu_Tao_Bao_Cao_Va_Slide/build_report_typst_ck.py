# -*- coding: utf-8 -*-
"""
================================================================================
SINH BÁO CÁO BÀI TẬP LỚN (MỤC 2.1 – 2.4c) — ĐEN-TRẮNG CỔ ĐIỂN VNU-HUS
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm
        trên bộ dữ liệu UCI Gallstone
Đầu ra:
  1. 01_Ban_Bao_Cao_Report/PhamNgocHuan_20_report.pdf (Typst, A4, Times New Roman 13pt)
  2. 03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/PhamNgocHuan_20_report.tex (XeLaTeX đồng bộ 100%)
Bố cục chuẩn học thuật:
  Bìa tối giản (1 dòng tiêu đề) -> Thông tin Dự án & Phân công 4 giai đoạn
  -> Mục lục -> Danh sách hình vẽ -> Danh sách bảng -> Chương 1..4
  -> Tài liệu tham khảo -> Phụ lục A (cặp 5 thành phần PCA & Kernel PCA Cosine).
================================================================================
"""

import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd
import pymupdf
import typst
from PIL import Image

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_TAB = os.path.join(ROOT, "02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu", "outputs_tables_figures")
OUT_PDF = os.path.join(ROOT, "01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom", "01_Ban_Bao_Cao_Report", "PhamNgocHuan_20_report.pdf")
OUT_TEX = os.path.join(ROOT, "03_Tai_Lieu_Tao_Bao_Cao_Va_Slide", "PhamNgocHuan_20_report.tex")
TEMP_TYP = os.path.join(ROOT, "03_Tai_Lieu_Tao_Bao_Cao_Va_Slide", "_report_ck_build.typ")

NBH = "\u2011"
COMPOUND_TERMS = [
    "ROC-AUC", "RT-AUC", "K-NN", "K-Means", "Ledoit-Wolf", "Yeo-Johnson",
    "Davies-Bouldin", "Calinski-Harabasz", "Holm-Bonferroni", "Round-trip",
    "Mann-Whitney", "Precision-Recall", "F1-Macro", "F1-M", "Log-odds",
    "Z-score", "VNU-HUS", "0-based", "quasi-separation", "bit-for-bit",
    "scikit-learn", "Support-vector", "machine learning-based", "ε-SVR",
    "Out-of-Fold", "5-fold", "Kolmogorov-Smirnov", "SVR-L", "SVR-RBF",
    "outer-train", "outer-test", "inner-CV", "p-value",
]


def protect_hyphens(s):
    for tok in COMPOUND_TERMS:
        if tok in s:
            s = s.replace(tok, tok.replace("-", NBH))
    return s


def rcsv(rel):
    return pd.read_csv(os.path.join(OUT_TAB, rel))


def esc(val):
    s = str(val)
    if s in ("nan", "None"):
        return "—"
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = protect_hyphens(s)
    for a, b in [
        ("\\", "\\\\"), ("#", "\\#"), ("$", "\\$"), ("@", "\\@"),
        ("*", "\\*"), ("_", "\\_"), ("<", "\\<"), (">", "\\>"),
        ("[", "\\["), ("]", "\\]"), ("`", "\\`"), ("~", "\\~"),
    ]:
        s = s.replace(a, b)
    return s


def esc_tex(val):
    s = str(val)
    if s in ("nan", "None"):
        return "--"
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = s.replace("−", "-").replace("–", "--").replace("—", "---").replace("‑", "-")
    s = s.replace("≥", r"$\ge$").replace("≤", r"$\le$").replace("×", r"$\times$")
    s = s.replace("⊂", r"$\subset$").replace("↔", r"$\leftrightarrow$")
    s = s.replace("α", r"$\alpha$").replace("γ", r"$\gamma$").replace("ε", r"$\varepsilon$")
    s = s.replace("ρ", r"$\rho$").replace("σ", r"$\sigma$").replace("∞", r"$\infty$")
    s = s.replace("Δ", r"$\Delta$").replace("±", r"$\pm$").replace("→", r"$\rightarrow$")
    s = s.replace("↑", r"$\uparrow$").replace("↓", r"$\downarrow$").replace("ℝ", r"$\mathbb{R}$")
    s = s.replace("∈", r"$\in$").replace("ŷ", r"$\hat{y}$")
    s = s.replace("₁", r"$_1$").replace("₀", r"$_0$").replace("₂", r"$_2$")
    s = s.replace("‖", r"$\|$").replace("ᵀ", r"$^\top$")
    s = s.replace("⁻⁹", r"$^{-9}$").replace("⁻⁶", r"$^{-6}$").replace("⁻⁴", r"$^{-4}$")
    s = s.replace("⁻³", r"$^{-3}$").replace("⁻²", r"$^{-2}$").replace("⁻¹", r"$^{-1}$")
    s = s.replace("⁻⁵", r"$^{-5}$").replace("⁻¹⁵", r"$^{-15}$")
    s = s.replace("³", r"$^{3}$").replace("²", r"$^{2}$")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("~", r"\textasciitilde{}")]:
        s = s.replace(a, b)
    return s


def fnum(val, dec=4):
    try:
        v = float(val)
        if pd.isna(v):
            return "—"
        q = Decimal("1").scaleb(-dec)
        dv = Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP)
        if dv == 0:
            dv = abs(dv)
        return str(dv)
    except Exception:
        return str(val)


def fnum_s(val, dec=4):
    s = fnum(val, dec)
    if s == "—":
        return s
    try:
        v = float(val)
        if v > 0 and not s.startswith("+") and float(s) != 0:
            return "+" + s
        if v < 0 and float(s) != 0:
            return s.replace("-", "−", 1)
    except Exception:
        pass
    return s


def fmt_sci_typst(val, dec=2):
    try:
        v = float(val)
        if pd.isna(v):
            return "—"
        if v == 0:
            return "0"
        s = f"{v:.{dec}e}"
        mant, exp = s.split("e")
        return f"${mant} times 10^({int(exp)})$"
    except Exception:
        return esc(val)


def fmt_sci_tex(val, dec=2):
    try:
        v = float(val)
        if pd.isna(v):
            return "--"
        if v == 0:
            return "0"
        s = f"{v:.{dec}e}"
        mant, exp = s.split("e")
        return rf"${mant} \times 10^{{{int(exp)}}}$"
    except Exception:
        return esc_tex(val)


def fpct(val, dec=2):
    try:
        v = float(val)
        if pd.isna(v):
            return "—"
        return f"{fnum(v, dec)}%"
    except Exception:
        return str(val)


def fmt_oob(val):
    if pd.isna(val) or str(val).strip() in ("", "N/A", "nan", "None"):
        return "N/A"
    return str(int(float(val)))


def fmt_model(m):
    return {
        "SVM Linear": "SVM Tuyến tính",
        "SVM RBF": "SVM RBF",
        "Logistic": "Hồi quy Logistic",
        "GaussianNB": "Gaussian Naïve Bayes",
        "K-NN": "K-NN",
        "K-NN Reg": "K-NN Regression",
        "SVR Linear": "SVR Tuyến tính",
        "SVR RBF": "SVR RBF",
        "Dummy (mean)": "Dummy (trung bình)",
        "Dummy (most_frequent)": "Phân lớp đa số",
        "GaussianNB (Yeo-Johnson 6 xét nghiệm)": "GaussianNB + Yeo-Johnson (6 XN)",
        "Logistic (Không điều chuẩn C=inf)": "Logistic (không điều chuẩn)",
    }.get(str(m), str(m))


def fmt_params(p):
    s = str(p)
    s = s.replace("strategy=most_frequent", "Đoán lớp đa số")
    s = s.replace("kpca=cosine", "nhân Cosine").replace("kpca=rbf", "nhân RBF")
    s = s.replace("uniform", "đều").replace("distance", "nghịch đảo")
    s = s.replace("C=inf", "C = ∞").replace("C=", "C = ").replace("K=", "K = ")
    s = s.replace("vs=", "làm mượt ").replace("γ=", "γ = ").replace("ε=", "ε = ").replace("p=", "p = ")
    s = s.replace("100.0", "100").replace("10.0", "10").replace("5.0", "5").replace("1.0", "1")
    s = s.replace("1e-09", "10⁻⁹").replace("1e-06", "10⁻⁶").replace("1e-04", "10⁻⁴")
    s = s.replace("1e-03", "10⁻³").replace("1e-02", "10⁻²").replace("1e-01", "10⁻¹")
    s = s.replace("1e+00", "1.0").replace("5e-01", "0.5").replace("5e-02", "0.05")
    return s


def fmt_sp(s):
    return {"raw": "Gốc 32D", "pca": "PCA 10D", "kpca": "KPCA 10D", "pca11": "PCA 11D", "kpca11": "KPCA 11D"}.get(str(s), str(s))


def fmt_pair_vn(s):
    return str(s).replace("SVR Linear", "SVR Tuyến tính").replace("K-NN Reg", "K-NN Regression")


def load_data():
    return {
        "audit39": rcsv("muc_2_1_tien_xu_ly/bang_01_kiem_toan_39_cot_va_quyet_dinh_loc.csv"),
        "label_chk": rcsv("muc_2_1_tien_xu_ly/bang_02_doi_chieu_ma_nhan_va_nguon.csv"),
        "tbw_chk": rcsv("muc_2_1_tien_xu_ly/bang_03_kiem_toan_bat_nhat_TBW_va_bien_hiem.csv"),
        "scale_chk": rcsv("muc_2_1_tien_xu_ly/bang_04_kiem_chung_chuan_hoa_3_ty_le.csv"),
        "eda_desc": rcsv("muc_2_1_tien_xu_ly/bang_05_thong_ke_mo_ta_truoc_sau_xu_ly.csv"),
        "pca_sum": rcsv("muc_2_2_giam_chieu_pca_kpca/bang_01_tong_hop_pca_va_do_nhay_32scale.csv"),
        "spca": rcsv("muc_2_2_giam_chieu_pca_kpca/bang_02_so_sanh_pca5_vs_sparsepca5.csv"),
        "kpca_ker": rcsv("muc_2_2_giam_chieu_pca_kpca/bang_05_so_sanh_nhan_kernel_pca.csv"),
        "sig_chk": rcsv("muc_2_2_giam_chieu_pca_kpca/bang_07_kiem_chung_pho_kernel_sigmoid.csv"),
        "km_eval": rcsv("muc_2_3_phan_cum_kmeans/bang_02_danh_gia_kmeans_k2_doi_chieu_nhan.csv"),
        "km_cross": rcsv("muc_2_3_phan_cum_kmeans/bang_03_bang_cheo_cum_32D_vs_nhan_va_ho_so_cum.csv"),
        "knn9": rcsv("muc_2_4a_phan_loai_knn/bang_02_ket_qua_KNN_9_kich_ban.csv"),
        "nblr_ext": rcsv("muc_2_4b_phan_loai_nb_logistic/bang_04_khao_sat_YeoJohnson_va_Unreg_Logistic.csv"),
        "main15": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv"),
        "cls_ncv": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_03_nested_cv_5x5.csv"),
        "cls_stat": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_04_kiem_dinh_bootstrap_va_mcnemar.csv"),
        "cls_folds": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_07_nhat_ky_outer_fold_nested_cv_phan_loai.csv"),
        "cls_3sp": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_08_doi_chieu_3_ty_le_va_nested_cv_32D.csv"),
        "cls_swap": rcsv("muc_2_4d_tong_hop_4_mo_hinh/bang_09_hoan_doi_lop_duong_0_vs_1_4_1.csv"),
        "oof_audit": rcsv("muc_2_4c_tao_dau_ra_oof/bang_01_kiem_toan_dau_ra_oof_logistic_3_ty_le.csv"),
        "oof_corr": rcsv("muc_2_4c_tao_dau_ra_oof/bang_02_tuong_quan_dau_ra_oof_voi_dac_trung_sinh_hoc.csv"),
        "knn_r6": rcsv("muc_2_4c_hoi_quy_knn/bang_02_ket_qua_KNN_Regression_6_kich_ban_chinh.csv"),
        "svr_r12": rcsv("muc_2_4c_hoi_quy_svr/bang_01_ket_qua_SVR_12_kich_ban_chinh.csv"),
        "dummy_reg": rcsv("muc_2_4c_hoi_quy_svr/bang_02_doi_chung_Dummy_Regressor.csv"),
        "svr_conv": rcsv("muc_2_4c_hoi_quy_svr/bang_04_kiem_toan_hoi_tu_SVR.csv"),
        "reg_18": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_01_tong_hop_18_cau_hinh_hoi_quy.csv"),
        "reg_41": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv"),
        "reg_ncv": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_03_nested_cv_5x5_hoi_quy.csv"),
        "reg_stat": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_04_kiem_dinh_bootstrap_6_cap_hoi_quy.csv"),
        "reg_ext": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_05_doi_chieu_thang_prob_vs_logit_va_kpca11.csv"),
        "res_corr": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_06_phan_tich_phan_du_va_tuong_quan_dau_vao.csv"),
        "top_err": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_07_top_ca_sai_so_lon_nhat.csv"),
        "reg_278": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_08_do_nhay_bo_dong_278_4_1.csv"),
        "reg_folds": rcsv("muc_2_4c_tong_hop_hoi_quy/bang_09_nhat_ky_outer_fold_nested_cv_hoi_quy_goiB.csv"),
    }


def plain_table(caption, headers, rows, col_widths=None, aligns=None, font_size="9.5pt", inset_y="5.5pt", inset_x="5pt"):
    n = len(headers)
    cols = f"({', '.join(col_widths)})" if col_widths else f"({', '.join(['1fr']*n)})"
    al = f"({', '.join(aligns)})" if aligns else f"({', '.join(['center']*n)})"
    hc = ", ".join(f"[*{esc(h)}*]" for h in headers)
    rbody = ",\n    ".join(", ".join(f"[{c}]" for c in r) for r in rows)
    return f"""#block(width: 100%, above: 6pt, below: 6pt, breakable: false)[
  #align(center)[#text(size: 12.8pt, weight: "bold")[{esc(caption)}]]
  #v(5pt)
  #set text(size: {font_size}, font: "Times New Roman")
  #set par(justify: false, leading: 0.50em, spacing: 0.36em)
  #table(
    columns: {cols},
    align: {al},
    inset: (x: {inset_x}, y: {inset_y}),
    stroke: 0.5pt + black,
    fill: (x, y) => if y == 0 {{ rgb("#f3f3f3") }} else {{ white }},
    table.header({hc}),
    {rbody}
  )
]"""


def bw_table(caption, headers, rows, col_widths=None, aligns=None, font_size="8.0pt", inset_y="2.7pt", inset_x="3.3pt", note=None):
    n = len(headers)
    cols = f"({', '.join(col_widths)})" if col_widths else f"({', '.join(['1fr']*n)})"
    al = f"({', '.join(aligns)})" if aligns else f"({', '.join(['center']*n)})"
    hc = ", ".join(f"[{h}]" if h.startswith("$") or h.startswith("*") else f"[*{esc(h)}*]" for h in headers)
    rbody = ",\n      ".join(", ".join(f"[{c}]" for c in r) for r in rows)
    note_blk = (
        f"\n    #v(2.5pt)\n    #align(left)[#set par(justify: false, leading: 0.44em)\n"
        f"      #text(size: 8.3pt, style: \"italic\")[{note}]]"
        if note else ""
    )
    return f"""#figure(
  kind: table,
  supplement: [Bảng],
  caption: [{esc(caption)}],
)[
  #set text(size: {font_size}, font: "Times New Roman")
  #set par(justify: false, leading: 0.42em, spacing: 0.26em)
  #table(
    columns: {cols},
    align: {al},
    inset: (x: {inset_x}, y: {inset_y}),
    stroke: 0.5pt + black,
    fill: (x, y) => if y == 0 {{ rgb("#f3f3f3") }} else {{ white }},
    table.header({hc}),
    {rbody}
  ){note_blk}
]"""


def fig_box(rel_path, caption, max_w_cm=16.5, max_h_cm=6.0, appendix_num=None):
    full_p = os.path.join(OUT_TAB, rel_path)
    with Image.open(full_p) as im:
        iw, ih = im.size
    ar = iw / ih
    if max_w_cm / max_h_cm > ar:
        draw_h = max_h_cm
        draw_w = draw_h * ar
    else:
        draw_w = max_w_cm
        draw_h = draw_w / ar
    num_opt = f"\n  numbering: n => \"{appendix_num}\"," if appendix_num else ""
    return f"""#figure(
  kind: image,
  supplement: [Hình],{num_opt}
  caption: [{esc(caption)}],
)[
  #box(stroke: 0.4pt + rgb("#d0d0d0"), inset: 1.5pt)[
    #image("/02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu/outputs_tables_figures/{rel_path}", width: {draw_w:.2f}cm, height: {draw_h:.2f}cm)
  ]
]"""


def tex_table(caption, col_spec, headers, rows, font_cmd=r"\scriptsize", note=None):
    hc = " & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\"
    rbody = "\n".join(" & ".join(str(c) for c in r) + r" \\" for r in rows)
    note_tex = f"\n\\par\\smallskip\\raggedright\\textit{{\\footnotesize {note}}}" if note else ""
    return rf"""\begin{{table}}[htbp]
\centering
\caption{{{esc_tex(caption)}}}
{font_cmd}
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{{col_spec}}}
\toprule
{hc}
\midrule
{rbody}
\bottomrule
\end{{tabular}}{note_tex}
\end{{table}}
"""


def tex_fig(rel_path, caption, w="0.94"):
    return rf"""\begin{{figure}}[htbp]
\centering
\includegraphics[width={w}\textwidth]{{../02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu/outputs_tables_figures/{rel_path}}}
\caption{{{esc_tex(caption)}}}
\end{{figure}}
"""


def build_all(d):
    dropped = d["audit39"][d["audit39"]["Quyet_Dinh"] == "LOẠI"]
    pca41 = d["pca_sum"][d["pca_sum"]["Ty_Le"] == "4:1"].iloc[0]
    p11_col = "PC_11_Cum_HoiQuy (%)"
    kp41_cos = d["kpca_ker"][(d["kpca_ker"]["Ty_Le"] == "4:1") & (d["kpca_ker"]["Ma_Nhan"] == "cosine")].iloc[0]
    kp41_rbf = d["kpca_ker"][(d["kpca_ker"]["Ty_Le"] == "4:1") & (d["kpca_ker"]["Ma_Nhan"] == "rbf_001")].iloc[0] if "rbf_001" in d["kpca_ker"]["Ma_Nhan"].values else d["kpca_ker"][(d["kpca_ker"]["Ty_Le"] == "4:1") & (d["kpca_ker"]["Cau_Hinh_Nhan"].str.contains("0.01"))].iloc[0]
    sig0, sig1 = d["sig_chk"].iloc[0], d["sig_chk"].iloc[1]
    km_a, km_b, km_c = d["km_eval"].iloc[0], d["km_eval"].iloc[1], d["km_eval"].iloc[2]
    km_c0, km_c1 = d["km_cross"].iloc[0], d["km_cross"].iloc[1]
    conv = d["svr_conv"].iloc[0]
    n_outer_tot = len(d["reg_folds"])
    n_outer_conv = int((d["reg_folds"]["Outer_Fit_Status"] == 0).sum())
    nonconv_rf = d["reg_folds"][d["reg_folds"]["Outer_Fit_Status"] != 0]
    nonconv_desc = ", ".join(
        f"fold {int(r['Outer_Fold'])} ({fmt_model(r['Mo_Hinh'])} {fmt_sp(r['Khong_Gian'])})"
        for _, r in nonconv_rf.iterrows()
    ) if len(nonconv_rf) else "không có"

    def cn(m, sp):
        return d["cls_ncv"][(d["cls_ncv"]["Mo_Hinh"] == m) & (d["cls_ncv"]["Khong_Gian"] == sp)].iloc[0]

    def rn(m, sp):
        return d["reg_ncv"][(d["reg_ncv"]["Mo_Hinh"] == m) & (d["reg_ncv"]["Khong_Gian"] == sp)].iloc[0]

    def r41(m, sp):
        return d["reg_41"][(d["reg_41"]["Mo_Hinh"] == m) & (d["reg_41"]["Khong_Gian"] == sp)].iloc[0]

    def rs12(m, sp, rt):
        return d["svr_r12"][(d["svr_r12"]["Mo_Hinh"] == m) & (d["svr_r12"]["Khong_Gian"] == sp) & (d["svr_r12"]["Ty_Le"] == rt)].iloc[0]

    def rk6(sp, rt):
        return d["knn_r6"][(d["knn_r6"]["Khong_Gian"] == sp) & (d["knn_r6"]["Ty_Le"] == rt)].iloc[0]

    def rext(m, sp, tm, rt="4:1"):
        return d["reg_ext"][(d["reg_ext"]["Mo_Hinh"] == m) & (d["reg_ext"]["Khong_Gian"] == sp) & (d["reg_ext"]["Thang_Muc_Tieu"] == tm) & (d["reg_ext"]["Ty_Le"] == rt)].iloc[0]

    def gdum(rt):
        return d["dummy_reg"][(d["dummy_reg"]["Ty_Le"] == rt) & (d["dummy_reg"]["Thang_Muc_Tieu"] == "prob")].iloc[0]

    def gcls41(m, sp):
        return d["main15"][(d["main15"]["Mo_Hinh"] == m) & (d["main15"]["Khong_Gian"] == sp)].iloc[0]

    # Key live metrics
    sl_41, sr_41, kn_41 = r41("SVR Linear", "raw"), r41("SVR RBF", "raw"), r41("K-NN Reg", "raw")
    kn_p41 = r41("K-NN Reg", "pca11")
    sl_s41, sr_s41 = rs12("SVR Linear", "raw", "4:1"), rs12("SVR RBF", "raw", "4:1")
    sl_lg, sr_lg = rext("SVR Linear", "raw", "logit"), rext("SVR RBF", "raw", "logit")
    sl_kp, sr_kp = rext("SVR Linear", "kpca11", "prob"), rext("SVR RBF", "kpca11", "prob")
    o41, o73, o64 = d["oof_audit"].iloc[0], d["oof_audit"].iloc[1], d["oof_audit"].iloc[2]
    b_crp = d["audit39"][d["audit39"]["Ten_Cot_Goc"] == "C-Reactive Protein (CRP)"].iloc[0]
    b_vd = d["audit39"][d["audit39"]["Ten_Cot_Goc"] == "Vitamin D"].iloc[0]
    b_ast = d["audit39"][d["audit39"]["Ten_Cot_Goc"] == "Aspartat Aminotransferaz (AST)"].iloc[0]
    b_hyp = d["audit39"][d["audit39"]["Ten_Cot_Goc"] == "Hyperlipidemia"].iloc[0]
    bio0, bio1, bio2, bio3 = d["oof_corr"].iloc[0], d["oof_corr"].iloc[1], d["oof_corr"].iloc[2], d["oof_corr"].iloc[3]
    rc0, rc1, rc2 = d["res_corr"].iloc[0], d["res_corr"].iloc[1], d["res_corr"].iloc[2]
    e0, e1, e2 = d["top_err"].iloc[0], d["top_err"].iloc[1], d["top_err"].iloc[2]
    cls_n_pca10 = int((d["cls_folds"][d["cls_folds"]["Khong_Gian"] == "pca"]["So_Chieu_Chon"] == 10).sum())
    cls_n_pca_tot = int((d["cls_folds"]["Khong_Gian"] == "pca").sum())
    gnb_cos_n = int((d["cls_folds"][(d["cls_folds"]["Mo_Hinh"] == "GaussianNB") & (d["cls_folds"]["Khong_Gian"] == "kpca")]["KPCA_Kernel_Chon"] == "cosine").sum())
    svl_cos_n = int((d["cls_folds"][(d["cls_folds"]["Mo_Hinh"] == "SVM Linear") & (d["cls_folds"]["Khong_Gian"] == "kpca")]["KPCA_Kernel_Chon"] == "cosine").sum())
    lr_cos_n = int((d["cls_folds"][(d["cls_folds"]["Mo_Hinh"] == "Logistic") & (d["cls_folds"]["Khong_Gian"] == "kpca")]["KPCA_Kernel_Chon"] == "cosine").sum())
    svr_cos_n = int((d["cls_folds"][(d["cls_folds"]["Mo_Hinh"] == "SVM RBF") & (d["cls_folds"]["Khong_Gian"] == "kpca")]["KPCA_Kernel_Chon"] == "cosine").sum())
    knn_cos_n = int((d["cls_folds"][(d["cls_folds"]["Mo_Hinh"] == "K-NN") & (d["cls_folds"]["Khong_Gian"] == "kpca")]["KPCA_Kernel_Chon"] == "cosine").sum())
    mc_lin_rbf = d["cls_stat"][d["cls_stat"]["Cap_So_Sanh"].str.contains("SVM Linear vs SVM RBF")].iloc[0]
    mc_rbf_kp = d["cls_stat"][d["cls_stat"]["Cap_So_Sanh"].str.contains("Kernel PCA vs PCA")].iloc[0]
    n_mc_sig = int((d["cls_stat"]["McNemar_p_Holm"] < 0.05).sum())
    b_sl_kn = d["reg_stat"].iloc[0]
    b_sr_kn = d["reg_stat"].iloc[1]
    b_sl_sr = d["reg_stat"].iloc[2]
    b_sl_32_11 = d["reg_stat"].iloc[4]
    gnb_yj = d["nblr_ext"].iloc[0]
    gnb_kp41 = gcls41("GaussianNB", "kpca")
    gnb_r41 = gcls41("GaussianNB", "raw")
    svmrbf_r41 = gcls41("SVM RBF", "raw")
    svmlin_r41 = gcls41("SVM Linear", "raw")
    lr_r41 = gcls41("Logistic", "raw")
    knn_r41 = gcls41("K-NN", "raw")
    knn_kp41 = gcls41("K-NN", "kpca")
    knn_p_cls41 = gcls41("K-NN", "pca")
    svmrbf_kp41 = gcls41("SVM RBF", "kpca")
    svmrbf_p41 = gcls41("SVM RBF", "pca")

    # ---- BẢNG TRANG 2 ----
    tbl_members = plain_table(
        "Thành viên nhóm & Phân công thực hiện",
        ["Họ và tên", "Mã sinh viên", "Vai trò", "Phần việc kỹ thuật chung & Mô hình cá nhân"],
        [
            ["*Phạm Ngọc Huân*", "24002015", "Trưởng nhóm",
             "- *Giai đoạn 1 (Mục 2.1):* Kiểm toán Strict OOXML, lọc 39 → 32 thuộc tính sạch, khóa 3 tỷ lệ chia (4:1, 7:3, 6:4) và xây dựng bộ nạp dữ liệu thống nhất.\n- *Giai đoạn 3 (Mục 2.4a):* Mô hình *K láng giềng gần nhất (K‑NN)*.\n- *Giai đoạn 4 (Mục 2.4c & Đóng gói):* Mô hình *K‑NN Regression* (32D vs. PCA 11D), biên tập Báo cáo PDF/XeLaTeX, Slide, README và đại diện nộp bài."],
            ["*Nguyễn Tuấn Khôi*", "24002031", "Thành viên",
             "- *Giai đoạn 2 (Mục 2.2 & 2.3):* Giảm chiều *PCA & SparsePCA* (10D/11D) và phân cụm ẩn nhãn *K‑Means* (319 mẫu, kèm nhánh 31D bỏ Gender).\n- *Giai đoạn 3 (Mục 2.4a–b):* Mô hình sinh *Gaussian Naïve Bayes*, *Hồi quy Logistic L2*, tổng hợp 45 cấu hình phân loại & Nested CV 5×5.\n- *Giai đoạn 4 (Mục 2.4c):* Đầu ra *OOF Logistic* (Gói B lồng 2 cấp), tổng hợp 18 cấu hình hồi quy, Bootstrap, phần dư & độ nhạy dòng 278."],
            ["*Lê Phú Bình*", "24001978", "Thành viên",
             "- *Giai đoạn 2 (Mục 2.2):* Giảm chiều phi tuyến *Kernel PCA 10D* (4 cấu hình / 3 họ nhân PSD, kiểm chứng phổ sigmoid) và so sánh định lượng.\n- *Giai đoạn 3 (Mục 2.4a):* Mô hình *SVM Tuyến tính & RBF*, đối chứng *DummyClassifier*.\n- *Giai đoạn 4 (Mục 2.4c):* Mô hình *SVR Tuyến tính & SVR RBF* (32D vs. PCA 11D, ống ε, $N_(\"SV\")$, kiểm toán hội tụ, cắt ngưỡng [0, 1]) và *DummyRegressor*."],
        ],
        col_widths=["1.45fr", "0.95fr", "0.85fr", "3.45fr"],
        aligns=["left", "center", "center", "left"], font_size="9.4pt", inset_y="6.0pt", inset_x="5.5pt",
    )

    # ---- BẢNG CHƯƠNG 1 ----
    tbl_labels = bw_table(
        "Đối chiếu quy ước mã nhãn Gallstone Status theo bài báo gốc và từ điển UCI",
        ["Mã", "Quy ước làm việc", "Số mẫu", "Tỷ lệ", "Nữ / Nam", "CRP TB (TV)", "Vit. D TB (TV)", "TBFR TB"],
        [[f"*{int(r['Ma_Nhan'])}*", esc(r["Quy_Uoc_Lam_Viec"]), str(int(r["So_Mau"])), fpct(r["Ty_Le_Phan_Tram"]),
          f"{int(r['Nu_Gender_1'])} / {int(r['Nam_Gender_0'])}",
          f"{fnum(r['CRP_Mean'],2)} ({fnum(r['CRP_Median'],2)})",
          f"{fnum(r['VitaminD_Mean'],2)} ({fnum(r['VitaminD_Median'],2)})",
          fpct(r["TBFR_Mean"])] for _, r in d["label_chk"].iterrows()],
        col_widths=["0.42fr", "1.82fr", "0.58fr", "0.62fr", "0.74fr", "1.05fr", "1.08fr", "0.72fr"],
        font_size="7.9pt", inset_y="2.7pt",
        note="Mâu thuẫn nhãn gốc: phần Methods của Esen et al. (2024) gán 1 = có sỏi và liệt kê 90 nữ + 68 nam (= 158), nhưng cùng đoạn lại ghi tổng 161. Abstract, từ điển UCI #1150 và bài PLOS ONE ghi 0 = có sỏi (161), 1 = đối chứng (158); trang UCI hiển thị 320 dòng do tính cả tiêu đề (XLSX sạch có 319 bản ghi). Nhóm giữ nguyên dữ liệu thô, dùng nhãn trung tính theo Methods.",
    )

    tbl_swap = bw_table(
        "Kiểm chứng hoán đổi lớp dương (Mã 1 theo Methods vs. Mã 0 theo UCI/Abstract) — SVM RBF 32D (4:1)",
        ["Lớp dương chọn", "TP/FP/TN/FN", "Acc", "Recall", "Spec", "Precision", "F1 dương", "F1‑M", "AUC", "AP", "MCC"],
        [[esc(r["Lop_Duong"]), f"{int(r['TP'])}/{int(r['FP'])}/{int(r['TN'])}/{int(r['FN'])}",
          fpct(r["Acc (%)"]), fpct(r["Recall_Lop_Duong (%)"]), fpct(r["Specificity (%)"]),
          fpct(r["Precision (%)"]), fnum(r["F1_Lop_Duong"]), fnum(r["F1_Macro"]),
          fnum(r["ROC_AUC"]), fnum(r["AP"]), fnum(r["MCC"])]
         for _, r in d["cls_swap"].iterrows()],
        col_widths=["1.96fr", "0.86fr", "0.54fr", "0.56fr", "0.54fr", "0.62fr", "0.60fr", "0.50fr", "0.52fr", "0.50fr", "0.52fr"],
        aligns=["left", "center", "center", "center", "center", "center", "center", "center", "center", "center", "center"],
        font_size="7.6pt", inset_y="2.5pt",
        note="Khi đảo lớp dương đồng thời đảo chiều điểm quyết định (−score), Acc (89.06%), F1‑Macro, ROC‑AUC (0.9307) và MCC bất biến; Recall và Specificity hoán đổi cho nhau (84.38% ↔ 93.75%).",
    )

    role_map = {
        "Hepatic Fat Accumulation (HFA)": "Ngoài mục tiêu (siêu âm)",
        "Body Mass Index (BMI)": "Biến dẫn xuất",
        "Glomerular Filtration Rate (GFR)": "Biến dẫn xuất",
        "Comorbidity": "Biến tổng hợp",
        "Obesity (%)": "Lỗi nhập cực trị",
        "Lean Mass (LM) (%)": "Gần cộng tuyến",
    }
    tbl_dropped = bw_table(
        "Danh sách 6 thuộc tính bị loại (phân theo vai trò) để giữ 32 đặc trưng ngoài siêu âm",
        ["Thuộc tính loại bỏ", "Vai trò / Nhóm", "Lý do loại khỏi 32 thuộc tính giữ lại"],
        [[esc(r["Ten_Cot_Goc"]), esc(role_map.get(r["Ten_Cot_Goc"], r["Vai_Tro"])), esc(r["Ghi_Chu_Ly_Do"])] for _, r in dropped.iterrows()],
        col_widths=["1.98fr", "1.30fr", "3.30fr"], aligns=["left", "center", "left"], font_size="7.8pt", inset_y="2.5pt",
    )

    def fmt_audit_action(r):
        idx = int(r["Chi_So_Python_0based"])
        tp = str(r["Loai_Kiem_Toan"])
        if idx in (168, 178, 300):
            return "Giữ / độ nhạy median HL"
        if idx == 60:
            return "Giữ (lệch biên)"
        if "Obesity" in tp or "BMI" in tp or "LM" in tp:
            return "Đã loại cột"
        if "CRP = 0" in tp:
            return "Giữ (không quy là thiếu)"
        return "Giữ / gắn cờ nguồn"

    tbl_tbw = bw_table(
        "Nhật ký kiểm toán dữ liệu gốc: bất nhất TBW, lỗi nhập và cực trị cần kiểm tra nguồn",
        ["Nội dung kiểm toán", "Chỉ số", "Excel", "Nhãn / Giới", "Giá trị / Lệch", "Hướng xử lý"],
        [[esc(str(r["Loai_Kiem_Toan"]).replace("TBW + ", "").replace("bất nhất lớn (>1.0 L)", "lệch lớn (> 1.0 L)")),
          str(int(r["Chi_So_Python_0based"])) if int(r["Chi_So_Python_0based"]) >= 0 else "—",
          str(int(r["Dong_Excel_Thuc_Te"])) if int(r["Dong_Excel_Thuc_Te"]) >= 0 else "—",
          f"{int(r['Gallstone_Status'])} / {int(r['Gender'])}" if pd.notna(r["Gallstone_Status"]) and int(r["Chi_So_Python_0based"]) >= 0 else "—",
          fnum(r["Chenh_Lech_TBW_tru_ECW_ICW"], 2) if pd.notna(r["Chenh_Lech_TBW_tru_ECW_ICW"]) else "—",
          esc(fmt_audit_action(r))]
         for _, r in d["tbw_chk"].iterrows()],
        col_widths=["2.48fr", "0.46fr", "0.48fr", "0.78fr", "0.80fr", "1.48fr"],
        aligns=["left", "center", "center", "center", "center", "left"], font_size="7.5pt", inset_y="2.2pt",
    )

    # ---- BẢNG CHƯƠNG 2 ----
    tbl_models = bw_table(
        "Tổng quan các họ mô hình Phân loại (Mục 2.4a) và Hồi quy (Mục 2.4c)",
        ["Mô hình (Phụ trách)", "Nhóm / Loại", "Không gian", "Đầu ra & Độ đo chính", "Siêu tham số chính"],
        [
            ["*K‑NN* (Huân)", "Nhóm 1 (phi tuyến)", "32D, PCA10, KPCA10", "Xác suất / ROC‑AUC", "K = 1..25; đều / nghịch đảo"],
            ["*Gaussian Naïve Bayes* (Khôi)", "Nhóm 1 (sinh)", "32D, PCA10, KPCA10", "Xác suất / ROC‑AUC", "Làm mượt $10^(-9)$..1.0 + YJ"],
            ["*Hồi quy Logistic L2* (Khôi)", "Nhóm 2 (tuyến tính)", "32D, PCA10, KPCA10", "Xác suất / ROC‑AUC (OOF)", "L2, C = $10^(-3)$..$10^2$"],
            ["*SVM Tuyến tính / RBF* (Bình)", "Nhóm 3 (biên rộng)", "32D, PCA10, KPCA10", "Điểm biên / ROC‑AUC, AP", "C = $10^(-3)$..$10^2$; γ = $10^(-3)$..1.0, scale"],
            ["*K‑NN Regression* (Huân)", "Hồi quy phi tuyến", "32D, PCA11 (1/3)", "Điểm phân loại / $R^2$, RMSE", "K = 1..25; p ∈ {1, 2}"],
            ["*SVR Tuyến tính / RBF* (Bình)", "Hồi quy lề ε", "32D, PCA11 (1/3)", "Điểm phân loại / $R^2$, RMSE", "C, γ, ống ε, $N_(\"SV\")$"],
        ],
        col_widths=["1.78fr", "1.04fr", "1.08fr", "1.42fr", "1.62fr"],
        aligns=["left", "center", "center", "left", "left"], font_size="7.3pt", inset_y="1.8pt",
    )

    # ---- BẢNG CHƯƠNG 3 ----
    tbl_eda = bw_table(
        "Thống kê mô tả trước và sau chuẩn hóa của 10 đặc trưng tiêu biểu (319 mẫu)",
        ["Đặc trưng", "Loại", "Miền gốc", "Mã 0: TV [IQR] / Tần suất", "Mã 1: TV [IQR] / Tần suất", "Sau chuẩn hóa (Train 4:1)"],
        [[esc(r["Bien"]), esc(r["Loai"]), esc(r["Goc_MinMax"]),
          esc(r["Ma0_TV_IQR_hoac_TanSuat"]), esc(r["Ma1_TV_IQR_hoac_TanSuat"]),
          esc(r["Sau_ChuanHoa_Train41"])] for _, r in d["eda_desc"].iterrows()],
        col_widths=["1.38fr", "0.62fr", "0.96fr", "1.30fr", "1.30fr", "1.38fr"],
        aligns=["left", "center", "center", "center", "center", "center"], font_size="7.4pt", inset_y="2.3pt",
    )

    tbl_scale = bw_table(
        "Kiểm chứng chia tập phân tầng và chuẩn hóa Z-score (chỉ 27 biến số)",
        ["Tỷ lệ", "Vai trò", "Huấn luyện (0/1)", "Kiểm tra (0/1)", "Max |TB HL|", "TB |TB KT|", "Mỡ máu (HL/KT)"],
        [[f"*{esc(r['Ty_Le'])}*", esc(r["Vai_Tro"]),
          f"{int(r['Train_N'])} ({int(r['Train_Lop0'])}/{int(r['Train_Lop1'])})",
          f"{int(r['Val_N'])} ({int(r['Val_Lop0'])}/{int(r['Val_Lop1'])})",
          fmt_sci_typst(r["Train_MaxAbsMean_27num"], 2), fnum(r["Val_MeanAbsMean_27num"], 4),
          esc(r["Hyperlipidemia_Train_Val"])] for _, r in d["scale_chk"].iterrows()],
        col_widths=["0.52fr", "0.70fr", "1.15fr", "1.10fr", "1.08fr", "0.84fr", "1.08fr"], font_size="8.0pt", inset_y="2.7pt",
        note="Mỡ máu cao (Hyperlipidemia): bảng 2×2 [161, 0; 150, 8] → kiểm định Fisher hai phía p = 0.00330. Tập kiểm tra 4:1 và 7:3 không có ca dương nào.",
    )

    tbl_pca = bw_table(
        "Tổng hợp PCA (mốc 85%, 11 PC cho hồi quy) và SparsePCA (5 chiều)",
        ["Tỷ lệ", "PC≥85%", "P.sai 10D", "PC1–2 / PC1–5", "11 PC (1/3)", "32 cột", "Độ thưa SPCA", "Tái tạo Val (PCA5 / SPCA span / reg)"],
        [[f"*{esc(r['Ty_Le'])}*", str(int(r["PC_85pct_Chinh_27num"])), fpct(r["Phuong_Sai_85pct_Train (%)"]),
          f"{fpct(r['PC_1_2_Cum (%)'],1)} / {fpct(r['PC_1_5_Cum (%)'],1)}", fpct(r[p11_col]),
          f"{int(r['Do_Nhay_PC_85pct_32scale'])} PC", fpct(sp["Do_Thua_SparsePCA (%)"], 1),
          f"{fpct(sp['V_recon_PCA5_Val (%)'],1)} / {fpct(sp['V_recon_SparsePCA_Subspace_Val (%)'],1)} / {fpct(sp['V_recon_SparsePCA_Transform_Val (%)'],1)}"]
         for (_, r), (_, sp) in zip(d["pca_sum"].iterrows(), d["spca"].iterrows())],
        col_widths=["0.44fr", "0.52fr", "0.68fr", "0.94fr", "0.68fr", "0.50fr", "0.78fr", "1.90fr"], font_size="7.6pt", inset_y="2.6pt",
        note="Mẫu số Frobenius thống nhất quanh trung bình Train. Cột SPCA tách rõ chiếu bình phương tối thiểu lên không gian con sinh bởi tải trọng (span) và tọa độ transform có điều chuẩn (reg).",
    )

    tbl_kpca = bw_table(
        "Khảo sát 4 cấu hình thuộc 3 họ nhân PSD của Kernel PCA tại mốc 10 chiều",
        ["Tỷ lệ", "Cấu hình nhân", "Trị riêng > 0", "Chiều ≥ 85%", "P.sai nhân 10D", "Tái tạo 10D", "Silhouette (↑)", "Fisher (↑)"],
        [[esc(r["Ty_Le"]), esc(r["Cau_Hinh_Nhan"]), str(int(r["So_Tri_Rieng_Duong"])),
          str(int(r["K_85pct_KhongGianNhan"])), fpct(r["EVR_10D (%)"]), fpct(r["V_recon_Val_10D (%)"]),
          fnum(r["Silhouette_Val"], 4), fnum(r["Fisher_Ratio_Val"], 4)] for _, r in d["kpca_ker"].iterrows()],
        col_widths=["0.46fr", "1.64fr", "0.78fr", "0.68fr", "0.86fr", "0.78fr", "0.82fr", "0.64fr"],
        aligns=["center", "left", "center", "center", "center", "center", "center", "center"],
        font_size="7.6pt", inset_y="2.4pt",
        note=f"Tỷ phần trị riêng của Kernel PCA tính trong không gian nhân (khác thang Euclid của PCA). Nhân sigmoid bị loại do không PSD: (γ = 0.01, coef0 = 0) có trị âm = {fpct(sig0['Ty_Le_Am_Tren_Duong (%)'])}; mặc định (γ = 1/32, coef0 = 1) = {fpct(sig1['Ty_Le_Am_Tren_Duong (%)'])}.",
    )

    tbl_km = bw_table(
        "Tóm tắt K-Means ẩn nhãn (k = 2) trên toàn bộ 319 mẫu (kèm đối chiếu bỏ Gender)",
        ["Nhánh / Cụm", "Số mẫu", "Silhouette (↑)", "DBI (↓)", "ARI vs Giới", "ARI vs Mã sỏi", "NMI / Tỷ lệ Nữ"],
        [
            ["K‑Means 32D (chính)", "319", fnum(km_a["Silhouette_NoiTai"]), fnum(km_a["Davies_Bouldin_NoiTai"]), fnum(km_a["ARI_vs_Gender"]), fnum(km_a["ARI_vs_NhanThat"]), f"NMI = {fnum(km_a['NMI_vs_NhanThat'])}"],
            ["K‑Means PCA 2D", "319", fnum(km_b["Silhouette_NoiTai"]), fnum(km_b["Davies_Bouldin_NoiTai"]), fnum(km_b["ARI_vs_Gender"]), fnum(km_b["ARI_vs_NhanThat"]), f"NMI = {fnum(km_b['NMI_vs_NhanThat'])}"],
            ["K‑Means 31D (bỏ Gender)", "319", fnum(km_c["Silhouette_NoiTai"]), fnum(km_c["Davies_Bouldin_NoiTai"]), fnum(km_c["ARI_vs_Gender"]), fnum(km_c["ARI_vs_NhanThat"]), f"NMI = {fnum(km_c['NMI_vs_NhanThat'])}"],
            ["Cụm 0 (nhánh 32D)", str(int(km_c0["Tong_Mau"])), "—", "—", "—", f"Mã 0: {int(km_c0['Khong_Soi_0'])} | Mã 1: {int(km_c0['Co_Soi_1'])}", f"Nữ: {fpct(km_c0['Ty_Le_Nu_Gender1 (%)'],1)}"],
            ["Cụm 1 (nhánh 32D)", str(int(km_c1["Tong_Mau"])), "—", "—", "—", f"Mã 0: {int(km_c1['Khong_Soi_0'])} | Mã 1: {int(km_c1['Co_Soi_1'])}", f"Nữ: {fpct(km_c1['Ty_Le_Nu_Gender1 (%)'],1)}"],
        ],
        col_widths=["1.66fr", "0.52fr", "0.84fr", "0.60fr", "0.78fr", "1.24fr", "1.02fr"],
        aligns=["left", "center", "center", "center", "center", "center", "center"], font_size="7.7pt", inset_y="2.5pt",
        note="ARI ổn định = 1.0000 đo độ ổn định qua 10 hạt giống khởi tạo trên cùng tập 319 mẫu (không đo ổn định khi lấy lại mẫu). Bỏ riêng Gender vẫn giữ ARI với giới = 0.7102 do thể hình/nước/cơ.",
    )

    def fmt_nb_param_typ(p):
        s = fmt_params(p)
        return s.replace("10⁻³", "$10^(-3)$").replace("10⁻¹", "$10^(-1)$").replace("làm mượt 0.05", "làm mượt $5 times 10^(-2)$")

    tbl_nblr_ext = bw_table(
        "Khảo sát Yeo-Johnson (GaussianNB) và bỏ điều chuẩn L2 (Logistic)",
        ["Thí nghiệm mở rộng", "Tỷ lệ", "Tham số", "Chuẩn L2 ||w||", "KĐ Acc", "KĐ AUC", "F1‑Macro"],
        [[esc(fmt_model(r["Mo_Hinh"])), esc(r["Ty_Le"]), fmt_nb_param_typ(r["Sieu_Tham_So"]),
          fnum(r["Norm_W"], 2) if pd.notna(r["Norm_W"]) else "—",
          fpct(r["Val_Acc (%)"]), fnum(r["Val_ROC_AUC"]), fpct(r["Val_F1_Macro (%)"])] for _, r in d["nblr_ext"].iterrows()],
        col_widths=["2.18fr", "0.48fr", "1.08fr", "0.94fr", "0.66fr", "0.66fr", "0.70fr"],
        aligns=["left", "center", "center", "center", "center", "center", "center"], font_size="7.8pt", inset_y="2.6pt",
        note="Trên cùng lần chia 4:1, khi bỏ điều chuẩn (C = 5 → C = ∞), ||w||₂ tăng từ 6.77 lên 15.20 và AUC giảm từ 0.8818 xuống 0.8574. Ba dòng C = ∞ (15.20 → 21.62 → 24.89) phản ánh kích thước Train giảm dần (255 → 223 → 191).",
    )

    top_bold_cls = {("SVM RBF", "raw"), ("SVM Linear", "raw"), ("GaussianNB", "kpca")}
    tbl_main15 = bw_table(
        "Tổng hợp 15 cấu hình phân loại chính tại tỷ lệ 4:1 (64 mẫu Kiểm tra: 32 Mã 0 / 32 Mã 1)",
        ["Mô hình", "KG", "TP/FP/TN/FN", "Acc (CI 95%)", "Rec₁", "Spec₀", "F1‑M", "AUC", "AP", "MCC"],
        [[f"*{esc(fmt_model(r['Mo_Hinh']))}*" if (str(r["Mo_Hinh"]), str(r["Khong_Gian"])) in top_bold_cls else esc(fmt_model(r["Mo_Hinh"])),
          {"raw": "Gốc", "pca": "PCA", "kpca": "KPCA"}[str(r["Khong_Gian"])],
          f"{int(r['TP'])}/{int(r['FP'])}/{int(r['TN'])}/{int(r['FN'])}",
          f"{fpct(r['Val_Acc (%)'])} {esc(r['Acc_CI_95 (%)'])}",
          fpct(r["Recall_Pos"]*100, 1), fpct(r["Specificity"]*100, 1),
          fnum(r["F1_Macro"]), fnum(r["ROC_AUC"]), fnum(r["AP"]), fnum(r["MCC"])]
         for _, r in d["main15"].iterrows()],
        col_widths=["1.46fr", "0.46fr", "0.86fr", "1.36fr", "0.50fr", "0.50fr", "0.50fr", "0.50fr", "0.50fr", "0.50fr"],
        aligns=["left", "center", "center", "center", "center", "center", "center", "center", "center", "center"],
        font_size="7.6pt", inset_y="2.3pt",
        note="Lớp dương theo Methods là Mã 1 (đảo lớp dương xem Bảng 1.2). Toàn bộ CSV và báo cáo đều dùng chung chuẩn làm tròn ROUND\\_HALF\\_UP (vd. SVM Tuyến tính PCA 4:1: 50/64 = 78.13%). Mốc DummyClassifier: Acc = 50.00% (4:1, 7:3) và 50.78% (6:4); AUC = 0.5000.",
    )

    tbl_cls_3sp = bw_table(
        "Đối chiếu 3 tỷ lệ chia lồng nhau và Nested CV 5×5 trên dữ liệu gốc 32D",
        ["Mô hình", "4:1 Acc / AUC", "7:3 Acc / AUC", "6:4 Acc / AUC", "Nested CV Acc (TB ± ĐLC)", "Nested CV AUC (TB ± ĐLC)"],
        [[esc(fmt_model(r["Mo_Hinh"])),
          f"{fpct(r['Acc_4_1 (%)'],2)} / {fnum(r['AUC_4_1'])}",
          f"{fpct(r['Acc_7_3 (%)'],2)} / {fnum(r['AUC_7_3'])}",
          f"{fpct(r['Acc_6_4 (%)'],2)} / {fnum(r['AUC_6_4'])}",
          f"{fpct(r['NestedCV_Acc_Mean (%)'],2)} ± {fnum(r['NestedCV_Acc_Std (%)'],2)}%",
          f"{fnum(r['NestedCV_AUC_Mean'])} ± {fnum(r['NestedCV_AUC_Std'])}"]
         for _, r in d["cls_3sp"].iterrows()],
        col_widths=["1.38fr", "1.10fr", "1.10fr", "1.10fr", "1.22fr", "1.22fr"],
        aligns=["left", "center", "center", "center", "center", "center"], font_size="7.6pt", inset_y="2.4pt",
        note="Ba tập kiểm tra lồng nhau hoàn toàn (4:1 ⊂ 7:3 ⊂ 6:4) nên phục vụ khảo sát độ nhạy kích thước mẫu, không phải 3 lần xác nhận độc lập.",
    )

    tbl_cls_ncv = bw_table(
        "Nested Stratified 5×5 CV phân loại trên toàn bộ 319 mẫu (Mục 2.4b)",
        ["Mô hình", "Gốc 32D AUC (TB ± ĐLC)", "Gốc 32D (%)", "PCA 10D AUC", "KPCA 10D AUC (TB ± ĐLC)", "KPCA 10D (%)"],
        [[esc(fmt_model(m)),
          f"{fnum(cn(m,'raw')['NestedCV_AUC_Mean'])} ± {fnum(cn(m,'raw')['NestedCV_AUC_Std'],4)}",
          fpct(cn(m, "raw")["NestedCV_Acc_Mean (%)"]), fnum(cn(m, "pca")["NestedCV_AUC_Mean"]),
          f"{fnum(cn(m,'kpca')['NestedCV_AUC_Mean'])} ± {fnum(cn(m,'kpca')['NestedCV_AUC_Std'],4)}",
          fpct(cn(m, "kpca")["NestedCV_Acc_Mean (%)"])]
         for m in ["SVM Linear", "Logistic", "SVM RBF", "K-NN", "GaussianNB"]],
        col_widths=["1.36fr", "1.46fr", "0.76fr", "0.76fr", "1.46fr", "0.76fr"],
        aligns=["left", "center", "center", "center", "center", "center"], font_size="7.8pt", inset_y="2.6pt",
        note=f"Nhật ký từng outer fold: PCA(0.85) chọn đúng 10D trên {cls_n_pca10}/{cls_n_pca_tot} lượt; KPCA chọn Cosine {gnb_cos_n}/5 (GaussianNB), {svl_cos_n}/5 (SVM Tuyến tính), {lr_cos_n}/5 (Logistic), {svr_cos_n}/5 (SVM RBF), {knn_cos_n}/5 (K‑NN). Lưới inner rút gọn (Logistic không gồm C = 5).",
    )

    tbl_cls_stat = bw_table(
        "Kiểm định cặp Exact McNemar + Holm & Bootstrap (B = 2000) tại 4:1 (Mục 2.4b)",
        ["Cặp so sánh", "n₁₀ / n₀₁", "p McNemar", "p Holm", "ΔAUC (CI 95%)", "ΔF1‑Macro (CI 95%)"],
        [[esc(r["Cap_So_Sanh"]),
          f"{int(r['A_Dung_B_Sai_n10'])} / {int(r['A_Sai_B_Dung_n01'])}",
          fnum(r["McNemar_p_raw"], 5), fnum(r["McNemar_p_Holm"], 5),
          f"{fnum_s(r['Delta_AUC_Mean'],4)} {esc(r['Delta_AUC_CI95'])}",
          f"{fnum_s(r['Delta_F1Macro_Mean'],4)} {esc(r['Delta_F1Macro_CI95'])}"]
         for _, r in d["cls_stat"].iterrows()],
        col_widths=["1.86fr", "0.60fr", "0.68fr", "0.62fr", "1.46fr", "1.46fr"],
        aligns=["left", "center", "center", "center", "center", "center"], font_size="7.4pt", inset_y="2.4pt",
        note=f"Không có cặp nào ({n_mc_sig}/6) có p Holm < 0.05 (McNemar kiểm định bất đồng phân loại, không kiểm định chênh AUC). Khoảng Bootstrap chưa hiệu chỉnh nhiều cặp.",
    )

    # ---- BẢNG HỒI QUY GÓI B (MỤC 3.5) ----
    tbl_oof_aud = bw_table(
        "Kiểm toán điểm phân loại Logistic OOF (Gói B — chọn C kín trong từng fold)",
        ["Tỷ lệ", "C refit", "C theo 5 fold OOF", "OOF AUC", "Refit AUC", "TB ± ĐLC (Tr / Te)", "KS (p‑value)"],
        [[esc(r["Ty_Le"]), fnum(r["C_Toi_Uu_CV"], 1), esc(str(r["C_Theo_5Fold_OOF"]).replace(".0", "")),
          fnum(r["OOF_Train_AUC"]), fnum(r["Test_Refit_AUC"]),
          f"{fnum(r['Prob_Tr_Mean'],3)}±{fnum(r['Prob_Tr_Std'],3)} / {fnum(r['Prob_Te_Mean'],3)}±{fnum(r['Prob_Te_Std'],3)}",
          f"{fnum(r['KS_Stat_Tr_vs_Te'],3)} ({fnum(r['KS_p_value'],3)})"]
         for _, r in d["oof_audit"].iterrows()],
        col_widths=["0.46fr", "0.48fr", "1.40fr", "0.64fr", "0.64fr", "1.68fr", "0.96fr"],
        font_size="7.5pt", inset_y="2.5pt",
        note="Ở mức ý nghĩa 5%, kiểm định KS hai mẫu chưa đủ bằng chứng bác bỏ giả thuyết hai phân phối giống nhau (chỉ mang tính mô tả, không chứng minh quy trình không rò rỉ).",
    )

    tbl_oof_corr = bw_table(
        "Top 8 đặc trưng tương quan Spearman mô tả với điểm Logistic OOF (Train 4:1)",
        ["Thuộc tính", "Spearman với OOF", "|ρ|", "p‑value", "Spearman với nhãn gốc"],
        [[esc(r["Ten_Viet"]), fnum_s(r["Spearman_vs_OOF_Prob"], 4), fnum(r["Abs_Spearman"]),
          fmt_sci_typst(r["p_value"], 2), fnum_s(r["Spearman_vs_NhanGoc"], 4)]
         for _, r in d["oof_corr"].head(8).iterrows()],
        col_widths=["2.10fr", "1.14fr", "0.60fr", "1.06fr", "1.32fr"],
        aligns=["left", "center", "center", "center", "center"], font_size="7.9pt", inset_y="2.4pt",
        note="Tương quan mô tả trên điểm do chính Logistic sử dụng các đặc trưng này tạo ra; không xác lập quan hệ nhân quả hay tác dụng bảo vệ.",
    )

    tbl_knn_r = bw_table(
        "Kết quả K-NN Regression trên 6 kịch bản chính (Gói B · 32D vs. PCA 11D)",
        ["Tỷ lệ", "KG", "Cấu hình CV 5×3", "CV RMSE", "Test R²", "K=1 R²", "RMSE", "MAE", "ρ", "RT‑AUC"],
        [[esc(r["Ty_Le"]), fmt_sp(r["Khong_Gian"]), esc(fmt_params(r["Sieu_Tham_So_CV"])),
          fnum(r["CV_RMSE_Mean"]), fnum_s(r["Test_R2"], 4),
          fnum_s(r["K1_Uniform_Test_R2"], 4), fnum(r["Test_RMSE"]), fnum(r["Test_MAE"]),
          fnum(r["Spearman_Rho"], 3), fnum(r["RT_ROC_AUC"], 3)]
         for _, r in d["knn_r6"].iterrows()],
        col_widths=["0.44fr", "0.66fr", "1.34fr", "0.62fr", "0.68fr", "0.66fr", "0.56fr", "0.54fr", "0.48fr", "0.58fr"],
        aligns=["center", "center", "left", "center", "center", "center", "center", "center", "center", "center"],
        font_size="7.6pt", inset_y="2.4pt",
    )

    tbl_svr_r = bw_table(
        "Kết quả SVR Tuyến tính & SVR RBF trên 12 kịch bản chính (Gói B · giới hạn lặp = 100000)",
        ["Mô hình", "Tỷ lệ", "KG", "Cấu hình CV", "$N_(\"SV\")$", "CV RMSE", "R² thô", "RMSE", "OOB", "R² cắt", "RT‑AUC"],
        [[esc(fmt_model(r["Mo_Hinh"])), esc(r["Ty_Le"]), fmt_sp(r["Khong_Gian"]),
          esc(fmt_params(r["Sieu_Tham_So_CV"])), f"{int(r['N_SV'])} ({fnum(r['SV_Ratio (%)'],0)}%)",
          fnum(r["CV_RMSE_Mean"]), fnum_s(r["Test_R2"], 4), fnum(r["Test_RMSE"]),
          fmt_oob(r["OOB_Count"]), fnum_s(r["Clipped_R2"], 4), fnum(r["RT_ROC_AUC"], 3)]
         for _, r in d["svr_r12"].iterrows()],
        col_widths=["0.98fr", "0.38fr", "0.58fr", "1.30fr", "0.68fr", "0.58fr", "0.60fr", "0.52fr", "0.38fr", "0.60fr", "0.52fr"],
        aligns=["left", "center", "center", "left", "center", "center", "center", "center", "center", "center", "center"],
        font_size="7.5pt", inset_y="2.3pt",
        note=f"Kiểm toán hội tụ (giới hạn {int(conv['Max_Iter'])} vòng lặp): {int(conv['Selected_12_Total'])-int(conv['Selected_12_NonConv'])}/{int(conv['Selected_12_Total'])} cấu hình chọn đạt mã hội tụ 0; {int(conv['Full_Configs_NonConv'])}/{int(conv['Full_Configs_Total'])} cấu hình toàn lưới và {int(conv['CV_Fits_NonConv'])}/{int(conv['CV_Fits_Total'])} lượt CV ({int(conv['CV_Configs_With_Any_NonConv'])} cấu hình) chạm trần lặp. Mốc Dummy (TB): R² = {fnum_s(gdum('4:1')['Test_R2'])} (4:1), {fnum_s(gdum('7:3')['Test_R2'])} (7:3), {fnum_s(gdum('6:4')['Test_R2'])} (6:4).",
    )

    tbl_reg_41 = bw_table(
        "Tổng hợp 6 cấu hình hồi quy chính tại tỷ lệ 4:1 kèm Bootstrap CI 95% (Gói B)",
        ["Mô hình", "KG", "CV RMSE", "Test R² (CI 95%)", "Test RMSE (CI 95%)", "ρ", "R² cắt", "RT‑AUC"],
        [[esc(fmt_model(r["Mo_Hinh"])), fmt_sp(r["Khong_Gian"]),
          fnum(r["CV_RMSE_Mean"]),
          f"{fnum_s(r['Test_R2'], 4)} {esc(r['R2_CI_95'])}",
          f"{fnum(r['Test_RMSE'])} {esc(r['RMSE_CI_95'])}",
          fnum(r["Spearman_Rho"], 3), fnum_s(r["Clipped_R2"], 4), fnum(r["RT_ROC_AUC"])]
         for _, r in d["reg_41"].iterrows()],
        col_widths=["1.18fr", "0.62fr", "0.64fr", "1.46fr", "1.34fr", "0.52fr", "0.64fr", "0.62fr"],
        aligns=["left", "center", "center", "center", "center", "center", "center", "center"], font_size="7.6pt", inset_y="2.4pt",
    )

    tbl_reg_ncv = bw_table(
        "Nested Stratified 5×5 CV hồi quy — Gói B (319 mẫu, 25 tập OOF lồng kín 2 cấp)",
        ["Mô hình", "KG", "Nested CV R² (TB ± ĐLC)", "Nested CV RMSE (TB ± ĐLC)", "MAE", "Spearman ρ", "RT‑AUC"],
        [[esc(fmt_model(r["Mo_Hinh"])), fmt_sp(r["Khong_Gian"]),
          f"{fnum_s(r['NestedCV_R2_Mean'], 4)} ± {fnum(r['NestedCV_R2_Std'],4)}",
          f"{fnum(r['NestedCV_RMSE_Mean'])} ± {fnum(r['NestedCV_RMSE_Std'],4)}",
          fnum(r["NestedCV_MAE_Mean"]), fnum(r["NestedCV_Spearman_Mean"]), fnum(r["NestedCV_RT_AUC_Mean"])]
         for _, r in d["reg_ncv"].iterrows()],
        col_widths=["1.20fr", "0.64fr", "1.56fr", "1.56fr", "0.60fr", "0.70fr", "0.62fr"],
        aligns=["left", "center", "center", "center", "center", "center", "center"], font_size="7.8pt", inset_y="2.6pt",
        note=f"Tạo lại điểm Logistic OOF (kèm chọn C kín) bên trong từng fold inner (5 outer × 5 inner = 25 tập); nhãn outer-test và inner-val hoàn toàn cách ly. Hội tụ outer refit: {n_outer_conv}/{n_outer_tot} đạt mã 0 ({esc(nonconv_desc)} chạm trần lặp).",
    )

    tbl_reg_ext = bw_table(
        "Đối chiếu phụ thang Log-odds (4:1) và không gian Kernel PCA 11D (Cosine, 4:1)",
        ["Mô hình", "KG", "Thang", "Cấu hình CV", "Test R²", "RMSE", "OOB", "ρ", "RT‑AUC"],
        [[esc(fmt_model(r["Mo_Hinh"])), fmt_sp(r["Khong_Gian"]),
          "Log‑odds z" if r["Thang_Muc_Tieu"] == "logit" else "Xác suất p",
          esc(fmt_params(r["Sieu_Tham_So_CV"])), fnum_s(r["Test_R2"], 4),
          fnum(r["Test_RMSE"]), fmt_oob(r["OOB_Count"]), fnum(r["Spearman_Rho"], 3), fnum(r["RT_ROC_AUC"])]
         for _, r in d["reg_ext"][d["reg_ext"]["Ty_Le"] == "4:1"].iterrows()],
        col_widths=["1.10fr", "0.64fr", "0.74fr", "1.40fr", "0.62fr", "0.58fr", "0.42fr", "0.52fr", "0.60fr"],
        aligns=["left", "center", "center", "left", "center", "center", "center", "center", "center"], font_size="7.4pt", inset_y="2.2pt",
        note="Không so sánh trực tiếp RMSE giữa thang xác suất [0, 1] và thang Log‑odds (−∞, +∞). OOB = N/A đối với thang Log‑odds do không có biên [0, 1].",
    )

    tbl_reg_stat = bw_table(
        "Kiểm định ghép cặp Bootstrap (B = 2000; kiểm chứng B = 100000 cho cặp cận biên) tại 4:1",
        ["Cặp so sánh", "ΔR² TB", "ΔR² (CI 95%)", "ΔRMSE (CI 95%)", "Kiểm chứng B = 100000"],
        [[esc(fmt_pair_vn(r["Cap_So_Sanh"])), fnum_s(r["Delta_R2_Mean"], 4), esc(r["Delta_R2_CI95"]),
          esc(r["Delta_RMSE_CI95"]),
          esc(r["B100k_Delta_R2_CI95"]) if str(r["B100k_Delta_R2_CI95"]) != "—" else "—"]
         for _, r in d["reg_stat"].iterrows()],
        col_widths=["2.08fr", "0.62fr", "1.30fr", "1.30fr", "1.48fr"],
        aligns=["left", "center", "center", "center", "center"], font_size="7.5pt", inset_y="2.4pt",
        note="Khoảng Bootstrap chưa hiệu chỉnh nhiều cặp; dùng chênh lệch trực tiếp trên mẫu làm ước lượng điểm. Cặp SVR Tuyến tính vs. SVR RBF (32D) chứa 0 ở cả B = 2000 lẫn B = 100000.",
    )

    tbl_top_err = bw_table(
        "Top 10 dòng có sai số phần dư lớn nhất (minh họa SVR Tuyến tính, Gốc 32D, 4:1)",
        ["Chỉ số / Excel", "Mã", "p Logistic (test)", "$hat(y)$ SVR‑L", "Phần dư", "$hat(y)$ SVR‑RBF", "CRP", "Vit. D", "TBFR", "AST"],
        [[f"{int(r['Chi_So_Python'])} / {int(r['Dong_Excel'])}", str(int(r["Nhan_Goc"])),
          fnum(r["p_Logistic_Refit_Test"]), fnum(r["Y_DuDoan_SVR_Lin"]), fnum_s(r["Phan_Du_SVR_Lin"], 4),
          fnum(r["Y_DuDoan_SVR_RBF"]), fnum(r["CRP"], 2), fnum(r["Vitamin_D"], 1),
          fpct(r["TBFR"], 1), fnum(r["AST"], 1)]
         for _, r in d["top_err"].iterrows()],
        col_widths=["0.88fr", "0.34fr", "0.94fr", "0.66fr", "0.64fr", "0.70fr", "0.52fr", "0.52fr", "0.54fr", "0.52fr"],
        font_size="7.5pt", inset_y="2.3pt",
    )

    tbl_s278 = bw_table(
        "Độ nhạy xếp hạng ROC-AUC khi tạm bỏ dòng chỉ số 278 (4:1: 64 vs. 63 dòng)",
        ["Tập kiểm tra", "N", "Mô hình", "R²", "RMSE", "MAE", "RT‑Acc", "RT‑AUC"],
        [[esc(r["Tap_Kiem_Tra"]), str(int(r["N"])), esc(fmt_model(r["Mo_Hinh"])),
          fnum_s(r["R2"], 4) if str(r["R2"]) != "—" else "—",
          fnum(r["RMSE"], 4) if str(r["RMSE"]) != "—" else "—",
          fnum(r["MAE"], 4) if str(r["MAE"]) != "—" else "—",
          fpct(r["RT_Acc (%)"]), fnum(r["RT_ROC_AUC"])]
         for _, r in d["reg_278"].iterrows()],
        col_widths=["1.68fr", "0.38fr", "1.46fr", "0.66fr", "0.62fr", "0.62fr", "0.62fr", "0.62fr"],
        aligns=["left", "center", "left", "center", "center", "center", "center", "center"],
        font_size="7.7pt", inset_y="2.4pt",
        note="Không dùng mô hình đã fit lại; chỉ đổi tập chấm điểm để kiểm tra độ nhạy với 1 dòng ngoại lệ (dòng Excel 280, AST = 195.0 U/L).",
    )

    # ---- TYPST SOURCE ----
    typst_src = f"""#set document(title: "Báo cáo Bài tập lớn — Nhóm 20 (UCI Gallstone)", author: "Nhóm 20 — VNU-HUS")

#set page(paper: "a4", margin: (left: 2.15cm, right: 1.75cm, top: 1.85cm, bottom: 1.85cm), footer: none)
#set text(font: "Times New Roman", size: 12.5pt, lang: "vi", fill: black, hyphenate: false)
#show math.equation: set text(font: "Cambria Math")
#set par(justify: true, leading: 0.60em, spacing: 0.44em)

#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: image): set figure.caption(position: bottom)
#show figure: set block(above: 6.5pt, below: 7.5pt, breakable: false)
#show figure.caption: it => {{
  set text(font: "Times New Roman", size: if it.kind == table {{ 9.8pt }} else {{ 9.2pt }},
            weight: if it.kind == table {{ "bold" }} else {{ "regular" }},
            style: if it.kind == image {{ "italic" }} else {{ "normal" }})
  set par(justify: false, leading: 0.45em)
  [#it.supplement #context it.counter.display(it.numbering): #it.body]
}}

#show heading.where(level: 1): it => {{
  if it.numbering != none {{
    counter(figure.where(kind: image)).update(0)
    counter(figure.where(kind: table)).update(0)
    block(above: 2pt, below: 9pt, sticky: true, width: 100%)[
      #set par(justify: false, leading: 0.48em)
      #text(size: 12.5pt, weight: "bold")[CHƯƠNG #counter(heading).display("1")]
      #linebreak()#v(2pt)
      #text(size: 16.5pt, weight: "bold")[#it.body]
      #v(4pt)#line(length: 100%, stroke: 0.75pt + black)
    ]
  }} else {{
    block(above: 10pt, below: 6pt, sticky: true, width: 100%)[
      #set par(justify: false, leading: 0.48em)
      #text(size: 13.5pt, weight: "bold")[#it.body]
      #v(3pt)#line(length: 100%, stroke: 0.5pt + black)
    ]
  }}
}}
#show heading.where(level: 2): it => {{
  block(above: 9.5pt, below: 5.5pt, sticky: true)[
    #set par(justify: false, leading: 0.48em)
    #text(size: 12.8pt, weight: "bold")[#if it.numbering != none [#counter(heading).display("1.1")#h(0.42em)]#it.body]
  ]
}}
#show heading.where(level: 3): it => {{
  block(above: 7.5pt, below: 4.5pt, sticky: true)[
    #set par(justify: false, leading: 0.46em)
    #text(size: 12.3pt, weight: "bold")[#if it.numbering != none [#counter(heading).display("1.1.1")#h(0.42em)]#it.body]
  ]
}}

#set figure(numbering: n => numbering("1.1", counter(heading).get().first(), n))

#show outline.entry.where(level: 1): it => {{
  if it.element.func() == heading {{
    if it.element.numbering != none {{
      let num = numbering("1", ..counter(heading).at(it.element.location()))
      link(it.element.location(), block(width: 100%, above: 0pt, below: 0pt, inset: (top: 6.5pt, bottom: 3.5pt))[
        #set par(justify: false, leading: 0.56em)
        #text(size: 11.4pt, weight: "bold")[Chương #num. #it.element.body]#h(4pt)#box(width: 1fr, repeat([#h(1.5pt).#h(1.5pt)]))#h(4pt)#text(size: 11.4pt, weight: "bold")[#it.page()]
      ])
    }} else {{
      link(it.element.location(), block(width: 100%, above: 0pt, below: 0pt, inset: (top: 6.5pt, bottom: 3.5pt))[
        #set par(justify: false, leading: 0.56em)
        #text(size: 11.4pt, weight: "bold")[#it.element.body]#h(4pt)#box(width: 1fr, repeat([#h(1.5pt).#h(1.5pt)]))#h(4pt)#text(size: 11.4pt, weight: "bold")[#it.page()]
      ])
    }}
  }} else if it.element.kind == image {{
    let chap = counter(heading).at(it.element.location()).first()
    let fnum = it.element.counter.at(it.element.location()).first()
    let lbl = if chap == 99 {{ "A." + str(fnum) }} else {{ numbering("1.1", chap, fnum) }}
    link(it.element.location(), block(width: 100%, above: 0pt, below: 0pt, inset: (top: 4.1pt, bottom: 3.4pt))[
      #set par(justify: false, leading: 0.56em)
      #text(size: 8.8pt)[#lbl #it.element.caption.body]#h(4pt)#box(width: 1fr, repeat([#h(1.4pt).#h(1.4pt)]))#h(4pt)#text(size: 8.8pt)[#it.page()]
    ])
  }} else {{
    let chap = counter(heading).at(it.element.location()).first()
    let fnum = it.element.counter.at(it.element.location()).first()
    let lbl = numbering("1.1", chap, fnum)
    link(it.element.location(), block(width: 100%, above: 0pt, below: 0pt, inset: (top: 4.6pt, bottom: 3.8pt))[
      #set par(justify: false, leading: 0.56em)
      #text(size: 9.5pt)[#lbl #it.element.caption.body]#h(4pt)#box(width: 1fr, repeat([#h(1.4pt).#h(1.4pt)]))#h(4pt)#text(size: 9.5pt)[#it.page()]
    ])
  }}
}}
#show outline.entry.where(level: 2): it => {{
  let pre = if it.element.numbering != none {{ numbering("1.1", ..counter(heading).at(it.element.location())) + " " }} else {{ "" }}
  link(it.element.location(), block(width: 100%, above: 0pt, below: 0pt, inset: (left: 1.2em, top: 4.0pt, bottom: 3.2pt))[
    #set par(justify: false, leading: 0.54em)
    #text(size: 11.2pt)[#pre#it.element.body]#h(4pt)#box(width: 1fr, repeat([#h(1.5pt).#h(1.5pt)]))#h(4pt)#text(size: 11.2pt)[#it.page()]
  ])
}}
#show outline.entry.where(level: 3): it => {{
  let pre = numbering("1.1.1", ..counter(heading).at(it.element.location()))
  link(it.element.location(), block(width: 100%, above: 0pt, below: 0pt, inset: (left: 2.4em, top: 3.6pt, bottom: 2.9pt))[
    #set par(justify: false, leading: 0.52em)
    #text(size: 11.0pt)[#pre #it.element.body]#h(4pt)#box(width: 1fr, repeat([#h(1.5pt).#h(1.5pt)]))#h(4pt)#text(size: 11.0pt)[#it.page()]
  ])
}}

// TRANG 1: BÌA (tối giản, duy nhất 1 dòng tiêu đề)
#align(center)[
  #v(1.2cm)
  #text(size: 13.5pt)[ĐẠI HỌC QUỐC GIA HÀ NỘI] \\
  #v(4pt)#text(size: 13.5pt, weight: "bold")[TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN] \\
  #v(2.3cm)#image("/03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/assets/hus_logo.png", width: 3.2cm)
  #v(3.0cm)#text(size: 13.5pt, weight: "bold")[BÁO CÁO BÀI TẬP LỚN] \\
  #v(0.8cm)#set par(justify: false, leading: 0.60em)
  #text(size: 21.5pt, weight: "bold")[Phân loại tình trạng sỏi túi mật]
  #v(3.0cm)#text(size: 13pt, weight: "bold")[Nhóm thực hiện – Nhóm 20:] \\
  #v(0.45cm)#text(size: 13pt)[Phạm Ngọc Huân – 24002015 \\ #v(4pt) Nguyễn Tuấn Khôi – 24002031 \\ #v(4pt) Lê Phú Bình – 24001978]
  #v(1fr)#text(size: 12.5pt)[Học phần: Học máy (Machine Learning) \\ #v(3pt) Học kỳ 1, Năm học 2026–2027]
  #v(1.2cm)
]
#pagebreak()

// TRANG 2: THÔNG TIN DỰ ÁN & PHÂN CÔNG
#align(center)[#text(size: 15.5pt, weight: "bold")[Thông tin Dự án]]
#v(0.45cm)
#block(width: 100%)[
  #set text(size: 11.2pt)
  #set par(justify: false, leading: 0.54em)
  #table(
    columns: (4.0cm, 1fr), stroke: none, inset: (x: 6pt, y: 4.5pt), align: (right, left),
    [*Học phần:*], [Học máy (Machine Learning)],
    [*Học kỳ:*], [Học kỳ 1, Năm học 2026–2027],
    [*Trường:*], [Trường Đại học Khoa học Tự nhiên – ĐHQGHN (VNU{NBH}HUS)],
    [*Nhóm thực hiện:*], [*Nhóm số 20* (Đại diện nộp bài: Phạm Ngọc Huân – 24002015)],
    [*Tên đề tài:*], [Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone],
    [*Phạm vi nghiên cứu:*], [Dữ liệu cắt ngang tại thời điểm khám; Mục 2.1–2.4(c) gồm phân loại 4 họ mô hình và hồi quy điểm phân loại Logistic OOF (Gói B)],
    [*Bộ dữ liệu:*], [Gallstone Dataset (UCI ID: 1150 — 319 bản ghi × 32 thuộc tính sạch)],
    [*Hạt giống chung:*], [Cố định bằng 2006 (chia phân tầng 3 tỷ lệ 4:1, 7:3, 6:4)],
  )
]
#v(0.60cm)
{tbl_members}
#pagebreak()

// TRANG 3: MỤC LỤC
#block(width: 100%, below: 10pt)[#text(size: 17pt, weight: "bold")[Mục lục]#v(4pt)#line(length: 100%, stroke: 0.75pt + black)]
#set text(size: 11.2pt)
#set par(justify: false, leading: 0.56em, spacing: 0.0em)
#outline(title: none, target: heading, depth: 3)
#pagebreak()

// TRANG 4: DANH SÁCH HÌNH VẼ
#block(width: 100%, below: 10pt)[#text(size: 17pt, weight: "bold")[Danh sách hình vẽ]#v(4pt)#line(length: 100%, stroke: 0.75pt + black)]
#set par(justify: false, leading: 0.50em, spacing: 0.0em)
#outline(title: none, target: figure.where(kind: image))
#pagebreak()

// TRANG 5: DANH SÁCH BẢNG
#block(width: 100%, below: 10pt)[#text(size: 17pt, weight: "bold")[Danh sách bảng]#v(4pt)#line(length: 100%, stroke: 0.75pt + black)]
#set par(justify: false, leading: 0.50em, spacing: 0.0em)
#outline(title: none, target: figure.where(kind: table))

// NỘI DUNG CHÍNH
#set text(size: 12.0pt)
#set par(justify: true, leading: 0.58em, spacing: 0.42em)
#set page(paper: "a4", margin: (left: 2.15cm, right: 1.75cm, top: 1.85cm, bottom: 1.85cm),
  footer: context align(center)[#text(font: "Times New Roman", size: 11pt, fill: black)[#counter(page).display()]])
#counter(page).update(1)
#set heading(numbering: "1.1")
#pagebreak()

= Giới thiệu

== Tóm tắt
Báo cáo trình bày quy trình nghiên cứu học máy của Nhóm 20 cho đề tài *Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone* (319 bản ghi cắt ngang, 39 cột ban đầu, lọc còn 32 thuộc tính sạch gồm 5 biến nhị phân và 27 biến số). Nghiên cứu triển khai trọn vẹn Mục 2.1–2.4(c): kiểm toán dữ liệu Strict OOXML và tiền xử lý trong fold (Mục 2.1); giảm chiều PCA, SparsePCA và Kernel PCA 10 chiều với 4 cấu hình thuộc 3 họ nhân PSD (Mục 2.2); phân cụm mô tả không giám sát K{NBH}Means ẩn nhãn (Mục 2.3); huấn luyện 4 họ mô hình phân loại gồm K{NBH}NN, Gaussian Naïve Bayes, Hồi quy Logistic L2 và SVM Tuyến tính/RBF (Mục 2.4a–b); và chuyển sang bài toán hồi quy *điểm phân loại (xác suất ước lượng của Logistic L2)* bằng quy trình *Gói B* lồng 2 cấp (Mục 2.4c), đối chiếu K{NBH}NN Regression với SVR Tuyến tính/RBF trên 32D gốc so với PCA 11D (1/3 số chiều, giữ {fpct(pca41[p11_col])} phương sai tại 4:1).

Trong đánh giá Nested Stratified 5×5 CV trên 319 bản ghi: (i) phân loại: SVM Tuyến tính 32D đạt AUC {fnum(cn('SVM Linear','raw')['NestedCV_AUC_Mean'])} ({fpct(cn('SVM Linear','raw')['NestedCV_Acc_Mean (%)'])}), Hồi quy Logistic L2 32D đạt {fnum(cn('Logistic','raw')['NestedCV_AUC_Mean'])} (độ lệch chuẩn ± {fnum(cn('Logistic','raw')['NestedCV_AUC_Std'])}), SVM RBF 32D đạt {fnum(cn('SVM RBF','raw')['NestedCV_AUC_Mean'])}, còn Gaussian Naïve Bayes đạt đỉnh trên Kernel PCA 10D Cosine ({fnum(cn('GaussianNB','kpca')['NestedCV_AUC_Mean'])}; tại 4:1 đạt {fnum(gnb_kp41['ROC_AUC'])}); (ii) hồi quy Gói B: *SVR RBF 32D* đạt $R^2 = {fnum_s(rn('SVR RBF','raw')['NestedCV_R2_Mean'])}$ (RMSE = {fnum(rn('SVR RBF','raw')['NestedCV_RMSE_Mean'])}, RT{NBH}AUC = {fnum(rn('SVR RBF','raw')['NestedCV_RT_AUC_Mean'])}), bám sát là *SVR Tuyến tính 32D* ($R^2 = {fnum_s(rn('SVR Linear','raw')['NestedCV_R2_Mean'])}$), vượt xa K{NBH}NN Regression ({fnum_s(rn('K-NN Reg','raw')['NestedCV_R2_Mean'])}) và mốc Dummy ($R^2 approx 0$).

== Bài toán đặt ra, kiểm toán dữ liệu và mâu thuẫn nhãn gốc
Bộ dữ liệu ghi nhận tình trạng sỏi túi mật *tại thời điểm khám* (thiết kế cắt ngang, không theo dõi dọc để dự báo phát bệnh tương lai), thu thập giai đoạn 06/2022–06/2023, công bố trong bài báo Esen et al. (2024) và phát hành trên kho UCI năm 2025. Mục tiêu học thuật là đánh giá khả năng phân biệt hai mã nhãn sẵn có từ nhân khẩu học, bệnh nền, phân tích trở kháng điện sinh học (BIA) và xét nghiệm máu thường quy (loại bỏ phép đo siêu âm gan HFA). Nghiên cứu *không* khẳng định thay thế siêu âm hay đưa ra chỉ định lâm sàng.

Tệp #box[`dataset-uci.xlsx`] (Strict OOXML, 78082 bytes) có 319 bản ghi dữ liệu, 0 giá trị thiếu, 0 dòng trùng, 0 công thức Excel và khớp mã băm SHA{NBH}256 ngay trong bước nạp dữ liệu. Lưu ý các dòng dữ liệu thô được sắp xếp liên tiếp 161 dòng Mã 0 rồi 158 dòng Mã 1, do đó pipeline chỉ dùng danh sách 32 tên cột tường minh và tuyệt đối không đưa chỉ số hàng vào mô hình. Bảng 1.1 công khai quy ước mã nhãn và mâu thuẫn tài liệu gốc; Bảng 1.2 kiểm chứng trực tiếp phép hoán đổi lớp dương trên cùng mô hình SVM RBF 32D (4:1).

{tbl_labels}

{tbl_swap}

Bảng 1.3 phân loại 6 thuộc tính bị loại theo đúng vai trò (không gọi chung là cột lỗi); Bảng 1.4 ghi nhận cả 4 dòng bất nhất nước cơ thể (TBW vs. ECW + ICW) và các cực trị cần kiểm tra nguồn (MM = 4.7, Triglyceride = 1.39, HDL = 273, CRP = 0 ở 94/161 Mã 0 và 31/158 Mã 1). Các cực trị sinh học này được giữ nguyên trong phân tích chính để tránh sửa dữ liệu khi chưa có căn cứ bệnh án gốc.

{tbl_dropped}

{tbl_tbw}

== Quy trình thực nghiệm và giao thức chống rò rỉ (Gói B)
Toàn bộ 319 bản ghi được chia phân tầng theo 3 tỷ lệ *4:1* (255/64 — kịch bản đối chiếu chính), *7:3* (223/96) và *6:4* (191/128) với hạt giống 2006. Ba tập kiểm tra này lồng nhau ($4:1 subset 7:3 subset 6:4$) nên phục vụ khảo sát độ nhạy kích thước huấn luyện, không phải 3 lần xác nhận độc lập. Mọi phép chuẩn hóa Z{NBH}score (chỉ trên 27 biến số, giữ 5 cờ nhị phân 0/1 để tránh phóng đại biến hiếm Hyperlipidemia lên ~6.40 SD), Yeo{NBH}Johnson, PCA và Kernel PCA đều nằm kín trong đường ống của từng fold huấn luyện.

Ở *Mục 2.4(c)*, đích hồi quy là *điểm phân loại (xác suất ước lượng của Logistic L2)* — không phải thước đo lâm sàng độc lập. Nhóm áp dụng *Gói B (lồng kín 2 cấp)*: (1) khi tạo vector mục tiêu OOF 5-fold trên tập huấn luyện, hệ số điều chuẩn $C$ được chọn *bên trong từng fold tạo OOF* (không dùng trước $C^*$ từ toàn tập huấn luyện); (2) trong Nested Stratified 5×5 CV, toàn bộ quy trình sinh điểm OOF và chọn $C$ được *tái chạy riêng trong từng fold inner* (5 outer × 5 inner = 25 tập mục tiêu cách ly nhãn inner-val và outer-test).

#pagebreak()

#[
#set text(size: 11.4pt)
#set par(leading: 0.52em, spacing: 0.34em)
#set list(spacing: 0.24em)
#show math.equation.where(block: true): set block(above: 4pt, below: 4pt)
#show figure: set block(above: 7pt, below: 2pt, breakable: false)
#show heading.where(level: 2): it => {{
  block(above: 7.5pt, below: 5.5pt, sticky: true)[
    #set par(justify: false, leading: 0.48em)
    #text(size: 12.1pt, weight: "bold")[#if it.numbering != none [#counter(heading).display("1.1")#h(0.42em)]#it.body]
  ]
}}

= Cơ sở lý thuyết các phương pháp

== Tiền xử lý, chuẩn hóa Z{NBH}score và biến đổi Yeo{NBH}Johnson
Chuẩn hóa Z{NBH}score cho thuộc tính số thứ $j$ chỉ ước lượng từ tập huấn luyện: $z_j = (x_j - mu_j^(\"HL\")) / sigma_j^(\"HL\")$. Với 6 xét nghiệm máu lệch phải mạnh (ALT, AST, CRP, Glucose, HDL, Triglyceride), phép biến đổi Yeo{NBH}Johnson được khảo sát bổ sung cho Gaussian Naïve Bayes nhằm kéo phân phối về gần dạng chuẩn mà vẫn xử lý an toàn giá trị 0.

== Giảm chiều dữ liệu: PCA, SparsePCA và Kernel PCA
*PCA* chiếu trực giao theo phương sai cực đại ($R_k = sum_(i=1)^k lambda_i slash sum_(j=1)^p lambda_j$); đồ án dùng mốc *10 chiều* ($R_(10) >= 0.85$) cho phân loại và *11 chiều* ($round(32/3) = 11$, $R_(11) approx 0.882$) cho hồi quy Mục 2.4(c). *SparsePCA* thêm phạt $L_1$ để tạo tải trọng thưa dễ diễn giải. *Kernel PCA* ánh xạ phi tuyến qua ma trận Gram tâm hóa $tilde(K) = K - bold(1)_n K - K bold(1)_n + bold(1)_n K bold(1)_n$ ($tilde(K) alpha_m = lambda_m alpha_m$), khảo sát *4 cấu hình thuộc 3 họ nhân PSD* (Cosine, RBF với $gamma = 0.01$ và $1/32$, Poly bậc 2); nhân sigmoid bị loại vì phổ trị riêng có giá trị âm.

== Phân cụm không giám sát K{NBH}Means
K{NBH}Means cực tiểu hóa tổng bình phương nội cụm $I = sum_(c=1)^k sum_(x_i in C_c) norm(x_i - mu_c)_2^2$ trên dữ liệu ẩn nhãn. Biểu đồ khuỷu tay (Elbow) khảo sát $k = 1..8$; Silhouette, Davies{NBH}Bouldin, Calinski{NBH}Harabasz và độ ổn định khởi tạo (10 hạt giống) khảo sát $k = 2..8$. Nhãn gốc chỉ được mở lại hậu nghiệm để đo mức đồng thuận ARI và NMI.

== Các mô hình phân loại và quy tắc chọn siêu tham số
- *K{NBH}NN (Nhóm 1, phi tuyến):* phân lớp theo đa số có trọng số (đều hoặc nghịch đảo khoảng cách) của $K$ láng giềng gần nhất; với trọng số nghịch đảo, mẫu huấn luyện trùng chính nó ở khoảng cách 0 nên độ chính xác huấn luyện có thể chạm 100%.
- *Gaussian Naïve Bayes (Nhóm 1, sinh):* $P(x | y) = product_j cal(N)(x_j; mu_(y,j), sigma_(y,j)^2 + epsilon_(\"vs\"))$, xấp xỉ cả 5 biến nhị phân như biến chuẩn; hệ số làm mượt $epsilon_(\"vs\")$ ổn định các lớp có phương sai gần 0.
- *Hồi quy Logistic L2 (Nhóm 2, tuyến tính):* $P(y = 1 | x) = sigma(w^top x + b) = 1 / (1 + e^(-(w^top x + b)))$, phạt chuẩn L2 hạn chế phình trọng số khi tách gần hoàn toàn (*quasi{NBH}separation*).
- *SVM Tuyến tính và RBF (Nhóm 3, biên rộng):* cực đại hóa lề mềm với phạt $C$ và hàm mất mát Hinge; nhân RBF $K(x_i, x_j) = exp(-gamma norm(x_i - x_j)_2^2)$ tạo biên cong phi tuyến.

*Quy tắc chọn siêu tham số:* lọc các cấu hình đạt F1{NBH}Macro ≥ 0.45 (khi có phương án thỏa mãn); nếu các cấu hình có CV ROC{NBH}AUC cách đỉnh không quá 0.001 thì phá hòa lần lượt theo F1{NBH}Macro, Accuracy và ROC{NBH}AUC. Kiểm chứng chéo lồng nhau (Nested Stratified 5×5 CV) kết hợp Wilson CI 95%, Exact McNemar + Holm và Bootstrap ghép cặp (B = 2000).

== Chuyển bài toán sang hồi quy điểm phân loại OOF (Mục 2.4c)
Từ Hồi quy Logistic L2, log{NBH}odds là $z(x) = w^top x + b in bb(R)$ và xác suất ước lượng là $p(x) = sigma(z(x)) in (0, 1)$. Đồ án chọn $p$ (sinh bằng Gói B) làm đích hồi quy chính và đối chiếu phụ trên thang $z$. Hai mô hình hồi quy:
- *K{NBH}NN Regression:* $hat(y)(x) = (sum_(i in cal(N)_K(x)) w_i y_i) / (sum_(i in cal(N)_K(x)) w_i)$, chuẩn Minkowski $p in {{1, 2}}$.
- *ε{NBH}SVR (Tuyến tính & RBF):*
$ min_(w, b, xi, xi^*) 1/2 norm(w)_2^2 + C sum_(i=1)^n (xi_i + xi_i^*), quad y_i - f(x_i) <= epsilon + xi_i, quad f(x_i) - y_i <= epsilon + xi_i^*, quad xi_i, xi_i^* >= 0. $
Độ đo chính là $R^2$, RMSE, MAE và Spearman $rho$ so với điểm Logistic tham chiếu; kiểm chứng ngược *Round{NBH}trip ROC{NBH}AUC* so với mã nhãn gốc là phân tích bổ sung. Với đích xác suất, phép cắt ngưỡng về $[0, 1]$ là phép chiếu không làm tăng sai số bình phương (không đồng nghĩa mô hình đã hiệu chuẩn).

#v(4pt)
{tbl_models}
]

#pagebreak()

= Dữ liệu và Kết quả thực nghiệm

== Tiền xử lý và khám phá dữ liệu (Mục 2.1)
Bảng 3.1 tóm tắt thống kê mô tả trước và sau chuẩn hóa của 10 đặc trưng tiêu biểu. Bảng 3.2 xác nhận Z{NBH}score chỉ fit trên tập huấn luyện (trị tuyệt đối trung bình tập huấn luyện cỡ $10^(-15)$, trong khi tập kiểm tra lệch 0.09–0.10). Kiểm định đơn biến toàn mẫu mang tính *mô tả* (không dùng nhãn để chọn biến): CRP đạt AUC = {fnum(b_crp['Raw_AUC_Class1'])} (đối xứng {fnum(b_crp['Sym_ROC_AUC_DonBien'])}), Vitamin D đạt AUC thô {fnum(b_vd['Raw_AUC_Class1'])} (đảo chiều: {fnum(b_vd['Sym_ROC_AUC_DonBien'])}), AST đạt {fnum(b_ast['Sym_ROC_AUC_DonBien'])}; Hyperlipidemia cho kiểm định *Fisher chính xác* $p = {fnum(b_hyp['p_value_vs_y'], 5)}$ (Bảng 3.2, Hình 3.1–3.2).

{tbl_eda}

{tbl_scale}

{fig_box("muc_2_1_tien_xu_ly/01_phan_bo_nhan_va_dac_trung_sinh_hoc.png", "Phân bố cân bằng hai mã nhãn (161 / 158) và ba chỉ dấu lâm sàng tiêu biểu (CRP, Vitamin D, TBFR).", max_w_cm=16.2, max_h_cm=5.4)}

{fig_box("muc_2_1_tien_xu_ly/02_ma_tran_tuong_quan_va_phan_tich_don_bien.png", "Ma trận tương quan cặp giữa các biến BIA/sinh hóa và Top 15 AUC đơn biến đối xứng mô tả (319 mẫu).", max_w_cm=16.2, max_h_cm=6.0)}

== Phân tích và giảm chiều dữ liệu: PCA, SparsePCA và Kernel PCA (Mục 2.2)
PCA tuyến tính cần đúng *10 thành phần* để đạt ≥ 85% phương sai ({fpct(pca41['Phuong_Sai_85pct_Train (%)'])} ở 4:1) và *11 thành phần* (1/3 chiều) giữ *{fpct(pca41[p11_col])}* (Bảng 3.3, Hình 3.3). SparsePCA (5D) đạt độ thưa 62.5%–65.0%. Đối chiếu *4 cấu hình thuộc 3 họ nhân PSD* của Kernel PCA tại 10D (Bảng 3.4, Hình 3.4–3.5), *Cosine* là nhân duy nhất đạt ≥ 85% trị phần phương sai *trong không gian nhân* ({fpct(kp41_cos['EVR_10D (%)'])} ở 4:1 — không so sánh trực tiếp như lượng thông tin y khoa với PCA Euclid). Nhân *RBF (γ = 0.01)* đạt Fisher cao nhất ({fnum(kp41_rbf['Fisher_Ratio_Val'])}), còn *Poly bậc 2* tái tạo tiền ảnh Ridge tốt nhất. Ma trận phân tán cặp 5 thành phần (PCA và KPCA Cosine) được đặt tại *Phụ lục A* (Hình A.1–A.2).

{tbl_pca}

{fig_box("muc_2_2_giam_chieu_pca_kpca/01_pca_scree_plot_3_ty_le.png", "Biểu đồ Scree Plot PCA (4:1) và tính ổn định đường tích lũy qua 3 tỷ lệ chia (kèm mốc 11 PC).", max_w_cm=16.2, max_h_cm=5.4)}

{tbl_kpca}

{fig_box("muc_2_2_giam_chieu_pca_kpca/05_kpca_scree_va_tai_tao_4_nhan_4_1.png", "Hội tụ phương sai trong không gian nhân và tái tạo tiền ảnh Ridge ngoài mẫu (10D, mẫu số trung bình Train).", max_w_cm=16.2, max_h_cm=5.5)}

{fig_box("muc_2_2_giam_chieu_pca_kpca/07_so_sanh_truc_quan_pca_sparsepca_kpca.png", "Đối chiếu trực quan PCA 2D, SparsePCA 2D và Kernel PCA 2D (Cosine) ngoài mẫu (4:1).", max_w_cm=16.2, max_h_cm=5.4)}

== Phân cụm dữ liệu không giám sát K{NBH}Means (Mục 2.3)
Khảo sát Elbow từ $k = 1..8$ và Silhouette/ARI từ $k = 2..8$ trên 319 bản ghi ẩn nhãn (Hình 3.6–3.7, Bảng 3.5) chọn $k = 2$ (Silhouette 32D = {fnum(km_a['Silhouette_NoiTai'])}, còn chồng lấn). Khi mở lại nhãn bệnh, *mức đồng thuận với nhãn rất thấp* (ARI = {fnum(km_a['ARI_vs_NhanThat'])}), ngược lại *ARI với giới tính đạt {fnum(km_a['ARI_vs_Gender'])}* (Cụm 0 gồm 96.2% nam, Cụm 1 gồm 93.8% nữ). Ngay cả khi bỏ riêng cột Gender (*Nhánh C 31D*), ARI với giới vẫn đạt *{fnum(km_c['ARI_vs_Gender'])}* (ARI với mã sỏi = {fnum(km_c['ARI_vs_NhanThat'])}) do các biến cơ, nước và chiều cao vẫn phản ánh cấu trúc thể hình/giới tính mạnh hơn mã bệnh.

{tbl_km}

{fig_box("muc_2_3_phan_cum_kmeans/01_kmeans_elbow_silhouette_on_dinh_k2_8.png", "Khảo sát số cụm: Inertia (k = 1..8), Silhouette và độ ổn định khởi tạo (k = 2..8) trên 319 mẫu ẩn nhãn.", max_w_cm=16.2, max_h_cm=5.2)}

{fig_box("muc_2_3_phan_cum_kmeans/02_kmeans_truc_quan_mau_cum_hinh_nhan.png", "Phân bố cụm K-Means (màu sắc) đối chiếu mã nhãn (hình dạng) trên mặt phẳng PCA 2D.", max_w_cm=16.2, max_h_cm=5.4)}

== Huấn luyện, kiểm soát quá khớp và đánh giá 4 họ mô hình phân loại (Mục 2.4a–b)

=== Kết quả mô hình K{NBH}NN (Phạm Ngọc Huân)
Tại 4:1, tinh chỉnh CV 5×3 chọn $K = 14$ (nghịch đảo) trên 32D đạt {fpct(knn_r41['Val_Acc (%)'])} (AUC = {fnum(knn_r41['ROC_AUC'])}), PCA 10D đạt {fpct(knn_p_cls41['Val_Acc (%)'])} (AUC = {fnum(knn_p_cls41['ROC_AUC'])}) và KPCA Cosine 10D nâng Recall₁ lên *{fpct(knn_kp41['Recall_Pos']*100, 1)}* (Hình 3.8–3.9). Lưu ý với trọng số nghịch đảo khoảng cách, độ chính xác tập huấn luyện 100% đến từ láng giềng khoảng cách 0 (chính mẫu truy vấn), nên việc đánh giá quá khớp cần dựa vào đường cong CV theo $K$.

{fig_box("muc_2_4a_phan_loai_knn/01_knn_duong_cong_CV_AUC_theo_K_4_1.png", "Đường cong CV ROC-AUC của K-NN theo số láng giềng K và trọng số tại tỷ lệ 4:1.", max_w_cm=16.2, max_h_cm=5.4)}

{fig_box("muc_2_4a_phan_loai_knn/02_knn_qua_khop_K1_vs_K_toi_uu_9_kich_ban.png", "Đối chiếu K = 1 với K* tối ưu trên 9 kịch bản phân loại K-NN.", max_w_cm=16.2, max_h_cm=5.3)}

=== Kết quả mô hình sinh Gaussian Naïve Bayes (Nguyễn Tuấn Khôi)
Trên dữ liệu gốc 32D (4:1), GaussianNB đạt {fpct(gnb_r41['Val_Acc (%)'])} (AUC = {fnum(gnb_r41['ROC_AUC'])}) do vi phạm giả định độc lập chuẩn và xấp xỉ 5 cờ nhị phân bằng Gaussian. Khi thêm *Yeo{NBH}Johnson* cho 6 xét nghiệm lệch phải (Bảng 3.6), AUC tăng lên {fnum(gnb_yj['Val_ROC_AUC'])}. Khi chiếu sang không gian gần trực giao *Kernel PCA 10D (Cosine)*, mô hình đạt *{fpct(gnb_kp41['Val_Acc (%)'])} (AUC = {fnum(gnb_kp41['ROC_AUC'])}, AP = {fnum(gnb_kp41['AP'])})* tại 4:1 và *Nested CV 5×5 = {fnum(cn('GaussianNB','kpca')['NestedCV_AUC_Mean'])}* (Hình 3.10).

{fig_box("muc_2_4b_phan_loai_nb_logistic/01_gnb_var_smoothing_va_yeojohnson_4_1.png", "Tác động của hệ số làm mượt phương sai, Yeo-Johnson và KPCA 10D lên GaussianNB (4:1).", max_w_cm=16.2, max_h_cm=5.3)}

=== Kết quả mô hình Hồi quy Logistic L2 (Nguyễn Tuấn Khôi)
Hồi quy Logistic L2 trên 32D đạt {fpct(lr_r41['Val_Acc (%)'])} (AUC = {fnum(lr_r41['ROC_AUC'])}) tại 4:1 với $C^* = 5.0$. Hình 3.11 và Bảng 3.6 minh họa *quasi{NBH}separation*: trên cùng lần chia 4:1, bỏ điều chuẩn ($C = 5 -> infinity$) đẩy chuẩn $norm(w)_2$ từ *6.77* lên *15.20* và kéo AUC giảm từ *0.8818* xuống *0.8574*. Khi thu nhỏ tập huấn luyện (255 → 223 → 191), mô hình $C = infinity$ có chuẩn tăng dần 15.20 → 21.62 → 24.89.

{tbl_nblr_ext}

{fig_box("muc_2_4b_phan_loai_nb_logistic/02_logistic_dieu_chuan_L2_va_quasi_separation_4_1.png", "Đường cong điều chuẩn L2 theo C và phình trọng số khi bỏ phạt Logistic (4:1).", max_w_cm=16.2, max_h_cm=5.3)}

=== Kết quả mô hình SVM Tuyến tính và SVM RBF (Lê Phú Bình)
Tại 4:1 trên 32D gốc, *SVM Tuyến tính* đạt {fpct(svmlin_r41['Val_Acc (%)'])} (AUC = {fnum(svmlin_r41['ROC_AUC'])}) và *SVM RBF* đạt đỉnh *{fpct(svmrbf_r41['Val_Acc (%)'])} (AUC = {fnum(svmrbf_r41['ROC_AUC'])}, MCC = {fnum(svmrbf_r41['MCC'])})* (Hình 3.12). Trên *Kernel PCA 10D (Cosine)*, SVM RBF tăng từ AUC {fnum(svmrbf_p41['ROC_AUC'])} (PCA 10D) lên *{fnum(svmrbf_kp41['ROC_AUC'])}* ($Delta \"AUC\" = {fnum_s(mc_rbf_kp['Delta_AUC_Mean'])}$, CI 95% {esc(mc_rbf_kp['Delta_AUC_CI95'])}). Hình 3.13 là *minh họa 2D* của hai SVM huấn luyện riêng trên KPC1–KPC2 (không phải ranh giới mô hình 10D/32D).

{fig_box("muc_2_4c_phan_loai_svm/01_svm_rbf_heatmap_C_gamma_CV_4_1.png", "Bản đồ nhiệt tinh chỉnh (C, γ) của SVM RBF theo CV ROC-AUC trên 3 không gian (4:1).", max_w_cm=16.2, max_h_cm=7.8)}

{fig_box("muc_2_4c_phan_loai_svm/03_svm_ranh_gioi_quyet_dinh_KPCA2D_4_1.png", "Minh họa ranh giới quyết định 2D của SVM huấn luyện riêng trên KPC1–KPC2 (Cosine, 4:1).", max_w_cm=16.2, max_h_cm=5.6)}

=== Tổng hợp 45 cấu hình, đối chiếu 3 tỷ lệ, Nested CV 5×5 và kiểm định
Bảng 3.7 tổng hợp 15 cấu hình tại 4:1; Bảng 3.8 đối chiếu cả 3 tỷ lệ lồng nhau với Nested CV trên 32D; Bảng 3.9 báo cáo đầy đủ Nested Stratified 5×5 CV; và Bảng 3.10 trình bày kiểm định cặp *Exact McNemar + Holm* cùng Bootstrap. Trên 319 bản ghi, SVM Tuyến tính 32D đạt AUC trung bình cao nhất ({fnum(cn('SVM Linear','raw')['NestedCV_AUC_Mean'])}, hơn Logistic {fnum(float(cn('SVM Linear','raw')['NestedCV_AUC_Mean']) - float(cn('Logistic','raw')['NestedCV_AUC_Mean']))}), còn Logistic L2 có *độ lệch chuẩn thấp nhất (± {fnum(cn('Logistic','raw')['NestedCV_AUC_Std'])})*. Tuy nhiên, không có cặp nào ({n_mc_sig}/6) đạt $p_(\"Holm\") < 0.05$ (SVM Tuyến tính vs. RBF 4:1: $n_(10)={int(mc_lin_rbf['A_Dung_B_Sai_n10'])}, n_(01)={int(mc_lin_rbf['A_Sai_B_Dung_n01'])}, p_(\"Holm\") = {fnum(mc_lin_rbf['McNemar_p_Holm'], 3)}$, $Delta \"AUC\"$ CI 95% {esc(mc_lin_rbf['Delta_AUC_CI95'])}) nên chưa đủ bằng chứng khẳng định mô hình nào thắng tuyệt đối.

{tbl_main15}

{tbl_cls_3sp}

{tbl_cls_ncv}

{tbl_cls_stat}

{fig_box("muc_2_4d_tong_hop_4_mo_hinh/01_ma_tran_nham_lan_chung_4_mo_hinh_4_1.png", "Ma trận nhầm lẫn chung của 5 nhánh phân loại trên 3 không gian tại 4:1 (64 mẫu; lớp dương Mã 1).", max_w_cm=16.4, max_h_cm=8.4)}

{fig_box("muc_2_4d_tong_hop_4_mo_hinh/02_duong_cong_ROC_va_PR_4_mo_hinh_4_1.png", "Đường cong ROC và Precision–Recall trên Gốc 32D tại 4:1 (lớp dương Mã 1 theo Methods).", max_w_cm=16.2, max_h_cm=5.5)}

{fig_box("muc_2_4d_tong_hop_4_mo_hinh/03_doi_chieu_du_doan_thuc_te_va_phan_tich_loi_FP_FN.png", "Đối chiếu điểm dự đoán so với mã nhãn và phân bố đặc trưng ở nhóm FP/FN (4:1).", max_w_cm=16.2, max_h_cm=5.5)}

{fig_box("muc_2_4d_tong_hop_4_mo_hinh/04_tong_hop_hieu_nang_Val_CI_va_NestedCV.png", "Wilson CI 95% (4:1) và ROC-AUC Nested CV 5×5 của 5 nhánh phân loại (319 mẫu).", max_w_cm=16.2, max_h_cm=5.5)}

== Chuyển sang hồi quy điểm phân loại Logistic OOF — Gói B (Mục 2.4c)

=== Xây dựng và kiểm toán điểm phân loại Logistic OOF (Gói B)
Với giao thức *Gói B*, hệ số điều chuẩn $C$ được chọn kín bên trong từng fold tạo OOF (ví dụ 4:1 chọn `{str(o41['C_Theo_5Fold_OOF']).replace('.0', '')}`), trong khi mô hình refit toàn Train để tạo đích kiểm tra đều chọn $C^* = 5.0$ trên cả 3 tỷ lệ (Bảng 3.11, Hình 3.18). Điểm OOF Train đạt AUC {fnum(o41['OOF_Train_AUC'])}–{fnum(o64['OOF_Train_AUC'])}, đích refit Test đạt {fnum(o41['Test_Refit_AUC'])}–{fnum(o73['Test_Refit_AUC'])}. Kiểm định KS hai mẫu đều cho $p > 0.05$ ({fnum(o73['KS_p_value'],3)} đến {fnum(o41['KS_p_value'],3)}) — tức ở mức 5%, *chưa đủ bằng chứng bác bỏ giả thuyết hai phân phối giống nhau*. Bảng 3.12 và Hình 3.19 thống kê *tương quan mô tả* giữa đặc trưng và điểm do chính Logistic tạo ra: Vitamin D ($rho = {fnum_s(bio0['Spearman_vs_OOF_Prob'])}$), CRP (${fnum_s(bio1['Spearman_vs_OOF_Prob'])}$), TBFR (${fnum_s(bio2['Spearman_vs_OOF_Prob'])}$), AST (${fnum_s(bio3['Spearman_vs_OOF_Prob'])}$).

{tbl_oof_aud}

{fig_box("muc_2_4c_tao_dau_ra_oof/01_oof_target_phan_bo_train_vs_test_4_1.png", "Phân bố điểm phân loại Logistic OOF Train vs. Test (4:1) và ánh xạ Sigmoid.", max_w_cm=16.2, max_h_cm=5.4)}

{tbl_oof_corr}

{fig_box("muc_2_4c_tao_dau_ra_oof/02_oof_target_tuong_quan_sinh_hoc_4_1.png", "Top 12 đặc trưng tương quan mô tả với điểm phân loại Logistic OOF (Train 4:1, không nhân quả).", max_w_cm=16.2, max_h_cm=5.0)}

=== Kết quả mô hình hồi quy K{NBH}NN Regression (Phạm Ngọc Huân)
Tại $K = 1$ (đồng đều), mô hình quá khớp nặng (6:4 PCA 11D rơi xuống $R^2 = {fnum_s(rk6('pca11','6:4')['K1_Uniform_Test_R2'])}$). Sau tinh chỉnh RepeatedKFold 5×3 theo RMSE (Bảng 3.13, Hình 3.20–3.21), mô hình chọn $K^* = 7..11$ (nghịch đảo khoảng cách), đạt *$R^2 = {fnum_s(kn_41['Test_R2'])}$* (RMSE = {fnum(kn_41['Test_RMSE'])}) trên 32D và *{fnum_s(kn_p41['Test_R2'])}* trên PCA 11D tại 4:1. Tại 7:3, PCA 11D ({fnum_s(rk6('pca11','7:3')['Test_R2'])}) nhỉnh hơn 32D ({fnum_s(rk6('raw','7:3')['Test_R2'])}). Dự đoán luôn nằm trong $[0, 1]$ (OOB = 0) nhưng co cụm về trung tâm.

{tbl_knn_r}

{fig_box("muc_2_4c_hoi_quy_knn/01_knn_reg_duong_cong_CV_RMSE_theo_K_4_1.png", "Đường cong CV RMSE theo số láng giềng K của K-NN Regression (4:1, Gói B).", max_w_cm=16.2, max_h_cm=5.4)}

{fig_box("muc_2_4c_hoi_quy_knn/02_knn_reg_qua_khop_K1_vs_Ktoi_uu_3_ty_le.png", "So sánh K = 1 với K* tối ưu trên 3 tỷ lệ chia và 2 không gian (K-NN Regression).", max_w_cm=16.2, max_h_cm=5.4)}

=== Kết quả mô hình SVR Tuyến tính, SVR RBF và Dummy (Lê Phú Bình)
Hai nhánh ε{NBH}SVR vượt trội K{NBH}NN Regression và mốc Dummy ($R^2 approx 0$, RMSE {fnum(gdum('4:1')['Test_RMSE'])}–{fnum(gdum('7:3')['Test_RMSE'])}) trên cả 12 kịch bản chính (Bảng 3.14, Hình 3.22–3.24). Tại 4:1 trên 32D, *SVR RBF* thắng CV (*CV RMSE = {fnum(sr_41['CV_RMSE_Mean'])}*, Test $R^2 = {fnum_s(sr_41['Test_R2'])}$, cắt ngưỡng {fnum_s(sr_41['Clipped_R2'])}, RT{NBH}AUC = {fnum(sr_41['RT_ROC_AUC'])}), còn *SVR Tuyến tính* (CV RMSE = {fnum(sl_41['CV_RMSE_Mean'])}, {int(sl_s41['N_SV'])}/255 véc-tơ hỗ trợ = {fpct(sl_s41['SV_Ratio (%)'],1)}) đạt Test $R^2 = {fnum_s(sl_41['Test_R2'])}$ (cắt ngưỡng {fnum_s(sl_41['Clipped_R2'])}, RT{NBH}AUC = {fnum(sl_41['RT_ROC_AUC'])}). Trên cả 7:3 và 6:4, SVR RBF dẫn đầu ({fnum_s(rs12('SVR RBF','raw','7:3')['Test_R2'])} và {fnum_s(rs12('SVR RBF','raw','6:4')['Test_R2'])}). Nâng trần lặp lên {int(conv['Max_Iter'])} giúp 12/12 cấu hình chọn hội tụ hoàn toàn; 26/384 điểm toàn lưới và 365/5760 lượt CV (28 cấu hình) vẫn chạm trần lặp ở vùng tham số cực đoan.

{tbl_svr_r}

{fig_box("muc_2_4c_hoi_quy_svr/01_svr_rbf_heatmap_C_gamma_4_1.png", "Bản đồ nhiệt tinh chỉnh (C, γ) của SVR RBF theo CV RMSE và chênh lệch CV − Train (4:1).", max_w_cm=15.6, max_h_cm=7.4)}

{fig_box("muc_2_4c_hoi_quy_svr/02_svr_epsilon_NSV_va_vuot_bien_01_4_1.png", "Đánh đổi ống ε, số véc-tơ hỗ trợ và hiệu quả phép chiếu cắt biên [0, 1] (4:1).", max_w_cm=16.2, max_h_cm=5.6)}

{fig_box("muc_2_4c_hoi_quy_svr/03_svr_so_sanh_32D_vs_PCA11D_3_ty_le.png", "So sánh Test R² và RMSE của SVR Tuyến tính / RBF trên 32D vs. PCA 11D qua 3 tỷ lệ.", max_w_cm=16.2, max_h_cm=5.3)}

=== Tổng hợp 18 cấu hình, Nested CV 5×5 (Gói B) và Log-odds / KPCA 11D
Bảng 3.15 tổng hợp 6 cấu hình chính tại 4:1 kèm Bootstrap CI 95%; Bảng 3.16 trình bày *Nested Stratified 5×5 CV — Gói B* (25 tập OOF nội bộ, Hình 3.25). *SVR RBF (32D)* dẫn đầu cả trung bình lẫn độ ổn định (*$R^2 = {fnum_s(rn('SVR RBF','raw')['NestedCV_R2_Mean'])} ± {fnum(rn('SVR RBF','raw')['NestedCV_R2_Std'])}$*, RMSE = {fnum(rn('SVR RBF','raw')['NestedCV_RMSE_Mean'])}, RT{NBH}AUC = {fnum(rn('SVR RBF','raw')['NestedCV_RT_AUC_Mean'])}), theo sát là *SVR Tuyến tính (32D)* (*$R^2 = {fnum_s(rn('SVR Linear','raw')['NestedCV_R2_Mean'])} ± {fnum(rn('SVR Linear','raw')['NestedCV_R2_Std'])}$*, RT{NBH}AUC = {fnum(rn('SVR Linear','raw')['NestedCV_RT_AUC_Mean'])}), vượt xa PCA 11D ({fnum_s(rn('SVR Linear','pca11')['NestedCV_R2_Mean'])}–{fnum_s(rn('SVR RBF','pca11')['NestedCV_R2_Mean'])}) và K{NBH}NN Regression ({fnum_s(rn('K-NN Reg','pca11')['NestedCV_R2_Mean'])}–{fnum_s(rn('K-NN Reg','raw')['NestedCV_R2_Mean'])}).

Trên nhánh đối chiếu *thang Log{NBH}odds* (Bảng 3.17, Hình 3.26, OOB = N/A), *SVR RBF 32D* đạt *$R^2 = {fnum_s(sr_lg['Test_R2'])}$* ($rho = {fnum(sr_lg['Spearman_Rho'])}$) và *SVR Tuyến tính 32D* đạt *{fnum_s(sl_lg['Test_R2'])}* ($rho = {fnum(sl_lg['Spearman_Rho'])}$). Trên *KPCA 11D (Cosine)*, $R^2$ xấp xỉ PCA 11D nhưng RT{NBH}AUC cao hơn nhẹ ({fnum(sl_kp['RT_ROC_AUC'])} và {fnum(sr_kp['RT_ROC_AUC'])} so với PCA 11D {fnum(rs12('SVR Linear','pca11','4:1')['RT_ROC_AUC'])}).

{tbl_reg_41}

{tbl_reg_ncv}

{fig_box("muc_2_4c_tong_hop_hoi_quy/01_tong_hop_R2_RMSE_va_NestedCV_2_4c.png", "Test R² tại 4:1 (Bootstrap CI 95%) và Nested CV 5×5 R² — Gói B (319 mẫu).", max_w_cm=16.2, max_h_cm=5.4)}

{tbl_reg_ext}

{fig_box("muc_2_4c_tong_hop_hoi_quy/02_doi_chieu_prob_vs_logit_va_kpca11.png", "Đối chiếu thang Xác suất Sigmoid vs. Log-odds (trái) và 32D, PCA 11D vs. KPCA 11D (phải).", max_w_cm=16.2, max_h_cm=5.4)}

=== Kiểm định Bootstrap, phân tích phần dư và độ nhạy dòng 278
Kiểm định Bootstrap ghép cặp chưa hiệu chỉnh nhiều cặp (Bảng 3.18) có *2 cặp* nằm hẳn ngoài 0 tại 4:1: SVR Tuyến tính vượt K{NBH}NN Regression (32D: $Delta R^2 = {fnum_s(b_sl_kn['Delta_R2_Mean'])}$, CI {esc(b_sl_kn['Delta_R2_CI95'])}) và SVR Tuyến tính 32D vượt PCA 11D ($Delta R^2 = {fnum_s(b_sl_32_11['Delta_R2_Mean'])}$, CI {esc(b_sl_32_11['Delta_R2_CI95'])}). Cặp *SVR Tuyến tính vs. SVR RBF (32D)* chứa 0 ở cả B = 2000 ({esc(b_sl_sr['Delta_R2_CI95'])}) lẫn B = 100000 ({esc(b_sl_sr['B100k_Delta_R2_CI95'])}), nên chưa tách biệt rõ.

Về lựa chọn mô hình phân tích phần dư: *SVR RBF thắng theo CV RMSE ({fnum(sr_41['CV_RMSE_Mean'])})*; đồ án minh họa thêm phần dư trên *SVR Tuyến tính* (Bảng 3.19, Hình 3.27–3.28) để dễ diễn giải hệ số tuyến tính. Độ lớn phần dư $|e|$ tương quan Spearman mạnh nhất với *Men gan AST* (${fnum_s(rc0['Rho_vs_AbsResidual_SVR_Lin'])}$, $p = {fnum(rc0['p_AbsResidual'],4)}$), *ECW* (${fnum_s(rc1['Rho_vs_AbsResidual_SVR_Lin'])}$) và *ALT* (${fnum_s(rc2['Rho_vs_AbsResidual_SVR_Lin'])}$). Ba dòng sai lệch lớn nhất gồm *chỉ số 278 / Excel 280* ($e = {fnum_s(e0['Phan_Du_SVR_Lin'])}$, AST = 195.0), *chỉ số 23 / Excel 25* (${fnum_s(e1['Phan_Du_SVR_Lin'])}$) và *chỉ số 231 / Excel 233* (${fnum_s(e2['Phan_Du_SVR_Lin'])}$, CRP = 36.1). Bảng 3.20 kiểm chứng *độ nhạy khi tạm bỏ dòng 278* (63 dòng): AUC của Logistic nguồn tăng mạnh từ 0.8818 lên 0.9103, thu hẹp khoảng cách với SVR Tuyến tính (0.9214) và SVR RBF (0.9294) — cho thấy chênh lệch xếp hạng nhạy với từng mẫu đơn lẻ và *chưa thể quy kết* ưu thế riêng cho ống $epsilon$.

{tbl_reg_stat}

{tbl_top_err}

{tbl_s278}

{fig_box("muc_2_4c_tong_hop_hoi_quy/03_phan_tich_phan_du_actual_vs_pred_4_1.png", "Thực tế (p Logistic test) vs. Dự đoán và phần dư của SVR Tuyến tính & RBF (32D, 4:1).", max_w_cm=15.6, max_h_cm=7.2)}

{fig_box("muc_2_4c_tong_hop_hoi_quy/04_tuong_quan_phan_du_va_kiem_chung_nguoc_4_1.png", "Top 10 thuộc tính tương quan với |phần dư| và kiểm chứng ngược Round-trip ROC-AUC (4:1).", max_w_cm=16.2, max_h_cm=5.2)}

*Tổng hợp thận trọng về cơ chế:* Khi kiểm tra tái tạo từng biến trên tập Train từ PCA 11D, tỷ lệ $R^2$ giữ được là *CRP = 96.3%*, *Vitamin D = 89.2%*, nhưng chỉ *7.4% đối với Hyperlipidemia* (ở 7:3 và 6:4, CRP vẫn đạt 92.1% và 91.7%). Do đó, báo cáo *không* kết luận PCA 11D làm mất CRP; cách diễn giải có cơ sở là *giảm chiều có thể làm mất những hướng phương sai nhỏ hữu ích cho dự đoán, nhưng chưa xác định riêng lẻ biến nào gây giảm hiệu năng* (cần thí nghiệm bổ sung lại từng nhóm biến để kiểm chứng).

#pagebreak()

= Kết luận và Hướng phát triển

#[
#set par(justify: true, leading: 0.48em, spacing: 0.28em)
== Tổng kết các kết quả chính
Trên 319 bản ghi cắt ngang UCI Gallstone, đồ án Nhóm 20 đã thực hiện trọn vẹn Mục 2.1–2.4(c) theo giao thức cách ly tập kiểm tra và công khai minh bạch các mâu thuẫn dữ liệu gốc:
1. *Tiền xử lý, giảm chiều & phân cụm (Mục 2.1–2.3):* Khóa SHA{NBH}256 ngay khi nạp Strict OOXML, loại 6 cột theo đúng vai trò, kiểm chứng Z{NBH}score chỉ fit trên tập huấn luyện (trị tuyệt đối trung bình cỡ $10^(-15)$). PCA giữ ≥ 85% tại 10D ({fpct(pca41[p11_col])} tại 11D); Kernel PCA Cosine giữ {fpct(kp41_cos['EVR_10D (%)'])} trong không gian nhân; K{NBH}Means ẩn nhãn ($k = 2$) gắn chặt với giới/thể hình (ARI với giới = 0.8088, kể cả khi bỏ Gender vẫn đạt 0.7102) hơn là mã sỏi (0.0245).
2. *Phân loại 4 họ mô hình (Mục 2.4a–b):* Nested CV 5×5 trên 32D ghi nhận *SVM Tuyến tính* (AUC {fnum(cn('SVM Linear','raw')['NestedCV_AUC_Mean'])}) và *Hồi quy Logistic L2* ({fnum(cn('Logistic','raw')['NestedCV_AUC_Mean'])}, độ lệch chuẩn thấp nhất ± {fnum(cn('Logistic','raw')['NestedCV_AUC_Std'])}) dẫn đầu; tuy nhiên 0/6 cặp McNemar còn $p_(\"Holm\") < 0.05$. Giảm chiều giúp *Gaussian Naïve Bayes* tăng đều (0.7236 → 0.7653 → {fnum(cn('GaussianNB','kpca')['NestedCV_AUC_Mean'])}; tại 4:1 đạt {fnum(gnb_kp41['ROC_AUC'])}) nhưng làm giảm hiệu năng nhóm biên lớn.
3. *Hồi quy điểm phân loại OOF — Gói B (Mục 2.4c):* Sinh lại điểm Logistic OOF kèm chọn $C$ kín bên trong 25 fold inner. Trên Nested CV 5×5, *SVR RBF 32D* ({fnum_s(rn('SVR RBF','raw')['NestedCV_R2_Mean'])} ± {fnum(rn('SVR RBF','raw')['NestedCV_R2_Std'])}, RT{NBH}AUC {fnum(rn('SVR RBF','raw')['NestedCV_RT_AUC_Mean'])}) và *SVR Tuyến tính 32D* ({fnum_s(rn('SVR Linear','raw')['NestedCV_R2_Mean'])} ± {fnum(rn('SVR Linear','raw')['NestedCV_R2_Std'])}) tái tạo điểm Logistic tốt hơn hẳn PCA 11D và K{NBH}NN Regression ({fnum_s(rn('K-NN Reg','raw')['NestedCV_R2_Mean'])}).

== Hạn chế và hướng phát triển
*Hạn chế:* (i) cỡ mẫu nhỏ ($N = 319$) nên KTC còn rộng và kết luận xếp hạng nhạy với từng bản ghi (vd. dòng 278); (ii) đích hồi quy là đầu ra mô hình Logistic chứ không phải thang đo lâm sàng độc lập; (iii) tồn tại mâu thuẫn mô tả mã nhãn 0/1 giữa phần Methods và Abstract/UCI cần xác nhận từ tác giả gốc; (iv) biến hiếm Hyperlipidemia (8/8 dương) không xuất hiện ở tập kiểm tra 4:1/7:3; (v) có {int(conv['Full_Configs_NonConv'])}/{int(conv['Full_Configs_Total'])} cấu hình toàn lưới SVR và {n_outer_tot - n_outer_conv}/{n_outer_tot} outer refit Gói B chạm trần {int(conv['Max_Iter'])} vòng lặp; (vi) khi tái lập chéo môi trường thư viện/BLAS, các số thực SVR RBF có thể xê dịch nhỏ nhưng giữ nguyên kết luận xếp hạng; (vii) kết quả chỉ phục vụ học thuật, không thay thế siêu âm chẩn đoán.

*Hướng phát triển:* Xác minh nhãn gốc với tác giả; xác thực ngoài đa trung tâm; bổ sung thí nghiệm tách riêng giá trị tăng thêm của nhóm BIA (32D vs. 20D không BIA); thử nghiệm hồi quy Beta/Sigmoid có chặn miền $[0, 1]$ và đối chứng BernoulliNB cho 5 biến nhị phân.
]

#heading(level: 1, numbering: none)[Tài liệu tham khảo]
#[
#set text(size: 8.8pt)
#set par(justify: true, leading: 0.34em, spacing: 0.14em)
1. Esen, İ., Arslan, H., Aktürk Esen, S., Gülşen, M., Kültekin, N., & Özdemir, O. (2024). *Early prediction of gallstone disease with a machine learning{NBH}based method from bioimpedance and laboratory data*. Medicine, 103(8), e37258. DOI: 10.1097/MD.0000000000037258.
2. UCI Machine Learning Repository (2025). *Gallstone Dataset (ID: 1150)*. https://archive.ics.uci.edu/dataset/1150/gallstone-1.
3. PLOS ONE (2025/2026). Nghiên cứu sử dụng bản UCI Gallstone #1150 (quy ước mã 0 = có sỏi, mục 2.1). DOI: 10.1371/journal.pone.0342945.
4. Schölkopf, B., Smola, A., & Müller, K.{NBH}R. (1998). *Nonlinear component analysis as a kernel eigenvalue problem*. Neural Computation, 10(5), 1299–1319.
5. Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer Series in Statistics.
6. Zou, H., Hastie, T., & Tibshirani, R. (2006). *Sparse Principal Component Analysis*. JCGS, 15(2), 265–286.
7. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer, New York.
8. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
9. Cortes, C., & Vapnik, V. (1995). *Support{NBH}vector networks*. Machine Learning, 20(3), 273–297.
10. Drucker, H., Burges, C. J. C., Kaufman, L., Smola, A., & Vapnik, V. (1997). *Support vector regression machines*. NeurIPS, 9, 155–161.
11. Pedregosa, F. et al. (2011). *Scikit{NBH}learn: Machine Learning in Python*. JMLR, 12, 2825–2830 (phiên bản 1.9.1).
12. Wilson, E. B. (1927). JASA, 22(158), 209–212; Holm, S. (1979). Scand. J. Stat., 6(2), 65–70.
]

#pagebreak()
#heading(level: 1, numbering: none)[Phụ lục A: Biểu đồ phân tán cặp 5 thành phần chính (Mục 2.2)]
#set text(size: 11.2pt)
#set par(justify: true, leading: 0.50em, spacing: 0.34em)
Hai hình dưới đây đáp ứng đầy đủ yêu cầu trực quan hóa từng cặp 02 thành phần trên 4–6 thành phần đầu tiên (tập huấn luyện 4:1, 255 bản ghi). Ở cả PCA tuyến tính (Hình A.1) lẫn Kernel PCA nhân Cosine (Hình A.2), mật độ hai mã nhãn chồng lấn rất mạnh trên hầu hết các mặt phẳng 2D (đặc biệt PC1–PC2 nơi tương quan tuyến tính với nhãn thấp), củng cố nhận xét cần kết hợp nhiều chiều thông qua mô hình học có giám sát để phân biệt tốt hai mã.

#counter(heading).update(99)
#counter(figure.where(kind: image)).update(0)
{fig_box("muc_2_2_giam_chieu_pca_kpca/02_pca_pairplot_5_thanh_phan_4_1.png", "Ma trận phân tán cặp 5 thành phần chính đầu tiên của PCA tuyến tính (Train 4:1).", max_w_cm=15.6, max_h_cm=10.6, appendix_num="A.1")}

{fig_box("muc_2_2_giam_chieu_pca_kpca/06_kpca_pairplot_5_thanh_phan_4_1.png", "Ma trận phân tán cặp 5 thành phần đầu tiên của Kernel PCA nhân Cosine (Train 4:1).", max_w_cm=15.6, max_h_cm=10.6, appendix_num="A.2")}
"""

    # ---- BẢN XELATEX ĐỒNG BỘ 100% ----
    t_labels = tex_table(
        "Đối chiếu quy ước mã nhãn Gallstone Status theo bài báo gốc và từ điển UCI", "clcccccc",
        ["Mã", "Quy ước làm việc", "Số mẫu", "Tỷ lệ", "Nữ / Nam", "CRP TB (TV)", "Vit. D TB (TV)", "TBFR TB"],
        [[str(int(r["Ma_Nhan"])), esc_tex(r["Quy_Uoc_Lam_Viec"]), str(int(r["So_Mau"])),
          esc_tex(fpct(r["Ty_Le_Phan_Tram"])), f"{int(r['Nu_Gender_1'])} / {int(r['Nam_Gender_0'])}",
          f"{fnum(r['CRP_Mean'],2)} ({fnum(r['CRP_Median'],2)})",
          f"{fnum(r['VitaminD_Mean'],2)} ({fnum(r['VitaminD_Median'],2)})",
          esc_tex(fpct(r["TBFR_Mean"]))] for _, r in d["label_chk"].iterrows()],
        note=r"Methods Esen et al. (2024) gán 1 = có sỏi (90 nữ + 68 nam = 158) nhưng cùng đoạn ghi tổng 161. Abstract/UCI/PLOS ONE ghi 0 = có sỏi (161). Trang UCI ghi 320 do tính cả tiêu đề (XLSX sạch có 319 bản ghi).",
    )
    t_swap = tex_table(
        "Kiểm chứng hoán đổi lớp dương (Mã 1 vs. Mã 0) -- SVM RBF 32D (4:1)", "lcccccccccc",
        ["Lớp dương", "TP/FP/TN/FN", "Acc", "Recall", "Spec", "Prec", "F1+", "F1-M", "AUC", "AP", "MCC"],
        [[esc_tex(r["Lop_Duong"]), f"{int(r['TP'])}/{int(r['FP'])}/{int(r['TN'])}/{int(r['FN'])}",
          esc_tex(fpct(r["Acc (%)"])), esc_tex(fpct(r["Recall_Lop_Duong (%)"])), esc_tex(fpct(r["Specificity (%)"])),
          esc_tex(fpct(r["Precision (%)"])), fnum(r["F1_Lop_Duong"]), fnum(r["F1_Macro"]),
          fnum(r["ROC_AUC"]), fnum(r["AP"]), fnum(r["MCC"])]
         for _, r in d["cls_swap"].iterrows()],
        note=r"Đảo lớp dương kèm đảo chiều điểm: Acc (89.06\%), F1-Macro, ROC-AUC (0.9307) và MCC bất biến; Recall $\leftrightarrow$ Specificity (84.38\% $\leftrightarrow$ 93.75\%).",
    )
    t_dropped = tex_table(
        "Danh sách 6 thuộc tính bị loại (phân theo vai trò) để giữ 32 đặc trưng ngoài siêu âm", "lcp{7.2cm}",
        ["Thuộc tính loại bỏ", "Vai trò", "Lý do loại"],
        [[esc_tex(r["Ten_Cot_Goc"]), esc_tex(role_map.get(r["Ten_Cot_Goc"], r["Vai_Tro"])), esc_tex(r["Ghi_Chu_Ly_Do"])] for _, r in dropped.iterrows()],
    )
    t_tbw = tex_table(
        "Nhật ký kiểm toán dữ liệu gốc: bất nhất TBW, lỗi nhập và cực trị cần kiểm tra nguồn", "lccccl",
        ["Nội dung kiểm toán", "Chỉ số", "Excel", "Nhãn / Giới", "Giá trị / Lệch", "Hướng xử lý"],
        [[esc_tex(str(r["Loai_Kiem_Toan"])),
          str(int(r["Chi_So_Python_0based"])) if int(r["Chi_So_Python_0based"]) >= 0 else "--",
          str(int(r["Dong_Excel_Thuc_Te"])) if int(r["Dong_Excel_Thuc_Te"]) >= 0 else "--",
          f"{int(r['Gallstone_Status'])} / {int(r['Gender'])}" if pd.notna(r["Gallstone_Status"]) and int(r["Chi_So_Python_0based"]) >= 0 else "--",
          fnum(r["Chenh_Lech_TBW_tru_ECW_ICW"], 2) if pd.notna(r["Chenh_Lech_TBW_tru_ECW_ICW"]) else "--",
          esc_tex(fmt_audit_action(r))]
         for _, r in d["tbw_chk"].iterrows()],
    )
    t_models = tex_table(
        "Tổng quan các họ mô hình Phân loại (Mục 2.4a) và Hồi quy (Mục 2.4c)", "lccll",
        ["Mô hình (Phụ trách)", "Nhóm / Loại", "Không gian", "Đầu ra & Độ đo", "Siêu tham số chính"],
        [
            ["K-NN (Huân)", "Nhóm 1 (phi tuyến)", "32D, PCA10, KPCA10", "Xác suất / ROC-AUC", "K = 1..25; đều / nghịch đảo"],
            ["Gaussian Naïve Bayes (Khôi)", "Nhóm 1 (sinh)", "32D, PCA10, KPCA10", "Xác suất / ROC-AUC", r"Làm mượt $10^{-9}$..1.0 + YJ"],
            ["Hồi quy Logistic L2 (Khôi)", "Nhóm 2 (tuyến tính)", "32D, PCA10, KPCA10", "Xác suất / ROC-AUC (OOF)", r"L2, C = $10^{-3}$..$10^{2}$"],
            ["SVM Tuyến tính / RBF (Bình)", "Nhóm 3 (biên rộng)", "32D, PCA10, KPCA10", "Điểm biên / ROC-AUC, AP", r"C = $10^{-3}$..$10^{2}$; $\gamma$ = $10^{-3}$..1.0, scale"],
            ["K-NN Regression (Huân)", "Hồi quy phi tuyến", "32D, PCA11 (1/3)", r"Điểm phân loại / $R^2$, RMSE", r"K = 1..25; $p \in \{1, 2\}$"],
            ["SVR Tuyến tính / RBF (Bình)", r"Hồi quy lề $\varepsilon$", "32D, PCA11 (1/3)", r"Điểm phân loại / $R^2$, RMSE", r"C, $\gamma$, ống $\varepsilon$, $N_{\mathrm{SV}}$"],
        ],
    )
    t_eda = tex_table(
        "Thống kê mô tả trước và sau chuẩn hóa của 10 đặc trưng tiêu biểu (319 mẫu)", "lccccc",
        ["Đặc trưng", "Loại", "Miền gốc", "Mã 0: TV [IQR]", "Mã 1: TV [IQR]", "Sau chuẩn hóa (Train 4:1)"],
        [[esc_tex(r["Bien"]), esc_tex(r["Loai"]), esc_tex(r["Goc_MinMax"]),
          esc_tex(r["Ma0_TV_IQR_hoac_TanSuat"]), esc_tex(r["Ma1_TV_IQR_hoac_TanSuat"]),
          esc_tex(r["Sau_ChuanHoa_Train41"])] for _, r in d["eda_desc"].iterrows()],
    )
    t_scale = tex_table(
        "Kiểm chứng chia tập phân tầng và chuẩn hóa Z-score (chỉ 27 biến số)", "ccccccc",
        ["Tỷ lệ", "Vai trò", "Huấn luyện (0/1)", "Kiểm tra (0/1)", "Max |TB HL|", "TB |TB KT|", "Mỡ máu (HL/KT)"],
        [[esc_tex(r["Ty_Le"]), esc_tex(r["Vai_Tro"]),
          f"{int(r['Train_N'])} ({int(r['Train_Lop0'])}/{int(r['Train_Lop1'])})",
          f"{int(r['Val_N'])} ({int(r['Val_Lop0'])}/{int(r['Val_Lop1'])})",
          fmt_sci_tex(r["Train_MaxAbsMean_27num"], 2), fnum(r["Val_MeanAbsMean_27num"], 4),
          esc_tex(r["Hyperlipidemia_Train_Val"])] for _, r in d["scale_chk"].iterrows()],
        note=r"Hyperlipidemia: Fisher chính xác hai phía p = 0.00330; không có ca dương ở tập kiểm tra 4:1 và 7:3.",
    )
    t_pca = tex_table(
        "Tổng hợp PCA (mốc 85%, 11 PC cho hồi quy) và SparsePCA (5 chiều)", "cccccccc",
        ["Tỷ lệ", r"PC$\ge$85\%", "P.sai 10D", "PC1--2 / PC1--5", "11 PC", "32 cột", "Độ thưa", "Tái tạo Val (PCA5/span/reg)"],
        [[esc_tex(r["Ty_Le"]), str(int(r["PC_85pct_Chinh_27num"])), esc_tex(fpct(r["Phuong_Sai_85pct_Train (%)"])),
          f"{esc_tex(fpct(r['PC_1_2_Cum (%)'],1))} / {esc_tex(fpct(r['PC_1_5_Cum (%)'],1))}", esc_tex(fpct(r[p11_col])),
          f"{int(r['Do_Nhay_PC_85pct_32scale'])} PC", esc_tex(fpct(sp["Do_Thua_SparsePCA (%)"], 1)),
          f"{esc_tex(fpct(sp['V_recon_PCA5_Val (%)'],1))} / {esc_tex(fpct(sp['V_recon_SparsePCA_Subspace_Val (%)'],1))} / {esc_tex(fpct(sp['V_recon_SparsePCA_Transform_Val (%)'],1))}"]
         for (_, r), (_, sp) in zip(d["pca_sum"].iterrows(), d["spca"].iterrows())],
    )
    t_kpca = tex_table(
        "Khảo sát 4 cấu hình thuộc 3 họ nhân PSD của Kernel PCA tại mốc 10 chiều", "clcccccc",
        ["Tỷ lệ", "Cấu hình nhân", "Trị riêng > 0", r"Chiều $\ge$ 85\%", "P.sai nhân 10D", "Tái tạo 10D", "Silhouette", "Fisher"],
        [[esc_tex(r["Ty_Le"]), esc_tex(r["Cau_Hinh_Nhan"]), str(int(r["So_Tri_Rieng_Duong"])),
          str(int(r["K_85pct_KhongGianNhan"])), esc_tex(fpct(r["EVR_10D (%)"])), esc_tex(fpct(r["V_recon_Val_10D (%)"])),
          fnum(r["Silhouette_Val"], 4), fnum(r["Fisher_Ratio_Val"], 4)] for _, r in d["kpca_ker"].iterrows()],
        note=rf"Nhân sigmoid bị loại do không PSD: ($\gamma=0.01$, coef0=0) trị âm = {esc_tex(fpct(sig0['Ty_Le_Am_Tren_Duong (%)']))}; mặc định = {esc_tex(fpct(sig1['Ty_Le_Am_Tren_Duong (%)']))}.",
    )
    t_km = tex_table(
        "Tóm tắt K-Means ẩn nhãn (k = 2) trên toàn bộ 319 mẫu", "lcccccc",
        ["Nhánh / Cụm", "Số mẫu", "Silhouette", "DBI", "ARI vs Giới", "ARI vs Mã sỏi", "NMI / Tỷ lệ Nữ"],
        [
            ["K-Means 32D (chính)", "319", fnum(km_a["Silhouette_NoiTai"]), fnum(km_a["Davies_Bouldin_NoiTai"]), fnum(km_a["ARI_vs_Gender"]), fnum(km_a["ARI_vs_NhanThat"]), f"NMI = {fnum(km_a['NMI_vs_NhanThat'])}"],
            ["K-Means PCA 2D", "319", fnum(km_b["Silhouette_NoiTai"]), fnum(km_b["Davies_Bouldin_NoiTai"]), fnum(km_b["ARI_vs_Gender"]), fnum(km_b["ARI_vs_NhanThat"]), f"NMI = {fnum(km_b['NMI_vs_NhanThat'])}"],
            ["K-Means 31D (bỏ Gender)", "319", fnum(km_c["Silhouette_NoiTai"]), fnum(km_c["Davies_Bouldin_NoiTai"]), fnum(km_c["ARI_vs_Gender"]), fnum(km_c["ARI_vs_NhanThat"]), f"NMI = {fnum(km_c['NMI_vs_NhanThat'])}"],
            ["Cụm 0 (nhánh 32D)", str(int(km_c0["Tong_Mau"])), "--", "--", "--", f"Mã 0: {int(km_c0['Khong_Soi_0'])} | Mã 1: {int(km_c0['Co_Soi_1'])}", f"Nữ: {esc_tex(fpct(km_c0['Ty_Le_Nu_Gender1 (%)'],1))}"],
            ["Cụm 1 (nhánh 32D)", str(int(km_c1["Tong_Mau"])), "--", "--", "--", f"Mã 0: {int(km_c1['Khong_Soi_0'])} | Mã 1: {int(km_c1['Co_Soi_1'])}", f"Nữ: {esc_tex(fpct(km_c1['Ty_Le_Nu_Gender1 (%)'],1))}"],
        ],
    )
    t_nblr_ext = tex_table(
        "Khảo sát Yeo-Johnson (GaussianNB) và bỏ điều chuẩn L2 (Logistic)", "lcccccc",
        ["Thí nghiệm mở rộng", "Tỷ lệ", "Tham số", "Chuẩn L2 ||w||", "KĐ Acc", "KĐ AUC", "F1-Macro"],
        [[esc_tex(fmt_model(r["Mo_Hinh"])), esc_tex(r["Ty_Le"]),
          esc_tex(fmt_params(r["Sieu_Tham_So"])).replace("làm mượt 0.05", r"làm mượt $5\times10^{-2}$"),
          fnum(r["Norm_W"], 2) if pd.notna(r["Norm_W"]) else "--",
          esc_tex(fpct(r["Val_Acc (%)"])), fnum(r["Val_ROC_AUC"]), esc_tex(fpct(r["Val_F1_Macro (%)"]))]
         for _, r in d["nblr_ext"].iterrows()],
        note=r"Trên cùng 4:1, C=5 ($\|w\|_2$=6.77, AUC=0.8818) $\rightarrow$ C=$\infty$ ($\|w\|_2$=15.20, AUC=0.8574). Ba dòng C=$\infty$ tăng 15.20 $\rightarrow$ 21.62 $\rightarrow$ 24.89 khi Train giảm 255 $\rightarrow$ 223 $\rightarrow$ 191.",
    )
    t_main15 = tex_table(
        "Tổng hợp 15 cấu hình phân loại chính tại tỷ lệ 4:1 (64 mẫu Kiểm tra: 32/32)", "lccccccccc",
        ["Mô hình", "KG", "TP/FP/TN/FN", "Acc (CI 95\\%)", r"Rec$_1$", r"Spec$_0$", "F1-M", "AUC", "AP", "MCC"],
        [[(rf"\textbf{{{esc_tex(fmt_model(r['Mo_Hinh']))}}}" if (str(r["Mo_Hinh"]), str(r["Khong_Gian"])) in top_bold_cls else esc_tex(fmt_model(r["Mo_Hinh"]))),
          {"raw": "Gốc", "pca": "PCA", "kpca": "KPCA"}[str(r["Khong_Gian"])],
          f"{int(r['TP'])}/{int(r['FP'])}/{int(r['TN'])}/{int(r['FN'])}",
          f"{esc_tex(fpct(r['Val_Acc (%)']))} {esc_tex(r['Acc_CI_95 (%)'])}",
          esc_tex(fpct(r["Recall_Pos"]*100, 1)), esc_tex(fpct(r["Specificity"]*100, 1)),
          fnum(r["F1_Macro"]), fnum(r["ROC_AUC"]), fnum(r["AP"]), fnum(r["MCC"])]
         for _, r in d["main15"].iterrows()],
        note=r"Toàn bộ CSV và báo cáo dùng chung ROUND\_HALF\_UP (SVM Tuyến tính PCA 4:1 = 78.13\%). DummyClassifier: 50.00\% (4:1, 7:3), 50.78\% (6:4); AUC = 0.5000.",
    )
    t_cls_3sp = tex_table(
        "Đối chiếu 3 tỷ lệ chia lồng nhau và Nested CV 5x5 trên dữ liệu gốc 32D", "lccccc",
        ["Mô hình", "4:1 Acc / AUC", "7:3 Acc / AUC", "6:4 Acc / AUC", r"Nested Acc (TB $\pm$ ĐLC)", r"Nested AUC (TB $\pm$ ĐLC)"],
        [[esc_tex(fmt_model(r["Mo_Hinh"])),
          f"{esc_tex(fpct(r['Acc_4_1 (%)'],2))} / {fnum(r['AUC_4_1'])}",
          f"{esc_tex(fpct(r['Acc_7_3 (%)'],2))} / {fnum(r['AUC_7_3'])}",
          f"{esc_tex(fpct(r['Acc_6_4 (%)'],2))} / {fnum(r['AUC_6_4'])}",
          rf"{esc_tex(fpct(r['NestedCV_Acc_Mean (%)'],2))} $\pm$ {fnum(r['NestedCV_Acc_Std (%)'],2)}\%",
          rf"{fnum(r['NestedCV_AUC_Mean'])} $\pm$ {fnum(r['NestedCV_AUC_Std'])}"]
         for _, r in d["cls_3sp"].iterrows()],
        note=r"Ba tập kiểm tra lồng nhau ($4:1 \subset 7:3 \subset 6:4$), dùng khảo sát độ nhạy kích thước mẫu.",
    )
    t_cls_ncv = tex_table(
        "Nested Stratified 5x5 CV phân loại trên toàn bộ 319 mẫu (Mục 2.4b)", "lccccc",
        ["Mô hình", r"Gốc 32D AUC (TB $\pm$ ĐLC)", "Gốc 32D (\\%)", "PCA 10D AUC", r"KPCA 10D AUC (TB $\pm$ ĐLC)", "KPCA 10D (\\%)"],
        [[esc_tex(fmt_model(m)),
          rf"{fnum(cn(m,'raw')['NestedCV_AUC_Mean'])} $\pm$ {fnum(cn(m,'raw')['NestedCV_AUC_Std'],4)}",
          esc_tex(fpct(cn(m, "raw")["NestedCV_Acc_Mean (%)"])), fnum(cn(m, "pca")["NestedCV_AUC_Mean"]),
          rf"{fnum(cn(m,'kpca')['NestedCV_AUC_Mean'])} $\pm$ {fnum(cn(m,'kpca')['NestedCV_AUC_Std'],4)}",
          esc_tex(fpct(cn(m, "kpca")["NestedCV_Acc_Mean (%)"]))]
         for m in ["SVM Linear", "Logistic", "SVM RBF", "K-NN", "GaussianNB"]],
    )
    t_cls_stat = tex_table(
        "Kiểm định cặp Exact McNemar + Holm & Bootstrap (B = 2000) tại 4:1", "lccccc",
        ["Cặp so sánh", r"$n_{10}/n_{01}$", "p McNemar", "p Holm", r"$\Delta$AUC (CI 95\%)", r"$\Delta$F1-Macro (CI 95\%)"],
        [[esc_tex(r["Cap_So_Sanh"]),
          f"{int(r['A_Dung_B_Sai_n10'])} / {int(r['A_Sai_B_Dung_n01'])}",
          fnum(r["McNemar_p_raw"], 5), fnum(r["McNemar_p_Holm"], 5),
          f"{fnum_s(r['Delta_AUC_Mean'],4)} {esc_tex(r['Delta_AUC_CI95'])}",
          f"{fnum_s(r['Delta_F1Macro_Mean'],4)} {esc_tex(r['Delta_F1Macro_CI95'])}"]
         for _, r in d["cls_stat"].iterrows()],
    )
    t_oof_aud = tex_table(
        "Kiểm toán điểm phân loại Logistic OOF (Gói B -- chọn C kín trong từng fold)", "cclcccc",
        ["Tỷ lệ", "C*", "C theo 5 fold OOF", "OOF AUC", "Refit AUC", r"TB $\pm$ ĐLC (Tr / Te)", "KS (p)"],
        [[esc_tex(r["Ty_Le"]), fnum(r["C_Toi_Uu_CV"], 1), esc_tex(str(r["C_Theo_5Fold_OOF"]).replace(".0", "")),
          fnum(r["OOF_Train_AUC"]), fnum(r["Test_Refit_AUC"]),
          rf"{fnum(r['Prob_Tr_Mean'],3)}$\pm${fnum(r['Prob_Tr_Std'],3)} / {fnum(r['Prob_Te_Mean'],3)}$\pm${fnum(r['Prob_Te_Std'],3)}",
          f"{fnum(r['KS_Stat_Tr_vs_Te'],3)} ({fnum(r['KS_p_value'],3)})"]
         for _, r in d["oof_audit"].iterrows()],
    )
    t_oof_corr = tex_table(
        "Top 8 đặc trưng tương quan Spearman mô tả với điểm Logistic OOF (Train 4:1)", "lcccc",
        ["Thuộc tính", "Spearman với OOF", r"$|\rho|$", "p-value", "Spearman với nhãn gốc"],
        [[esc_tex(r["Ten_Viet"]), fnum_s(r["Spearman_vs_OOF_Prob"], 4), fnum(r["Abs_Spearman"]),
          fmt_sci_tex(r["p_value"], 2), fnum_s(r["Spearman_vs_NhanGoc"], 4)]
         for _, r in d["oof_corr"].head(8).iterrows()],
    )
    t_knn_r = tex_table(
        "Kết quả K-NN Regression trên 6 kịch bản chính (Gói B, 32D vs. PCA 11D)", "cclccccccc",
        ["Tỷ lệ", "KG", r"Cấu hình CV $5\times3$", "CV RMSE", r"Test $R^2$", r"K=1 $R^2$", "RMSE", "MAE", r"$\rho$", "RT-AUC"],
        [[esc_tex(r["Ty_Le"]), esc_tex(fmt_sp(r["Khong_Gian"])), esc_tex(fmt_params(r["Sieu_Tham_So_CV"])),
          fnum(r["CV_RMSE_Mean"]), fnum_s(r["Test_R2"], 4), fnum_s(r["K1_Uniform_Test_R2"], 4),
          fnum(r["Test_RMSE"]), fnum(r["Test_MAE"]), fnum(r["Spearman_Rho"], 3), fnum(r["RT_ROC_AUC"], 3)]
         for _, r in d["knn_r6"].iterrows()],
    )
    t_svr_r = tex_table(
        "Kết quả SVR Tuyến tính & SVR RBF trên 12 kịch bản chính (Gói B, giới hạn lặp 100000)", "lcclccccccc",
        ["Mô hình", "Tỷ lệ", "KG", "Cấu hình CV", r"$N_{\mathrm{SV}}$", "CV RMSE", r"$R^2$ thô", "RMSE", "OOB", r"$R^2$ cắt", "RT-AUC"],
        [[esc_tex(fmt_model(r["Mo_Hinh"])), esc_tex(r["Ty_Le"]), esc_tex(fmt_sp(r["Khong_Gian"])),
          esc_tex(fmt_params(r["Sieu_Tham_So_CV"])), f"{int(r['N_SV'])} ({fnum(r['SV_Ratio (%)'],0)}\\%)",
          fnum(r["CV_RMSE_Mean"]), fnum_s(r["Test_R2"], 4), fnum(r["Test_RMSE"]),
          fmt_oob(r["OOB_Count"]), fnum_s(r["Clipped_R2"], 4), fnum(r["RT_ROC_AUC"], 3)]
         for _, r in d["svr_r12"].iterrows()],
        note=rf"Hội tụ: {int(conv['Selected_12_Total'])-int(conv['Selected_12_NonConv'])}/12 cấu hình chọn đạt mã 0; {int(conv['Full_Configs_NonConv'])}/{int(conv['Full_Configs_Total'])} cấu hình toàn lưới và {int(conv['CV_Fits_NonConv'])}/{int(conv['CV_Fits_Total'])} lượt CV chạm trần lặp {int(conv['Max_Iter'])}.",
    )
    t_reg_41 = tex_table(
        "Tổng hợp 6 cấu hình hồi quy chính tại tỷ lệ 4:1 kèm Bootstrap CI 95% (Gói B)", "lccccccc",
        ["Mô hình", "KG", "CV RMSE", r"Test $R^2$ (CI 95\%)", "Test RMSE (CI 95\\%)", r"$\rho$", r"$R^2$ cắt", "RT-AUC"],
        [[esc_tex(fmt_model(r["Mo_Hinh"])), esc_tex(fmt_sp(r["Khong_Gian"])), fnum(r["CV_RMSE_Mean"]),
          f"{fnum_s(r['Test_R2'], 4)} {esc_tex(r['R2_CI_95'])}",
          f"{fnum(r['Test_RMSE'])} {esc_tex(r['RMSE_CI_95'])}",
          fnum(r["Spearman_Rho"], 3), fnum_s(r["Clipped_R2"], 4), fnum(r["RT_ROC_AUC"])]
         for _, r in d["reg_41"].iterrows()],
    )
    t_reg_ncv = tex_table(
        "Nested Stratified 5x5 CV hồi quy -- Gói B (319 mẫu, 25 tập OOF lồng kín 2 cấp)", "lcccccc",
        ["Mô hình", "KG", r"Nested CV $R^2$ (TB $\pm$ ĐLC)", r"Nested CV RMSE (TB $\pm$ ĐLC)", "MAE", r"Spearman $\rho$", "RT-AUC"],
        [[esc_tex(fmt_model(r["Mo_Hinh"])), esc_tex(fmt_sp(r["Khong_Gian"])),
          rf"{fnum_s(r['NestedCV_R2_Mean'], 4)} $\pm$ {fnum(r['NestedCV_R2_Std'],4)}",
          rf"{fnum(r['NestedCV_RMSE_Mean'])} $\pm$ {fnum(r['NestedCV_RMSE_Std'],4)}",
          fnum(r["NestedCV_MAE_Mean"]), fnum(r["NestedCV_Spearman_Mean"]), fnum(r["NestedCV_RT_AUC_Mean"])]
         for _, r in d["reg_ncv"].iterrows()],
        note=rf"Hội tụ outer refit: {n_outer_conv}/{n_outer_tot} đạt mã 0 ({esc_tex(nonconv_desc)} chạm trần lặp).",
    )
    t_reg_ext = tex_table(
        "Đối chiếu phụ thang Log-odds (4:1) và không gian Kernel PCA 11D (Cosine, 4:1)", "lcclccccc",
        ["Mô hình", "KG", "Thang", "Cấu hình CV", r"Test $R^2$", "RMSE", "OOB", r"$\rho$", "RT-AUC"],
        [[esc_tex(fmt_model(r["Mo_Hinh"])), esc_tex(fmt_sp(r["Khong_Gian"])),
          "Log-odds z" if r["Thang_Muc_Tieu"] == "logit" else "Xác suất p",
          esc_tex(fmt_params(r["Sieu_Tham_So_CV"])), fnum_s(r["Test_R2"], 4),
          fnum(r["Test_RMSE"]), fmt_oob(r["OOB_Count"]), fnum(r["Spearman_Rho"], 3), fnum(r["RT_ROC_AUC"])]
         for _, r in d["reg_ext"][d["reg_ext"]["Ty_Le"] == "4:1"].iterrows()],
    )
    t_reg_stat = tex_table(
        "Kiểm định ghép cặp Bootstrap (B = 2000; kiểm chứng B = 100000) tại 4:1", "lcccc",
        ["Cặp so sánh", r"$\Delta R^2$ TB", r"$\Delta R^2$ (CI 95\%)", r"$\Delta$RMSE (CI 95\%)", "B = 100000"],
        [[esc_tex(fmt_pair_vn(r["Cap_So_Sanh"])), fnum_s(r["Delta_R2_Mean"], 4), esc_tex(r["Delta_R2_CI95"]),
          esc_tex(r["Delta_RMSE_CI95"]),
          esc_tex(r["B100k_Delta_R2_CI95"]) if str(r["B100k_Delta_R2_CI95"]) != "—" else "--"]
         for _, r in d["reg_stat"].iterrows()],
    )
    t_top_err = tex_table(
        "Top 10 dòng có sai số phần dư lớn nhất (minh họa SVR Tuyến tính, Gốc 32D, 4:1)", "cccccccccc",
        ["Chỉ số / Excel", "Mã", "p Logistic (test)", r"$\hat{y}$ SVR-L", "Phần dư", r"$\hat{y}$ SVR-RBF", "CRP", "Vit. D", "TBFR", "AST"],
        [[f"{int(r['Chi_So_Python'])} / {int(r['Dong_Excel'])}", str(int(r["Nhan_Goc"])),
          fnum(r["p_Logistic_Refit_Test"]), fnum(r["Y_DuDoan_SVR_Lin"]), fnum_s(r["Phan_Du_SVR_Lin"], 4),
          fnum(r["Y_DuDoan_SVR_RBF"]), fnum(r["CRP"], 2), fnum(r["Vitamin_D"], 1),
          esc_tex(fpct(r["TBFR"], 1)), fnum(r["AST"], 1)]
         for _, r in d["top_err"].iterrows()],
    )
    t_s278 = tex_table(
        "Độ nhạy xếp hạng ROC-AUC khi tạm bỏ dòng chỉ số 278 (4:1: 64 vs. 63 dòng)", "lclccccc",
        ["Tập kiểm tra", "N", "Mô hình", r"$R^2$", "RMSE", "MAE", "RT-Acc", "RT-AUC"],
        [[esc_tex(r["Tap_Kiem_Tra"]), str(int(r["N"])), esc_tex(fmt_model(r["Mo_Hinh"])),
          fnum_s(r["R2"], 4) if str(r["R2"]) != "—" else "--",
          fnum(r["RMSE"], 4) if str(r["RMSE"]) != "—" else "--",
          fnum(r["MAE"], 4) if str(r["MAE"]) != "—" else "--",
          esc_tex(fpct(r["RT_Acc (%)"])), fnum(r["RT_ROC_AUC"])]
         for _, r in d["reg_278"].iterrows()],
    )

    tex_src = rf"""% !TEX TS-program = xelatex
% Báo cáo Bài tập lớn Học máy (Mục 2.1--2.4c) -- Nhóm 20 (UCI Gallstone)
\documentclass[12pt,a4paper]{{extreport}}
\usepackage{{fontspec}}
\setmainfont{{Times New Roman}}
\usepackage[left=2.15cm,right=1.75cm,top=1.85cm,bottom=1.85cm]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,array,setspace,hyperref}}
\renewcommand{{\chaptername}}{{Chương}}
\renewcommand{{\contentsname}}{{Mục lục}}
\renewcommand{{\listfigurename}}{{Danh sách hình vẽ}}
\renewcommand{{\listtablename}}{{Danh sách bảng}}
\renewcommand{{\figurename}}{{Hình}}
\renewcommand{{\tablename}}{{Bảng}}
\renewcommand{{\bibname}}{{Tài liệu tham khảo}}
\setstretch{{1.25}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{5pt}}
\hyphenpenalty=10000\exhyphenpenalty=10000
\begin{{document}}

\begin{{titlepage}}
\centering\vspace*{{1.2cm}}
{{\large ĐẠI HỌC QUỐC GIA HÀ NỘI}}\\[3pt]
{{\large\bfseries TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN}}\\[2.3cm]
\includegraphics[width=3.2cm]{{assets/hus_logo.png}}\\[3.0cm]
{{\large\bfseries BÁO CÁO BÀI TẬP LỚN}}\\[0.8cm]
{{\huge\bfseries Phân loại tình trạng sỏi túi mật}}\\[3.0cm]
{{\bfseries Nhóm thực hiện -- Nhóm 20:}}\\[0.4cm]
Phạm Ngọc Huân -- 24002015\\
Nguyễn Tuấn Khôi -- 24002031\\
Lê Phú Bình -- 24001978
\vfill
Học phần: Học máy (Machine Learning)\\
Học kỳ 1, Năm học 2026--2027
\end{{titlepage}}

\thispagestyle{{empty}}
\begin{{center}}{{\Large\bfseries Thông tin Dự án}}\end{{center}}
\vspace{{0.4cm}}
\begin{{tabular}}{{r@{{\hspace{{0.4cm}}}}p{{11.5cm}}}}
\textbf{{Học phần:}} & Học máy (Machine Learning)\\[4pt]
\textbf{{Học kỳ:}} & Học kỳ 1, Năm học 2026--2027\\[4pt]
\textbf{{Trường:}} & Trường Đại học Khoa học Tự nhiên -- ĐHQGHN (VNU-HUS)\\[4pt]
\textbf{{Nhóm thực hiện:}} & \textbf{{Nhóm số 20}} (Đại diện nộp bài: Phạm Ngọc Huân -- 24002015)\\[4pt]
\textbf{{Tên đề tài:}} & Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone\\[4pt]
\textbf{{Phạm vi nghiên cứu:}} & Dữ liệu cắt ngang; Mục 2.1--2.4(c), hồi quy điểm phân loại Logistic OOF (Gói B)\\[4pt]
\textbf{{Bộ dữ liệu:}} & Gallstone Dataset (UCI ID: 1150 -- 319 bản ghi $\times$ 32 thuộc tính sạch)\\[4pt]
\textbf{{Hạt giống chung:}} & Cố định bằng 2006 (chia phân tầng ở 3 tỷ lệ 4:1, 7:3, 6:4)\\
\end{{tabular}}

\vspace{{0.7cm}}
\begin{{center}}{{\large\bfseries Thành viên nhóm \& Phân công thực hiện}}\end{{center}}
\vspace{{0.25cm}}
\small
\begin{{tabular}}{{p{{3.1cm}}ccp{{8.3cm}}}}\toprule
\textbf{{Họ và tên}} & \textbf{{Mã SV}} & \textbf{{Vai trò}} & \textbf{{Phần việc kỹ thuật chung \& Mô hình cá nhân}}\\\midrule
\textbf{{Phạm Ngọc Huân}} & 24002015 & Trưởng nhóm &
-- \textbf{{GĐ 1 (Mục 2.1):}} Kiểm toán Strict OOXML, lọc 39 $\rightarrow$ 32 thuộc tính sạch, khóa 3 tỷ lệ chia và bộ nạp dữ liệu thống nhất.\par
-- \textbf{{GĐ 3 (Mục 2.4a):}} Mô hình K-NN.\par
-- \textbf{{GĐ 4 (Mục 2.4c):}} K-NN Regression (32D vs. PCA 11D), Báo cáo PDF/XeLaTeX, Slide, README và đại diện nộp bài.\\\midrule
\textbf{{Nguyễn Tuấn Khôi}} & 24002031 & Thành viên &
-- \textbf{{GĐ 2 (Mục 2.2 \& 2.3):}} PCA, SparsePCA (10D/11D) và K-Means ẩn nhãn (319 mẫu, nhánh 31D bỏ Gender).\par
-- \textbf{{GĐ 3 (Mục 2.4a--b):}} Gaussian Naïve Bayes, Hồi quy Logistic L2, tổng hợp 45 cấu hình \& Nested CV $5\times5$.\par
-- \textbf{{GĐ 4 (Mục 2.4c):}} Điểm phân loại OOF Logistic (Gói B), tổng hợp 18 cấu hình hồi quy, Bootstrap, phần dư \& độ nhạy dòng 278.\\\midrule
\textbf{{Lê Phú Bình}} & 24001978 & Thành viên &
-- \textbf{{GĐ 2 (Mục 2.2):}} Kernel PCA 10D (4 cấu hình / 3 họ nhân PSD, phổ sigmoid) và so sánh định lượng.\par
-- \textbf{{GĐ 3 (Mục 2.4a):}} SVM Tuyến tính \& RBF, đối chứng DummyClassifier.\par
-- \textbf{{GĐ 4 (Mục 2.4c):}} SVR Tuyến tính \& RBF (32D vs. PCA 11D, ống $\varepsilon$, $N_{{\mathrm{{SV}}}}$, kiểm toán hội tụ, cắt ngưỡng), DummyRegressor.\\\bottomrule
\end{{tabular}}
\normalsize\clearpage

\tableofcontents\clearpage
\listoffigures\clearpage
\listoftables\clearpage
\pagenumbering{{arabic}}

\chapter{{Giới thiệu}}
\section{{Tóm tắt}}
Báo cáo trình bày quy trình nghiên cứu của Nhóm 20 cho đề tài \textbf{{Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone}} (319 bản ghi cắt ngang, 32 thuộc tính sạch: 5 nhị phân + 27 số). Ở đánh giá Nested Stratified $5\times5$ CV: (i) phân loại: SVM Tuyến tính 32D đạt AUC {fnum(cn('SVM Linear','raw')['NestedCV_AUC_Mean'])}, Logistic L2 32D đạt {fnum(cn('Logistic','raw')['NestedCV_AUC_Mean'])} (độ lệch chuẩn $\pm$ {fnum(cn('Logistic','raw')['NestedCV_AUC_Std'])}), SVM RBF 32D đạt {fnum(cn('SVM RBF','raw')['NestedCV_AUC_Mean'])}, Gaussian Naïve Bayes đạt đỉnh trên Kernel PCA 10D Cosine ({fnum(cn('GaussianNB','kpca')['NestedCV_AUC_Mean'])}; 4:1 đạt {fnum(gnb_kp41['ROC_AUC'])}); (ii) hồi quy Gói B: SVR RBF 32D đạt $R^2 = {fnum_s(rn('SVR RBF','raw')['NestedCV_R2_Mean'])}$ (RMSE = {fnum(rn('SVR RBF','raw')['NestedCV_RMSE_Mean'])}), SVR Tuyến tính 32D đạt ${fnum_s(rn('SVR Linear','raw')['NestedCV_R2_Mean'])}$, vượt xa K-NN Regression ({fnum_s(rn('K-NN Reg','raw')['NestedCV_R2_Mean'])}) và Dummy ($R^2 \approx 0$).

\section{{Bài toán đặt ra, kiểm toán dữ liệu và mâu thuẫn nhãn gốc}}
Dữ liệu cắt ngang thu thập 06/2022--06/2023, công bố trong Esen et al. (2024) và phát hành trên UCI năm 2025. Các dòng dữ liệu thô xếp liên tiếp 161 dòng Mã 0 rồi 158 dòng Mã 1; pipeline chỉ đọc danh sách 32 cột tường minh và khóa SHA-256 khi nạp tệp \texttt{{dataset-uci.xlsx}}.
{t_labels}
{t_swap}
{t_dropped}
{t_tbw}

\section{{Quy trình thực nghiệm và giao thức chống rò rỉ (Gói B)}}
Toàn bộ 319 bản ghi chia phân tầng theo 3 tỷ lệ lồng nhau 4:1 (255/64), 7:3 (223/96), 6:4 (191/128) với hạt giống 2006. Ở Mục 2.4(c), đích hồi quy là điểm phân loại Logistic L2 theo giao thức \textbf{{Gói B}} (lồng kín 2 cấp: chọn $C$ kín trong từng fold tạo OOF và tái tạo OOF trong cả 25 fold inner của Nested CV $5\times5$).

\chapter{{Cơ sở lý thuyết các phương pháp}}
\section{{Tiền xử lý, chuẩn hóa Z-score và biến đổi Yeo-Johnson}}
\begin{{equation*}} z_j = \frac{{x_j - \mu_j^{{\mathrm{{HL}}}}}}{{\sigma_j^{{\mathrm{{HL}}}}}}. \end{{equation*}}
Yeo-Johnson khảo sát bổ sung trên 6 xét nghiệm máu lệch phải cho Gaussian Naïve Bayes.

\section{{Giảm chiều dữ liệu: PCA, SparsePCA và Kernel PCA}}
\begin{{equation*}} R_k = \frac{{\sum_{{i=1}}^k \lambda_i}}{{\sum_{{j=1}}^p \lambda_j}}, \qquad \tilde{{K}} = K - \mathbf{{1}}_n K - K \mathbf{{1}}_n + \mathbf{{1}}_n K \mathbf{{1}}_n, \qquad \tilde{{K}}\alpha_m = \lambda_m \alpha_m. \end{{equation*}}
Khảo sát 4 cấu hình thuộc 3 họ nhân PSD; loại nhân sigmoid vì trị riêng âm.

\section{{Phân cụm không giám sát K-Means}}
\begin{{equation*}} I = \sum_{{c=1}}^k \sum_{{x_i \in C_c}} \|x_i - \mu_c\|_2^2. \end{{equation*}}
Elbow khảo sát $k = 1..8$; Silhouette/DBI/ARI khảo sát $k = 2..8$.

\section{{Các mô hình phân loại và quy tắc chọn siêu tham số}}
Lọc F1-Macro $\ge 0.45$ khi có phương án thỏa mãn; phá hòa trong dung sai AUC 0.001 bằng F1-Macro, Accuracy rồi AUC. GaussianNB xấp xỉ 5 biến nhị phân như biến Gaussian với hệ số làm mượt phương sai; Logistic L2 dùng $P(y=1\mid x)=\sigma(w^\top x+b)$; SVM RBF dùng $K(x_i,x_j)=\exp(-\gamma\|x_i-x_j\|_2^2)$.

\section{{Chuyển bài toán sang hồi quy điểm phân loại OOF (Mục 2.4c)}}
\begin{{equation*}} \hat{{y}}(x) = \frac{{\sum_{{i \in \mathcal{{N}}_K(x)}} w_i y_i}}{{\sum_{{i \in \mathcal{{N}}_K(x)}} w_i}}, \qquad \min_{{w,b,\xi,\xi^*}} \frac{{1}}{{2}}\|w\|_2^2 + C \sum_{{i=1}}^n (\xi_i + \xi_i^*), \quad y_i - f(x_i) \le \varepsilon + \xi_i, \quad f(x_i) - y_i \le \varepsilon + \xi_i^*, \quad \xi_i, \xi_i^* \ge 0. \end{{equation*}}
{t_models}

\chapter{{Dữ liệu và Kết quả thực nghiệm}}
\section{{Tiền xử lý và khám phá dữ liệu (Mục 2.1)}}
{t_eda}
{t_scale}
{tex_fig("muc_2_1_tien_xu_ly/01_phan_bo_nhan_va_dac_trung_sinh_hoc.png", "Phân bố cân bằng hai mã nhãn (161 / 158) và ba chỉ dấu lâm sàng tiêu biểu (CRP, Vitamin D, TBFR).")}
{tex_fig("muc_2_1_tien_xu_ly/02_ma_tran_tuong_quan_va_phan_tich_don_bien.png", "Ma trận tương quan cặp giữa các biến BIA/sinh hóa và Top 15 AUC đơn biến đối xứng mô tả (319 mẫu).")}

\section{{Phân tích và giảm chiều dữ liệu: PCA, SparsePCA và Kernel PCA (Mục 2.2)}}
{t_pca}
{tex_fig("muc_2_2_giam_chieu_pca_kpca/01_pca_scree_plot_3_ty_le.png", "Biểu đồ Scree Plot PCA (4:1) và tính ổn định đường tích lũy qua 3 tỷ lệ chia (kèm mốc 11 PC).")}
{t_kpca}
{tex_fig("muc_2_2_giam_chieu_pca_kpca/05_kpca_scree_va_tai_tao_4_nhan_4_1.png", "Hội tụ phương sai trong không gian nhân và tái tạo tiền ảnh Ridge ngoài mẫu (10D, mẫu số trung bình Train).")}
{tex_fig("muc_2_2_giam_chieu_pca_kpca/07_so_sanh_truc_quan_pca_sparsepca_kpca.png", "Đối chiếu trực quan PCA 2D, SparsePCA 2D và Kernel PCA 2D (Cosine) ngoài mẫu (4:1).")}

\section{{Phân cụm dữ liệu không giám sát K-Means (Mục 2.3)}}
{t_km}
{tex_fig("muc_2_3_phan_cum_kmeans/01_kmeans_elbow_silhouette_on_dinh_k2_8.png", "Khảo sát số cụm: Inertia (k = 1..8), Silhouette và độ ổn định khởi tạo (k = 2..8) trên 319 mẫu ẩn nhãn.")}
{tex_fig("muc_2_3_phan_cum_kmeans/02_kmeans_truc_quan_mau_cum_hinh_nhan.png", "Phân bố cụm K-Means (màu sắc) đối chiếu mã nhãn (hình dạng) trên mặt phẳng PCA 2D.")}

\section{{Huấn luyện, kiểm soát quá khớp và đánh giá 4 họ mô hình phân loại (Mục 2.4a--b)}}
\subsection{{Kết quả mô hình K-NN (Phạm Ngọc Huân)}}
{tex_fig("muc_2_4a_phan_loai_knn/01_knn_duong_cong_CV_AUC_theo_K_4_1.png", "Đường cong CV ROC-AUC của K-NN theo số láng giềng K và trọng số tại tỷ lệ 4:1.")}
{tex_fig("muc_2_4a_phan_loai_knn/02_knn_qua_khop_K1_vs_K_toi_uu_9_kich_ban.png", "Đối chiếu K = 1 với K* tối ưu trên 9 kịch bản phân loại K-NN.")}

\subsection{{Kết quả mô hình sinh Gaussian Naïve Bayes (Nguyễn Tuấn Khôi)}}
{tex_fig("muc_2_4b_phan_loai_nb_logistic/01_gnb_var_smoothing_va_yeojohnson_4_1.png", "Tác động của hệ số làm mượt phương sai, Yeo-Johnson và KPCA 10D lên GaussianNB (4:1).")}

\subsection{{Kết quả mô hình Hồi quy Logistic L2 (Nguyễn Tuấn Khôi)}}
{t_nblr_ext}
{tex_fig("muc_2_4b_phan_loai_nb_logistic/02_logistic_dieu_chuan_L2_va_quasi_separation_4_1.png", "Đường cong điều chuẩn L2 theo C và phình trọng số khi bỏ phạt Logistic (4:1).")}

\subsection{{Kết quả mô hình SVM Tuyến tính và SVM RBF (Lê Phú Bình)}}
{tex_fig("muc_2_4c_phan_loai_svm/01_svm_rbf_heatmap_C_gamma_CV_4_1.png", "Bản đồ nhiệt tinh chỉnh (C, gamma) của SVM RBF theo CV ROC-AUC trên 3 không gian (4:1).")}
{tex_fig("muc_2_4c_phan_loai_svm/03_svm_ranh_gioi_quyet_dinh_KPCA2D_4_1.png", "Minh họa ranh giới quyết định 2D của SVM huấn luyện riêng trên KPC1--KPC2 (Cosine, 4:1).")}

\subsection{{Tổng hợp 45 cấu hình, đối chiếu 3 tỷ lệ, Nested CV 5x5 và kiểm định}}
{t_main15}
{t_cls_3sp}
{t_cls_ncv}
{t_cls_stat}
{tex_fig("muc_2_4d_tong_hop_4_mo_hinh/01_ma_tran_nham_lan_chung_4_mo_hinh_4_1.png", "Ma trận nhầm lẫn chung của 5 nhánh phân loại trên 3 không gian tại 4:1 (64 mẫu; lớp dương Mã 1).")}
{tex_fig("muc_2_4d_tong_hop_4_mo_hinh/02_duong_cong_ROC_va_PR_4_mo_hinh_4_1.png", "Đường cong ROC và Precision--Recall trên Gốc 32D tại 4:1 (lớp dương Mã 1 theo Methods).")}
{tex_fig("muc_2_4d_tong_hop_4_mo_hinh/03_doi_chieu_du_doan_thuc_te_va_phan_tich_loi_FP_FN.png", "Đối chiếu điểm dự đoán so với mã nhãn và phân bố đặc trưng ở nhóm FP/FN (4:1).")}
{tex_fig("muc_2_4d_tong_hop_4_mo_hinh/04_tong_hop_hieu_nang_Val_CI_va_NestedCV.png", "Wilson CI 95% (4:1) và ROC-AUC Nested CV 5x5 của 5 nhánh phân loại (319 mẫu).")}

\section{{Chuyển sang hồi quy điểm phân loại Logistic OOF -- Gói B (Mục 2.4c)}}
\subsection{{Xây dựng và kiểm toán điểm phân loại Logistic OOF (Gói B)}}
{t_oof_aud}
{tex_fig("muc_2_4c_tao_dau_ra_oof/01_oof_target_phan_bo_train_vs_test_4_1.png", "Phân bố điểm phân loại Logistic OOF Train vs. Test (4:1) và ánh xạ Sigmoid.")}
{t_oof_corr}
{tex_fig("muc_2_4c_tao_dau_ra_oof/02_oof_target_tuong_quan_sinh_hoc_4_1.png", "Top 12 đặc trưng tương quan mô tả với điểm phân loại Logistic OOF (Train 4:1, không nhân quả).")}

\subsection{{Kết quả mô hình hồi quy K-NN Regression (Phạm Ngọc Huân)}}
{t_knn_r}
{tex_fig("muc_2_4c_hoi_quy_knn/01_knn_reg_duong_cong_CV_RMSE_theo_K_4_1.png", "Đường cong CV RMSE theo số láng giềng K của K-NN Regression (4:1, Gói B).")}
{tex_fig("muc_2_4c_hoi_quy_knn/02_knn_reg_qua_khop_K1_vs_Ktoi_uu_3_ty_le.png", "So sánh K = 1 với K* tối ưu trên 3 tỷ lệ chia và 2 không gian (K-NN Regression).")}

\subsection{{Kết quả mô hình SVR Tuyến tính, SVR RBF và Dummy (Lê Phú Bình)}}
{t_svr_r}
{tex_fig("muc_2_4c_hoi_quy_svr/01_svr_rbf_heatmap_C_gamma_4_1.png", "Bản đồ nhiệt tinh chỉnh (C, gamma) của SVR RBF theo CV RMSE và chênh lệch CV - Train (4:1).")}
{tex_fig("muc_2_4c_hoi_quy_svr/02_svr_epsilon_NSV_va_vuot_bien_01_4_1.png", "Đánh đổi ống epsilon, số véc-tơ hỗ trợ và hiệu quả phép chiếu cắt biên [0, 1] (4:1).")}
{tex_fig("muc_2_4c_hoi_quy_svr/03_svr_so_sanh_32D_vs_PCA11D_3_ty_le.png", "So sánh Test R2 và RMSE của SVR Tuyến tính / RBF trên 32D vs. PCA 11D qua 3 tỷ lệ.")}

\subsection{{Tổng hợp 18 cấu hình, Nested CV 5x5 (Gói B) và Log-odds / KPCA 11D}}
{t_reg_41}
{t_reg_ncv}
{tex_fig("muc_2_4c_tong_hop_hoi_quy/01_tong_hop_R2_RMSE_va_NestedCV_2_4c.png", "Test R2 tại 4:1 (Bootstrap CI 95%) và Nested CV 5x5 R2 -- Gói B (319 mẫu).")}
{t_reg_ext}
{tex_fig("muc_2_4c_tong_hop_hoi_quy/02_doi_chieu_prob_vs_logit_va_kpca11.png", "Đối chiếu thang Xác suất Sigmoid vs. Log-odds (trái) và 32D, PCA 11D vs. KPCA 11D (phải).")}

\subsection{{Kiểm định Bootstrap, phân tích phần dư và độ nhạy dòng 278}}
SVR RBF thắng theo CV RMSE ({fnum(sr_41['CV_RMSE_Mean'])}); đồ án minh họa thêm phần dư trên SVR Tuyến tính để dễ diễn giải. Kiểm tra tái tạo từng biến trên Train từ PCA 11D cho CRP = 96.3\%, Vitamin D = 89.2\%, Hyperlipidemia = 7.4\% (không kết luận PCA làm mất CRP).
{t_reg_stat}
{t_top_err}
{t_s278}
{tex_fig("muc_2_4c_tong_hop_hoi_quy/03_phan_tich_phan_du_actual_vs_pred_4_1.png", "Thực tế (p Logistic test) vs. Dự đoán và phần dư của SVR Tuyến tính & RBF (32D, 4:1).")}
{tex_fig("muc_2_4c_tong_hop_hoi_quy/04_tuong_quan_phan_du_va_kiem_chung_nguoc_4_1.png", "Top 10 thuộc tính tương quan với |phần dư| và kiểm chứng ngược Round-trip ROC-AUC (4:1).")}

\chapter{{Kết luận và Hướng phát triển}}
\section{{Tổng kết các kết quả chính}}
Trên 319 bản ghi cắt ngang UCI Gallstone, SVM Tuyến tính 32D ({fnum(cn('SVM Linear','raw')['NestedCV_AUC_Mean'])}) và Logistic L2 32D ({fnum(cn('Logistic','raw')['NestedCV_AUC_Mean'])}, $\pm$ {fnum(cn('Logistic','raw')['NestedCV_AUC_Std'])}) dẫn đầu Nested CV phân loại (0/6 cặp McNemar $p_{{\mathrm{{Holm}}}} < 0.05$). Giảm chiều giúp GaussianNB tăng đều (0.7236 $\rightarrow$ 0.7653 $\rightarrow$ {fnum(cn('GaussianNB','kpca')['NestedCV_AUC_Mean'])}). K-Means gắn với giới tính/thể hình hơn mã sỏi. Trong hồi quy Gói B (25 tập OOF lồng kín), SVR RBF 32D ({fnum_s(rn('SVR RBF','raw')['NestedCV_R2_Mean'])} $\pm$ {fnum(rn('SVR RBF','raw')['NestedCV_R2_Std'])}) và SVR Tuyến tính 32D ({fnum_s(rn('SVR Linear','raw')['NestedCV_R2_Mean'])}) vượt xa PCA 11D và K-NN Regression.

\section{{Hạn chế và hướng phát triển}}
Cỡ mẫu nhỏ ($N = 319$), đích hồi quy là đầu ra mô hình Logistic, mâu thuẫn nhãn gốc Methods vs. Abstract/UCI, biến hiếm Hyperlipidemia (8/8 dương), {int(conv['Full_Configs_NonConv'])}/{int(conv['Full_Configs_Total'])} cấu hình lưới SVR và {n_outer_tot - n_outer_conv}/{n_outer_tot} outer refit Gói B chạm trần {int(conv['Max_Iter'])} vòng lặp, và sai lệch số thực nhỏ chéo môi trường BLAS. Hướng mở rộng: xác minh nhãn gốc, xác thực đa trung tâm, kiểm chứng riêng nhóm BIA (32D vs. 20D), hồi quy Beta/Sigmoid và BernoulliNB.

\begin{{thebibliography}}{{12}}
\bibitem{{esen2024}} Esen, \.I., Arslan, H., Akt\"urk Esen, S., G\"ul\c{{s}}en, M., K\"ultekin, N., \& \"Ozdemir, O. (2024). \textit{{Early prediction of gallstone disease with a machine learning-based method from bioimpedance and laboratory data}}. Medicine, 103(8), e37258. DOI: 10.1097/MD.0000000000037258.
\bibitem{{uci2025}} UCI Machine Learning Repository (2025). \textit{{Gallstone Dataset (ID: 1150)}}. https://archive.ics.uci.edu/dataset/1150/gallstone-1.
\bibitem{{plos2025}} PLOS ONE (2025/2026). Nghiên cứu dùng bản UCI Gallstone \#1150 (0 = có sỏi, mục 2.1). DOI: 10.1371/journal.pone.0342945.
\bibitem{{scholkopf1998}} Sch\"olkopf, B., Smola, A., \& M\"uller, K.-R. (1998). \textit{{Nonlinear component analysis as a kernel eigenvalue problem}}. Neural Computation, 10(5), 1299--1319.
\bibitem{{jolliffe2002}} Jolliffe, I. T. (2002). \textit{{Principal Component Analysis}} (2nd ed.). Springer.
\bibitem{{zou2006}} Zou, H., Hastie, T., \& Tibshirani, R. (2006). \textit{{Sparse Principal Component Analysis}}. JCGS, 15(2), 265--286.
\bibitem{{bishop2006}} Bishop, C. M. (2006). \textit{{Pattern Recognition and Machine Learning}}. Springer.
\bibitem{{hastie2009}} Hastie, T., Tibshirani, R., \& Friedman, J. (2009). \textit{{The Elements of Statistical Learning}} (2nd ed.). Springer.
\bibitem{{cortes1995}} Cortes, C., \& Vapnik, V. (1995). \textit{{Support-vector networks}}. Machine Learning, 20(3), 273--297.
\bibitem{{drucker1997}} Drucker, H., Burges, C. J. C., Kaufman, L., Smola, A., \& Vapnik, V. (1997). \textit{{Support vector regression machines}}. NeurIPS, 9, 155--161.
\bibitem{{sklearn2011}} Pedregosa, F. et al. (2011). \textit{{Scikit-learn: Machine Learning in Python}}. JMLR, 12, 2825--2830 (1.9.1).
\bibitem{{wilson1927}} Wilson, E. B. (1927). \textit{{JASA}}, 22(158), 209--212; Holm, S. (1979). \textit{{Scand. J. Stat.}}, 6(2), 65--70.
\end{{thebibliography}}

\appendix
\chapter{{Biểu đồ phân tán cặp 5 thành phần chính (Mục 2.2)}}
Hai hình đáp ứng yêu cầu trực quan hóa từng cặp 02 thành phần trên 4--6 thành phần đầu tiên (Train 4:1, 255 bản ghi); hai mã nhãn chồng lấn mạnh trên hầu hết các mặt phẳng 2D.
{tex_fig("muc_2_2_giam_chieu_pca_kpca/02_pca_pairplot_5_thanh_phan_4_1.png", "Ma trận phân tán cặp 5 thành phần chính đầu tiên của PCA tuyến tính (Train 4:1).", w="0.90")}
{tex_fig("muc_2_2_giam_chieu_pca_kpca/06_kpca_pairplot_5_thanh_phan_4_1.png", "Ma trận phân tán cặp 5 thành phần đầu tiên của Kernel PCA nhân Cosine (Train 4:1).", w="0.90")}
\end{{document}}
"""
    return typst_src, tex_src


def main():
    d = load_data()
    typst_src, tex_src = build_all(d)
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    with open(TEMP_TYP, "w", encoding="utf-8") as f:
        f.write(typst_src)
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write(tex_src)
    typst.compile(TEMP_TYP, output=OUT_PDF, root=ROOT)
    if os.path.exists(TEMP_TYP):
        os.remove(TEMP_TYP)

    doc = pymupdf.open(OUT_PDF)
    print(f"[OK] Compiled Report PDF: {OUT_PDF}")
    print(f"     Total pages: {len(doc)} | Size: {os.path.getsize(OUT_PDF)/(1024*1024):.2f} MiB")
    print(f"[OK] Wrote XeLaTeX src  : {OUT_TEX} ({os.path.getsize(OUT_TEX):,} bytes)")
    for i, pg in enumerate(doc):
        print(f"     Page {i+1:02d}: {len(pg.get_text('text').strip()):4d} chars | {len(pg.get_images())} imgs")


if __name__ == "__main__":
    main()
