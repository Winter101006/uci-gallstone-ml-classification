# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm
        trên bộ dữ liệu UCI Gallstone (UCI #1150)

Bộ tiện ích & nạp dữ liệu thống nhất dùng chung cho toàn bộ các giai đoạn 1, 2, 3, 4.
Người thiết kế : Phạm Ngọc Huân (MSV: 24002015 — Trưởng nhóm)
Thành viên nhóm:
  1. Phạm Ngọc Huân (24002015) - Tiền xử lý Mục 2.1, bộ nạp Strict OOXML, K-NN, K-NN Regression, Báo cáo/Slide/Readme
  2. Nguyễn Tuấn Khôi (24002031) - PCA/SparsePCA, K-Means, Logistic L2, GaussianNB, OOF Logistic, Tổng hợp 2.4(b–c)
  3. Lê Phú Bình (24001978)      - Kernel PCA 10D & So sánh, SVM Linear/RBF, SVR Linear/RBF & Dummy
================================================================================
"""

import hashlib
import io
import os
import pickle
import platform
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import KernelPCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

sys.dont_write_bytecode = True

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ==============================================================================
# 1. HẰNG SỐ DỮ LIỆU & CẤU HÌNH THỰC NGHIỆM KHÓA TOÀN CỤC
# ==============================================================================
RANDOM_STATE = 2006
TARGET_COL = "Gallstone Status"
EXPECTED_RAW_SHAPE = (319, 39)
EXPECTED_XLSX_SHA256 = "FF197F8C7BB458DB49DA2BB8A3EF006C5CD97EE34A4776C79B286C81FF748897"

# Quy ước làm việc đã đối chiếu với phần Methods của Esen et al. (2024, Medicine 103(8), e37258):
# 90/157 nữ (Gender=1) và 68/162 nam (Gender=0) mang mã 1 -> 158 mẫu mã 1, 161 mẫu mã 0.
# LƯU Ý MÂU THUẪN: Trong cùng Methods lại ghi tổng 161 có sỏi; Abstract & từ điển UCI ghi 0 = có sỏi.
CLASS_LABELS_VN = {
    0: "Mã 0 (Đối chứng theo Methods)",
    1: "Mã 1 (Có sỏi theo Methods)",
}


def round_hu(val, ndigits=2):
    """Làm tròn nửa lên (ROUND_HALF_UP) đồng nhất giữa CSV và báo cáo."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    dv = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    return int(dv) if ndigits == 0 else float(dv)


def log_environment_info():
    """Ghi nhận phiên bản môi trường để hỗ trợ đối chiếu tái lập."""
    import matplotlib
    import scipy
    import sklearn
    print(
        f"[MÔI TRƯỜNG] Python {platform.python_version()} | "
        f"NumPy {np.__version__} | SciPy {scipy.__version__} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | "
        f"matplotlib {matplotlib.__version__} | random_state={RANDOM_STATE}"
    )

# 6 cột bị loại bỏ khỏi tập đầu vào theo quy tắc kiểm toán trước khi huấn luyện
DROPPED_COLS = [
    "Hepatic Fat Accumulation (HFA)",      # Đo bằng siêu âm gan (trái mục tiêu trước siêu âm)
    "Body Mass Index (BMI)",               # Dẫn xuất từ Weight / (Height/100)^2 (3 dòng lệch > 0.5)
    "Glomerular Filtration Rate (GFR)",    # Dẫn xuất từ Creatinine, Age, Gender
    "Comorbidity",                         # Tổng bệnh nền (lệch tổng 4 cột lẻ ở 12.9% dòng)
    "Obesity (%)",                         # Lỗi nhập dấu thập phân (chỉ số 239 / dòng Excel 241 = 1954.0)
    "Lean Mass (LM) (%)",                   # Gần cộng tuyến với TBFR (r = -0.994; 7 dòng lệch > 0.5%)
]

DROP_REASONS_VN = {
    "Hepatic Fat Accumulation (HFA)": "Đo bằng siêu âm gan — loại bỏ để chỉ dùng 32 đặc trưng ngoài siêu âm",
    "Body Mass Index (BMI)": "Biến dẫn xuất từ Cân nặng / Chiều cao² (có 3 dòng lệch > 0.5)",
    "Glomerular Filtration Rate (GFR)": "Biến ước tính dẫn xuất từ Creatinine, Tuổi và Giới tính",
    "Comorbidity": "Biến tổng hợp bệnh nền (không khớp tổng 4 bệnh nền lẻ ở 12.9% mẫu)",
    "Obesity (%)": "Lỗi nhập liệu cực trị (chỉ số Python 239 / Excel 241 ghi 1954.0%)",
    "Lean Mass (LM) (%)": "Gần cộng tuyến với TBFR (%) (r = −0.994; 7 dòng lệch tổng 100% > 0.5 điểm %, tối đa 13.26 ở chỉ số 116)",
}

# 5 biến phân loại nhị phân (0/1) giữ nguyên thang đo 0/1 trong cấu hình chính
BINARY_COLS = [
    "Gender",
    "Coronary Artery Disease (CAD)",
    "Hypothyroidism",
    "Hyperlipidemia",
    "Diabetes Mellitus (DM)",
]

# 27 biến số liên tục/rời rạc (tuổi, nhân trắc, 12 BIA sạch, 12 xét nghiệm máu)
NUMERIC_COLS = [
    "Age",
    "Height",
    "Weight",
    "Total Body Water (TBW)",
    "Extracellular Water (ECW)",
    "Intracellular Water (ICW)",
    "Extracellular Fluid/Total Body Water (ECF/TBW)",
    "Total Body Fat Ratio (TBFR) (%)",
    "Body Protein Content (Protein) (%)",
    "Visceral Fat Rating (VFR)",
    "Bone Mass (BM)",
    "Muscle Mass (MM)",
    "Total Fat Content (TFC)",
    "Visceral Fat Area (VFA)",
    "Visceral Muscle Area (VMA) (Kg)",
    "Glucose",
    "Total Cholesterol (TC)",
    "Low Density Lipoprotein (LDL)",
    "High Density Lipoprotein (HDL)",
    "Triglyceride",
    "Aspartat Aminotransferaz (AST)",
    "Alanin Aminotransferaz (ALT)",
    "Alkaline Phosphatase (ALP)",
    "Creatinine",
    "C-Reactive Protein (CRP)",
    "Hemoglobin (HGB)",
    "Vitamin D",
]

RETAINED_COLS = BINARY_COLS + NUMERIC_COLS  # Đúng 32 thuộc tính được giữ lại
assert len(BINARY_COLS) == 5 and len(NUMERIC_COLS) == 27 and len(RETAINED_COLS) == 32

# 6 xét nghiệm máu lệch phải mạnh (|skew| > 2.5) — dùng riêng cho khảo sát Yeo-Johnson ở GaussianNB
SKEWED_BLOOD_COLS = [
    "Alanin Aminotransferaz (ALT)",
    "Aspartat Aminotransferaz (AST)",
    "High Density Lipoprotein (HDL)",
    "Glucose",
    "C-Reactive Protein (CRP)",
    "Triglyceride",
]

# 3 chỉ số Python (0-based) có bất nhất lớn |TBW - (ECW + ICW)| > 1.0 (dòng Excel = index + 2)
TBW_ANOMALY_INDICES = [168, 178, 300]
TBW_GROUP_COLS = [
    "Total Body Water (TBW)",
    "Extracellular Water (ECW)",
    "Intracellular Water (ICW)",
    "Extracellular Fluid/Total Body Water (ECF/TBW)",
]

# Cấu hình 3 tỷ lệ chia tập phân tầng (4:1 là kịch bản báo cáo chính; 7:3 và 6:4 là khảo sát độ nhạy)
SPLIT_CONFIGS = {
    "4_1": {
        "ratio_str": "4:1",
        "folder": "split_4_1_80_20",
        "test_size": 0.20,
        "role": "Chính",
        "label_vn": "Tỷ lệ 4:1 (80% Train : 20% Val) — Kịch bản chính",
        "train_n": 255,
        "val_n": 64,
    },
    "7_3": {
        "ratio_str": "7:3",
        "folder": "split_7_3_70_30",
        "test_size": 0.30,
        "role": "Độ nhạy",
        "label_vn": "Tỷ lệ 7:3 (70% Train : 30% Val) — Độ nhạy",
        "train_n": 223,
        "val_n": 96,
    },
    "6_4": {
        "ratio_str": "6:4",
        "folder": "split_6_4_60_40",
        "test_size": 0.40,
        "role": "Độ nhạy",
        "label_vn": "Tỷ lệ 6:4 (60% Train : 40% Val) — Độ nhạy",
        "train_n": 191,
        "val_n": 128,
    },
}

RATIO_ALIASES = {
    "4:1": "4_1", "4_1": "4_1", "80:20": "4_1", "80_20": "4_1",
    "7:3": "7_3", "7_3": "7_3", "70:30": "7_3", "70_30": "7_3",
    "6:4": "6_4", "6_4": "6_4", "60:40": "6_4", "60_40": "6_4",
}

# Tên ngắn gọn tiếng Việt phục vụ biểu đồ & bảng báo cáo
SHORT_VN_NAMES = {
    "Gallstone Status": "Tình trạng sỏi mật",
    "Age": "Tuổi",
    "Gender": "Giới tính (1=Nữ)",
    "Comorbidity": "Số bệnh nền (tổng)",
    "Coronary Artery Disease (CAD)": "Bệnh mạch vành (CAD)",
    "Hypothyroidism": "Suy giáp",
    "Hyperlipidemia": "Mỡ máu cao",
    "Diabetes Mellitus (DM)": "Tiểu đường (DM)",
    "Height": "Chiều cao (cm)",
    "Weight": "Cân nặng (kg)",
    "Body Mass Index (BMI)": "Chỉ số BMI",
    "Total Body Water (TBW)": "Tổng nước cơ thể (TBW)",
    "Extracellular Water (ECW)": "Nước ngoại bào (ECW)",
    "Intracellular Water (ICW)": "Nước nội bào (ICW)",
    "Extracellular Fluid/Total Body Water (ECF/TBW)": "Tỷ lệ ECF/TBW (%)",
    "Total Body Fat Ratio (TBFR) (%)": "Tỷ lệ mỡ cơ thể (TBFR)",
    "Lean Mass (LM) (%)": "Tỷ lệ khối nạc (LM)",
    "Body Protein Content (Protein) (%)": "Tỷ lệ đạm cơ thể",
    "Visceral Fat Rating (VFR)": "Chỉ số mỡ nội tạng (VFR)",
    "Bone Mass (BM)": "Khối lượng xương (BM)",
    "Muscle Mass (MM)": "Khối lượng cơ (MM)",
    "Obesity (%)": "Độ béo phì (%)",
    "Total Fat Content (TFC)": "Tổng khối lượng mỡ (TFC)",
    "Visceral Fat Area (VFA)": "Diện tích mỡ nội tạng (VFA)",
    "Visceral Muscle Area (VMA) (Kg)": "Khối cơ vùng thân (VMA)",
    "Hepatic Fat Accumulation (HFA)": "Mỡ gan siêu âm (HFA)",
    "Glucose": "Đường huyết (Glucose)",
    "Total Cholesterol (TC)": "Cholesterol TP (TC)",
    "Low Density Lipoprotein (LDL)": "LDL Cholesterol",
    "High Density Lipoprotein (HDL)": "HDL Cholesterol",
    "Triglyceride": "Triglyceride",
    "Aspartat Aminotransferaz (AST)": "Men gan AST",
    "Alanin Aminotransferaz (ALT)": "Men gan ALT",
    "Alkaline Phosphatase (ALP)": "Men ALP",
    "Creatinine": "Creatinine",
    "Glomerular Filtration Rate (GFR)": "Mức lọc cầu thận (GFR)",
    "C-Reactive Protein (CRP)": "Chỉ số viêm CRP",
    "Hemoglobin (HGB)": "Hemoglobin (HGB)",
    "Vitamin D": "Vitamin D",
}

COL_UNITS = {
    "Gallstone Status": "Nhị phân (0/1)",
    "Age": "năm",
    "Gender": "0=Nam, 1=Nữ",
    "Comorbidity": "0..3",
    "Coronary Artery Disease (CAD)": "0/1",
    "Hypothyroidism": "0/1",
    "Hyperlipidemia": "0/1",
    "Diabetes Mellitus (DM)": "0/1",
    "Height": "cm",
    "Weight": "kg",
    "Body Mass Index (BMI)": "kg/m²",
    "Total Body Water (TBW)": "L",
    "Extracellular Water (ECW)": "L",
    "Intracellular Water (ICW)": "L",
    "Extracellular Fluid/Total Body Water (ECF/TBW)": "%",
    "Total Body Fat Ratio (TBFR) (%)": "%",
    "Lean Mass (LM) (%)": "%",
    "Body Protein Content (Protein) (%)": "%",
    "Visceral Fat Rating (VFR)": "điểm",
    "Bone Mass (BM)": "kg",
    "Muscle Mass (MM)": "kg",
    "Obesity (%)": "%",
    "Total Fat Content (TFC)": "kg",
    "Visceral Fat Area (VFA)": "cm²/10",
    "Visceral Muscle Area (VMA) (Kg)": "kg",
    "Hepatic Fat Accumulation (HFA)": "độ 0..4",
    "Glucose": "mg/dL",
    "Total Cholesterol (TC)": "mg/dL",
    "Low Density Lipoprotein (LDL)": "mg/dL",
    "High Density Lipoprotein (HDL)": "mg/dL",
    "Triglyceride": "mg/dL",
    "Aspartat Aminotransferaz (AST)": "U/L",
    "Alanin Aminotransferaz (ALT)": "U/L",
    "Alkaline Phosphatase (ALP)": "U/L",
    "Creatinine": "mg/dL",
    "Glomerular Filtration Rate (GFR)": "mL/phút",
    "C-Reactive Protein (CRP)": "mg/L",
    "Hemoglobin (HGB)": "g/dL",
    "Vitamin D": "ng/mL",
}


# ==============================================================================
# 2. ĐỊNH VỊ THƯ MỤC LINH HOẠT (WORKSPACE / ĐỘC LẬP / PHẲNG)
# ==============================================================================
def resolve_project_dirs():
    """Trả về (script_dir, code_root, work_dir) cho cả 3 chế độ chạy."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    code_root = (
        os.path.dirname(script_dir)
        if os.path.basename(script_dir).lower() in ("src", "notebooks")
        else script_dir
    )
    for cand in (script_dir, os.path.join(code_root, "src"), code_root):
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)

    env_dir = os.environ.get("BTL_GALLSTONE_WORK_DIR")
    if env_dir:
        work_dir = os.path.abspath(env_dir)
    else:
        raw_hits = (
            os.path.isfile(os.path.join(code_root, "dataset-uci.xlsx")),
            os.path.isfile(os.path.join(code_root, "dataset-uci.zip")),
            os.path.isfile(os.path.join(code_root, "gallstone-1.zip")),
            os.path.isfile(os.path.join(code_root, "gallstone_raw_319x39.csv")),
            os.path.isdir(os.path.join(code_root, "data_raw")),
            os.path.isdir(os.path.join(code_root, "data_processed")),
        )
        if any(raw_hits):
            work_dir = code_root
        else:
            vault_candidates = [
                os.path.join(os.path.dirname(os.path.dirname(code_root)), "02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu"),
                os.path.join(os.path.dirname(code_root), "02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu"),
            ]
            work_dir = next((os.path.abspath(v) for v in vault_candidates if os.path.isdir(v)), code_root)
    return script_dir, code_root, work_dir


def find_raw_data_file(code_root=None, work_dir=None):
    """Tự động tìm tệp dữ liệu gốc dataset-uci.xlsx, zip hoặc CSV đã trích xuất."""
    if code_root is None or work_dir is None:
        _, code_root, work_dir = resolve_project_dirs()
    parent_1 = os.path.dirname(code_root)
    parent_2 = os.path.dirname(parent_1)
    search_dirs = [
        os.path.join(work_dir, "data_raw"),
        work_dir,
        code_root,
        os.path.join(code_root, "data_raw"),
        parent_1,
        os.path.join(parent_1, "data_raw"),
        parent_2,
    ]
    preferred_names = [
        "dataset-uci.xlsx",
        "dataset-uci.zip",
        "gallstone-1.zip",
        "gallstone_raw_319x39.csv",
    ]
    for name in preferred_names:
        for d in search_dirs:
            cand = os.path.join(d, name)
            if os.path.isfile(cand):
                return os.path.abspath(cand)
    raise FileNotFoundError(
        "Không tìm thấy dữ liệu Gallstone (dataset-uci.xlsx / dataset-uci.zip / gallstone-1.zip). "
        "Hãy tải từ https://archive.ics.uci.edu/dataset/1150/gallstone-1 và đặt vào thư mục mã nguồn hoặc data_raw/."
    )


def compute_sha256(file_path):
    """Tính mã kiểm tra toàn vẹn SHA-256 (chữ in hoa)."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


# ==============================================================================
# 3. ĐỌC TỆP STRICT OOXML XLSX (TRÁNH LỖI SHEET RỖNG CỦA OPENPYXL)
# ==============================================================================
def _col_ref_to_idx(ref):
    match = re.match(r"([A-Z]+)", ref)
    s = match.group(1)
    idx = 0
    for ch in s:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_strict_ooxml_xlsx(source):
    """
    Đọc trực tiếp sheet đầu tiên của tệp Strict OOXML (.xlsx) bằng zipfile + XML parser.
    Chấp nhận đường dẫn file hoặc đối tượng bytes/BytesIO. Trả về (DataFrame, n_formulas).
    """
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with zipfile.ZipFile(stream, "r") as z:
        shared_strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            root_ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root_ss.iter():
                if si.tag.endswith("}si"):
                    texts = [t.text or "" for t in si.iter() if t.tag.endswith("}t")]
                    shared_strings.append("".join(texts))

        sheet_names = sorted(
            n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)
        )
        if not sheet_names:
            raise ValueError("Không tìm thấy sheet XML nào trong tệp xlsx.")
        root_ws = ET.fromstring(z.read(sheet_names[0]))
        ns = root_ws.tag.split("}")[0].strip("{") if "}" in root_ws.tag else ""
        prefix = f"{{{ns}}}" if ns else ""

        n_formulas = len(root_ws.findall(f".//{prefix}f"))
        rows = []
        for row_el in root_ws.findall(f".//{prefix}sheetData/{prefix}row"):
            rdict = {}
            for c_el in row_el.findall(f"{prefix}c"):
                ref = c_el.attrib.get("r")
                cell_type = c_el.attrib.get("t", "")
                v_el = c_el.find(f"{prefix}v")
                is_el = c_el.find(f"{prefix}is")
                val = None
                if cell_type == "s" and v_el is not None:
                    val = shared_strings[int(v_el.text)]
                elif cell_type == "inlineStr" and is_el is not None:
                    val = "".join(t.text or "" for t in is_el.iter() if t.tag.endswith("}t"))
                elif v_el is not None:
                    val = v_el.text
                if ref:
                    rdict[_col_ref_to_idx(ref)] = val
            if rdict:
                max_col = max(rdict.keys())
                rows.append([rdict.get(i) for i in range(max_col + 1)])

    header = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
    df = pd.DataFrame(rows[1:], columns=header)
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass
    return df, n_formulas


def load_raw_dataframe(file_path=None, verify_sha256=True):
    """
    Nạp bộ dữ liệu Gallstone nguyên bản (319 x 39). Hỗ trợ .xlsx, .zip (lồng nhau từ UCI)
    hoặc .csv đã trích xuất. Kiểm tra SHA-256 nghiêm ngặt khi verify_sha256=True.
    Trả về (df, metadata_dict).
    """
    if file_path is None:
        file_path = find_raw_data_file()
    ext = os.path.splitext(file_path)[1].lower()
    source_sha256 = compute_sha256(file_path)
    xlsx_sha256 = None
    n_formulas = 0

    if ext == ".xlsx":
        xlsx_sha256 = source_sha256
        df, n_formulas = read_strict_ooxml_xlsx(file_path)
    elif ext == ".zip":
        with zipfile.ZipFile(file_path, "r") as z1:
            names = z1.namelist()
            if any(n.lower().endswith(".xlsx") for n in names):
                inner_name = next(n for n in names if n.lower().endswith(".xlsx"))
                xlsx_bytes = z1.read(inner_name)
                xlsx_sha256 = hashlib.sha256(xlsx_bytes).hexdigest().upper()
                df, n_formulas = read_strict_ooxml_xlsx(xlsx_bytes)
            elif any(n.lower().endswith(".zip") for n in names):
                inner_zip_name = next(n for n in names if n.lower().endswith(".zip"))
                with zipfile.ZipFile(io.BytesIO(z1.read(inner_zip_name)), "r") as z2:
                    inner_xlsx = next(n for n in z2.namelist() if n.lower().endswith(".xlsx"))
                    xlsx_bytes = z2.read(inner_xlsx)
                    xlsx_sha256 = hashlib.sha256(xlsx_bytes).hexdigest().upper()
                    df, n_formulas = read_strict_ooxml_xlsx(xlsx_bytes)
            else:
                raise ValueError(f"Không tìm thấy tệp .xlsx bên trong {file_path}: {names}")
    elif ext == ".csv":
        df = pd.read_csv(file_path)
        xlsx_sha256 = "CSV_EXTRACTED_FROM_UCI_XLSX"
    else:
        raise ValueError(f"Định dạng không hỗ trợ: {file_path}")

    # Xác nhận chuẩn 319 x 39, SHA-256 tệp gốc và đủ tên cột bắt buộc
    if verify_sha256 and xlsx_sha256 and xlsx_sha256 != "CSV_EXTRACTED_FROM_UCI_XLSX":
        assert xlsx_sha256 == EXPECTED_XLSX_SHA256, (
            f"SHA-256 không khớp! Nhận {xlsx_sha256}, kỳ vọng {EXPECTED_XLSX_SHA256}"
        )
    assert df.shape == EXPECTED_RAW_SHAPE, f"Kích thước bất thường: {df.shape} != {EXPECTED_RAW_SHAPE}"
    required_cols = [TARGET_COL] + DROPPED_COLS + RETAINED_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]
    assert not missing_cols, f"Thiếu cột bắt buộc: {missing_cols}"

    meta = {
        "source_path": file_path,
        "source_sha256": source_sha256,
        "xlsx_sha256": xlsx_sha256,
        "n_formulas": int(n_formulas),
        "raw_shape": list(df.shape),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicates_total": int(df.duplicated().sum()),
    }
    return df, meta


# ==============================================================================
# 4. BỘ NẠP CHIA TẬP THỐNG NHẤT & PIPELINE TIỀN XỬ LÝ CHỐNG RÒ RỈ
# ==============================================================================
def normalize_ratio_key(ratio):
    key = RATIO_ALIASES.get(str(ratio).strip())
    if key is None:
        raise ValueError(f"ratio='{ratio}' không hợp lệ. Chọn: '4:1', '7:3' hoặc '6:4'.")
    return key


# Cấu hình mặc định cho giảm chiều phi tuyến Kernel PCA (đối chiếu công bằng PCA 10D)
KPCA_N_COMPONENTS = 10


def build_kpca_transformer(kpca_mode="cosine", n_components=KPCA_N_COMPONENTS, fit_inverse_transform=False, alpha=None):
    """Tạo bộ biến đổi KernelPCA nửa xác định dương (PSD) nhất quán toàn dự án."""
    if kpca_mode == "cosine":
        return KernelPCA(
            n_components=n_components, kernel="cosine",
            fit_inverse_transform=fit_inverse_transform,
            alpha=(0.01 if alpha is None else alpha),
            random_state=RANDOM_STATE,
        )
    if kpca_mode == "rbf":
        return KernelPCA(
            n_components=n_components, kernel="rbf", gamma=0.01,
            fit_inverse_transform=fit_inverse_transform,
            alpha=(0.01 if alpha is None else alpha),
            random_state=RANDOM_STATE,
        )
    if kpca_mode == "rbf_auto":
        return KernelPCA(
            n_components=n_components, kernel="rbf", gamma=1.0 / 32.0,
            fit_inverse_transform=fit_inverse_transform,
            alpha=(0.01 if alpha is None else alpha),
            random_state=RANDOM_STATE,
        )
    if kpca_mode == "poly":
        return KernelPCA(
            n_components=n_components, kernel="poly", degree=2, gamma=1.0 / 32.0, coef0=1.0,
            fit_inverse_transform=fit_inverse_transform,
            alpha=(0.1 if alpha is None else alpha),
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"kpca_mode='{kpca_mode}' không hợp lệ. Chọn: 'cosine', 'rbf', 'rbf_auto', 'poly'.")


def load_raw_split(ratio="4:1", impute_tbw_mask=False, work_dir=None):
    """
    Trả về (X_train_df, X_val_df, y_train_s, y_val_s, train_idx, val_idx) chưa chuẩn hóa
    để Stage 2 & 3 đặt StandardScaler / Imputer / PCA / Kernel PCA bên trong Pipeline của từng fold.
    Nếu impute_tbw_mask=True, gán NaN cho 4 cột nước ở 3 chỉ số bất nhất lớn [168, 178, 300]
    (sẽ được điền median bên trong từng fold Train để phân tích độ nhạy).
    """
    if work_dir is None:
        _, _, work_dir = resolve_project_dirs()
    key = normalize_ratio_key(ratio)
    pkl_path = os.path.join(work_dir, "data_processed", "stage1_splits", "data_locked.pkl")
    if not os.path.isfile(pkl_path):
        raise FileNotFoundError(
            f"Chưa tìm thấy {pkl_path}. Vui lòng chạy PhamNgocHuan_20_stage1_preprocessing_Huan.py trước!"
        )
    with open(pkl_path, "rb") as f:
        locked = pickle.load(f)

    sp = locked["splits"][key]
    X_train = sp["X_train_raw"].copy()
    X_val = sp["X_val_raw"].copy()
    y_train = sp["y_train"].copy()
    y_val = sp["y_val"].copy()
    train_idx = np.asarray(sp["train_indices"], dtype=int)
    val_idx = np.asarray(sp["val_indices"], dtype=int)

    if impute_tbw_mask:
        mask_tr = X_train.index.isin(TBW_ANOMALY_INDICES)
        mask_va = X_val.index.isin(TBW_ANOMALY_INDICES)
        X_train.loc[mask_tr, TBW_GROUP_COLS] = np.nan
        X_val.loc[mask_va, TBW_GROUP_COLS] = np.nan

    return X_train, X_val, y_train, y_val, train_idx, val_idx


def build_preprocessor(scale_binary=False, yeo_johnson_cols=None, impute_median=False):
    """
    Xây dựng ColumnTransformer chống rò rỉ dữ liệu:
      - Mặc định (scale_binary=False): StandardScaler chỉ trên 27 cột số, giữ nguyên 5 cột nhị phân 0/1.
      - Nếu scale_binary=True: chuẩn hóa cả 32 cột (dùng cho phân tích độ nhạy).
      - Nếu yeo_johnson_cols được truyền vào: áp dụng PowerTransformer(method='yeo-johnson', standardize=True)
        lên đúng nhóm cột xét nghiệm máu lệch phải (không áp lên biến nhị phân).
      - Nếu impute_median=True: thêm SimpleImputer(strategy='median') trước bước biến đổi (dùng cho nhánh TBW).
    Thứ tự cột đầu ra giữ cố định: [BINARY_COLS, skewed_cols (nếu có), other_numeric_cols].
    """
    yeo_cols = list(yeo_johnson_cols) if yeo_johnson_cols else []
    for c in yeo_cols:
        if c not in NUMERIC_COLS:
            raise ValueError(f"Không áp Yeo-Johnson lên biến không phải số: {c}")
    other_num_cols = [c for c in NUMERIC_COLS if c not in yeo_cols]

    transformers = []
    if scale_binary:
        bin_steps = []
        if impute_median:
            bin_steps.append(("imputer", SimpleImputer(strategy="median")))
        bin_steps.append(("scaler", StandardScaler()))
        transformers.append(("bin", Pipeline(bin_steps), list(BINARY_COLS)))
    else:
        if impute_median:
            transformers.append(("bin", SimpleImputer(strategy="most_frequent"), list(BINARY_COLS)))
        else:
            transformers.append(("bin", "passthrough", list(BINARY_COLS)))

    if yeo_cols:
        yj_steps = []
        if impute_median:
            yj_steps.append(("imputer", SimpleImputer(strategy="median")))
        yj_steps.append(("power", PowerTransformer(method="yeo-johnson", standardize=True)))
        transformers.append(("num_yj", Pipeline(yj_steps), yeo_cols))

    if other_num_cols:
        num_steps = []
        if impute_median:
            num_steps.append(("imputer", SimpleImputer(strategy="median")))
        num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), other_num_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def get_feature_names_for_preprocessor(scale_binary=False, yeo_johnson_cols=None):
    yeo_cols = list(yeo_johnson_cols) if yeo_johnson_cols else []
    other_num_cols = [c for c in NUMERIC_COLS if c not in yeo_cols]
    return list(BINARY_COLS) + yeo_cols + other_num_cols


def make_inner_cv(n_splits=5, n_repeats=3, random_state=RANDOM_STATE):
    """Dùng chung một danh sách fold RepeatedStratifiedKFold (5x3 = 15 fold) cho mọi mô hình."""
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)


def make_cv_splits(X, y, n_splits=5, n_repeats=3, random_state=RANDOM_STATE):
    """Trả về list cố định các cặp (tr_pos, va_pos) để đảm bảo mọi mô hình dùng đúng cùng fold."""
    rskf = make_inner_cv(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    return list(rskf.split(X, y))


def select_best_cv_record(
    records,
    auc_key="CV_ROC_AUC_Mean",
    f1_key="CV_F1_Macro_Mean",
    acc_key="CV_Acc_Mean",
    tol=1e-3,
    min_f1=0.45,
):
    """
    Quy tắc chọn siêu tham số DUY NHẤT dựa trên CV của Train (0% rò rỉ từ Validation):
      1. Lọc bỏ các cấu hình suy biến (sập về 1 lớp) có F1-Macro < min_f1 nếu còn ứng viên khác.
      2. Tìm max ROC-AUC trong tập hợp lệ.
      3. Phá hòa đồng hạng trong ngưỡng [max_auc - tol]:
         ưu tiên CV F1-Macro cao nhất -> CV Accuracy cao nhất -> CV ROC-AUC cao nhất.
    """
    valid = [r for r in records if r[f1_key] >= min_f1]
    pool = valid if valid else list(records)
    max_auc = max(r[auc_key] for r in pool)
    near_tied = [r for r in pool if r[auc_key] >= max_auc - tol]
    return max(near_tied, key=lambda r: (r[f1_key], r[acc_key], r[auc_key]))


def make_gridsearch_refit_selector(tol=1e-3, min_f1=0.45):
    """Trả về callable refit cho GridSearchCV(scoring={'roc_auc':..., 'f1_macro':..., 'accuracy':...})."""
    def _selector(cv_results):
        aucs = cv_results["mean_test_roc_auc"]
        f1s = cv_results["mean_test_f1_macro"]
        accs = cv_results["mean_test_accuracy"]
        records = [
            {"idx": i, "auc": float(aucs[i]), "f1": float(f1s[i]), "acc": float(accs[i])}
            for i in range(len(aucs))
        ]
        best = select_best_cv_record(records, auc_key="auc", f1_key="f1", acc_key="acc", tol=tol, min_f1=min_f1)
        return int(best["idx"])
    return _selector


# ==============================================================================
# 5. ĐỘ ĐO NHỊ PHÂN, KHOẢNG TIN CẬY WILSON 95% & ĐÁNH GIÁ CHUNG
# ==============================================================================
def wilson_ci(k, n, z=1.959963984540054):
    """Khoảng tin cậy Wilson 95% cho tỷ lệ nhị thức k/n (trả về [0, 1])."""
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def evaluate_binary_predictions(y_true, y_pred, y_score=None):
    """
    Tính toàn bộ chỉ số báo cáo cho bài toán phân loại nhị phân (lớp dương = 1: Có sỏi mật).
    y_score: xác suất lớp 1 (NB, Logistic, K-NN) hoặc decision_function (SVM).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    n_total = len(y_true)
    n_pos = tp + fn
    n_neg = tn + fp

    acc = accuracy_score(y_true, y_pred)
    rec_pos = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    spec = tn / n_neg if n_neg > 0 else np.nan
    prec_pos = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_pos = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    acc_lo, acc_hi = wilson_ci(tp + tn, n_total)
    rec_lo, rec_hi = wilson_ci(tp, n_pos)
    spec_lo, spec_hi = wilson_ci(tn, n_neg)

    roc_auc = np.nan
    ap = np.nan
    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        if np.all(np.isfinite(y_score)) and len(np.unique(y_true)) == 2:
            roc_auc = float(roc_auc_score(y_true, y_score))
            ap = float(average_precision_score(y_true, y_score))

    return {
        "N": n_total,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Acc": float(acc),
        "Acc_CI_Low": acc_lo,
        "Acc_CI_High": acc_hi,
        "Recall_Pos": float(rec_pos),
        "Recall_CI_Low": rec_lo,
        "Recall_CI_High": rec_hi,
        "Specificity": float(spec),
        "Spec_CI_Low": spec_lo,
        "Spec_CI_High": spec_hi,
        "Precision_Pos": float(prec_pos),
        "F1_Pos": float(f1_pos),
        "F1_Macro": float(f1_macro),
        "Balanced_Acc": float(bal_acc),
        "ROC_AUC": roc_auc,
        "AP": ap,
        "MCC": float(mcc),
    }


def get_continuous_score(estimator, X):
    """Lấy xác suất lớp 1 (NB, Logistic, K-NN) hoặc decision_function (SVC, LinearSVC)."""
    last = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    cls_name = last.__class__.__name__
    if cls_name in ("SVC", "LinearSVC") and hasattr(estimator, "decision_function"):
        s = estimator.decision_function(X)
        if s.ndim == 2:
            return s[:, 1]
        return np.asarray(s, dtype=float)
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        s = estimator.decision_function(X)
        if s.ndim == 2:
            return s[:, 1]
        return np.asarray(s, dtype=float)
    return np.asarray(estimator.predict(X), dtype=float)


def get_score_type_name(estimator):
    """Ghi rõ bản chất score: 'probability' vs 'decision_function'."""
    last = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    cls_name = last.__class__.__name__
    if cls_name in ("SVC", "LinearSVC"):
        return "decision_function"
    return "probability"


# Số thành phần PCA giảm về 1/3 số chiều cho bài toán hồi quy Mục 2.4(c): round(32 / 3) = 11
PCA_REG_COMPONENTS = 11


def make_reg_cv_splits(X, n_splits=5, n_repeats=3, random_state=RANDOM_STATE):
    """Tạo danh sách fold RepeatedKFold cố định dùng chung cho mọi mô hình hồi quy Mục 2.4(c)."""
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    return list(rkf.split(X))


def evaluate_regression_predictions(y_true, y_pred, y_cls_true=None, threshold=0.5, clip_bounds=(0.0, 1.0)):
    """
    Tính toàn bộ độ đo hồi quy Mục 2.4(c): R2, RMSE, MAE, Spearman, Pearson,
    số mẫu vượt biên [0, 1], R2/RMSE sau cắt ngưỡng clip và kiểm chứng ngược phân loại (Round-trip).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n_total = len(yt)
    r2_v = float(r2_score(yt, yp))
    rmse_v = float(root_mean_squared_error(yt, yp))
    mae_v = float(mean_absolute_error(yt, yp))

    if np.std(yp) < 1e-12 or np.std(yt) < 1e-12:
        sp_rho, sp_p, pr_r = 0.0, 1.0, 0.0
    else:
        sp_res = spearmanr(yt, yp)
        sp_rho = float(sp_res.statistic)
        sp_p = float(sp_res.pvalue)
        pr_r = float(pearsonr(yt, yp).statistic)

    if clip_bounds is not None:
        lo, hi = clip_bounds
        oob = int(((yp < lo) | (yp > hi)).sum())
        yp_c = np.clip(yp, lo, hi)
        c_r2 = float(r2_score(yt, yp_c))
        c_rmse = float(root_mean_squared_error(yt, yp_c))
    else:
        oob, c_r2, c_rmse = None, r2_v, rmse_v

    out = {
        "N": n_total,
        "R2": r2_v,
        "RMSE": rmse_v,
        "MAE": mae_v,
        "Spearman_Rho": sp_rho,
        "Spearman_p": sp_p,
        "Pearson_r": pr_r,
        "OOB_Count": oob,
        "Clipped_R2": c_r2,
        "Clipped_RMSE": c_rmse,
    }
    if y_cls_true is not None:
        yc = np.asarray(y_cls_true, dtype=int)
        yc_pred = (yp >= threshold).astype(int)
        out["RT_Acc"] = float(accuracy_score(yc, yc_pred))
        out["RT_F1_Macro"] = float(f1_score(yc, yc_pred, average="macro", zero_division=0))
        out["RT_ROC_AUC"] = float(roc_auc_score(yc, yp)) if len(np.unique(yc)) == 2 else np.nan
    return out


def list_all_experiments():
    return [(r, s) for s in ("raw", "pca", "kpca") for r in ("4:1", "7:3", "6:4")]


if __name__ == "__main__":
    sd, cr, wd = resolve_project_dirs()
    raw_path = find_raw_data_file(cr, wd)
    df, meta = load_raw_dataframe(raw_path)
    print("=" * 72)
    print("KIỂM TRA PhamNgocHuan_20_data_loader_unified — GALLSTONE (UCI #1150)")
    print("=" * 72)
    print(f"code_root   : {cr}")
    print(f"work_dir    : {wd}")
    print(f"raw_file    : {raw_path}")
    print(f"xlsx_sha256 : {meta['xlsx_sha256']}")
    print(f"shape       : {meta['raw_shape']} | missing={meta['missing_total']} | dup={meta['duplicates_total']}")
    print(f"retained    : {len(RETAINED_COLS)} ({len(BINARY_COLS)} nhị phân + {len(NUMERIC_COLS)} số)")
