import os
import json
import time
import shutil
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter, maximum_filter
from sklearn.model_selection import train_test_split

# ==============================================================================
# 1. KONFIGURASI DIREKTORI & PARAMETER EKSPERIMEN
# ==============================================================================
BASE_DIR = "dataset_mc_unet"
IMAGE_DIR = os.path.join(BASE_DIR, "images")
JSON_DIR = os.path.join(BASE_DIR, "labels_json")
MASK_2D_DIR = os.path.join(BASE_DIR, "masks_2d")

# Direktori output utama
EXP_ROOT = os.path.join(BASE_DIR, "experiment_output")

# Direktori khusus tahap 2 filtering
EXP_DIR = os.path.join(EXP_ROOT, "stage2_filtering")

GT_BINARY_DIR = os.path.join(EXP_DIR, "00_ground_truth_binary")

# --- HAPUS DATA LAMA & GANTI DENGAN YANG BARU ---
if os.path.exists(EXP_DIR):
    print(f"[INFO] Menghapus folder eksperimen lama: {EXP_DIR}...")
    shutil.rmtree(EXP_DIR)
os.makedirs(EXP_DIR, exist_ok=True)
print(f"[INFO] Folder baru siap digunakan: {EXP_DIR}\n")

KERNEL_SIZE = 5
SPLIT_RATIO = (0.7, 0.2, 0.1)
RANDOM_SEED = 42
VALID_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

GT_TARGET_MODE = "whole_leaf"
GRAY_ENHANCE_MODE = "two_stage_disease"

# ==============================================================================
# FUNGSI PEMETAAN NAMA JENIS PENYAKIT
# ==============================================================================

label_penyakit = {
    "Bacterial_Spot": [
        "GCREC_Bact.Sp",
        "UF.GRC_BS_Lab"
    ],

    "Late_Blight": [
        "GHLB2ES",
        "GHLB_PS",
        "GHLB2",
        "GHLB",
        "RS_Late.B"
    ],

    "Early_Blight": [
        "RS_Erly.B"
    ],

    "Leaf_Mold": [
        "Crnl_L.Mold"
    ]
}


def extract_disease_type(filename, json_path):
    """
    Mengidentifikasi jenis penyakit berdasarkan kode pada nama file
    atau label di dalam file JSON.
    Mengembalikan nama penyakit sesuai label_penyakit.
    """

    # Gabungkan nama file dan label JSON sebagai sumber pencarian
    base_name = os.path.splitext(filename)[0].lower()

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    json_labels = [
        shape.get("label", "")
        for shape in data.get("shapes", [])
    ]

    # Gabungkan seluruh sumber label menjadi satu teks
    search_text = base_name + " " + " ".join(json_labels).lower()

    # Cocokkan kode penyakit dengan mapping
    for nama_penyakit, daftar_kode in label_penyakit.items():
        for kode in daftar_kode:
            if kode.lower() in search_text:
                return nama_penyakit

    return "Unknown"


# ==============================================================================
# 2. TAHAP 1: VALIDASI KELENGKAPAN DATA & PEMBAGIAN DATASET (STRATIFIED BY PENYAKIT)
# ==============================================================================
def validate_and_split_dataset():
    print("=" * 70)
    print(f"TAHAP 1: VALIDASI & SPLITTING DATA (OUTPUT: {EXP_DIR})")
    print("=" * 70)

    records = []
    missing_items = []

    image_files = sorted([
        f for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(VALID_EXT)
    ])

    for fname in image_files:
        base_name = os.path.splitext(fname)[0]
        img_path = os.path.join(IMAGE_DIR, fname)
        json_path = os.path.join(JSON_DIR, base_name + ".json")
        mask_path = os.path.join(MASK_2D_DIR, base_name + ".png")

        if not os.path.exists(json_path) or not os.path.exists(mask_path):
            missing_items.append((fname, os.path.exists(json_path), os.path.exists(mask_path)))
            continue

        img = cv2.imread(img_path)
        mask_2d = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None or mask_2d is None or img.shape[:2] != mask_2d.shape[:2]:
            missing_items.append((fname, "File rusak atau dimensi tidak cocok"))
            continue

        # Ekstrak label jenis penyakit
        disease_label = extract_disease_type(fname, json_path)
        unique_ids = np.unique(mask_2d)

        records.append({
            "base_name": base_name,
            "orig_filename": fname,
            "disease_type": disease_label,
            "image_path": img_path,
            "json_path": json_path,
            "mask_2d_path": mask_path,
            "height": img.shape[0],
            "width": img.shape[1],
            "present_mask_ids": str(list(unique_ids)),
            "stratify_label": disease_label
        })

    df_valid = pd.DataFrame(records)
    if df_valid.empty:
        raise RuntimeError("Tidak ada pasangan data valid yang ditemukan!")

    # Proses Splitting berdasarkan jenis penyakit
    train_r, val_r, test_r = SPLIT_RATIO
    class_counts = df_valid["stratify_label"].value_counts()
    stratify_col = df_valid["stratify_label"] if (class_counts.min() >= 3) else None

    df_train, df_temp = train_test_split(
        df_valid,
        test_size=(1.0 - train_r),
        stratify=stratify_col,
        random_state=RANDOM_SEED
    )

    val_rel = val_r / (val_r + test_r)
    stratify_temp = (
        df_temp["stratify_label"]
        if (stratify_col is not None and df_temp["stratify_label"].value_counts().min() >= 2)
        else None
    )

    df_val, df_test = train_test_split(
        df_temp,
        test_size=(1.0 - val_rel),
        stratify=stratify_temp,
        random_state=RANDOM_SEED
    )

    df_train = df_train.copy(); df_train["split"] = "train"
    df_val = df_val.copy();     df_val["split"] = "val"
    df_test = df_test.copy();   df_test["split"] = "test"

    df_split = pd.concat([df_train, df_val, df_test], ignore_index=True)

    for sp in ["train", "val", "test"]:
        os.makedirs(os.path.join(GT_BINARY_DIR, sp), exist_ok=True)

    std_ids = []
    gt_bin_paths = []
    split_counters = {"train": 0, "val": 0, "test": 0}

    for _, row in df_split.iterrows():
        sp = row["split"]
        disease = row["disease_type"]
        split_counters[sp] += 1
        
        std_id = f"{sp}_{split_counters[sp]:04d}_{disease}_{row['base_name']}"
        std_ids.append(std_id)

        mask_2d = cv2.imread(row["mask_2d_path"], cv2.IMREAD_GRAYSCALE)
        if GT_TARGET_MODE == "whole_leaf":
            gt_binary = np.where(mask_2d > 0, 255, 0).astype(np.uint8)
        else:
            gt_binary = np.where(mask_2d >= 2, 255, 0).astype(np.uint8)

        gt_out_path = os.path.join(GT_BINARY_DIR, sp, f"{std_id}_gt.png")
        cv2.imwrite(gt_out_path, gt_binary)
        gt_bin_paths.append(gt_out_path)

    df_split.insert(0, "standard_id", std_ids)
    df_split["gt_binary_path"] = gt_bin_paths

    print("\nDistribusi Jenis Penyakit per Split:")
    print(pd.crosstab(df_split["disease_type"], df_split["split"], margins=True))
    print("=" * 70 + "\n")

    return df_split

# ==============================================================================
# 3. FUNGSI KONVERSI GRAYSCALE & METODE FILTERING (KERNEL 3x3)
# ==============================================================================

def to_grayscale_luminance(img_bgr, mode="two_stage_disease"):
    """
    Meningkatkan kontras bercak penyakit dengan menghilangkan latar belakang terlebih dahulu.
    """
    if mode == "two_stage_disease":
        # --- LANGKAH 1: Isolasi Daun dari Latar Belakang (menggunakan HSV Saturation) ---
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        _, s_channel, _ = cv2.split(hsv)
        
        # Haluskan sedikit untuk meredam bintik noise, lalu pisahkan daun dengan Otsu
        s_blur = cv2.GaussianBlur(s_channel, (5, 5), 0)
        _, leaf_mask = cv2.threshold(s_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Rapikan mask daun dengan Morphological Closing agar lubang di dalam daun tertutup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)

        # --- LANGKAH 2: Deteksi Bercak Penyakit HANYA di Dalam Area Daun ---
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        _, a_channel, b_channel = cv2.split(lab)
        disease_score = cv2.addWeighted(a_channel, 0.7, b_channel, 0.3, 0)

        # Hitamkan (0) semua piksel di luar area daun agar background tidak pernah ikut terseleksi
        result = np.where(leaf_mask > 0, disease_score, 0).astype(np.uint8)
        return result

    elif mode == "lab_a_disease":
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        _, a_channel, b_channel = cv2.split(lab)
        return cv2.addWeighted(a_channel, 0.7, b_channel, 0.3, 0)

    elif mode == "hsv_saturation":
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        _, s_channel, _ = cv2.split(hsv)
        return s_channel

    else:
        b, g, r = cv2.split(img_bgr)
        gray = (0.299 * r) + (0.587 * g) + (0.114 * b)
        return np.clip(gray, 0, 255).astype(np.uint8)

def apply_no_filter(gray_img):
    return gray_img.copy()

def apply_gaussian_filter(gray_img, ksize=3):
    return cv2.GaussianBlur(gray_img, (ksize, ksize), 0)

def apply_median_filter(gray_img, ksize=3):
    return cv2.medianBlur(gray_img, ksize)

def apply_conservative_filter(gray_img, ksize=3):
    footprint = np.ones((ksize, ksize), dtype=bool)
    center = ksize // 2
    footprint[center, center] = False

    neighbor_min = minimum_filter(gray_img, footprint=footprint, mode="reflect")
    neighbor_max = maximum_filter(gray_img, footprint=footprint, mode="reflect")

    filtered = np.where(gray_img > neighbor_max, neighbor_max, gray_img)
    filtered = np.where(filtered < neighbor_min, neighbor_min, filtered)
    return filtered.astype(np.uint8)

# ==============================================================================
# 4. TAHAP 2: EKSEKUSI SKENARIO FILTERING, PENYIMPANAN & LOGGING WAKTU
# ==============================================================================
def run_filtering_experiments(df_split, ksize=3):
    print("=" * 70)
    print(f"TAHAP 2: EKSEKUSI SKENARIO FILTERING (KERNEL {ksize}x{ksize})")
    print("=" * 70)

    scenarios = {
        "01_no_filter_baseline": ("nofilter", apply_no_filter),
        f"02_gaussian_{ksize}x{ksize}": ("gaussian", lambda img: apply_gaussian_filter(img, ksize)),
        f"03_median_{ksize}x{ksize}": ("median", lambda img: apply_median_filter(img, ksize)),
        f"04_conservative_{ksize}x{ksize}": ("conservative", lambda img: apply_conservative_filter(img, ksize)),
    }

    for sc_folder in scenarios.keys():
        for sp in ["train", "val", "test"]:
            os.makedirs(os.path.join(EXP_DIR, sc_folder, sp), exist_ok=True)

    gray_cache = []
    for _, row in df_split.iterrows():
        img_bgr = cv2.imread(row["image_path"])
        gray_img = to_grayscale_luminance(img_bgr, mode=GRAY_ENHANCE_MODE)

        gray_cache.append((row["standard_id"], row["split"], row["disease_type"], row["base_name"], gray_img))


    timing_logs = []
    scenario_paths = {sc: [] for sc in scenarios.keys()}

    for sc_folder, (tag, filter_fn) in scenarios.items():
        total_time_sec = 0.0

        for std_id, sp, disease, base_name, gray_img in gray_cache:
            t_start = time.perf_counter()
            result_img = filter_fn(gray_img)
            t_end = time.perf_counter()

            elapsed_ms = (t_end - t_start) * 1000.0
            total_time_sec += (t_end - t_start)

            out_fname = f"{std_id}_{tag}.png"
            out_fpath = os.path.join(EXP_DIR, sc_folder, sp, out_fname)
            cv2.imwrite(out_fpath, result_img)

            scenario_paths[sc_folder].append(out_fpath)
            timing_logs.append({
                "standard_id": std_id,
                "split": sp,
                "disease_type": disease,
                "original_name": base_name,
                "scenario": sc_folder,
                "kernel_size": f"{ksize}x{ksize}" if tag != "nofilter" else "None",
                "computation_time_ms": round(elapsed_ms, 4),
                "output_path": out_fpath
            })

        avg_ms = (total_time_sec / len(gray_cache)) * 1000.0
        print(f"  {sc_folder:<24} | Total: {total_time_sec:.4f} dtk | Rata-rata: {avg_ms:.4f} ms/citra")

    df_manifest = df_split.copy()
    for sc_folder, paths in scenario_paths.items():
        df_manifest[f"path_{sc_folder}"] = paths

    manifest_csv = os.path.join(EXP_DIR, "dataset_manifest.csv")
    timing_csv = os.path.join(EXP_DIR, "laporan_waktu_filtering.csv")
    summary_csv = os.path.join(EXP_DIR, "ringkasan_waktu_filtering.csv")

    df_manifest.to_csv(manifest_csv, index=False)

    df_timing = pd.DataFrame(timing_logs)
    df_timing.to_csv(timing_csv, index=False)

    df_summary = df_timing.groupby(["scenario", "split", "disease_type"])["computation_time_ms"].agg(
        jumlah_citra="count",
        total_waktu_ms="sum",
        rata_rata_ms="mean",
        std_dev_ms="std",
        min_ms="min",
        max_ms="max"
    ).reset_index()
    df_summary.to_csv(summary_csv, index=False)

    print("-" * 70)
    print(f"Selesai! Data lama telah diganti dengan hasil baru di: {EXP_DIR}")
    print("=" * 70)

    return df_manifest

if __name__ == "__main__":
    df_split_data = validate_and_split_dataset()
    df_final_manifest = run_filtering_experiments(df_split_data, ksize=KERNEL_SIZE)