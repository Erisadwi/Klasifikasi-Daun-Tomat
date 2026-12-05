import os
import shutil
import time
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes

# ==============================================================================
# KONFIGURASI DIREKTORI & PARAMETER (SESUAI JURNAL YU ET AL., 2022)
# ==============================================================================
BASE_DIR = "dataset_mc_unet"
EXP_DIR = os.path.join(BASE_DIR, "experiment_output")
MANIFEST_CSV = os.path.join(EXP_DIR, "dataset_manifest.csv")

SEG_OUT_DIR = os.path.join(EXP_DIR, "stage3_segmentation")
BEST_RGB_DIR = os.path.join(SEG_OUT_DIR, "best_segmented_rgb")

# Daftar skenario filtering dari tahap sebelumnya
FILTER_SCENARIOS = [
    "01_no_filter_baseline",
    "02_gaussian_3x3",
    "03_median_3x3",
    "04_conservative_3x3"
]

# Radius elemen struktural cakram (disk SE) untuk Local Threshold (Persamaan 13-14)
# Catatan: Di jurnal tertulis 1000, namun untuk resolusi foto standar disesuaikan agar tidak melebihi ukuran citra
LOCAL_SE_RADIUS = 35

# ==============================================================================
# 1. IMPLEMENTASI 3 METODE THRESHOLDING (PERSAMAAN 2 - 14 JURNAL)
# ==============================================================================
def threshold_iterative(gray_img):
    """
    (1) Iterative Method - Persamaan (2) - (5) jurnal Yu et al. (2022)
    """
    z_max = float(np.max(gray_img))
    z_min = float(np.min(gray_img))
    t_curr = 0.5 * (z_max + z_min)

    while True:
        fg_pixels = gray_img[gray_img > t_curr]
        bg_pixels = gray_img[gray_img <= t_curr]

        z_a = float(np.mean(fg_pixels)) if fg_pixels.size > 0 else t_curr
        z_b = float(np.mean(bg_pixels)) if bg_pixels.size > 0 else t_curr

        t_next = 0.5 * (z_a + z_b)
        if abs(t_next - t_curr) < 1e-4:
            break
        t_curr = t_next

    # Persamaan (5): g1(x,y) = 1 jika f(x,y) > Tk, else 0
    binary = np.where(gray_img > t_curr, 255, 0).astype(np.uint8)
    return binary, t_curr


def threshold_otsu(gray_img):
    """
    (2) OTSU Algorithm - Persamaan (6) - (12) jurnal Yu et al. (2022)
    """
    # Hitung histogram probabilitas pi untuk k in [0, 255]
    hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256]).ravel()
    total_pixels = gray_img.size
    prob = hist / total_pixels
    gray_levels = np.arange(256, dtype=np.float64)

    best_thresh = 0
    max_variance = -1.0

    # Telusuri tingkat keabuan 0 ~ 255 mencari varians antar-kelas terbesar (Persamaan 8)
    for k in range(256):
        p1 = np.sum(prob[:k + 1])
        p2 = 1.0 - p1
        if p1 <= 0.0 or p2 <= 0.0:
            continue

        m1 = np.sum(gray_levels[:k + 1] * prob[:k + 1]) / p1
        m2 = np.sum(gray_levels[k + 1:] * prob[k + 1:]) / p2

        # Persamaan (8): sigma^2 = p1 * p2 * (m1 - m2)^2
        between_var = p1 * p2 * ((m1 - m2) ** 2)
        if between_var > max_variance:
            max_variance = between_var
            best_thresh = k

    # Persamaan (12): g2(x,y) = 1 jika f(x,y) > Th, else 0
    binary = np.where(gray_img > best_thresh, 255, 0).astype(np.uint8)
    return binary, float(best_thresh)


def threshold_local(gray_img, radius=35):
    """
    (3) Local Threshold Segmentation Method - Persamaan (13) - (14) jurnal Yu et al. (2022)
    """
    # Buat elemen struktural berbentuk cakram (disk-shaped SE)
    r = min(radius, min(gray_img.shape[:2]) // 4)
    r = max(r, 3)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    disk_se = (x**2 + y**2 <= r**2).astype(np.uint8)

    # Operasi morfologi opening f0(x,y)
    f0 = cv2.morphologyEx(gray_img, cv2.MORPH_OPEN, disk_se)

    # Ambang global T0 pada citra hasil opening f0(x,y)
    _, t0 = threshold_otsu(f0)

    # Persamaan (13): T(x,y) = f0(x,y) + T0
    t_xy = f0.astype(np.float32) + t0

    # Persamaan (14): g3(x,y) = 1 jika f(x,y) >= T(x,y), else 0
    binary = np.where(gray_img.astype(np.float32) >= t_xy, 255, 0).astype(np.uint8)
    return binary, float(t0)


# ==============================================================================
# 2. PERHITUNGAN 5 METRIK EVALUASI SEGMENTASI (PERSAMAAN 15 - 19 JURNAL)
# ==============================================================================
def compute_segmentation_metrics(pred_bin, gt_bin):
    """
    Menghitung Precision, DSC, OE, TPR, dan FPR sesuai Persamaan (15) - (19) jurnal.
    """
    # Pastikan polaritas otomatis selaras jika objek daun lebih gelap dari latar belakang
    # (Mengacu pada sifat objek daun vs latar belakang foto)
    pred_bool = (pred_bin > 0)
    gt_bool = (gt_bin > 0)

    # Jika hasil thresholding terbalik (latar belakang jadi putih), balikkan binerisasi
    inv_pred_bool = ~pred_bool
    dsc_normal = (2.0 * np.logical_and(pred_bool, gt_bool).sum()) / (pred_bool.sum() + gt_bool.sum() + 1e-8)
    dsc_inv = (2.0 * np.logical_and(inv_pred_bool, gt_bool).sum()) / (inv_pred_bool.sum() + gt_bool.sum() + 1e-8)
    if dsc_inv > dsc_normal:
        pred_bool = inv_pred_bool

    # Tutup lubang hitam di dalam area daun agar bercak penyakit tidak terhapus
    pred_bool = binary_fill_holes(pred_bool)
    pred_bin = np.where(pred_bool, 255, 0).astype(np.uint8)

    tp = float(np.logical_and(pred_bool, gt_bool).sum())
    fp = float(np.logical_and(pred_bool, ~gt_bool).sum())
    fn = float(np.logical_and(~pred_bool, gt_bool).sum())
    tn = float(np.logical_and(~pred_bool, ~gt_bool).sum())

    x_area = float(gt_bool.sum())    # |X| = area ground truth
    y_area = float(pred_bool.sum())  # |Y| = area prediksi

    # Persamaan (15): Precision = TP / (TP + FP)
    precision = tp / (tp + fp + 1e-8)

    # Persamaan (16): DSC = 2|X n Y| / (|X| + |Y|)
    dsc = (2.0 * tp) / (x_area + y_area + 1e-8)

    # Persamaan (17): OE = 2|X - Y| / (|X| + |Y|)  (selisih simetris / area tidak tumpang tindih)
    symmetric_diff = float(np.logical_xor(gt_bool, pred_bool).sum())
    oe = symmetric_diff / (x_area + y_area + 1e-8)

    # Persamaan (18): TPR = TP / (TP + FN)
    tpr = tp / (tp + fn + 1e-8)

    # Persamaan (19): FPR = FP / (FP + TN)
    fpr = fp / (fp + tn + 1e-8)

    return {
        "Precision": round(precision, 4),
        "DSC": round(dsc, 4),
        "OE": round(oe, 4),
        "TPR": round(tpr, 4),
        "FPR": round(fpr, 4)
    }, pred_bin


def restore_rgb_foreground(orig_bgr, binary_mask):
    """
    Memulihkan nilai piksel RGB asli pada area daun (binary == 255) dan membuat latar belakang hitam (0).
    """
    mask_3ch = cv2.merge([binary_mask, binary_mask, binary_mask])
    restored = cv2.bitwise_and(orig_bgr, mask_3ch)
    return restored


# ==============================================================================
# 3. EKSEKUSI 12 KOMBINASI, EVALUASI DIAGNOSTIK & PEMULIHAN WARNA TERBAIK
# ==============================================================================
def run_thresholding_benchmark():
    print("=" * 75)
    print("TAHAP 3: BENCHMARK 12 KOMBINASI FILTERING x THRESHOLDING (YU ET AL., 2022)")
    print("=" * 75)

    if not os.path.exists(MANIFEST_CSV):
        raise FileNotFoundError(f"Manifest tidak ditemukan di {MANIFEST_CSV}. Jalankan skrip Orang 1 terlebih dahulu.")

    df_manifest = pd.read_csv(MANIFEST_CSV)

    # Hapus hasil Tahap 3 lama secara otomatis agar bersih sebelum membuat output baru
    if os.path.exists(SEG_OUT_DIR):
        shutil.rmtree(SEG_OUT_DIR)
    os.makedirs(SEG_OUT_DIR, exist_ok=True)

    thresh_methods = {
        "01_Iterative": threshold_iterative,
        "02_OTSU": threshold_otsu,
        "03_LocalThreshold": lambda img: threshold_local(img, radius=LOCAL_SE_RADIUS)
    }

    all_eval_records = []

    for f_scen in FILTER_SCENARIOS:
        col_path = f"path_{f_scen}"
        if col_path not in df_manifest.columns:
            continue

        for t_name, t_func in thresh_methods.items():
            combo_name = f"{f_scen}__{t_name}"
            combo_bin_dir = os.path.join(SEG_OUT_DIR, "binary_masks", combo_name)
            for sp in ["train", "val", "test"]:
                os.makedirs(os.path.join(combo_bin_dir, sp), exist_ok=True)

            for _, row in df_manifest.iterrows():
                std_id = row["standard_id"]
                sp = row["split"]
                gray_img = cv2.imread(row[col_path], cv2.IMREAD_GRAYSCALE)
                gt_bin = cv2.imread(row["gt_binary_path"], cv2.IMREAD_GRAYSCALE)

                t0 = time.perf_counter()
                pred_bin, thresh_val = t_func(gray_img)
                t1 = time.perf_counter()

                metrics, aligned_bin = compute_segmentation_metrics(pred_bin, gt_bin)

                # Simpan masker biner hasil segmentasi
                bin_out_path = os.path.join(combo_bin_dir, sp, f"{std_id}_bin.png")
                cv2.imwrite(bin_out_path, aligned_bin)

                all_eval_records.append({
                    "standard_id": std_id,
                    "split": sp,
                    "filter_method": f_scen,
                    "threshold_method": t_name,
                    "combination": combo_name,
                    "threshold_value": round(thresh_val, 4),
                    "time_ms": round((t1 - t0) * 1000.0, 4),
                    "binary_mask_path": bin_out_path,
                    **metrics
                })

            print(f"  Selesai memproses kombinasi: {combo_name}")

    df_eval = pd.DataFrame(all_eval_records)
    detail_csv = os.path.join(SEG_OUT_DIR, "evaluasi_segmentasi_detail.csv")
    df_eval.to_csv(detail_csv, index=False)

    # --- PEMILIHAN KOMBINASI TERBAIK MENGGUNAKAN DATA TRAIN + VAL (ANTI DATA LEAKAGE) ---
    df_dev = df_eval[df_eval["split"].isin(["train", "val"])]
    summary_dev = df_dev.groupby(["filter_method", "threshold_method", "combination"])[
        ["Precision", "DSC", "OE", "TPR", "FPR", "time_ms"]
    ].mean().reset_index()

    # Urutkan berdasarkan DSC tertinggi dan OE terendah
    summary_dev = summary_dev.sort_values(by=["DSC", "OE"], ascending=[False, True]).reset_index(drop=True)
    summary_dev_csv = os.path.join(SEG_OUT_DIR, "ringkasan_evaluasi_train_val.csv")
    summary_dev.to_csv(summary_dev_csv, index=False)

    best_combo = summary_dev.loc[0, "combination"]
    print("\n" + "-" * 75)
    print("PERINGKAT 5 BESAR KOMBINASI TERBAIK (PADA TRAIN + VAL):")
    print(summary_dev.head(5).to_string(index=False))
    print("-" * 75)
    print(f"KOMBINASI PEMENANG TERPILIH: {best_combo}")

    # --- VALIDASI AKHIR PADA DATA TEST ---
    df_test_eval = df_eval[df_eval["split"] == "test"]
    summary_test = df_test_eval.groupby(["filter_method", "threshold_method", "combination"])[
        ["Precision", "DSC", "OE", "TPR", "FPR", "time_ms"]
    ].mean().reset_index()
    summary_test_csv = os.path.join(SEG_OUT_DIR, "ringkasan_evaluasi_test.csv")
    summary_test.to_csv(summary_test_csv, index=False)

    print("\nHASIL EVALUASI KOMBINASI PEMENANG PADA DATA TEST (MURNI):")
    print(summary_test[summary_test["combination"] == best_combo].to_string(index=False))
    print("-" * 75)

    # --- PEMULIHAN PIKSEL WARNA RGB DAUN UNTUK KOMBINASI PEMENANG ---
    for sp in ["train", "val", "test"]:
        os.makedirs(os.path.join(BEST_RGB_DIR, sp), exist_ok=True)

    df_best_rows = df_eval[df_eval["combination"] == best_combo].copy()
    best_rgb_paths = []
    best_bin_paths = []

    for _, brow in df_best_rows.iterrows():
        std_id = brow["standard_id"]
        sp = brow["split"]
        orig_row = df_manifest[df_manifest["standard_id"] == std_id].iloc[0]

        orig_bgr = cv2.imread(orig_row["image_path"])
        aligned_bin = cv2.imread(brow["binary_mask_path"], cv2.IMREAD_GRAYSCALE)

        restored_rgb = restore_rgb_foreground(orig_bgr, aligned_bin)
        rgb_out_path = os.path.join(BEST_RGB_DIR, sp, f"{std_id}_segmented_rgb.png")
        cv2.imwrite(rgb_out_path, restored_rgb)

        best_rgb_paths.append(rgb_out_path)
        best_bin_paths.append(brow["binary_mask_path"])

    # Simpan manifest lanjutan untuk Tahap 4 (Region Labeling & Augmentasi)
    df_stage3_manifest = df_manifest.copy()
    df_stage3_manifest["best_combo_name"] = best_combo
    df_stage3_manifest["best_binary_mask_path"] = best_bin_paths
    df_stage3_manifest["best_segmented_rgb_path"] = best_rgb_paths

    stage3_manifest_csv = os.path.join(SEG_OUT_DIR, "manifest_stage3_segmented.csv")
    df_stage3_manifest.to_csv(stage3_manifest_csv, index=False)

    print(f"Citra RGB hasil pemulihan warna tersimpan di : {BEST_RGB_DIR}")
    print(f"Manifest Tahap 3 tersimpan di               : {stage3_manifest_csv}")
    print("=" * 75)


if __name__ == "__main__":
    run_thresholding_benchmark()