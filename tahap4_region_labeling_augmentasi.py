import os
import shutil
import json
import cv2
import numpy as np
import pandas as pd

# ==============================================================================
# KONFIGURASI DIREKTORI & PARAMETER (SESUAI JURNAL YU ET AL., 2022)
# ==============================================================================
BASE_DIR = "dataset_mc_unet"
EXP_DIR = os.path.join(BASE_DIR, "experiment_output")
STAGE3_MANIFEST = os.path.join(EXP_DIR, "stage3_segmentation", "manifest_stage3_segmented.csv")

FINAL_DATASET_DIR = os.path.join(EXP_DIR, "stage4_final_classification_dataset")
SINGLE_LEAF_DIR = os.path.join(FINAL_DATASET_DIR, "01_single_leaves_100x100")
AUG_DATASET_DIR = os.path.join(FINAL_DATASET_DIR, "02_augmented_ready_for_training")

TARGET_SIZE = (100, 100)  # Normalisasi ukuran 100x100 piksel sesuai jurnal
RANDOM_SEED = 42


# ==============================================================================
# 1. FUNGSI REGION LABELING (PEMOTONGAN DAUN TUNGGAL OTOMATIS DARI JSON)
# ==============================================================================
def extract_single_leaves(segmented_rgb, json_path, padding=8):
    """
    Memotong area daun utuh berdasarkan bounding box dari seluruh piksel non-hitam
    pada citra hasil segmentasi (atau gabungan seluruh poligon JSON jika ada),
    bukan memotong bercak kecil satu per satu.
    """
    h, w = segmented_rgb.shape[:2]
    gray_fg = cv2.cvtColor(segmented_rgb, cv2.COLOR_BGR2GRAY)
    nonzero_pts = cv2.findNonZero(gray_fg)

    # Jika hasil segmentasi benar-benar hitam pekat (gagal segmentasi), kembalikan list kosong
    if nonzero_pts is None:
        return []

    x, y, bw, bh = cv2.boundingRect(nonzero_pts)

    # Abaikan jika objek terlalu kecil (noise)
    if bw < 15 or bh < 15:
        return []

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(w, x + bw + padding)
    y2 = min(h, y + bh + padding)

    crop_rgb = segmented_rgb[y1:y2, x1:x2]
    if crop_rgb.size == 0:
        return []

    return [(1, crop_rgb)]


# ==============================================================================
# 2. FUNGSI AUGMENTASI DATA SESUAI JURNAL YU ET AL. (2022) - HALAMAN 10-12
# ==============================================================================
def get_journal_gaussian_kernel():
    """
    Kernel Gaussian 3x3 ternormalisasi dengan sigma = 1.5 sesuai Persamaan (25)-(28) jurnal.
    """
    kernel = np.array([
        [0.0947416, 0.1183180, 0.0947416],
        [0.1183180, 0.1477610, 0.1183180],
        [0.0947416, 0.1183180, 0.0947416]
    ], dtype=np.float32)
    return kernel


def augment_single_leaf_journal(img_100, rng):
    """
    Menghasilkan 9 variasi augmentasi sesuai bagian 'Sample Expansion and Division' jurnal:
    1. Citra asli (100x100)
    2. Rotasi searah jarum jam 90 derajat
    3. Rotasi searah jarum jam 180 derajat
    4. Horizontal mirror transformation
    5. Reversal / Vertical flip
    6. Image brightening (+25 intensitas pada area daun)
    7. Image darkening (-25 intensitas pada area daun)
    8. Gaussian noise addition
    9. Gaussian filtering 3x3
    """
    augmented_list = []

    # 1. Original
    augmented_list.append(("orig", img_100.copy()))

    # 2. Clockwise Rotation 90 deg
    augmented_list.append(("rot90", cv2.rotate(img_100, cv2.ROTATE_90_CLOCKWISE)))

    # 3. Clockwise Rotation 180 deg
    augmented_list.append(("rot180", cv2.rotate(img_100, cv2.ROTATE_180)))

    # 4. Horizontal Mirror
    augmented_list.append(("hmirror", cv2.flip(img_100, 1)))

    # 5. Reversal (Vertical Flip)
    augmented_list.append(("reversal", cv2.flip(img_100, 0)))

    # Masker area daun agar perubahan kecerahan & noise tidak mengotori background hitam
    leaf_fg = np.any(img_100 > 0, axis=2)

    # 6. Image Brightening
    bright = np.clip(img_100.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    bright[~leaf_fg] = 0
    augmented_list.append(("bright", bright))

    # 7. Image Darkening
    dark = np.clip(img_100.astype(np.int16) - 25, 0, 255).astype(np.uint8)
    dark[~leaf_fg] = 0
    augmented_list.append(("dark", dark))

    # 8. Gaussian Noise Addition
    noise = rng.normal(0, 10.0, img_100.shape)
    noisy_img = np.clip(img_100.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    noisy_img[~leaf_fg] = 0
    augmented_list.append(("gnoise", noisy_img))

    # 9. Gaussian Filtering 3x3
    g_kernel = get_journal_gaussian_kernel()
    g_filtered = cv2.filter2D(img_100, -1, g_kernel)
    augmented_list.append(("gfilter3x3", g_filtered))

    return augmented_list


# ==============================================================================
# 3. EKSEKUSI REGION LABELING, NORMALISASI 100x100 & AUGMENTASI TERKONTROL
# ==============================================================================
def run_region_labeling_and_augmentation():
    print("=" * 75)
    print("TAHAP 4: REGION LABELING (DAUN TUNGGAL), RESIZE 100x100 & AUGMENTASI")
    print("=" * 75)

    if not os.path.exists(STAGE3_MANIFEST):
        raise FileNotFoundError(f"Manifest Tahap 3 tidak ditemukan di {STAGE3_MANIFEST}. Jalankan Tahap 3 dahulu.")

    df_seg = pd.read_csv(STAGE3_MANIFEST)
    rng = np.random.default_rng(RANDOM_SEED)

    # Hapus hasil Tahap 4 lama secara otomatis agar bersih
    if os.path.exists(FINAL_DATASET_DIR):
        shutil.rmtree(FINAL_DATASET_DIR)

    # Ambil daftar kelas penyakit unik langsung dari kolom 'disease_type'
    disease_classes = sorted(df_seg["disease_type"].dropna().unique().tolist())
    class_to_id = {cname: idx for idx, cname in enumerate(disease_classes)}

    # Buat struktur folder output per kelas penyakit
    for sp in ["train", "val", "test"]:
        for cname in disease_classes:
            os.makedirs(os.path.join(SINGLE_LEAF_DIR, sp, cname), exist_ok=True)
            os.makedirs(os.path.join(AUG_DATASET_DIR, sp, cname), exist_ok=True)

    final_records = []
    single_leaf_count = {"train": 0, "val": 0, "test": 0}
    final_count = {"train": 0, "val": 0, "test": 0}

    for _, row in df_seg.iterrows():
        std_id = row["standard_id"]
        sp = row["split"]
        class_name = str(row["disease_type"])
        class_id = class_to_id[class_name]

        seg_rgb = cv2.imread(row["best_segmented_rgb_path"])

        # Langkah A: Region Labeling (potong daun tunggal)
        leaves = extract_single_leaves(seg_rgb, row["json_path"])

        for leaf_idx, leaf_crop in leaves:
            # Langkah B: Normalisasi ukuran ke 100x100 piksel
            leaf_100 = cv2.resize(leaf_crop, TARGET_SIZE, interpolation=cv2.INTER_AREA)

            leaf_id = f"{std_id}_leaf{leaf_idx:02d}"
            single_path = os.path.join(SINGLE_LEAF_DIR, sp, class_name, f"{leaf_id}.png")
            cv2.imwrite(single_path, leaf_100)
            single_leaf_count[sp] += 1

            # One-hot encoding dinamis sesuai jumlah kelas penyakit
            one_hot = [1 if c == class_name else 0 for c in disease_classes]

            # Langkah C: Augmentasi Terkontrol (HANYA pada training set!)
            if sp == "train":
                aug_variants = augment_single_leaf_journal(leaf_100, rng)
            else:
                aug_variants = [("orig", leaf_100)]

            for aug_tag, aug_img in aug_variants:
                aug_fname = f"{leaf_id}_{aug_tag}.png"
                aug_fpath = os.path.join(AUG_DATASET_DIR, sp, class_name, aug_fname)
                cv2.imwrite(aug_fpath, aug_img)
                final_count[sp] += 1

                final_records.append({
                    "sample_id": f"{leaf_id}_{aug_tag}",
                    "parent_image_id": std_id,
                    "split": sp,
                    "class_id": class_id,
                    "class_name": class_name,
                    "one_hot_label": str(one_hot),
                    "augmentation": aug_tag,
                    "final_image_path": aug_fpath
                })

    df_final = pd.DataFrame(final_records)
    final_manifest_csv = os.path.join(FINAL_DATASET_DIR, "final_classification_manifest.csv")
    df_final.to_csv(final_manifest_csv, index=False)

    print("Jumlah Daun Tunggal Hasil Region Labeling (100x100):")
    print(f"  Train : {single_leaf_count['train']} daun")
    print(f"  Val   : {single_leaf_count['val']} daun")
    print(f"  Test  : {single_leaf_count['test']} daun")
    print("-" * 75)
    print("Jumlah Sampel Akhir Siap Latih (Setelah Augmentasi Khusus Train):")
    print(pd.crosstab(df_final["class_name"], df_final["split"], margins=True))
    print("-" * 75)
    print(f"Dataset siap latih tersimpan di : {AUG_DATASET_DIR}")
    print(f"Manifest akhir tersimpan di     : {final_manifest_csv}")
    print("=" * 75)


if __name__ == "__main__":
    run_region_labeling_and_augmentation()