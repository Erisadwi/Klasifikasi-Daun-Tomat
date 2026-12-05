
from pathlib import Path
import time
import os
import hashlib
import re

import cv2
import numpy as np
import pandas as pd
import joblib

from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler


# ==============================================================================
# TAHAP 5: EKSTRAKSI FITUR GLCM DAN FEATURE SCALING
# Acuan fitur: Nababan et al. (2025)
#
# INPUT:
#   Tahap 3 : manifest_stage3_segmented.csv
#   Tahap 4 : final_classification_manifest.csv
#   Tahap 4 : 01_single_leaves_100x100
#   Tahap 4 : 02_augmented_ready_for_training
#
# OUTPUT:
#   experiment_output/stage5_feature_extraction
#
# CATATAN:
#   Tidak mengubah dataset Tahap 2, 3, dan 4.
#   Augmentasi yang hilang direkonstruksi di memori.
# ==============================================================================


# ==============================================================================
# 1. KONFIGURASI DIREKTORI
# ==============================================================================

BASE_DIR = Path("dataset_mc_unet")

EXP_DIR = BASE_DIR / "experiment_output"

# Manifest Tahap 3
STAGE3_MANIFEST = (
    EXP_DIR
    / "stage3_segmentation"
    / "manifest_stage3_segmented.csv"
)

# Direktori Tahap 4
STAGE4_DIR = (
    EXP_DIR
    / "stage4_final_classification_dataset"
)

# Folder gambar daun tunggal
SINGLE_LEAF_DIR = (
    STAGE4_DIR
    / "01_single_leaves_100x100"
)

# Folder hasil augmentasi
AUGMENTED_DIR = (
    STAGE4_DIR
    / "02_augmented_ready_for_training"
)

# Manifest Tahap 4
FINAL_MANIFEST = (
    STAGE4_DIR
    / "final_classification_manifest.csv"
)


# ==============================================================================
# 2. DIREKTORI OUTPUT TAHAP 5
# ==============================================================================

OUTPUT_DIR = (
    EXP_DIR
    / "stage5_feature_extraction"
)

RAW_DIR = OUTPUT_DIR / "raw_features"

SCALED_DIR = OUTPUT_DIR / "scaled_features"

SCALER_DIR = OUTPUT_DIR / "scalers"


RAW_CSV = (
    OUTPUT_DIR
    / "fitur_glcm_semua_kombinasi.csv"
)

SCALED_CSV = (
    OUTPUT_DIR
    / "fitur_glcm_scaled_semua_kombinasi.csv"
)

FAILED_CSV = (
    OUTPUT_DIR
    / "laporan_sampel_gagal.csv"
)


# ==============================================================================
# 3. PARAMETER EKSTRAKSI GLCM
# ==============================================================================

LEVELS = 256

DISTANCES = [1, 2, 3]

ANGLES = [
    0.0,
    np.pi / 4,
    np.pi / 2,
    3 * np.pi / 4
]

ANGLE_DEGREES = [0, 45, 90, 135]

TARGET_SIZE = (100, 100)


# Delapan fitur GLCM
GLCM_PROPS = [
    "contrast",
    "ASM",
    "energy",
    "correlation",
    "homogeneity",
    "dissimilarity"
]


# Dua fitur tambahan
EXTRA_PROPS = [
    "entropy",
    "autocorrelation"
]


# Grid untuk autocorrelation
IDX_GRID = np.arange(
    LEVELS,
    dtype=np.float64
)

I_MAT, J_MAT = np.meshgrid(
    IDX_GRID,
    IDX_GRID,
    indexing="ij"
)


# ==============================================================================
# 4. FUNGSI MEMBACA CITRA DENGAN AMAN
# ==============================================================================

def baca_citra_aman(img_path):

    path = Path(str(img_path))

    if not path.is_absolute():
        path = Path.cwd() / path

    if not path.is_file():
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}"
        )

    try:

        data = np.fromfile(
            str(path),
            dtype=np.uint8
        )

        if data.size == 0:
            raise ValueError("File citra kosong.")

        img = cv2.imdecode(
            data,
            cv2.IMREAD_COLOR
        )

        if img is None:
            raise ValueError(
                "OpenCV gagal membaca citra."
            )

        return img

    except Exception as e:

        raise ValueError(
            f"Gagal membaca citra {path}: {e}"
        ) from e


# ==============================================================================
# 5. FUNGSI AUGMENTASI ULANG DI MEMORI
# ==============================================================================

def get_journal_gaussian_kernel():

    return np.array(
        [
            [0.0947416, 0.1183180, 0.0947416],
            [0.1183180, 0.1477610, 0.1183180],
            [0.0947416, 0.1183180, 0.0947416]
        ],
        dtype=np.float32
    )


def buat_augmentasi_memori(img_100, aug_tag, sample_id):

    """
    Membentuk kembali variasi augmentasi Tahap 4
    tanpa menyimpan atau mengubah file Tahap 4.

    Gaussian noise menggunakan seed deterministik
    berdasarkan sample_id.
    """

    if aug_tag == "orig":

        return img_100.copy()

    elif aug_tag == "rot90":

        return cv2.rotate(
            img_100,
            cv2.ROTATE_90_CLOCKWISE
        )

    elif aug_tag == "rot180":

        return cv2.rotate(
            img_100,
            cv2.ROTATE_180
        )

    elif aug_tag == "hmirror":

        return cv2.flip(
            img_100,
            1
        )

    elif aug_tag == "reversal":

        return cv2.flip(
            img_100,
            0
        )

    elif aug_tag == "bright":

        leaf_fg = np.any(
            img_100 > 0,
            axis=2
        )

        bright = np.clip(
            img_100.astype(np.int16) + 25,
            0,
            255
        ).astype(np.uint8)

        bright[~leaf_fg] = 0

        return bright

    elif aug_tag == "dark":

        leaf_fg = np.any(
            img_100 > 0,
            axis=2
        )

        dark = np.clip(
            img_100.astype(np.int16) - 25,
            0,
            255
        ).astype(np.uint8)

        dark[~leaf_fg] = 0

        return dark

    elif aug_tag == "gnoise":

        leaf_fg = np.any(
            img_100 > 0,
            axis=2
        )

        # Seed deterministik berdasarkan sample_id
        seed_bytes = hashlib.sha256(
            str(sample_id).encode("utf-8")
        ).digest()[:8]

        seed = int.from_bytes(
            seed_bytes,
            byteorder="big"
        )

        rng = np.random.default_rng(seed)

        noise = rng.normal(
            0,
            10.0,
            img_100.shape
        )

        noisy_img = np.clip(
            img_100.astype(np.float32) + noise,
            0,
            255
        ).astype(np.uint8)

        noisy_img[~leaf_fg] = 0

        return noisy_img

    elif aug_tag == "gfilter3x3":

        kernel = get_journal_gaussian_kernel()

        return cv2.filter2D(
            img_100,
            -1,
            kernel
        )

    else:

        raise ValueError(
            f"Jenis augmentasi tidak dikenal: {aug_tag}"
        )


# ==============================================================================
# 6. MENGAMBIL GAMBAR SUMBER DARI SINGLE LEAVES
# ==============================================================================

def cari_gambar_sumber(row):

    """
    Mengambil gambar asli dari folder:
    01_single_leaves_100x100/<split>/<class_name>/

    Contoh:
    train_0013_Bacterial_Spot_..._leaf01_bright

    Menjadi:
    train_0013_Bacterial_Spot_..._leaf01.png
    """

    sample_id = str(row["sample_id"])

    augmentation = str(
        row["augmentation"]
    )

    split = str(row["split"])

    class_name = str(row["class_name"])

    suffix = "_" + augmentation

    if not sample_id.endswith(suffix):

        raise ValueError(
            f"Format sample_id tidak sesuai: {sample_id}"
        )

    leaf_id = sample_id[:-len(suffix)]

    source_path = (
        SINGLE_LEAF_DIR
        / split
        / class_name
        / f"{leaf_id}.png"
    )

    if not source_path.is_file():

        raise FileNotFoundError(
            f"Gambar sumber tidak ditemukan: {source_path}"
        )

    return source_path


# ==============================================================================
# 7. MEMBACA GAMBAR FINAL ATAU REKONSTRUKSI AUGMENTASI
# ==============================================================================

def muat_gambar_final(row):

    """
    Prioritas:
    1. Membaca gambar hasil augmentasi Tahap 4.
    2. Jika tidak ditemukan atau rusak, membaca single leaf.
    3. Membentuk kembali augmentasi di memori.
    """

    final_path = Path(
        str(row["final_image_path"])
    )

    if not final_path.is_absolute():

        final_path = Path.cwd() / final_path

    # --------------------------------------------------
    # A. Mencoba membaca gambar hasil Tahap 4
    # --------------------------------------------------

    if final_path.is_file():

        try:

            img = baca_citra_aman(
                final_path
            )

            if img.shape[:2] != (100, 100):

                img = cv2.resize(
                    img,
                    TARGET_SIZE,
                    interpolation=cv2.INTER_AREA
                )

            return img, "file_tahap4"

        except Exception:

            pass

    # --------------------------------------------------
    # B. Jika tidak ada, gunakan gambar single leaf
    # --------------------------------------------------

    source_path = cari_gambar_sumber(
        row
    )

    img_source = baca_citra_aman(
        source_path
    )

    if img_source.shape[:2] != (100, 100):

        img_source = cv2.resize(
            img_source,
            TARGET_SIZE,
            interpolation=cv2.INTER_AREA
        )

    # --------------------------------------------------
    # C. Rekonstruksi augmentasi di memori
    # --------------------------------------------------

    img_reconstructed = buat_augmentasi_memori(
        img_source,
        str(row["augmentation"]),
        str(row["sample_id"])
    )

    return img_reconstructed, "rekonstruksi_memori"


# ==============================================================================
# 8. MEMBACA MANIFEST TAHAP 3 DAN TAHAP 4
# ==============================================================================

def muat_manifest():

    print("\n[1] MEMBACA MANIFEST TAHAP 3 DAN TAHAP 4")

    if not STAGE3_MANIFEST.is_file():

        raise FileNotFoundError(
            f"Manifest Tahap 3 tidak ditemukan:\n"
            f"{STAGE3_MANIFEST}"
        )

    if not FINAL_MANIFEST.is_file():

        raise FileNotFoundError(
            f"Manifest Tahap 4 tidak ditemukan:\n"
            f"{FINAL_MANIFEST}"
        )

    df_s3 = pd.read_csv(
        STAGE3_MANIFEST
    )

    df_s4 = pd.read_csv(
        FINAL_MANIFEST
    )

    # Kolom wajib Tahap 3
    required_s3 = [
        "standard_id",
        "best_combo_name"
    ]

    # Kolom wajib Tahap 4
    required_s4 = [
        "sample_id",
        "parent_image_id",
        "split",
        "class_id",
        "class_name",
        "augmentation",
        "final_image_path"
    ]

    for col in required_s3:

        if col not in df_s3.columns:

            raise KeyError(
                f"Kolom {col} tidak ditemukan di manifest Tahap 3."
            )

    for col in required_s4:

        if col not in df_s4.columns:

            raise KeyError(
                f"Kolom {col} tidak ditemukan di manifest Tahap 4."
            )

    # --------------------------------------------------
    # Menghubungkan kombinasi terbaik Tahap 3
    # --------------------------------------------------

    combo_map = dict(
        zip(
            df_s3["standard_id"].astype(str),
            df_s3["best_combo_name"].astype(str)
        )
    )

    df = df_s4.copy()

    df["parent_image_id"] = (
        df["parent_image_id"].astype(str)
    )

    df["combo"] = (
        df["parent_image_id"]
        .map(combo_map)
        .fillna("stage4_selected_combo")
    )

    # Normalisasi split
    df["split"] = (
        df["split"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # Normalisasi augmentation
    df["augmentation"] = (
        df["augmentation"]
        .fillna("orig")
        .astype(str)
        .str.strip()
    )

    # Mengambil data yang valid
    df = df[
        df["split"].isin(
            ["train", "val", "test"]
        )
    ].copy()

    df = df[
        df["final_image_path"].notna()
        & df["sample_id"].notna()
    ].copy()

    df = df.reset_index(drop=True)

    if df.empty:

        raise RuntimeError(
            "Manifest Tahap 4 tidak memiliki data yang valid."
        )

    print(
        f"Total sampel manifest : {len(df)}"
    )

    print("\nDistribusi split:")

    print(
        df["split"].value_counts()
    )

    print("\nDistribusi kelas:")

    print(
        df["class_name"].value_counts()
    )

    print("\nDistribusi kombinasi:")

    print(
        df["combo"].value_counts()
    )

    return df


# ==============================================================================
# 9. EKSTRAKSI 8 FITUR GLCM (TOTAL 96 FITUR)
# ==============================================================================

def hitung_fitur_glcm(img):

    """
    Ekstraksi 8 fitur GLCM:

    1. Contrast
    2. ASM
    3. Energy
    4. Correlation
    5. Homogeneity
    6. Dissimilarity
    7. Entropy
    8. Autocorrelation

    Parameter:
    Distance = 1, 2, 3
    Angle = 0, 45, 90, 135 derajat

    Total = 8 x 3 x 4 = 96 fitur.
    """

    # Konversi citra ke grayscale
    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    # GLCM
    glcm = graycomatrix(
        gray,
        distances=DISTANCES,
        angles=ANGLES,
        levels=LEVELS,
        symmetric=True,
        normed=True
    )

    features = {}

    # --------------------------------------------------
    # A. ENAM FITUR GLCM STANDAR
    # --------------------------------------------------

    for prop in GLCM_PROPS:

        values = graycoprops(
            glcm,
            prop
        )

        for d_idx, distance in enumerate(DISTANCES):

            for a_idx, angle in enumerate(ANGLE_DEGREES):

                feature_name = (
                    f"glcm_{prop}"
                    f"_d{distance}"
                    f"_a{angle}"
                )

                features[feature_name] = float(
                    values[d_idx, a_idx]
                )

    # --------------------------------------------------
    # B. ENTROPY DAN AUTOCORRELATION
    # --------------------------------------------------

    for d_idx, distance in enumerate(DISTANCES):

        for a_idx, angle in enumerate(ANGLE_DEGREES):

            P = glcm[:, :, d_idx, a_idx]

            # Entropy
            mask = P > 0

            entropy = -np.sum(
                P[mask] * np.log(P[mask])
            )

            # Autocorrelation
            autocorrelation = np.sum(
                I_MAT * J_MAT * P
            )

            features[
                f"glcm_entropy_d{distance}_a{angle}"
            ] = float(entropy)

            features[
                f"glcm_autocorrelation_d{distance}_a{angle}"
            ] = float(autocorrelation)

    # Memastikan tidak ada NaN atau Infinity
    for key in features:

        if not np.isfinite(features[key]):

            features[key] = 0.0

    return features


# ==============================================================================
# 10. EKSTRAKSI FITUR SELURUH DATA
# ==============================================================================

def ekstraksi_semua_fitur(df):

    print("\n[2] EKSTRAKSI FITUR GLCM")

    records = []
    failed_records = []

    total = len(df)

    berhasil = 0
    rekonstruksi = 0
    gagal = 0

    for idx, row in df.iterrows():

        nomor = idx + 1

        if (
            nomor == 1
            or nomor % 100 == 0
            or nomor == total
        ):

            print(
                f"Memproses {nomor}/{total} citra..."
            )

        try:

            # Membaca gambar atau rekonstruksi augmentasi
            img, sumber = muat_gambar_final(
                row
            )

            # Ekstraksi 96 fitur GLCM
            fitur = hitung_fitur_glcm(
                img
            )

            record = {

                "combo": row["combo"],

                "sample_id": row["sample_id"],

                "parent_image_id": row["parent_image_id"],

                "split": row["split"],

                "class_name": row["class_name"],

                "class_id": row["class_id"],

                "augmentation": row["augmentation"],

                "file": Path(
                    str(row["final_image_path"])
                ).name,

                "image_source": sumber

            }

            record.update(fitur)

            records.append(record)

            berhasil += 1

            if sumber == "rekonstruksi_memori":

                rekonstruksi += 1

        except Exception as e:

            gagal += 1

            failed_records.append({

                "sample_id": row["sample_id"],

                "split": row["split"],

                "class_name": row["class_name"],

                "augmentation": row["augmentation"],

                "final_image_path": row["final_image_path"],

                "error": str(e)

            })

            print(
                f"\n[ERROR] {row['sample_id']}: {e}"
            )

    if not records:

        raise RuntimeError(
            "Tidak ada gambar yang berhasil diekstraksi."
        )

    df_features = pd.DataFrame(
        records
    )

    # Mengambil kolom fitur
    feature_cols = [
        col for col in df_features.columns
        if col.startswith("glcm_")
    ]

    if len(feature_cols) != 96:

        raise ValueError(
            f"Jumlah fitur salah: {len(feature_cols)}. "
            "Seharusnya 96 fitur."
        )

    # Menyimpan fitur mentah
    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df_features.to_csv(
        RAW_CSV,
        index=False
    )

    # Menyimpan laporan kegagalan
    pd.DataFrame(
        failed_records
    ).to_csv(
        FAILED_CSV,
        index=False
    )

    print("\nHASIL EKSTRAKSI:")

    print(f"Total sampel       : {total}")

    print(f"Berhasil           : {berhasil}")

    print(f"Rekonstruksi memori: {rekonstruksi}")

    print(f"Gagal              : {gagal}")

    print(f"Jumlah fitur       : {len(feature_cols)}")

    print(f"Fitur mentah       : {RAW_CSV}")

    print(f"Laporan gagal      : {FAILED_CSV}")

    return df_features


# ==============================================================================
# 11. FEATURE SCALING MENGGUNAKAN STANDARD SCALER
# ==============================================================================

def lakukan_feature_scaling(df_features):

    print("\n[3] FEATURE SCALING")

    SCALED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SCALER_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_cols = [
        col for col in df_features.columns
        if col.startswith("glcm_")
    ]

    hasil_scaled = []

    combinations = sorted(
        df_features["combo"].dropna().unique()
    )

    for combo in combinations:

        print("\n" + "=" * 70)

        print(f"KOMBINASI: {combo}")

        print("=" * 70)

        df_combo = df_features[
            df_features["combo"] == combo
        ].copy()

        df_combo = df_combo.reset_index(
            drop=True
        )

        # Pisahkan berdasarkan split
        train_mask = (
            df_combo["split"] == "train"
        )

        val_mask = (
            df_combo["split"] == "val"
        )

        test_mask = (
            df_combo["split"] == "test"
        )

        if train_mask.sum() == 0:

            print(
                "[SKIP] Tidak tersedia data training."
            )

            continue

        # --------------------------------------------------
        # StandardScaler
        # --------------------------------------------------

        scaler = StandardScaler()

        # FIT DAN TRANSFORM HANYA TRAINING
        X_train = scaler.fit_transform(
            df_combo.loc[
                train_mask,
                feature_cols
            ]
        )

        # VALIDATION: TRANSFORM SAJA
        X_val = np.empty(
            (0, len(feature_cols))
        )

        if val_mask.any():

            X_val = scaler.transform(
                df_combo.loc[
                    val_mask,
                    feature_cols
                ]
            )

        # TESTING: TRANSFORM SAJA
        X_test = np.empty(
            (0, len(feature_cols))
        )

        if test_mask.any():

            X_test = scaler.transform(
                df_combo.loc[
                    test_mask,
                    feature_cols
                ]
            )

        # --------------------------------------------------
        # Menggabungkan kembali hasil scaling
        # --------------------------------------------------

        X_scaled = np.zeros(
            (len(df_combo), len(feature_cols)),
            dtype=np.float64
        )

        X_scaled[
            train_mask.to_numpy()
        ] = X_train

        if val_mask.any():

            X_scaled[
                val_mask.to_numpy()
            ] = X_val

        if test_mask.any():

            X_scaled[
                test_mask.to_numpy()
            ] = X_test

        df_result = df_combo.drop(
            columns=feature_cols
        ).copy()

        df_scaled_features = pd.DataFrame(
            X_scaled,
            columns=feature_cols
        )

        df_result = pd.concat(
            [
                df_result,
                df_scaled_features
            ],
            axis=1
        )

        # --------------------------------------------------
        # Menyimpan scaler
        # --------------------------------------------------

        safe_combo = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            str(combo)
        )

        scaler_path = (
            SCALER_DIR
            / f"standard_scaler_{safe_combo}.joblib"
        )

        joblib.dump(
            scaler,
            scaler_path
        )

        # --------------------------------------------------
        # Menyimpan hasil scaling per kombinasi
        # --------------------------------------------------

        scaled_path = (
            SCALED_DIR
            / f"scaled_{safe_combo}.csv"
        )

        df_result.to_csv(
            scaled_path,
            index=False
        )

        hasil_scaled.append(
            df_result
        )

        print(
            f"Training   : {train_mask.sum()}"
        )

        print(
            f"Validation : {val_mask.sum()}"
        )

        print(
            f"Testing    : {test_mask.sum()}"
        )

        print(
            "Scaler     : StandardScaler"
        )

        print(
            "Fit        : Training saja"
        )

        print(
            "Transform  : Validation dan Testing"
        )

        print(
            f"Scaler     : {scaler_path}"
        )

    if not hasil_scaled:

        raise RuntimeError(
            "Tidak ada kombinasi yang berhasil di-scaling."
        )

    # Menggabungkan seluruh hasil scaling
    df_all_scaled = pd.concat(
        hasil_scaled,
        ignore_index=True
    )

    df_all_scaled.to_csv(
        SCALED_CSV,
        index=False
    )

    return df_all_scaled


# ==============================================================================
# 12. PROGRAM UTAMA
# ==============================================================================

def main():

    start_time = time.perf_counter()

    print("=" * 75)

    print(
        "TAHAP 5: EKSTRAKSI FITUR GLCM DAN FEATURE SCALING"
    )

    print(
        "ACUAN FITUR: NABABAN ET AL. (2025)"
    )

    print("=" * 75)

    # Membuat direktori output
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SCALED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SCALER_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Membaca manifest
    df_manifest = muat_manifest()

    # 2. Ekstraksi fitur GLCM
    df_raw = ekstraksi_semua_fitur(
        df_manifest
    )

    # 3. Feature Scaling
    df_scaled = lakukan_feature_scaling(
        df_raw
    )

    elapsed = time.perf_counter() - start_time

    # --------------------------------------------------
    # RINGKASAN
    # --------------------------------------------------

    print("\n" + "=" * 75)

    print(
        "TAHAP 5 SELESAI"
    )

    print("=" * 75)

    print(
        f"Total data manifest : {len(df_manifest)}"
    )

    print(
        f"Berhasil diekstraksi: {len(df_raw)}"
    )

    print(
        f"Berhasil di-scaling: {len(df_scaled)}"
    )

    print(
        "Jumlah fitur GLCM  : 96"
    )

    print(
        f"Jumlah kombinasi   : {df_scaled['combo'].nunique()}"
    )

    print(
        f"Waktu proses       : {elapsed:.2f} detik"
    )

    print("-" * 75)

    print(
        "LOKASI OUTPUT:"
    )

    print(
        f"Folder utama : {OUTPUT_DIR}"
    )

    print(
        f"Fitur mentah : {RAW_CSV}"
    )

    print(
        f"Fitur scaled : {SCALED_CSV}"
    )

    print(
        f"Scaler       : {SCALER_DIR}"
    )

    print(
        f"Laporan gagal: {FAILED_CSV}"
    )
    
    print("=" * 75)


if __name__ == "__main__":

    main()
