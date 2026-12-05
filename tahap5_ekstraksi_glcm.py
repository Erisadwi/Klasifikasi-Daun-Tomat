from pathlib import Path
import time
import hashlib
import re
import csv
import gc

import cv2
import numpy as np
import pandas as pd
import joblib

from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern
)

from sklearn.preprocessing import StandardScaler

# ==============================================================================
# TAHAP 5: EKSTRAKSI FITUR GLCM DAN LBPH + FEATURE SCALING
#
# PERBAIKAN UTAMA:
# 1. Manifest dibaca dengan validasi kolom dan normalisasi path.
# 2. Ekstraksi disimpan bertahap (chunk), bukan menumpuk seluruh fitur di RAM.
# 3. File CSV disimpan dalam format gzip agar lebih hemat ruang.
# 4. Scaling dilakukan dua kali pembacaan data:
#       - Pass 1: partial_fit scaler hanya dari data training.
#       - Pass 2: transform train, validation, dan test per chunk.
# 5. Fungsi GLCM, LBP, LBPH, dan penggabungan fitur pada bagian 10–13
#    dipertahankan sesuai kode yang diberikan.
#
# CATATAN:
# StandardScaler.partial_fit menghasilkan statistik kumulatif yang setara
# dengan fitting bertahap pada seluruh data training (dengan pembobotan
# jumlah sampel), tanpa harus memuat seluruh data ke memori.
# ==============================================================================

# ==============================================================================
# 1. KONFIGURASI DIREKTORI
# ==============================================================================

BASE_DIR = Path("dataset_mc_unet")
EXP_DIR = BASE_DIR / "experiment_output"

STAGE3_MANIFEST = (
    EXP_DIR / "stage3_segmentation" / "manifest_stage3_segmented.csv"
)

STAGE4_DIR = EXP_DIR / "stage4_final_classification_dataset"
SINGLE_LEAF_DIR = STAGE4_DIR / "01_single_leaves_100x100"
AUGMENTED_DIR = STAGE4_DIR / "02_augmented_ready_for_training"
FINAL_MANIFEST = STAGE4_DIR / "final_classification_manifest.csv"

# ==============================================================================
# 2. DIREKTORI OUTPUT TAHAP 5
# ==============================================================================

OUTPUT_DIR = EXP_DIR / "stage5_feature_extraction"
RAW_DIR = OUTPUT_DIR / "raw_features"
SCALED_DIR = OUTPUT_DIR / "scaled_features"
SCALER_DIR = OUTPUT_DIR / "scalers"

# Menggunakan gzip untuk menghemat ruang penyimpanan.
RAW_CSV = OUTPUT_DIR / "fitur_glcm_lbph_semua_kombinasi.csv.gz"
SCALED_CSV = OUTPUT_DIR / "fitur_glcm_lbph_scaled_semua_kombinasi.csv.gz"
FAILED_CSV = OUTPUT_DIR / "laporan_sampel_gagal.csv"

# Banyak sampel yang ditampung sebelum ditulis ke disk.
# Jika RAM terbatas, turunkan menjadi 5 atau 10.
CHUNK_SIZE = 10

# Chunk saat membaca file CSV mentah untuk proses scaling.
SCALING_CHUNK_SIZE = 10

# ==============================================================================
# 3. PARAMETER EKSTRAKSI GLCM
# ==============================================================================

LEVELS = 256
DISTANCES = [1]

ANGLES = [
    0.0,
    np.pi / 4,
    np.pi / 2,
    3 * np.pi / 4
]

ANGLE_DEGREES = [0, 45, 90, 135]
TARGET_SIZE = (100, 100)

GLCM_PROPS = [
    "contrast",
    "ASM",
    "correlation",
    "dissimilarity",
    "energy",
    "homogeneity"
]

GLCM_STATISTICS = [
    "mean_i",
    "mean_j",
    "std_i",
    "std_j"
]

# ==============================================================================
# 4. PARAMETER LBP DAN LBPH
# ==============================================================================

LBP_POINTS = 8
LBP_RADIUS = 1
LBPH_GRID = 8
LBPH_BINS = 256

EXPECTED_LBPH_FEATURES = LBPH_GRID * LBPH_GRID * LBPH_BINS
EXPECTED_GLCM_FEATURES = 10
EXPECTED_TOTAL_FEATURES = (
    EXPECTED_GLCM_FEATURES + EXPECTED_LBPH_FEATURES
)

METADATA_COLUMNS = [
    "combo",
    "sample_id",
    "parent_image_id",
    "split",
    "class_name",
    "class_id",
    "augmentation",
    "file",
    "image_source"
]

# ==============================================================================
# 5. FUNGSI MEMBACA CITRA DENGAN AMAN
# ==============================================================================

def baca_citra_aman(img_path):
    path = Path(str(img_path))

    if not path.is_absolute():
        path = Path.cwd() / path

    if not path.is_file():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    try:
        data = np.fromfile(str(path), dtype=np.uint8)

        if data.size == 0:
            raise ValueError("File citra kosong.")

        img = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("OpenCV gagal membaca citra.")

        return img

    except Exception as e:
        raise ValueError(
            f"Gagal membaca citra {path}: {e}"
        ) from e


def normalisasi_path_manifest(value):
    """
    Menangani path relatif dari manifest.
    Path absolut dipakai apa adanya.
    Path relatif dicoba dari folder kerja saat ini terlebih dahulu,
    kemudian dari BASE_DIR.
    """
    if pd.isna(value) or not str(value).strip():
        return ""

    raw = str(value).strip().replace("\\", "/")
    path = Path(raw)

    if path.is_absolute():
        return str(path)

    kandidat_cwd = (Path.cwd() / path).resolve()
    if kandidat_cwd.exists():
        return str(kandidat_cwd)

    kandidat_base = (BASE_DIR / path).resolve()
    if kandidat_base.exists():
        return str(kandidat_base)

    # Pertahankan path relatif agar pesan error tetap informatif.
    return str(kandidat_cwd)


# ==============================================================================
# 6. FUNGSI AUGMENTASI ULANG DI MEMORI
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
    Gaussian noise menggunakan seed deterministik berdasarkan sample_id.
    """
    if aug_tag == "orig":
        return img_100.copy()

    elif aug_tag == "rot90":
        return cv2.rotate(img_100, cv2.ROTATE_90_CLOCKWISE)

    elif aug_tag == "rot180":
        return cv2.rotate(img_100, cv2.ROTATE_180)

    elif aug_tag == "hmirror":
        return cv2.flip(img_100, 1)

    elif aug_tag == "reversal":
        return cv2.flip(img_100, 0)

    elif aug_tag == "bright":
        leaf_fg = np.any(img_100 > 0, axis=2)
        bright = np.clip(
            img_100.astype(np.int16) + 25,
            0,
            255
        ).astype(np.uint8)
        bright[~leaf_fg] = 0
        return bright

    elif aug_tag == "dark":
        leaf_fg = np.any(img_100 > 0, axis=2)
        dark = np.clip(
            img_100.astype(np.int16) - 25,
            0,
            255
        ).astype(np.uint8)
        dark[~leaf_fg] = 0
        return dark

    elif aug_tag == "gnoise":
        leaf_fg = np.any(img_100 > 0, axis=2)

        seed_bytes = hashlib.sha256(
            str(sample_id).encode("utf-8")
        ).digest()[:8]

        seed = int.from_bytes(seed_bytes, byteorder="big")
        rng = np.random.default_rng(seed)

        noise = rng.normal(0, 10.0, img_100.shape)

        noisy_img = np.clip(
            img_100.astype(np.float32) + noise,
            0,
            255
        ).astype(np.uint8)

        noisy_img[~leaf_fg] = 0
        return noisy_img

    elif aug_tag == "gfilter3x3":
        kernel = get_journal_gaussian_kernel()
        return cv2.filter2D(img_100, -1, kernel)

    else:
        raise ValueError(
            f"Jenis augmentasi tidak dikenal: {aug_tag}"
        )


# ==============================================================================
# 7. MENGAMBIL GAMBAR SUMBER DARI SINGLE LEAVES
# ==============================================================================

def cari_gambar_sumber(row):
    sample_id = str(row["sample_id"])
    augmentation = str(row["augmentation"])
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
# 8. MEMBACA GAMBAR FINAL ATAU REKONSTRUKSI AUGMENTASI
# ==============================================================================

def muat_gambar_final(row):
    """
    Prioritas:
    1. Membaca gambar hasil augmentasi Tahap 4.
    2. Jika tidak ditemukan atau rusak, membaca single leaf.
    3. Membentuk kembali augmentasi di memori.
    """
    final_path = Path(str(row["final_image_path"]))

    if final_path.is_file():
        try:
            img = baca_citra_aman(final_path)

            if img.shape[:2] != (100, 100):
                img = cv2.resize(
                    img,
                    TARGET_SIZE,
                    interpolation=cv2.INTER_AREA
                )

            return img, "file_tahap4"

        except Exception:
            pass

    source_path = cari_gambar_sumber(row)
    img_source = baca_citra_aman(source_path)

    if img_source.shape[:2] != (100, 100):
        img_source = cv2.resize(
            img_source,
            TARGET_SIZE,
            interpolation=cv2.INTER_AREA
        )

    img_reconstructed = buat_augmentasi_memori(
        img_source,
        str(row["augmentation"]),
        str(row["sample_id"])
    )

    return img_reconstructed, "rekonstruksi_memori"


# ==============================================================================
# 9. MEMBACA MANIFEST TAHAP 3 DAN TAHAP 4
# ==============================================================================

def muat_manifest():
    print("\n[1] MEMBACA MANIFEST TAHAP 3 DAN TAHAP 4")

    if not STAGE3_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Manifest Tahap 3 tidak ditemukan:\n{STAGE3_MANIFEST.resolve()}"
        )

    if not FINAL_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Manifest Tahap 4 tidak ditemukan:\n{FINAL_MANIFEST.resolve()}"
        )

    # Membaca manifest dengan dtype string untuk menghindari ID berubah
    # menjadi angka atau kehilangan nol di depan.
    df_s3 = pd.read_csv(STAGE3_MANIFEST, dtype=str, low_memory=False)
    df_s4 = pd.read_csv(FINAL_MANIFEST, dtype=str, low_memory=False)

    required_s3 = ["standard_id", "best_combo_name"]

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

    df_s3 = df_s3.dropna(
        subset=["standard_id", "best_combo_name"]
    ).copy()

    combo_map = dict(
        zip(
            df_s3["standard_id"].astype(str).str.strip(),
            df_s3["best_combo_name"].astype(str).str.strip()
        )
    )

    df = df_s4.copy()

    for col in required_s4:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["parent_image_id"] = df["parent_image_id"].astype(str)

    df["combo"] = (
        df["parent_image_id"]
        .map(combo_map)
        .fillna("stage4_selected_combo")
    )

    df["split"] = df["split"].str.lower().str.strip()
    df["augmentation"] = df["augmentation"].replace("", "orig")

    df = df[df["split"].isin(["train", "val", "test"])].copy()

    df = df[
        (df["final_image_path"] != "")
        & (df["sample_id"] != "")
        & (df["class_name"] != "")
    ].copy()

    # Normalisasi path agar path relatif pada manifest tidak salah dibaca.
    df["final_image_path"] = df["final_image_path"].apply(
        normalisasi_path_manifest
    )

    df = df.drop_duplicates(
        subset=["sample_id"],
        keep="first"
    ).reset_index(drop=True)

    if df.empty:
        raise RuntimeError(
            "Manifest Tahap 4 tidak memiliki data valid."
        )

    print(f"Total sampel manifest: {len(df)}")
    print("\nDistribusi split:")
    print(df["split"].value_counts())
    print("\nDistribusi kelas:")
    print(df["class_name"].value_counts())
    print("\nDistribusi kombinasi:")
    print(df["combo"].value_counts())

    return df


# ==============================================================================
# 10. EKSTRAKSI FITUR GLCM
# ==============================================================================

def hitung_fitur_glcm(img):
    """
    GLCM berdasarkan subbab 3.3.1 Khan et al. (2024).

    Empat orientasi:
        0, 45, 90, 135 derajat.

    Matriks:
        Rata-rata empat orientasi.

    Sepuluh fitur:
        1. Contrast
        2. ASM
        3. Correlation
        4. Dissimilarity
        5. Energy
        6. Homogeneity
        7. Mean i
        8. Mean j
        9. Standard deviation i
        10. Standard deviation j

    Distance 1 adalah keputusan implementasi.
    """
    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    glcm_all = graycomatrix(
        gray,
        distances=DISTANCES,
        angles=ANGLES,
        levels=LEVELS,
        symmetric=True,
        normed=True
    )

    glcm_avg = np.mean(
        glcm_all,
        axis=3,
        keepdims=True
    )

    total_probability = glcm_avg.sum()

    if total_probability > 0:
        glcm_avg = glcm_avg / total_probability

    features = {}

    for prop in GLCM_PROPS:
        value = graycoprops(
            glcm_avg,
            prop
        )[0, 0]

        features[f"glcm_{prop}"] = float(value)

    P = glcm_avg[:, :, 0, 0]

    idx = np.arange(
        LEVELS,
        dtype=np.float64
    )

    px = np.sum(P, axis=1)
    py = np.sum(P, axis=0)

    mean_i = np.sum(idx * px)
    mean_j = np.sum(idx * py)

    variance_i = np.sum(((idx - mean_i) ** 2) * px)
    variance_j = np.sum(((idx - mean_j) ** 2) * py)

    std_i = np.sqrt(max(variance_i, 0.0))
    std_j = np.sqrt(max(variance_j, 0.0))

    features["glcm_mean_i"] = float(mean_i)
    features["glcm_mean_j"] = float(mean_j)
    features["glcm_std_i"] = float(std_i)
    features["glcm_std_j"] = float(std_j)

    for key in features:
        if not np.isfinite(features[key]):
            features[key] = 0.0

    if len(features) != EXPECTED_GLCM_FEATURES:
        raise ValueError(
            f"Jumlah fitur GLCM tidak sesuai: {len(features)}"
        )

    return features


# ==============================================================================
# 11. EKSTRAKSI LOCAL BINARY PATTERN (LBP)
# ==============================================================================

def hitung_lbp(img):
    """
    LBP berdasarkan subbab 3.3.2.

    Rumus:
    LBP(P,R) = SUM [2^l x S(I_l - I_c)]

    S(x) =
        1, jika x >= 0
        0, jika x < 0

    P = 8 tetangga.
    R = 1 sebagai keputusan implementasi.

    Hasil LBP:
        Nilai 0 sampai 255.
    """
    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    lbp = local_binary_pattern(
        gray,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method="default"
    )

    return lbp


# ==============================================================================
# 12. EKSTRAKSI LOCAL BINARY PATTERN HISTOGRAM (LBPH)
# ==============================================================================

def hitung_fitur_lbph(img):
    """
    LBPH berdasarkan subbab 3.3.3.

    Proses:
        1. Menghasilkan citra LBP.
        2. Membagi citra menjadi region.
        3. Menghitung frekuensi setiap nilai LBP.
        4. Menggunakan 256 bin histogram.
        5. Menggabungkan histogram seluruh region.

    Jumlah fitur:
        256 x 8 x 8 = 16.384 fitur.

    Histogram menggunakan frequency count,
    bukan normalisasi per region.
    """
    lbp = hitung_lbp(img)

    rows = np.array_split(
        np.arange(lbp.shape[0]),
        LBPH_GRID
    )

    cols = np.array_split(
        np.arange(lbp.shape[1]),
        LBPH_GRID
    )

    features = {}

    for row_idx, row_indices in enumerate(rows):
        for col_idx, col_indices in enumerate(cols):
            region = lbp[
                np.ix_(
                    row_indices,
                    col_indices
                )
            ]

            histogram, _ = np.histogram(
                region,
                bins=LBPH_BINS,
                range=(0, 256)
            )

            for bin_idx, value in enumerate(histogram):
                feature_name = (
                    f"lbph_r{row_idx}"
                    f"_c{col_idx}"
                    f"_bin{bin_idx}"
                )

                features[feature_name] = int(value)

    if len(features) != EXPECTED_LBPH_FEATURES:
        raise ValueError(
            f"Jumlah fitur LBPH tidak sesuai: {len(features)}"
        )

    return features


# ==============================================================================
# 13. PENGGABUNGAN FITUR GLCM DAN LBPH
# ==============================================================================

def hitung_semua_fitur(img):
    """
    Menggabungkan GLCM dan LBPH.

    GLCM:
        10 fitur.

    LBPH:
        16.384 fitur.

    TOTAL:
        16.394 fitur.
    """
    fitur_glcm = hitung_fitur_glcm(img)
    fitur_lbph = hitung_fitur_lbph(img)

    fitur_gabungan = {}
    fitur_gabungan.update(fitur_glcm)
    fitur_gabungan.update(fitur_lbph)

    if len(fitur_gabungan) != EXPECTED_TOTAL_FEATURES:
        raise ValueError(
            f"Total fitur tidak sesuai. "
            f"Ditemukan {len(fitur_gabungan)}, "
            f"seharusnya {EXPECTED_TOTAL_FEATURES}."
        )

    return fitur_gabungan


# ==============================================================================
# 14. NAMA KOLOM FITUR DAN EKSTRAKSI BERTAHAP
# ==============================================================================

def buat_daftar_kolom_fitur():
    kolom_glcm = [
        "glcm_contrast",
        "glcm_ASM",
        "glcm_correlation",
        "glcm_dissimilarity",
        "glcm_energy",
        "glcm_homogeneity",
        "glcm_mean_i",
        "glcm_mean_j",
        "glcm_std_i",
        "glcm_std_j"
    ]

    kolom_lbph = []

    for row_idx in range(LBPH_GRID):
        for col_idx in range(LBPH_GRID):
            for bin_idx in range(LBPH_BINS):
                kolom_lbph.append(
                    f"lbph_r{row_idx}_c{col_idx}_bin{bin_idx}"
                )

    kolom = kolom_glcm + kolom_lbph

    if len(kolom) != EXPECTED_TOTAL_FEATURES:
        raise ValueError("Daftar nama kolom fitur tidak sesuai.")

    return kolom


FEATURE_COLUMNS = buat_daftar_kolom_fitur()
ALL_COLUMNS = METADATA_COLUMNS + FEATURE_COLUMNS


def tulis_csv_bertahap(records, output_path, columns, append=False):
    """
    Menulis sekumpulan record ke CSV gzip.
    Mode append digunakan untuk menambahkan chunk berikutnya.
    """
    if not records:
        return

    df_chunk = pd.DataFrame(records, columns=columns)

    write_header = not append or not output_path.exists()

    df_chunk.to_csv(
        output_path,
        mode="a" if append else "w",
        index=False,
        header=write_header,
        compression="gzip"
    )


def ekstraksi_semua_fitur(df):
    print("\n[2] EKSTRAKSI FITUR GLCM DAN LBPH SECARA BERTAHAP")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Hapus hasil lama agar tidak tercampur dengan hasil proses baru.
    if RAW_CSV.exists():
        RAW_CSV.unlink()

    if FAILED_CSV.exists():
        FAILED_CSV.unlink()

    records = []
    failed_records = []

    total = len(df)
    berhasil = 0
    rekonstruksi = 0
    gagal = 0
    nomor = 0
    raw_written = False
    failed_written = False

    for row in df.itertuples(index=False):
        nomor += 1
        row_data = row._asdict()

        if nomor == 1 or nomor % 25 == 0 or nomor == total:
            print(f"Memproses {nomor}/{total} citra...")

        try:
            img, sumber = muat_gambar_final(row_data)
            fitur = hitung_semua_fitur(img)

            record = {
                "combo": row_data["combo"],
                "sample_id": row_data["sample_id"],
                "parent_image_id": row_data["parent_image_id"],
                "split": row_data["split"],
                "class_name": row_data["class_name"],
                "class_id": row_data["class_id"],
                "augmentation": row_data["augmentation"],
                "file": Path(
                    str(row_data["final_image_path"])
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
                "sample_id": row_data.get("sample_id", ""),
                "split": row_data.get("split", ""),
                "class_name": row_data.get("class_name", ""),
                "augmentation": row_data.get("augmentation", ""),
                "final_image_path": row_data.get("final_image_path", ""),
                "error": str(e)
            })

        # Simpan setiap CHUNK_SIZE sampel berhasil.
        if len(records) >= CHUNK_SIZE:
            tulis_csv_bertahap(
                records,
                RAW_CSV,
                ALL_COLUMNS,
                append=raw_written
            )
            raw_written = True
            records.clear()
            gc.collect()

        if len(failed_records) >= CHUNK_SIZE:
            failed_df = pd.DataFrame(failed_records)
            failed_df.to_csv(
                FAILED_CSV,
                mode="a" if failed_written else "w",
                index=False,
                header=not failed_written
            )
            failed_written = True
            failed_records.clear()

    # Simpan sisa record terakhir.
    if records:
        tulis_csv_bertahap(
            records,
            RAW_CSV,
            ALL_COLUMNS,
            append=raw_written
        )
        raw_written = True
        records.clear()

    if failed_records:
        failed_df = pd.DataFrame(failed_records)
        failed_df.to_csv(
            FAILED_CSV,
            mode="a" if failed_written else "w",
            index=False,
            header=not failed_written
        )
        failed_written = True
        failed_records.clear()

    if not raw_written:
        raise RuntimeError(
            "Tidak ada gambar yang berhasil diekstraksi."
        )

    print("\nHASIL EKSTRAKSI:")
    print(f"Total sampel        : {total}")
    print(f"Berhasil            : {berhasil}")
    print(f"Rekonstruksi memori : {rekonstruksi}")
    print(f"Gagal               : {gagal}")
    print(f"Jumlah fitur GLCM   : {EXPECTED_GLCM_FEATURES}")
    print(f"Jumlah fitur LBPH   : {EXPECTED_LBPH_FEATURES}")
    print(f"Total fitur         : {EXPECTED_TOTAL_FEATURES}")
    print(f"Fitur mentah        : {RAW_CSV}")
    print(f"Laporan gagal       : {FAILED_CSV}")

    return {
        "total": total,
        "berhasil": berhasil,
        "rekonstruksi": rekonstruksi,
        "gagal": gagal,
        "raw_csv": RAW_CSV
    }


# ==============================================================================
# 15. FEATURE SCALING STANDARD SCALER SECARA BERTAHAP
# ==============================================================================

def nama_aman_combo(combo):
    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(combo)
    )


def lakukan_feature_scaling():
    print("\n[3] FEATURE SCALING STANDARD SCALER SECARA BERTAHAP")

    SCALED_DIR.mkdir(parents=True, exist_ok=True)
    SCALER_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_CSV.is_file():
        raise FileNotFoundError(
            f"File fitur mentah tidak ditemukan: {RAW_CSV}"
        )

    if SCALED_CSV.exists():
        SCALED_CSV.unlink()

    # Ambil daftar kombinasi tanpa memuat seluruh kolom fitur.
    combo_df = pd.read_csv(
        RAW_CSV,
        usecols=["combo"],
        compression="gzip",
        dtype={"combo": str}
    )

    combinations = sorted(
        combo_df["combo"].dropna().unique().tolist()
    )

    del combo_df
    gc.collect()

    if not combinations:
        raise RuntimeError("Tidak ditemukan kombinasi untuk scaling.")

    total_scaled = 0
    combined_written = False

    for combo in combinations:
        print("\n" + "=" * 70)
        print(f"KOMBINASI: {combo}")
        print("=" * 70)

        scaler = StandardScaler()
        train_count = 0
        val_count = 0
        test_count = 0

        # --------------------------------------------------
        # PASS 1: FIT SCALER HANYA DENGAN DATA TRAINING
        # --------------------------------------------------
        print("[PASS 1] Menghitung statistik scaler dari training...")

        for chunk in pd.read_csv(
            RAW_CSV,
            compression="gzip",
            chunksize=SCALING_CHUNK_SIZE,
            low_memory=False
        ):
            subset = chunk[
                (chunk["combo"] == combo)
                & (chunk["split"] == "train")
            ]

            if subset.empty:
                continue

            X_train_chunk = subset[FEATURE_COLUMNS].to_numpy(
                dtype=np.float64,
                copy=True
            )

            # partial_fit memungkinkan fitting bertahap.
            scaler.partial_fit(X_train_chunk)
            train_count += len(subset)

            del X_train_chunk, subset, chunk
            gc.collect()

        if train_count == 0:
            print("[SKIP] Tidak tersedia data training.")
            continue

        # --------------------------------------------------
        # SIMPAN SCALER
        # --------------------------------------------------
        safe_combo = nama_aman_combo(combo)
        scaler_path = (
            SCALER_DIR
            / f"standard_scaler_{safe_combo}.joblib"
        )

        joblib.dump(scaler, scaler_path)

        # --------------------------------------------------
        # PASS 2: TRANSFORM SELURUH SPLIT PER CHUNK
        # --------------------------------------------------
        print("[PASS 2] Transform train, validation, dan test...")

        combo_scaled_path = (
            SCALED_DIR
            / f"scaled_{safe_combo}.csv.gz"
        )

        if combo_scaled_path.exists():
            combo_scaled_path.unlink()

        combo_written = False

        for chunk in pd.read_csv(
            RAW_CSV,
            compression="gzip",
            chunksize=SCALING_CHUNK_SIZE,
            low_memory=False
        ):
            subset = chunk[chunk["combo"] == combo].copy()

            if subset.empty:
                continue

            split_values = subset["split"].astype(str)

            # Transform dilakukan pada seluruh baris kombinasi.
            # Scaler sebelumnya hanya di-fit menggunakan train.
            X = subset[FEATURE_COLUMNS].to_numpy(
                dtype=np.float64,
                copy=True
            )

            X_scaled = scaler.transform(X)

            df_metadata = subset[METADATA_COLUMNS].reset_index(drop=True)

            df_scaled_features = pd.DataFrame(
                X_scaled,
                columns=FEATURE_COLUMNS
            )

            df_result = pd.concat(
                [df_metadata, df_scaled_features],
                axis=1
            )

            # Hitung jumlah masing-masing split.
            val_count += int((split_values == "val").sum())
            test_count += int((split_values == "test").sum())

            df_result.to_csv(
                combo_scaled_path,
                mode="a" if combo_written else "w",
                index=False,
                header=not combo_written,
                compression="gzip"
            )

            df_result.to_csv(
                SCALED_CSV,
                mode="a" if combined_written else "w",
                index=False,
                header=not combined_written,
                compression="gzip"
            )

            combo_written = True
            combined_written = True
            total_scaled += len(df_result)

            del (
                chunk,
                subset,
                X,
                X_scaled,
                df_metadata,
                df_scaled_features,
                df_result
            )
            gc.collect()

        print(f"Training   : {train_count}")
        print(f"Validation : {val_count}")
        print(f"Testing    : {test_count}")
        print("Scaler     : StandardScaler")
        print("Fit        : Training saja (partial_fit)")
        print("Transform  : Train, Validation, dan Testing")
        print(f"Scaler     : {scaler_path}")
        print(f"Output     : {combo_scaled_path}")

        del scaler
        gc.collect()

    if not combined_written:
        raise RuntimeError(
            "Tidak ada kombinasi yang berhasil di-scaling."
        )

    print("\nHASIL FEATURE SCALING:")
    print(f"Total data scaled : {total_scaled}")
    print(f"Jumlah fitur      : {EXPECTED_TOTAL_FEATURES}")
    print(f"File output       : {SCALED_CSV}")

    return {
        "total_scaled": total_scaled,
        "scaled_csv": SCALED_CSV,
        "combinations": combinations
    }


# ==============================================================================
# 16. PROGRAM UTAMA
# ==============================================================================

def main():
    start_time = time.perf_counter()

    print("=" * 75)
    print("TAHAP 5: EKSTRAKSI FITUR GLCM DAN LBPH")
    print("ACUAN: KHAN ET AL. (2024)")
    print("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SCALED_DIR.mkdir(parents=True, exist_ok=True)
    SCALER_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Membaca manifest.
    df_manifest = muat_manifest()

    # 2. Ekstraksi dan simpan fitur mentah bertahap.
    hasil_ekstraksi = ekstraksi_semua_fitur(df_manifest)

    # Manifest dapat dilepas dari RAM sebelum scaling.
    total_manifest = len(df_manifest)
    del df_manifest
    gc.collect()

    # 3. Scaling dari file mentah secara bertahap.
    hasil_scaling = lakukan_feature_scaling()

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 75)
    print("TAHAP 5 SELESAI")
    print("=" * 75)

    print(f"Total data manifest : {total_manifest}")
    print(f"Berhasil diekstraksi: {hasil_ekstraksi['berhasil']}")
    print(f"Berhasil di-scaling : {hasil_scaling['total_scaled']}")
    print(f"Jumlah fitur GLCM   : {EXPECTED_GLCM_FEATURES}")
    print(f"Jumlah fitur LBPH   : {EXPECTED_LBPH_FEATURES}")
    print(f"Jumlah seluruh fitur: {EXPECTED_TOTAL_FEATURES}")
    print(f"Jumlah kombinasi    : {len(hasil_scaling['combinations'])}")
    print(f"Waktu proses        : {elapsed:.2f} detik")

    print("\n" + "-" * 75)
    print("LOKASI OUTPUT:")
    print(f"Folder utama : {OUTPUT_DIR.resolve()}")
    print(f"Fitur mentah : {RAW_CSV.resolve()}")
    print(f"Fitur scaled : {SCALED_CSV.resolve()}")
    print(f"Scaler       : {SCALER_DIR.resolve()}")
    print(f"Laporan gagal: {FAILED_CSV.resolve()}")
    print("=" * 75)


# ==============================================================================
# EKSEKUSI PROGRAM
# ==============================================================================

if __name__ == "__main__":
    main()

