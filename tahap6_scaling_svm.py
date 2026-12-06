from pathlib import Path
import time
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_score
)


# ==============================================================================
# TAHAP 6: KLASIFIKASI SVM
# ACUAN METODE: KHAN ET AL. (2024)
#
# INPUT:
#   Tahap 5:
#   fitur_glcm_lbph_scaled_semua_kombinasi.csv.gz
#
# FITUR:
#   GLCM = 10 fitur
#   LBPH = 16.384 fitur
#   TOTAL = 16.394 fitur
#
# METODE:
#   - Menggunakan hasil StandardScaler dari Tahap 5.
#   - Tidak melakukan scaling ulang.
#   - Membandingkan empat kernel SVM:
#       1. Linear
#       2. Quadratic
#       3. Gaussian / RBF
#       4. Cubic
#   - Menggunakan 10-fold Stratified Group Cross-Validation.
#   - Group menggunakan parent_image_id untuk mencegah
#     variasi augmentasi gambar induk tersebar antar-fold.
#   - Model final dilatih menggunakan train + validation.
#   - Test hanya digunakan untuk menghasilkan prediksi.
#   - Evaluasi akhir dilakukan pada Tahap 7.
# ==============================================================================


# ==============================================================================
# 1. KONFIGURASI DIREKTORI
# ==============================================================================

PROJECT_DIR = Path(__file__).resolve().parent

BASE_DIR = PROJECT_DIR / "dataset_mc_unet"

EXP_DIR = BASE_DIR / "experiment_output"


# ------------------------------------------------------------------------------
# INPUT TAHAP 5
# ------------------------------------------------------------------------------

STAGE5_DIR = (
    EXP_DIR / "stage5_feature_extraction"
)

INPUT_CSV = (
    STAGE5_DIR
    / "fitur_glcm_lbph_scaled_semua_kombinasi.csv.gz"
)


# Jika hasil Tahap 5 sudah dipindahkan ke drive D,
# ganti konfigurasi STAGE5_DIR di atas menjadi:
#
# STAGE5_DIR = Path(
#     r"D:\DATASET_DAUN_TOMAT\stage5_feature_extraction"
# )
#
# INPUT_CSV akan otomatis mengikuti lokasi tersebut.


# ------------------------------------------------------------------------------
# OUTPUT TAHAP 6
# ------------------------------------------------------------------------------

OUTPUT_DIR = (
    EXP_DIR / "stage6_svm_classification"
)

PREDICTION_DIR = OUTPUT_DIR / "predictions"

MODEL_DIR = OUTPUT_DIR / "models"

REKAP_CSV = (
    OUTPUT_DIR / "rekap_svm_glcm_lbph.csv"
)


# ------------------------------------------------------------------------------
# KONFIGURASI JUMLAH FITUR
# ------------------------------------------------------------------------------

EXPECTED_GLCM_FEATURES = 10

EXPECTED_LBPH_FEATURES = 16384

EXPECTED_TOTAL_FEATURES = (
    EXPECTED_GLCM_FEATURES
    + EXPECTED_LBPH_FEATURES
)


# ------------------------------------------------------------------------------
# KONFIGURASI CROSS-VALIDATION
# ------------------------------------------------------------------------------

N_SPLITS = 10

RANDOM_STATE = 42

N_JOBS = 1

CACHE_SIZE = 500


# ------------------------------------------------------------------------------
# KONFIGURASI EMPAT KERNEL SVM
# ------------------------------------------------------------------------------

# Parameter berikut merupakan konfigurasi tetap eksperimen.
# Parameter ini bukan hasil tuning dan bukan klaim parameter
# terbaik yang ditetapkan oleh Khan et al. (2024).

KERNEL_CONFIGS = [

    # --------------------------------------------------------------------------
    # 1. LINEAR
    # --------------------------------------------------------------------------

    {
        "kernel_name": "Linear",
        "kernel": "linear",
        "C": 1.0
    },

    # --------------------------------------------------------------------------
    # 2. QUADRATIC
    # --------------------------------------------------------------------------

    {
        "kernel_name": "Quadratic",
        "kernel": "poly",
        "degree": 2,
        "C": 1.0,
        "gamma": "scale",
        "coef0": 0.0
    },

    # --------------------------------------------------------------------------
    # 3. GAUSSIAN / RBF
    # --------------------------------------------------------------------------

    {
        "kernel_name": "Gaussian",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale"
    },

    # --------------------------------------------------------------------------
    # 4. CUBIC
    # --------------------------------------------------------------------------

    {
        "kernel_name": "Cubic",
        "kernel": "poly",
        "degree": 3,
        "C": 1.0,
        "gamma": "scale",
        "coef0": 0.0
    }

]


# ==============================================================================
# 2. MEMBACA DATASET TAHAP 5
# ==============================================================================

def muat_dataset():

    print("\n[1] MEMBACA DATASET TAHAP 5")

    if not INPUT_CSV.is_file():

        raise FileNotFoundError(
            f"\nFile input Tahap 5 tidak ditemukan:\n"
            f"{INPUT_CSV}\n\n"
            "Pastikan lokasi file Tahap 5 sudah benar."
        )

    # --------------------------------------------------------------------------
    # MEMBACA HEADER TERLEBIH DAHULU
    # --------------------------------------------------------------------------

    header = pd.read_csv(
        INPUT_CSV,
        compression="gzip",
        nrows=0
    )

    available_cols = header.columns.tolist()

    # --------------------------------------------------------------------------
    # KOLOM METADATA
    # --------------------------------------------------------------------------

    required_cols = [
        "combo",
        "sample_id",
        "split",
        "class_name"
    ]

    for col in required_cols:

        if col not in available_cols:

            raise KeyError(
                f"Kolom metadata '{col}' tidak ditemukan."
            )

    # --------------------------------------------------------------------------
    # IDENTIFIKASI FITUR GLCM
    # --------------------------------------------------------------------------

    glcm_cols = [
        col
        for col in available_cols
        if col.lower().startswith("glcm_")
    ]

    # --------------------------------------------------------------------------
    # IDENTIFIKASI FITUR LBPH
    # --------------------------------------------------------------------------

    lbph_cols = [
        col
        for col in available_cols
        if col.lower().startswith("lbph_")
    ]

    # --------------------------------------------------------------------------
    # VALIDASI JUMLAH FITUR
    # --------------------------------------------------------------------------

    if len(glcm_cols) != EXPECTED_GLCM_FEATURES:

        raise ValueError(
            f"\nJumlah fitur GLCM tidak sesuai.\n"
            f"Ditemukan: {len(glcm_cols)}\n"
            f"Diharapkan: {EXPECTED_GLCM_FEATURES}\n\n"
            "Periksa kembali nama dan jumlah fitur pada Tahap 5."
        )

    if len(lbph_cols) != EXPECTED_LBPH_FEATURES:

        raise ValueError(
            f"\nJumlah fitur LBPH tidak sesuai.\n"
            f"Ditemukan: {len(lbph_cols)}\n"
            f"Diharapkan: {EXPECTED_LBPH_FEATURES}\n\n"
            "Periksa kembali konfigurasi LBPH pada Tahap 5."
        )

    feature_cols = glcm_cols + lbph_cols

    if len(feature_cols) != EXPECTED_TOTAL_FEATURES:

        raise ValueError(
            f"Jumlah total fitur salah: {len(feature_cols)}"
        )

    # --------------------------------------------------------------------------
    # MEMBACA HANYA KOLOM YANG DIPERLUKAN
    # --------------------------------------------------------------------------

    usecols = required_cols + feature_cols

    if "parent_image_id" in available_cols:

        usecols.append("parent_image_id")

    print(
        "\nMembaca data fitur GLCM dan LBPH..."
    )

    df = pd.read_csv(
        INPUT_CSV,
        compression="gzip",
        usecols=usecols,
        low_memory=False
    )

    # --------------------------------------------------------------------------
    # NORMALISASI METADATA
    # --------------------------------------------------------------------------

    df["combo"] = (
        df["combo"]
        .astype(str)
        .str.strip()
    )

    df["sample_id"] = (
        df["sample_id"]
        .astype(str)
        .str.strip()
    )

    df["class_name"] = (
        df["class_name"]
        .astype(str)
        .str.strip()
    )

    df["split"] = (
        df["split"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # Menyamakan kemungkinan variasi penamaan validation.

    df["split"] = df["split"].replace(
        {
            "validation": "val",
            "valid": "val"
        }
    )

    # --------------------------------------------------------------------------
    # MEMBERSIHKAN METADATA
    # --------------------------------------------------------------------------

    df = df.dropna(
        subset=required_cols
    ).copy()

    df = df[
        df["split"].isin(
            ["train", "val", "test"]
        )
    ].copy()

    if df.empty:

        raise RuntimeError(
            "Dataset kosong setelah proses validasi metadata."
        )

    # --------------------------------------------------------------------------
    # VALIDASI PEMBAGIAN DATA BERDASARKAN PARENT IMAGE
    # --------------------------------------------------------------------------

    if "parent_image_id" in df.columns:

        if df["parent_image_id"].isna().any():

            raise ValueError(
                "Ditemukan parent_image_id kosong pada dataset."
            )

        parent_split_count = (
            df.groupby("parent_image_id")["split"]
            .nunique()
        )

        if (parent_split_count > 1).any():

            raise ValueError(
                "\nDitemukan parent_image_id yang tersebar "
                "pada lebih dari satu split.\n"
                "Periksa pembagian train, validation, dan test "
                "untuk mencegah data leakage."
            )

    # --------------------------------------------------------------------------
    # MEMASTIKAN FITUR NUMERIK
    # --------------------------------------------------------------------------

    df[feature_cols] = df[
        feature_cols
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if df[feature_cols].isna().any().any():

        raise ValueError(
            "Ditemukan nilai NaN atau non-numerik pada fitur."
        )

    # Menggunakan float32 untuk mengurangi penggunaan RAM.

    df[feature_cols] = df[
        feature_cols
    ].astype(np.float32)

    feature_values = df[
        feature_cols
    ].to_numpy()

    if not np.isfinite(feature_values).all():

        raise ValueError(
            "Ditemukan nilai Infinity atau NaN pada fitur."
        )

    # --------------------------------------------------------------------------
    # RESET INDEX
    # --------------------------------------------------------------------------

    df = df.reset_index(drop=True)

    # --------------------------------------------------------------------------
    # INFORMASI DATASET
    # --------------------------------------------------------------------------

    print("\nINFORMASI DATASET")

    print(
        f"Total sampel          : {len(df)}"
    )

    print(
        f"Jumlah fitur GLCM     : {len(glcm_cols)}"
    )

    print(
        f"Jumlah fitur LBPH     : {len(lbph_cols)}"
    )

    print(
        f"Total fitur           : {len(feature_cols)}"
    )

    print("\nDistribusi split:")

    print(
        df["split"].value_counts()
    )

    print("\nDistribusi kombinasi:")

    print(
        df["combo"].value_counts()
    )

    print("\nDistribusi kelas:")

    print(
        df["class_name"].value_counts()
    )

    print(
        "\nScaling: menggunakan hasil StandardScaler Tahap 5."
    )

    print(
        "Scaling ulang: TIDAK dilakukan."
    )

    return df, feature_cols


# ==============================================================================
# 3. MEMBANGUN FOLD CROSS-VALIDATION
# ==============================================================================

def buat_fold_cross_validation(
    X_train,
    y_train,
    groups_train
):

    """
    Membuat 10-fold Stratified Group Cross-Validation.

    Stratified:
        Menjaga proporsi kelas pada setiap fold.

    Group:
        Memastikan parent_image_id yang sama tidak tersebar
        pada training fold dan validation fold.
    """

    jumlah_parent = pd.Series(
        groups_train
    ).nunique()

    if jumlah_parent < N_SPLITS:

        raise ValueError(
            f"Jumlah parent image hanya {jumlah_parent}. "
            f"Tidak cukup untuk {N_SPLITS}-fold CV."
        )

    cv_strategy = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    cv_splits = list(
        cv_strategy.split(
            X_train,
            y_train,
            groups_train
        )
    )

    seluruh_kelas = set(
        np.unique(y_train)
    )

    # --------------------------------------------------------------------------
    # VALIDASI HASIL PEMBAGIAN FOLD
    # --------------------------------------------------------------------------

    for fold_idx, (train_idx, val_idx) in enumerate(
        cv_splits,
        start=1
    ):

        y_fold_train = y_train[
            train_idx
        ]

        y_fold_val = y_train[
            val_idx
        ]

        groups_fold_train = set(
            groups_train[train_idx]
        )

        groups_fold_val = set(
            groups_train[val_idx]
        )

        # Memastikan tidak ada parent image yang bocor.

        if groups_fold_train.intersection(
            groups_fold_val
        ):

            raise ValueError(
                f"Data leakage ditemukan pada fold {fold_idx}."
            )

        # Memastikan semua kelas terdapat pada data training fold.

        if set(np.unique(y_fold_train)) != seluruh_kelas:

            raise ValueError(
                f"Tidak semua kelas terdapat pada training fold "
                f"{fold_idx}. Periksa distribusi parent image."
            )

        # Memastikan semua kelas terdapat pada validation fold.

        if set(np.unique(y_fold_val)) != seluruh_kelas:

            raise ValueError(
                f"Tidak semua kelas terdapat pada validation fold "
                f"{fold_idx}. Periksa distribusi parent image."
            )

    print(
        f"\nCross-validation berhasil dibentuk: "
        f"{len(cv_splits)} fold."
    )

    print(
        "Pemeriksaan group leakage: LULUS."
    )

    return cv_splits


# ==============================================================================
# 4. KLASIFIKASI SETIAP KOMBINASI DATASET
# ==============================================================================

def klasifikasi_per_kombinasi(
    df,
    feature_cols
):

    print("\n[2] PROSES KLASIFIKASI SVM")

    rekap_rows = []

    combinations = sorted(
        df["combo"].dropna().unique()
    )

    for combo_idx, combo in enumerate(
        combinations,
        start=1
    ):

        print("\n" + "=" * 80)

        print(
            f"KOMBINASI {combo_idx}/{len(combinations)}: {combo}"
        )

        print("=" * 80)

        df_combo = df[
            df["combo"] == combo
        ].copy()

        # ----------------------------------------------------------------------
        # A. PEMBAGIAN DATA
        # ----------------------------------------------------------------------

        train_df = df_combo[
            df_combo["split"] == "train"
        ].copy()

        val_df = df_combo[
            df_combo["split"] == "val"
        ].copy()

        test_df = df_combo[
            df_combo["split"] == "test"
        ].copy()

        if train_df.empty or test_df.empty:

            print(
                "[SKIP] Data training atau testing kosong."
            )

            continue

        if train_df["class_name"].nunique() < 2:

            print(
                "[SKIP] Training hanya memiliki satu kelas."
            )

            continue

        # ----------------------------------------------------------------------
        # B. VALIDASI PARENT IMAGE
        # ----------------------------------------------------------------------

        if "parent_image_id" not in train_df.columns:

            raise ValueError(
                "Kolom parent_image_id diperlukan untuk "
                "StratifiedGroupKFold."
            )

        if train_df["parent_image_id"].isna().any():

            raise ValueError(
                "Ditemukan parent_image_id kosong pada data training."
            )

        # ----------------------------------------------------------------------
        # C. PENGAMBILAN FITUR TRAINING
        # ----------------------------------------------------------------------

        X_train = train_df[
            feature_cols
        ].to_numpy(dtype=np.float32)

        y_train = train_df[
            "class_name"
        ].to_numpy()

        groups_train = train_df[
            "parent_image_id"
        ].astype(str).to_numpy()

        # ----------------------------------------------------------------------
        # D. PENGAMBILAN FITUR TEST
        # ----------------------------------------------------------------------

        X_test = test_df[
            feature_cols
        ].to_numpy(dtype=np.float32)

        # ----------------------------------------------------------------------
        # E. DATA FINAL TRAINING
        # ----------------------------------------------------------------------

        if not val_df.empty:

            X_val = val_df[
                feature_cols
            ].to_numpy(dtype=np.float32)

            y_val = val_df[
                "class_name"
            ].to_numpy()

            X_final = np.vstack(
                [
                    X_train,
                    X_val
                ]
            )

            y_final = np.concatenate(
                [
                    y_train,
                    y_val
                ]
            )

        else:

            X_final = X_train

            y_final = y_train

        print(
            f"Jumlah Train       : {len(train_df)}"
        )

        print(
            f"Jumlah Validation : {len(val_df)}"
        )

        print(
            f"Jumlah Test        : {len(test_df)}"
        )

        print(
            f"Jumlah Fitur       : {len(feature_cols)}"
        )

        print(
            f"Jumlah Parent Train: "
            f"{pd.Series(groups_train).nunique()}"
        )

        # ----------------------------------------------------------------------
        # F. MEMBANGUN 10-FOLD CROSS-VALIDATION
        # ----------------------------------------------------------------------

        print(
            "\n[10-FOLD CV] Membangun pembagian fold..."
        )

        cv_splits = buat_fold_cross_validation(
            X_train,
            y_train,
            groups_train
        )

        # ----------------------------------------------------------------------
        # G. PROSES EMPAT KERNEL SVM
        # ----------------------------------------------------------------------

        for kernel_idx, kernel_config in enumerate(
            KERNEL_CONFIGS,
            start=1
        ):

            kernel_name = kernel_config["kernel_name"]

            print("\n" + "-" * 80)

            print(
                f"KERNEL {kernel_idx}/{len(KERNEL_CONFIGS)}: "
                f"{kernel_name}"
            )

            print("-" * 80)

            # ------------------------------------------------------------------
            # MEMISAHKAN NAMA KERNEL DARI PARAMETER SVC
            # ------------------------------------------------------------------

            svm_params = {
                key: value
                for key, value in kernel_config.items()
                if key != "kernel_name"
            }

            print(
                f"Parameter SVM: {svm_params}"
            )

            # ------------------------------------------------------------------
            # CROSS-VALIDATION
            # ------------------------------------------------------------------

            print(
                "\n[10-FOLD CV] Menjalankan cross-validation..."
            )

            cv_model = SVC(
                decision_function_shape="ovr",
                cache_size=CACHE_SIZE,
                **svm_params
            )

            t_cv_start = time.perf_counter()

            cv_scores = cross_val_score(
                estimator=cv_model,
                X=X_train,
                y=y_train,
                cv=cv_splits,
                scoring="f1_macro",
                n_jobs=N_JOBS,
                error_score="raise"
            )

            cv_seconds = (
                time.perf_counter()
                - t_cv_start
            )

            cv_f1_mean = float(
                np.mean(cv_scores)
            )

            cv_f1_std = float(
                np.std(cv_scores)
            )

            print(
                f"F1 Macro CV Mean : {cv_f1_mean:.4f}"
            )

            print(
                f"F1 Macro CV Std  : {cv_f1_std:.4f}"
            )

            print(
                f"Waktu 10-Fold CV : {cv_seconds:.2f} detik"
            )

            # ------------------------------------------------------------------
            # FINAL TRAINING
            # ------------------------------------------------------------------

            print(
                "\n[TRAINING] Melatih model final..."
            )

            final_model = SVC(
                decision_function_shape="ovr",
                cache_size=CACHE_SIZE,
                **svm_params
            )

            t_train_start = time.perf_counter()

            final_model.fit(
                X_final,
                y_final
            )

            train_seconds = (
                time.perf_counter()
                - t_train_start
            )

            print(
                f"Waktu Training: {train_seconds:.2f} detik"
            )

            # ------------------------------------------------------------------
            # PREDIKSI TEST
            # ------------------------------------------------------------------

            print(
                "\n[PREDIKSI] Menghasilkan prediksi data test..."
            )

            t_pred_start = time.perf_counter()

            y_test_pred = final_model.predict(
                X_test
            )

            pred_seconds = (
                time.perf_counter()
                - t_pred_start
            )

            print(
                f"Waktu Prediksi: {pred_seconds:.2f} detik"
            )

            # ------------------------------------------------------------------
            # NAMA FILE AMAN
            # ------------------------------------------------------------------

            safe_combo = re.sub(
                r"[^A-Za-z0-9_-]+",
                "_",
                str(combo)
            )

            safe_kernel = re.sub(
                r"[^A-Za-z0-9_-]+",
                "_",
                kernel_name.lower()
            )

            # ------------------------------------------------------------------
            # MENYIMPAN MODEL
            # ------------------------------------------------------------------

            model_path = (
                MODEL_DIR
                / f"svm_{safe_combo}_{safe_kernel}.joblib"
            )

            joblib.dump(
                final_model,
                model_path
            )

            # ------------------------------------------------------------------
            # MENYIMPAN PREDIKSI TEST
            # ------------------------------------------------------------------

            output_cols = [
                "combo",
                "split",
                "sample_id",
                "class_name"
            ]

            if "parent_image_id" in test_df.columns:

                output_cols.append(
                    "parent_image_id"
                )

            test_output = test_df[
                output_cols
            ].copy()

            test_output = test_output.rename(
                columns={
                    "class_name": "y_true"
                }
            )

            test_output["kernel"] = kernel_name

            test_output["y_pred"] = y_test_pred

            ordered_cols = [
                "combo",
                "kernel",
                "split",
                "sample_id"
            ]

            if "parent_image_id" in test_output.columns:

                ordered_cols.append(
                    "parent_image_id"
                )

            ordered_cols.extend(
                [
                    "y_true",
                    "y_pred"
                ]
            )

            test_output = test_output[
                ordered_cols
            ]

            prediction_path = (
                PREDICTION_DIR
                / f"prediksi_test_{safe_combo}_{safe_kernel}.csv"
            )

            test_output.to_csv(
                prediction_path,
                index=False
            )

            # ------------------------------------------------------------------
            # MENYUSUN REKAP HASIL
            # ------------------------------------------------------------------

            row = {

                "combo": combo,

                "kernel": kernel_name,

                "kernel_type": svm_params["kernel"],

                "degree": svm_params.get(
                    "degree",
                    np.nan
                ),

                "C": svm_params["C"],

                "gamma": svm_params.get(
                    "gamma",
                    np.nan
                ),

                "coef0": svm_params.get(
                    "coef0",
                    np.nan
                ),

                "jumlah_train": len(train_df),

                "jumlah_val": len(val_df),

                "jumlah_train_final": len(y_final),

                "jumlah_test": len(test_df),

                "jumlah_parent_train": pd.Series(
                    groups_train
                ).nunique(),

                "jumlah_fitur_glcm": EXPECTED_GLCM_FEATURES,

                "jumlah_fitur_lbph": EXPECTED_LBPH_FEATURES,

                "jumlah_fitur_total": len(feature_cols),

                "cv_folds": N_SPLITS,

                "cv_f1_macro_mean": round(
                    cv_f1_mean,
                    4
                ),

                "cv_f1_macro_std": round(
                    cv_f1_std,
                    4
                ),

                "cv_time_sec": round(
                    cv_seconds,
                    2
                ),

                "train_time_sec": round(
                    train_seconds,
                    2
                ),

                "pred_time_sec": round(
                    pred_seconds,
                    2
                ),

                "model_path": str(
                    model_path
                ),

                "prediction_path": str(
                    prediction_path
                )

            }

            rekap_rows.append(row)

            # ------------------------------------------------------------------
            # MELEPAS OBJEK BESAR
            # ------------------------------------------------------------------

            del cv_model
            del final_model
            del cv_scores
            del y_test_pred
            del test_output

            print(
                f"\n[SELESAI] {combo} - {kernel_name}"
            )

        # ----------------------------------------------------------------------
        # MELEPAS ARRAY KOMBINASI
        # ----------------------------------------------------------------------

        del X_train
        del y_train
        del X_test
        del X_final
        del y_final
        del groups_train
        del cv_splits

        if not val_df.empty:

            del X_val
            del y_val

        print(
            f"\n[SELESAI] Seluruh kernel untuk kombinasi {combo}"
        )

    if not rekap_rows:

        raise RuntimeError(
            "Tidak ada kombinasi dataset yang berhasil diklasifikasikan."
        )

    return pd.DataFrame(rekap_rows)


# ==============================================================================
# 5. MENYIMPAN REKAP HASIL KLASIFIKASI
# ==============================================================================

def simpan_rekap(df_rekap):

    print(
        "\n[3] MENYIMPAN HASIL KLASIFIKASI"
    )

    # --------------------------------------------------------------------------
    # MENYIMPAN SELURUH HASIL KERNEL DAN KOMBINASI
    # --------------------------------------------------------------------------

    df_rekap.to_csv(
        REKAP_CSV,
        index=False
    )

    print(
        f"\nRekap seluruh hasil:\n{REKAP_CSV}"
    )

    # --------------------------------------------------------------------------
    # PERINGKAT BERDASARKAN CROSS-VALIDATION
    # --------------------------------------------------------------------------

    df_rank = df_rekap.sort_values(
        by="cv_f1_macro_mean",
        ascending=False
    )

    print(
        "\nPERINGKAT MODEL BERDASARKAN 10-FOLD CV"
    )

    print(
        df_rank[
            [
                "combo",
                "kernel",
                "cv_f1_macro_mean",
                "cv_f1_macro_std",
                "cv_time_sec",
                "train_time_sec"
            ]
        ].to_string(index=False)
    )

    print(
        "\nCatatan: peringkat ini hanya berdasarkan cross-validation."
    )

    print(
        "Evaluasi akhir test dan penentuan kombinasi terbaik "
        "dilakukan pada Tahap 7."
    )


# ==============================================================================
# 6. PROGRAM UTAMA
# ==============================================================================

def main():

    start_time = time.perf_counter()

    print("=" * 80)

    print(
        "TAHAP 6: KLASIFIKASI SVM"
    )

    print(
        "ACUAN METODE: KHAN ET AL. (2024)"
    )

    print(
        "FITUR: GLCM + LBPH"
    )

    print(
        f"TOTAL FITUR: {EXPECTED_TOTAL_FEATURES}"
    )

    print(
        "METODE: 10-FOLD STRATIFIED GROUP CROSS-VALIDATION"
    )

    print(
        "KERNEL: LINEAR, QUADRATIC, GAUSSIAN, CUBIC"
    )

    print("=" * 80)

    # --------------------------------------------------------------------------
    # MEMBUAT DIREKTORI OUTPUT
    # --------------------------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------------------------
    # 1. MEMBACA DATASET
    # --------------------------------------------------------------------------

    df, feature_cols = muat_dataset()

    # --------------------------------------------------------------------------
    # 2. KLASIFIKASI SVM
    # --------------------------------------------------------------------------

    df_rekap = klasifikasi_per_kombinasi(
        df,
        feature_cols
    )

    # --------------------------------------------------------------------------
    # 3. MENYIMPAN HASIL
    # --------------------------------------------------------------------------

    simpan_rekap(
        df_rekap
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    # --------------------------------------------------------------------------
    # 4. RINGKASAN AKHIR
    # --------------------------------------------------------------------------

    print("\n" + "=" * 80)

    print(
        "TAHAP 6 SELESAI"
    )

    print("=" * 80)

    print(
        f"Jumlah kombinasi dataset: "
        f"{df_rekap['combo'].nunique()}"
    )

    print(
        f"Jumlah model SVM: {len(df_rekap)}"
    )

    print(
        f"Jumlah kernel: {len(KERNEL_CONFIGS)}"
    )

    print(
        f"Jumlah fitur: {EXPECTED_TOTAL_FEATURES}"
    )

    print(
        f"Total waktu proses: {elapsed:.2f} detik"
    )

    print(
        f"Lokasi output: {OUTPUT_DIR}"
    )

    print("=" * 80)


if __name__ == "__main__":

    main()