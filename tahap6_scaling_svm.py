
from pathlib import Path
import time
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.model_selection import (
    GridSearchCV,
    PredefinedSplit,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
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
#   - Menggunakan StandardScaler dari Tahap 5.
#   - Tidak melakukan scaling ulang.
#   - Grid Search menggunakan validation set.
#   - Jika validation tidak tersedia, menggunakan StratifiedKFold.
#   - Model final dilatih menggunakan train + validation.
#   - Test hanya digunakan untuk evaluasi akhir.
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

OUTPUT_DIR = Path(
    r"D:\DATASET_DAUN_TOMAT\stage6_svm_classification"
)

PREDICTION_DIR = OUTPUT_DIR / "predictions"

MODEL_DIR = OUTPUT_DIR / "models"

REPORT_DIR = OUTPUT_DIR / "classification_reports"

REKAP_CSV = (
    OUTPUT_DIR / "rekap_svm_glcm_lbph.csv"
)

BEST_MODEL_CSV = (
    OUTPUT_DIR / "hasil_model_terbaik.csv"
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
# KONFIGURASI GRID SEARCH
# ------------------------------------------------------------------------------

C_VALUES = [
    0.1,
    1,
    10,
    100
]

GAMMA_VALUES = [
    "scale",
    0.01,
    0.1,
    1
]


# Linear, Gaussian/RBF, Quadratic dan Cubic/Polynomial.
#
# Polynomial degree 2 = Quadratic
# Polynomial degree 3 = Cubic
#
# Rentang C, gamma dan coef0 merupakan konfigurasi
# eksperimen penelitian, bukan parameter yang diklaim
# ditetapkan secara eksplisit oleh Khan et al. (2024).

PARAM_GRID = [

    # --------------------------------------------------------------------------
    # LINEAR KERNEL
    # --------------------------------------------------------------------------

    {
        "kernel": ["linear"],
        "C": C_VALUES
    },

    # --------------------------------------------------------------------------
    # GAUSSIAN / RBF KERNEL
    # --------------------------------------------------------------------------

    {
        "kernel": ["rbf"],
        "C": C_VALUES,
        "gamma": GAMMA_VALUES
    },

    # --------------------------------------------------------------------------
    # QUADRATIC DAN CUBIC / POLYNOMIAL KERNEL
    # --------------------------------------------------------------------------

    {
        "kernel": ["poly"],
        "C": C_VALUES,
        "gamma": GAMMA_VALUES,
        "degree": [2, 3],
        "coef0": [0.0, 1.0]
    }
]


# Jumlah pekerjaan paralel.
# Menggunakan 1 untuk mengurangi risiko RAM penuh
# karena jumlah fitur mencapai 16.394.

N_JOBS = 1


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
# 3. MEMBANGUN GRID SEARCH
# ==============================================================================

def buat_grid_search(
    X_train,
    y_train,
    X_val=None,
    y_val=None
):

    """
    Jika validation tersedia:
        Menggunakan PredefinedSplit.

        Train      = -1
        Validation = 0

    Jika validation tidak tersedia:
        Menggunakan StratifiedKFold pada training.
    """

    # --------------------------------------------------------------------------
    # VALIDATION SET TERSEDIA
    # --------------------------------------------------------------------------

    if X_val is not None and len(X_val) > 0:

        X_tune = np.vstack(
            [
                X_train,
                X_val
            ]
        )

        y_tune = np.concatenate(
            [
                y_train,
                y_val
            ]
        )

        test_fold = np.concatenate(
            [
                np.full(
                    len(X_train),
                    -1,
                    dtype=int
                ),

                np.zeros(
                    len(X_val),
                    dtype=int
                )
            ]
        )

        cv_strategy = PredefinedSplit(
            test_fold=test_fold
        )

        print(
            "Strategi tuning: PredefinedSplit"
        )

        print(
            "Training set digunakan untuk fitting."
        )

        print(
            "Validation set digunakan untuk scoring."
        )

    # --------------------------------------------------------------------------
    # VALIDATION TIDAK TERSEDIA
    # --------------------------------------------------------------------------

    else:

        class_counts = pd.Series(
            y_train
        ).value_counts()

        min_class_count = int(
            class_counts.min()
        )

        n_splits = min(
            5,
            min_class_count
        )

        if n_splits < 2:

            raise ValueError(
                "Jumlah sampel per kelas tidak cukup "
                "untuk StratifiedKFold."
            )

        cv_strategy = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        X_tune = X_train

        y_tune = y_train

        print(
            f"Strategi tuning: StratifiedKFold "
            f"({n_splits} folds)"
        )

    # --------------------------------------------------------------------------
    # GRID SEARCH
    # --------------------------------------------------------------------------

    grid = GridSearchCV(

        estimator=SVC(
            decision_function_shape="ovr",
            cache_size=500
        ),

        param_grid=PARAM_GRID,

        cv=cv_strategy,

        scoring="f1_macro",

        refit=False,

        n_jobs=N_JOBS,

        verbose=2,

        error_score="raise"
    )

    grid.fit(
        X_tune,
        y_tune
    )

    return grid


# ==============================================================================
# 4. EVALUASI MODEL
# ==============================================================================

def evaluasi_model(
    y_true,
    y_pred
):

    return {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

    }


# ==============================================================================
# 5. KLASIFIKASI SETIAP KOMBINASI DATASET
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
        # B. PENGAMBILAN FITUR
        # ----------------------------------------------------------------------

        X_train = train_df[
            feature_cols
        ].to_numpy(dtype=np.float32)

        y_train = train_df[
            "class_name"
        ].to_numpy()

        X_test = test_df[
            feature_cols
        ].to_numpy(dtype=np.float32)

        y_test = test_df[
            "class_name"
        ].to_numpy()

        X_val = None
        y_val = None

        if not val_df.empty:

            X_val = val_df[
                feature_cols
            ].to_numpy(dtype=np.float32)

            y_val = val_df[
                "class_name"
            ].to_numpy()

        print(
            f"Jumlah Train : {len(train_df)}"
        )

        print(
            f"Jumlah Val   : {len(val_df)}"
        )

        print(
            f"Jumlah Test  : {len(test_df)}"
        )

        print(
            f"Jumlah Fitur : {len(feature_cols)}"
        )

        # ----------------------------------------------------------------------
        # C. GRID SEARCH
        # ----------------------------------------------------------------------

        print(
            "\n[GRID SEARCH] Mencari hyperparameter terbaik..."
        )

        t_grid_start = time.perf_counter()

        grid = buat_grid_search(
            X_train,
            y_train,
            X_val,
            y_val
        )

        grid_seconds = (
            time.perf_counter()
            - t_grid_start
        )

        best_params = grid.best_params_

        best_tuning_f1 = float(
            grid.best_score_
        )

        print(
            "\nHyperparameter terbaik:"
        )

        print(
            best_params
        )

        print(
            f"Best tuning F1-macro: {best_tuning_f1:.4f}"
        )

        # ----------------------------------------------------------------------
        # D. MODEL UNTUK EVALUASI VALIDATION
        # ----------------------------------------------------------------------

        val_metrics = {

            "accuracy": np.nan,
            "precision_macro": np.nan,
            "recall_macro": np.nan,
            "f1_macro": np.nan

        }

        y_val_pred = None

        if not val_df.empty:

            print(
                "\n[VALIDATION] Evaluasi validation set..."
            )

            val_model = SVC(

                decision_function_shape="ovr",

                cache_size=500,

                **best_params
            )

            # Model validation hanya dilatih menggunakan training.

            val_model.fit(
                X_train,
                y_train
            )

            y_val_pred = val_model.predict(
                X_val
            )

            val_metrics = evaluasi_model(
                y_val,
                y_val_pred
            )

        # ----------------------------------------------------------------------
        # E. TRAINING MODEL FINAL
        # ----------------------------------------------------------------------

        print(
            "\n[TRAINING] Melatih model SVM final..."
        )

        t_train_start = time.perf_counter()

        if not val_df.empty:

            # Model final menggunakan gabungan train dan validation.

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

        best_svm = SVC(

            decision_function_shape="ovr",

            cache_size=500,

            **best_params
        )

        best_svm.fit(
            X_final,
            y_final
        )

        train_seconds = (
            time.perf_counter()
            - t_train_start
        )

        # ----------------------------------------------------------------------
        # F. EVALUASI TEST
        # ----------------------------------------------------------------------

        print(
            "\n[TESTING] Evaluasi data test..."
        )

        t_pred_start = time.perf_counter()

        y_test_pred = best_svm.predict(
            X_test
        )

        pred_seconds = (
            time.perf_counter()
            - t_pred_start
        )

        test_metrics = evaluasi_model(
            y_test,
            y_test_pred
        )

        # ----------------------------------------------------------------------
        # G. CLASSIFICATION REPORT
        # ----------------------------------------------------------------------

        report = classification_report(
            y_test,
            y_test_pred,
            digits=4,
            zero_division=0
        )

        print(
            "\nClassification Report (Test):"
        )

        print(report)

        # ----------------------------------------------------------------------
        # H. MENAMPILKAN METRIK
        # ----------------------------------------------------------------------

        print("\nHASIL EVALUASI")

        print(
            f"Validation Accuracy : "
            f"{val_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation F1-macro : "
            f"{val_metrics['f1_macro']:.4f}"
        )

        print(
            f"Test Accuracy       : "
            f"{test_metrics['accuracy']:.4f}"
        )

        print(
            f"Test Precision      : "
            f"{test_metrics['precision_macro']:.4f}"
        )

        print(
            f"Test Recall         : "
            f"{test_metrics['recall_macro']:.4f}"
        )

        print(
            f"Test F1-macro       : "
            f"{test_metrics['f1_macro']:.4f}"
        )

        print(
            f"Grid Search         : {grid_seconds:.2f} detik"
        )

        print(
            f"Final Training      : {train_seconds:.2f} detik"
        )

        print(
            f"Prediction          : {pred_seconds:.2f} detik"
        )

        # ----------------------------------------------------------------------
        # I. MENENTUKAN DASAR PEMILIHAN MODEL
        # ----------------------------------------------------------------------

        if not val_df.empty:

            selection_score = float(
                val_metrics["f1_macro"]
            )

            selection_basis = "validation_f1_macro"

        else:

            selection_score = best_tuning_f1

            selection_basis = "stratified_kfold_f1_macro"

        # ----------------------------------------------------------------------
        # J. NAMA FILE AMAN
        # ----------------------------------------------------------------------

        safe_combo = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            str(combo)
        )

        # ----------------------------------------------------------------------
        # K. MENYIMPAN MODEL
        # ----------------------------------------------------------------------

        model_path = (
            MODEL_DIR
            / f"svm_{safe_combo}.joblib"
        )

        joblib.dump(
            best_svm,
            model_path
        )

        # ----------------------------------------------------------------------
        # L. MENYIMPAN PREDIKSI TEST
        # ----------------------------------------------------------------------

        test_output = test_df[
            [
                "combo",
                "split",
                "sample_id",
                "class_name"
            ]
        ].copy()

        test_output = test_output.rename(
            columns={
                "class_name": "y_true"
            }
        )

        test_output["y_pred"] = (
            y_test_pred
        )

        test_output.to_csv(
            PREDICTION_DIR
            / f"prediksi_test_{safe_combo}.csv",
            index=False
        )

        # ----------------------------------------------------------------------
        # M. MENYIMPAN PREDIKSI VALIDATION
        # ----------------------------------------------------------------------

        if not val_df.empty:

            val_output = val_df[
                [
                    "combo",
                    "split",
                    "sample_id",
                    "class_name"
                ]
            ].copy()

            val_output = val_output.rename(
                columns={
                    "class_name": "y_true"
                }
            )

            val_output["y_pred"] = (
                y_val_pred
            )

            val_output.to_csv(
                PREDICTION_DIR
                / f"prediksi_val_{safe_combo}.csv",
                index=False
            )

        # ----------------------------------------------------------------------
        # N. MENYIMPAN CLASSIFICATION REPORT
        # ----------------------------------------------------------------------

        report_path = (
            REPORT_DIR
            / f"report_{safe_combo}.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                f"KOMBINASI: {combo}\n"
            )

            f.write(
                f"BEST PARAMS: {best_params}\n"
            )

            f.write(
                f"BEST TUNING F1: {best_tuning_f1:.4f}\n"
            )

            f.write(
                f"SELECTION BASIS: {selection_basis}\n\n"
            )

            f.write(
                "VALIDATION METRICS\n"
            )

            f.write(
                str(val_metrics)
            )

            f.write(
                "\n\nCLASSIFICATION REPORT (TEST)\n"
            )

            f.write(report)

        # ----------------------------------------------------------------------
        # O. MENYUSUN REKAP
        # ----------------------------------------------------------------------

        row = {

            "combo": combo,

            "jumlah_train": len(train_df),

            "jumlah_val": len(val_df),

            "jumlah_train_final": len(y_final),

            "jumlah_test": len(test_df),

            "jumlah_fitur_glcm": EXPECTED_GLCM_FEATURES,

            "jumlah_fitur_lbph": EXPECTED_LBPH_FEATURES,

            "jumlah_fitur_total": len(feature_cols),

            "kernel": best_params["kernel"],

            "best_params": str(best_params),

            "best_tuning_f1_macro": round(
                best_tuning_f1,
                4
            ),

            "selection_basis": selection_basis,

            "selection_score": round(
                selection_score,
                4
            ),

            "val_accuracy": val_metrics["accuracy"],

            "val_precision_macro": val_metrics["precision_macro"],

            "val_recall_macro": val_metrics["recall_macro"],

            "val_f1_macro": val_metrics["f1_macro"],

            "test_accuracy": round(
                float(test_metrics["accuracy"]),
                4
            ),

            "test_precision_macro": round(
                float(test_metrics["precision_macro"]),
                4
            ),

            "test_recall_macro": round(
                float(test_metrics["recall_macro"]),
                4
            ),

            "test_f1_macro": round(
                float(test_metrics["f1_macro"]),
                4
            ),

            "grid_search_sec": round(
                grid_seconds,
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
            )

        }

        rekap_rows.append(row)

        # ----------------------------------------------------------------------
        # P. MELEPAS OBJEK BESAR
        # ----------------------------------------------------------------------

        del grid

        if not val_df.empty:
            del val_model

        print(
            f"\n[SELESAI] Kombinasi {combo}"
        )

    if not rekap_rows:

        raise RuntimeError(
            "Tidak ada kombinasi dataset yang berhasil diklasifikasikan."
        )

    return pd.DataFrame(rekap_rows)


# ==============================================================================
# 6. MENYIMPAN REKAP HASIL
# ==============================================================================

def simpan_rekap(df_rekap):

    print(
        "\n[3] MENYIMPAN HASIL KLASIFIKASI"
    )

    # --------------------------------------------------------------------------
    # REKAP SELURUH KOMBINASI
    # --------------------------------------------------------------------------

    df_rekap.to_csv(
        REKAP_CSV,
        index=False
    )

    # --------------------------------------------------------------------------
    # PEMILIHAN MODEL TERBAIK
    #
    # TIDAK menggunakan test_f1_macro untuk memilih model.
    # Menggunakan selection_score dari validation atau CV.
    # --------------------------------------------------------------------------

    df_rank = df_rekap.sort_values(
        by=[
            "selection_score",
            "best_tuning_f1_macro"
        ],
        ascending=[
            False,
            False
        ]
    )

    df_rank.head(1).to_csv(
        BEST_MODEL_CSV,
        index=False
    )

    print(
        f"\nRekap seluruh kombinasi:\n{REKAP_CSV}"
    )

    print(
        f"\nModel terbaik berdasarkan validation/CV:\n"
        f"{BEST_MODEL_CSV}"
    )

    print(
        "\nPERINGKAT MODEL BERDASARKAN SELECTION SCORE"
    )

    print(
        df_rank[
            [
                "combo",
                "kernel",
                "selection_basis",
                "selection_score",
                "test_accuracy",
                "test_f1_macro"
            ]
        ].to_string(index=False)
    )


# ==============================================================================
# 7. PROGRAM UTAMA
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

    REPORT_DIR.mkdir(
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
        f"Jumlah kombinasi berhasil: {len(df_rekap)}"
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
