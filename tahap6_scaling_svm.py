
from pathlib import Path
import time
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ==============================================================================
# TAHAP 6: KLASIFIKASI SVM
# ACUAN: NABABAN ET AL. (2025)
#
# INPUT:
#   experiment_output/stage5_feature_extraction/
#       fitur_glcm_scaled_semua_kombinasi.csv
#
# OUTPUT:
#   experiment_output/stage6_svm_classification/
#
# CATATAN:
#   - Menggunakan 96 fitur GLCM dari Tahap 5.
#   - Menggunakan StandardScaler hasil Tahap 5.
#   - Tidak melakukan scaling ulang.
#   - Hyperparameter tuning menggunakan validation set.
#   - Test set hanya digunakan untuk evaluasi akhir.
# ==============================================================================


# ==============================================================================
# 1. KONFIGURASI DIREKTORI
# ==============================================================================

BASE_DIR = Path("dataset_mc_unet")

EXP_DIR = BASE_DIR / "experiment_output"


# Input Tahap 5
STAGE5_DIR = (
    EXP_DIR / "stage5_feature_extraction"
)

INPUT_CSV = (
    STAGE5_DIR
    / "fitur_glcm_scaled_semua_kombinasi.csv"
)


# Output Tahap 6
OUTPUT_DIR = (
    EXP_DIR / "stage6_svm_classification"
)

PREDICTION_DIR = (
    OUTPUT_DIR / "predictions"
)

MODEL_DIR = (
    OUTPUT_DIR / "models"
)

REPORT_DIR = (
    OUTPUT_DIR / "classification_reports"
)


REKAP_CSV = (
    OUTPUT_DIR / "rekap_svm_glcm.csv"
)

BEST_MODEL_CSV = (
    OUTPUT_DIR / "hasil_model_terbaik.csv"
)


# ==============================================================================
# 2. GRID SEARCH HYPERPARAMETER SVM
# MENGACU PADA TABEL IV NABABAN ET AL. (2025)
# ==============================================================================

PARAM_GRID = [

    # Linear Kernel
    {
        "kernel": ["linear"],

        "C": [
            0.001,
            0.01,
            0.1,
            1,
            10,
            100,
            1000
        ]
    },

    # RBF Kernel
    {
        "kernel": ["rbf"],

        "C": [
            0.001,
            0.01,
            0.1,
            1,
            10,
            100,
            1000
        ],

        "gamma": [
            0.001,
            0.01,
            0.1,
            1
        ]
    },

    # Polynomial Kernel
    {
        "kernel": ["poly"],

        "C": [
            0.001,
            0.01,
            0.1,
            1,
            10,
            100,
            1000
        ],

        "gamma": [
            0.001,
            0.01,
            0.1,
            1
        ],

        "degree": [
            2,
            3,
            4,
            5
        ],

        "coef0": [
            0.0,
            0.1,
            0.5,
            1.0
        ]
    }
]


# ==============================================================================
# 3. MEMBACA DATASET HASIL TAHAP 5
# ==============================================================================

def muat_dataset():

    print("\n[1] MEMBACA DATASET TAHAP 5")

    if not INPUT_CSV.is_file():

        raise FileNotFoundError(
            f"File input Tahap 5 tidak ditemukan:\n{INPUT_CSV}\n"
            "Pastikan Tahap 5 sudah selesai dijalankan."
        )

    df = pd.read_csv(INPUT_CSV)

    # Kolom metadata wajib
    required_cols = [
        "combo",
        "sample_id",
        "split",
        "class_name"
    ]

    for col in required_cols:

        if col not in df.columns:

            raise KeyError(
                f"Kolom '{col}' tidak ditemukan dalam CSV Tahap 5."
            )

    # Mengambil 96 fitur GLCM
    feature_cols = [
        col
        for col in df.columns
        if col.startswith("glcm_")
    ]

    if len(feature_cols) != 96:

        raise ValueError(
            f"Jumlah fitur ditemukan: {len(feature_cols)}.\n"
            "Seharusnya terdapat 96 fitur GLCM."
        )

    # Normalisasi penamaan split
    df["split"] = (
        df["split"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # Memastikan kelas dan kombinasi tidak kosong
    df = df.dropna(
        subset=[
            "combo",
            "sample_id",
            "split",
            "class_name"
        ]
    ).copy()

    # Memastikan split valid
    df = df[
        df["split"].isin(
            ["train", "val", "test"]
        )
    ].copy()

    # Memastikan seluruh fitur numerik
    df[feature_cols] = df[
        feature_cols
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if df[feature_cols].isna().any().any():

        raise ValueError(
            "Terdapat nilai kosong atau non-numerik pada fitur GLCM."
        )

    if not np.isfinite(
        df[feature_cols].to_numpy()
    ).all():

        raise ValueError(
            "Terdapat nilai Infinity atau NaN pada fitur GLCM."
        )

    df = df.reset_index(drop=True)

    if df.empty:

        raise RuntimeError(
            "Dataset Tahap 5 kosong."
        )

    print(
        f"Total sampel : {len(df)}"
    )

    print(
        f"Total fitur  : {len(feature_cols)}"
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
        "\nFeature scaling: menggunakan hasil StandardScaler Tahap 5."
    )

    print(
        "Scaling ulang: TIDAK dilakukan."
    )

    return df, feature_cols


# ==============================================================================
# 4. MEMBANGUN GRID SEARCH
# ==============================================================================

def buat_grid_search(
    X_train,
    y_train,
    X_val=None,
    y_val=None
):

    """
    Jika validation set tersedia:
    Menggunakan PredefinedSplit.

    Training set  : -1 (data pelatihan)
    Validation set:  0 (data validasi)

    Jika validation tidak tersedia:
    Menggunakan StratifiedKFold pada training set.
    """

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
            "Strategi tuning: PredefinedSplit (Train vs Validation)"
        )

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
                "Jumlah sampel per kelas pada training tidak cukup "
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
            f"Strategi tuning: StratifiedKFold ({n_splits} folds)"
        )

    grid = GridSearchCV(

        estimator=SVC(
            decision_function_shape="ovr"
        ),

        param_grid=PARAM_GRID,

        cv=cv_strategy,

        scoring="f1_macro",

        refit=False,

        n_jobs=-1,

        verbose=1,

        error_score="raise"
    )

    grid.fit(
        X_tune,
        y_tune
    )

    return grid


# ==============================================================================
# 5. EVALUASI MODEL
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
# 6. PROSES KLASIFIKASI SETIAP KOMBINASI
# ==============================================================================

def klasifikasi_per_kombinasi(
    df,
    feature_cols
):

    print("\n[2] PROSES KLASIFIKASI SVM")

    rekap_rows = []

    best_model_rows = []

    combinations = sorted(
        df["combo"].dropna().unique()
    )

    for combo_idx, combo in enumerate(
        combinations,
        start=1
    ):

        print("\n" + "=" * 75)

        print(
            f"KOMBINASI {combo_idx}/{len(combinations)}: {combo}"
        )

        print("=" * 75)

        df_combo = df[
            df["combo"] == combo
        ].copy()

        # --------------------------------------------------
        # A. PEMBAGIAN DATA
        # --------------------------------------------------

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
                "[SKIP] Data train atau test tidak tersedia."
            )

            continue

        if train_df["class_name"].nunique() < 2:

            print(
                "[SKIP] Data training hanya memiliki satu kelas."
            )

            continue

        # --------------------------------------------------
        # B. MENGAMBIL FITUR HASIL SCALING TAHAP 5
        # --------------------------------------------------

        X_train = train_df[
            feature_cols
        ].to_numpy()

        y_train = train_df[
            "class_name"
        ].to_numpy()

        X_test = test_df[
            feature_cols
        ].to_numpy()

        y_test = test_df[
            "class_name"
        ].to_numpy()

        X_val = None
        y_val = None

        if not val_df.empty:

            X_val = val_df[
                feature_cols
            ].to_numpy()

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
            f"Jumlah fitur : {len(feature_cols)}"
        )

        # --------------------------------------------------
        # C. GRID SEARCH HYPERPARAMETER
        # --------------------------------------------------

        print(
            "\n[GRID SEARCH] Pencarian hyperparameter terbaik..."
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

        best_cv_f1 = float(
            grid.best_score_
        )

        print(
            f"\nBest Params : {best_params}"
        )

        print(
            f"Best CV F1  : {best_cv_f1:.4f}"
        )

        # --------------------------------------------------
        # D. PELATIHAN MODEL FINAL
        # --------------------------------------------------

        print(
            "\n[TRAINING] Melatih model SVM terbaik..."
        )

        t_train_start = time.perf_counter()

        best_svm = SVC(
            decision_function_shape="ovr",
            **best_params
        )

        # Hanya training set
        best_svm.fit(
            X_train,
            y_train
        )

        train_seconds = (
            time.perf_counter()
            - t_train_start
        )

        # --------------------------------------------------
        # E. EVALUASI VALIDATION
        # --------------------------------------------------

        val_metrics = {}

        y_val_pred = None

        if not val_df.empty:

            y_val_pred = best_svm.predict(
                X_val
            )

            val_metrics = evaluasi_model(
                y_val,
                y_val_pred
            )

        else:

            val_metrics = {
                "accuracy": np.nan,
                "precision_macro": np.nan,
                "recall_macro": np.nan,
                "f1_macro": np.nan
            }

        # --------------------------------------------------
        # F. EVALUASI TEST SET
        # --------------------------------------------------

        print(
            "\n[TESTING] Mengevaluasi data testing..."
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

        # --------------------------------------------------
        # G. CLASSIFICATION REPORT
        # --------------------------------------------------

        report = classification_report(
            y_test,
            y_test_pred,
            digits=4,
            zero_division=0
        )

        print("\nClassification Report (Test):")

        print(report)

        # --------------------------------------------------
        # H. MENAMPILKAN HASIL
        # --------------------------------------------------

        print("\nHASIL EVALUASI:")

        print(
            f"Validation Accuracy  : "
            f"{val_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation F1-macro  : "
            f"{val_metrics['f1_macro']:.4f}"
        )

        print(
            f"Test Accuracy        : "
            f"{test_metrics['accuracy']:.4f}"
        )

        print(
            f"Test Precision       : "
            f"{test_metrics['precision_macro']:.4f}"
        )

        print(
            f"Test Recall          : "
            f"{test_metrics['recall_macro']:.4f}"
        )

        print(
            f"Test F1-macro        : "
            f"{test_metrics['f1_macro']:.4f}"
        )

        print(
            f"Grid Search          : {grid_seconds:.2f} detik"
        )

        print(
            f"Training             : {train_seconds:.2f} detik"
        )

        print(
            f"Prediction           : {pred_seconds:.2f} detik"
        )

        # --------------------------------------------------
        # I. MENYIMPAN MODEL
        # --------------------------------------------------

        safe_combo = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            str(combo)
        )

        model_path = (
            MODEL_DIR
            / f"svm_{safe_combo}.joblib"
        )

        joblib.dump(
            best_svm,
            model_path
        )

        # --------------------------------------------------
        # J. MENYIMPAN PREDIKSI TEST
        # --------------------------------------------------

        test_output = test_df[
            [
                "combo",
                "split",
                "sample_id",
                "class_name"
            ]
        ].copy()

        test_output["y_pred"] = (
            y_test_pred
        )

        test_output.to_csv(
            PREDICTION_DIR
            / f"prediksi_test_{safe_combo}.csv",
            index=False
        )

        # --------------------------------------------------
        # K. MENYIMPAN PREDIKSI VALIDATION
        # --------------------------------------------------

        if not val_df.empty:

            val_output = val_df[
                [
                    "combo",
                    "split",
                    "sample_id",
                    "class_name"
                ]
            ].copy()

            val_output["y_pred"] = (
                y_val_pred
            )

            val_output.to_csv(
                PREDICTION_DIR
                / f"prediksi_val_{safe_combo}.csv",
                index=False
            )

        # --------------------------------------------------
        # L. MENYIMPAN CLASSIFICATION REPORT
        # --------------------------------------------------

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
                f"BEST PARAMS: {best_params}\n\n"
            )

            f.write(
                "CLASSIFICATION REPORT (TEST)\n"
            )

            f.write(report)

        # --------------------------------------------------
        # M. REKAP HASIL
        # --------------------------------------------------

        row = {

            "combo": combo,

            "jumlah_train": len(train_df),

            "jumlah_val": len(val_df),

            "jumlah_test": len(test_df),

            "jumlah_fitur": len(feature_cols),

            "kernel": best_params["kernel"],

            "best_params": str(best_params),

            "best_cv_f1_macro": round(
                best_cv_f1,
                4
            ),

            "val_accuracy": round(
                float(val_metrics["accuracy"]),
                4
            ) if np.isfinite(val_metrics["accuracy"]) else np.nan,

            "val_precision_macro": round(
                float(val_metrics["precision_macro"]),
                4
            ) if np.isfinite(val_metrics["precision_macro"]) else np.nan,

            "val_recall_macro": round(
                float(val_metrics["recall_macro"]),
                4
            ) if np.isfinite(val_metrics["recall_macro"]) else np.nan,

            "val_f1_macro": round(
                float(val_metrics["f1_macro"]),
                4
            ) if np.isfinite(val_metrics["f1_macro"]) else np.nan,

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
                4
            ),

            "pred_time_sec": round(
                pred_seconds,
                4
            ),

            "model_path": str(
                model_path
            )

        }

        rekap_rows.append(row)

        best_model_rows.append(row)

    if not rekap_rows:

        raise RuntimeError(
            "Tidak ada kombinasi yang berhasil diklasifikasikan."
        )

    return (
        pd.DataFrame(rekap_rows),
        pd.DataFrame(best_model_rows)
    )


# ==============================================================================
# 7. MENYIMPAN REKAP HASIL
# ==============================================================================

def simpan_rekap(
    df_rekap,
    df_best
):

    print("\n[3] MENYIMPAN HASIL KLASIFIKASI")

    df_rekap = df_rekap.sort_values(
        by="test_f1_macro",
        ascending=False
    )

    df_rekap.to_csv(
        REKAP_CSV,
        index=False
    )

    df_best = df_best.sort_values(
        by="test_f1_macro",
        ascending=False
    )

    df_best.head(1).to_csv(
        BEST_MODEL_CSV,
        index=False
    )

    print(
        f"\nRekap seluruh kombinasi: {REKAP_CSV}"
    )

    print(
        f"Model dengan F1 tertinggi: {BEST_MODEL_CSV}"
    )

    print("\nPERINGKAT HASIL KLASIFIKASI:")

    print(
        df_rekap[
            [
                "combo",
                "kernel",
                "test_accuracy",
                "test_f1_macro"
            ]
        ].to_string(index=False)
    )


# ==============================================================================
# 8. PROGRAM UTAMA
# ==============================================================================

def main():

    start_time = time.perf_counter()

    print("=" * 75)

    print(
        "TAHAP 6: KLASIFIKASI SVM"
    )

    print(
        "ACUAN: NABABAN ET AL. (2025)"
    )

    print("=" * 75)

    # Membuat direktori output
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

    # 1. Membaca dataset Tahap 5
    df, feature_cols = muat_dataset()

    # 2. Klasifikasi SVM
    df_rekap, df_best = klasifikasi_per_kombinasi(
        df,
        feature_cols
    )

    # 3. Menyimpan hasil
    simpan_rekap(
        df_rekap,
        df_best
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print("\n" + "=" * 75)

    print(
        "TAHAP 6 SELESAI"
    )

    print("=" * 75)

    print(
        f"Jumlah kombinasi berhasil: {len(df_rekap)}"
    )

    print(
        f"Total waktu proses: {elapsed:.2f} detik"
    )

    print(
        f"Lokasi output: {OUTPUT_DIR}"
    )

    print("=" * 75)


if __name__ == "__main__":

    main()
