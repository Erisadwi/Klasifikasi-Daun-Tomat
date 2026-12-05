from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

# ==============================================================================
# KONFIGURASI DIREKTORI & GRID SEARCH SVM (NABABAN ET AL., 2025)
# ==============================================================================
BASE_DIR = Path("dataset_mc_unet")
SVM_DIR = BASE_DIR / "svm_output"
INPUT_CSV = SVM_DIR / "fitur_glcm_semua_kombinasi.csv"
REKAP_CSV = SVM_DIR / "rekap_svm_glcm.csv"

# Grid kernel & hyperparameter mengacu pada Tabel IV jurnal Nababan et al. (2025)
PARAM_GRID = [
    {
        "kernel": ["linear"],
        "C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
    },
    {
        "kernel": ["rbf"],
        "C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
        "gamma": [0.001, 0.01, 0.1, 1],
    },
    {
        "kernel": ["poly"],
        "C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
        "gamma": [0.001, 0.01, 0.1, 1],
        "degree": [2, 3, 4, 5],
        "coef0": [0.0, 0.1, 0.5, 1.0],
    },
]


def main():
  print("=" * 75, flush=True)
  print("TAHAP 6: FEATURE SCALING & GRID SEARCH SVM (NABABAN ET AL., 2025)", flush=True)
  print("=" * 75, flush=True)

  if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"File fitur tidak ditemukan: {INPUT_CSV}. Jalankan"
        " tahap5_ekstraksi_glcm.py dahulu."
    )

  df = pd.read_csv(INPUT_CSV)
  feature_cols = [col for col in df.columns if col.startswith("glcm_")]
  if not feature_cols:
    raise RuntimeError("Kolom fitur 'glcm_*' tidak ditemukan di CSV input.")

  rekap_rows = []

  for combo, df_combo in df.groupby("combo"):
    train_df = df_combo[df_combo["split"] == "train"].copy()
    val_df = df_combo[df_combo["split"] == "val"].copy()
    test_df = df_combo[df_combo["split"] == "test"].copy()

    if train_df.empty or test_df.empty:
      print(f"[Lewati] Kombinasi '{combo}' tidak memiliki data train/test.", flush=True)
      continue

    X_train = train_df[feature_cols].values
    y_train = train_df["label"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    # 1. FEATURE SCALING: fit HANYA pada X_train (anti data leakage)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 2. TUNING HYPERPARAMETER SVM: gunakan val set jika tersedia (PredefinedSplit),
    # sehingga sampel augmentasi di train tidak bocor ke validasi
    t_grid_start = time.perf_counter()
    if not val_df.empty:
      X_val = val_df[feature_cols].values
      y_val = val_df["label"].values
      X_val_scaled = scaler.transform(X_val)

      X_tune = np.vstack([X_train_scaled, X_val_scaled])
      y_tune = np.concatenate([y_train, y_val])
      test_fold = np.concatenate([
          np.full(len(X_train_scaled), -1, dtype=int),
          np.zeros(len(X_val_scaled), dtype=int),
      ])
      cv_strategy = PredefinedSplit(test_fold=test_fold)

      grid = GridSearchCV(
          estimator=SVC(decision_function_shape="ovr"),
          param_grid=PARAM_GRID,
          cv=cv_strategy,
          scoring="f1_macro",
          refit=False,  # jangan refit pakai val agar parameter tetap murni dari train
          n_jobs=-1,
      )
      grid.fit(X_tune, y_tune)
      val_best_f1 = float(grid.best_score_)
    else:
      grid = GridSearchCV(
          estimator=SVC(decision_function_shape="ovr"),
          param_grid=PARAM_GRID,
          cv=5,
          scoring="f1_macro",
          refit=False,
          n_jobs=-1,
      )
      grid.fit(X_train_scaled, y_train)
      val_best_f1 = float(grid.best_score_)

    grid_seconds = time.perf_counter() - t_grid_start

    # 3. LATIH MODEL FINAL DENGAN PARAMETER TERBAIK HANYA PADA X_train_scaled
    t_train_start = time.perf_counter()
    best_svm = SVC(decision_function_shape="ovr", **grid.best_params_)
    best_svm.fit(X_train_scaled, y_train)
    train_seconds = time.perf_counter() - t_train_start

    # Evaluasi pada validation set (jika ada)
    if not val_df.empty:
      y_val_pred = best_svm.predict(X_val_scaled)
      val_acc = accuracy_score(y_val, y_val_pred)
      val_f1 = f1_score(y_val, y_val_pred, average="macro")
    else:
      val_acc, val_f1 = np.nan, val_best_f1

    # 4. PREDIKSI & EVALUASI PADA TEST SET MURNI
    t_pred_start = time.perf_counter()
    y_test_pred = best_svm.predict(X_test_scaled)
    pred_seconds = time.perf_counter() - t_pred_start

    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average="macro")

    print(f"\nKombinasi: {combo}", flush=True)
    print(f"  Best Params : {grid.best_params_}", flush=True)
    print(f"  Val  Acc    : {val_acc:.4f} | Val  F1-macro: {val_f1:.4f}", flush=True)
    print(f"  Test Acc    : {test_acc:.4f} | Test F1-macro: {test_f1:.4f}", flush=True)
    print(
        f"  Waktu       : GridSearch {grid_seconds:.2f}s | Train"
        f" {train_seconds:.4f}s | Pred {pred_seconds:.4f}s",
        flush=True,
    )
    print("\nClassification Report (Test Set):", flush=True)
    print(classification_report(y_test, y_test_pred, digits=4), flush=True)

    rekap_rows.append({
        "combo": combo,
        "jumlah_train": len(X_train),
        "jumlah_val": len(val_df),
        "jumlah_test": len(X_test),
        "best_params": str(grid.best_params_),
        "val_accuracy": round(float(val_acc), 4),
        "val_f1_macro": round(float(val_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_f1_macro": round(float(test_f1), 4),
        "grid_search_sec": round(grid_seconds, 2),
        "train_time_sec": round(train_seconds, 4),
        "pred_time_sec": round(pred_seconds, 4),
    })

    # Simpan prediksi test set & val set untuk diserahkan ke Orang 4
    pred_test_df = test_df[
        ["combo", "split", "sample_id", "file", "label"]
    ].copy()
    pred_test_df["y_pred"] = y_test_pred
    pred_test_df.to_csv(SVM_DIR / f"prediksi_test_{combo}.csv", index=False)

    if not val_df.empty:
      pred_val_df = val_df[
          ["combo", "split", "sample_id", "file", "label"]
      ].copy()
      pred_val_df["y_pred"] = y_val_pred
      pred_val_df.to_csv(SVM_DIR / f"prediksi_val_{combo}.csv", index=False)

  df_rekap = pd.DataFrame(rekap_rows).sort_values(
      "test_f1_macro", ascending=False
  )
  df_rekap.to_csv(REKAP_CSV, index=False)
  print("-" * 75, flush=True)
  print(f"Rekap hasil SVM tersimpan ke: {REKAP_CSV}", flush=True)
  print("=" * 75, flush=True)


if __name__ == "__main__":
  main()