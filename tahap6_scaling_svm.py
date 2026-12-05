from pathlib import Path
import time
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

SVM_DIR = Path("dataset_mc_unet/svm_output")
INPUT_CSV = SVM_DIR / "fitur_glcm_semua_kombinasi.csv"
REKAP_CSV = SVM_DIR / "rekap_svm_glcm.csv"

# Grid parameter mengacu pada kernel Linear, RBF, dan Polynomial di jurnal
PARAM_GRID = [
    {
        "kernel": ["linear"],
        "C": [0.1, 1, 10, 100],
    },
    {
        "kernel": ["rbf"],
        "C": [0.1, 1, 10, 100],
        "gamma": [0.01, 0.1, 1, "scale"],
    },
    {
        "kernel": ["poly"],
        "C": [0.1, 1, 10, 100],
        "gamma": [0.01, 0.1, 1],
        "degree": [2, 3, 4],
        "coef0": [0.0, 1.0],
    },
]


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"File fitur tidak ditemukan: {INPUT_CSV}. Jalankan tahap5_ekstraksi_glcm.py dulu."
        )

    df = pd.read_csv(INPUT_CSV)
    feature_cols = [col for col in df.columns if col.startswith("glcm_")]

    rekap_rows = []

    for combo, df_combo in df.groupby("combo"):
        train_df = df_combo[df_combo["split"] == "train"]
        test_df = df_combo[df_combo["split"] == "test"]

        if train_df.empty or test_df.empty:
            print(f"[Lewati] Kombinasi '{combo}' belum memiliki data train atau test.")
            continue

        X_train = train_df[feature_cols].values
        y_train = train_df["label"].values
        X_test = test_df[feature_cols].values
        y_test = test_df["label"].values

        # WAJIB: fit scaler HANYA pada X_train untuk mencegah data leakage
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        t_train_start = time.perf_counter()
        grid = GridSearchCV(
            estimator=SVC(),
            param_grid=PARAM_GRID,
            cv=5,
            scoring="f1_macro",
            n_jobs=-1,
        )
        grid.fit(X_train_scaled, y_train)
        train_seconds = time.perf_counter() - t_train_start

        t_pred_start = time.perf_counter()
        y_pred = grid.best_estimator_.predict(X_test_scaled)
        pred_seconds = time.perf_counter() - t_pred_start

        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")

        rekap_rows.append({
            "combo": combo,
            "best_params": str(grid.best_params_),
            "cv_best_f1_macro": round(float(grid.best_score_), 4),
            "test_accuracy": round(float(acc), 4),
            "test_f1_macro": round(float(f1_macro), 4),
            "train_time_sec": round(train_seconds, 2),
            "pred_time_sec": round(pred_seconds, 4),
        })

        pred_df = test_df[["combo", "split", "file", "label"]].copy()
        pred_df["y_pred"] = y_pred
        pred_df.to_csv(SVM_DIR / f"prediksi_test_{combo}.csv", index=False)

        print(
            f"[{combo}] Acc: {acc:.4f} | F1-macro: {f1_macro:.4f} | "
            f"Params: {grid.best_params_}"
        )

    df_rekap = pd.DataFrame(rekap_rows).sort_values("test_f1_macro", ascending=False)
    df_rekap.to_csv(REKAP_CSV, index=False)
    print(f"\nRekap tersimpan ke: {REKAP_CSV}")


if __name__ == "__main__":
    main()