from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# TAHAP 7: EVALUASI AKHIR HASIL KLASIFIKASI SVM
# ============================================================

BASE_DIR = Path(r"D:\DATASET_DAUN_TOMAT")

STAGE6_DIR = BASE_DIR / "stage6_svm_classification"
PREDICTION_DIR = STAGE6_DIR / "predictions"

STAGE7_DIR = BASE_DIR / "stage7_evaluasi_svm"

CONFUSION_DIR = STAGE7_DIR / "confusion_matrices"
REPORT_DIR = STAGE7_DIR / "classification_reports"
ERROR_DIR = STAGE7_DIR / "error_analysis"

REKAP_FILE = STAGE7_DIR / "rekap_evaluasi_svm.csv"
REKAP_PER_KELAS_FILE = STAGE7_DIR / "rekap_per_kelas.csv"
REKAP_ERROR_FILE = STAGE7_DIR / "rekap_kesalahan_klasifikasi.csv"
ERROR_DETAIL_FILE = ERROR_DIR / "detail_sampel_salah_klasifikasi.csv"


# ============================================================
# MEMBUAT FOLDER OUTPUT
# ============================================================

def buat_folder():

    for folder in [
        STAGE7_DIR,
        CONFUSION_DIR,
        REPORT_DIR,
        ERROR_DIR
    ]:
        folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# MEMBACA FILE PREDIKSI TEST
# ============================================================

def muat_prediksi_test(file_path):

    df = pd.read_csv(file_path)

    kolom_wajib = [
        "combo",
        "split",
        "sample_id",
        "y_true",
        "y_pred"
    ]

    kolom_hilang = [
        kolom for kolom in kolom_wajib
        if kolom not in df.columns
    ]

    if kolom_hilang:
        raise ValueError(
            f"Kolom tidak ditemukan pada {file_path.name}: "
            f"{kolom_hilang}"
        )

    # Hanya menggunakan data testing
    df = df[df["split"].astype(str).str.lower() == "test"].copy()

    if df.empty:
        raise ValueError(
            f"Tidak ditemukan data test pada {file_path.name}"
        )

    if df[["y_true", "y_pred"]].isnull().any().any():
        raise ValueError(
            f"Ditemukan nilai kosong pada y_true/y_pred: "
            f"{file_path.name}"
        )

    # Menyamakan tipe label agar evaluasi konsisten
    df["y_true"] = df["y_true"].astype(str)
    df["y_pred"] = df["y_pred"].astype(str)

    return df


# ============================================================
# MEMBUAT NAMA FILE YANG AMAN
# ============================================================

def nama_aman_combo(combo):

    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(combo)
    ).strip("_")


# ============================================================
# MENYIMPAN CONFUSION MATRIX
# ============================================================

def simpan_confusion_matrix(
    y_true,
    y_pred,
    labels,
    safe_combo
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    # Menyimpan confusion matrix dalam CSV
    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    cm_df.index.name = "Aktual"
    cm_df.columns.name = "Prediksi"

    cm_csv = CONFUSION_DIR / (
        f"confusion_matrix_{safe_combo}.csv"
    )

    cm_df.to_csv(cm_csv)

    # Membuat visualisasi confusion matrix
    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Prediksi",
        ylabel="Aktual",
        title=f"Confusion Matrix - {safe_combo}"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )

    # Menampilkan jumlah prediksi pada setiap sel
    batas = cm.max() / 2 if cm.max() > 0 else 0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > batas else "black"
            )

    fig.tight_layout()

    cm_png = CONFUSION_DIR / (
        f"confusion_matrix_{safe_combo}.png"
    )

    fig.savefig(
        cm_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return cm


# ============================================================
# EVALUASI METRIK KLASIFIKASI
# ============================================================

def evaluasi_metrik(y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1
    }


# ============================================================
# MENYIMPAN CLASSIFICATION REPORT
# ============================================================

def simpan_classification_report(
    y_true,
    y_pred,
    labels,
    safe_combo
):

    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    # Menyimpan laporan dalam TXT
    report_txt = REPORT_DIR / (
        f"classification_report_{safe_combo}.txt"
    )

    with open(
        report_txt,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"CLASSIFICATION REPORT\n"
            f"Kombinasi: {safe_combo}\n\n"
        )

        file.write(report_text)

    # Menyimpan laporan per kelas dalam CSV
    report_df = pd.DataFrame(report_dict).transpose()

    report_df.index.name = "Kelas"

    report_csv = REPORT_DIR / (
        f"classification_report_{safe_combo}.csv"
    )

    report_df.to_csv(report_csv)

    return report_dict


# ============================================================
# MENGIDENTIFIKASI SAMPEL SALAH KLASIFIKASI
# ============================================================

def analisis_sampel_salah(df, safe_combo):

    salah = df[
        df["y_true"] != df["y_pred"]
    ].copy()

    salah["combo"] = salah["combo"].astype(str)

    salah["status"] = "Salah Klasifikasi"

    salah["kelas_aktual"] = salah["y_true"]
    salah["kelas_prediksi"] = salah["y_pred"]

    return salah


# ============================================================
# PROSES EVALUASI SETIAP KOMBINASI
# ============================================================

def evaluasi_per_kombinasi(file_path):

    mulai = time.time()

    print("\n" + "=" * 65)
    print(f"EVALUASI: {file_path.name}")
    print("=" * 65)

    df = muat_prediksi_test(file_path)

    combo = str(df["combo"].iloc[0])
    safe_combo = nama_aman_combo(combo)

    y_true = df["y_true"].tolist()
    y_pred = df["y_pred"].tolist()

    # Menggunakan gabungan label aktual dan prediksi
    labels = sorted(
        set(y_true) | set(y_pred)
    )

    # Menghitung metrik klasifikasi
    metrik = evaluasi_metrik(
        y_true,
        y_pred
    )

    # Membuat confusion matrix
    cm = simpan_confusion_matrix(
        y_true,
        y_pred,
        labels,
        safe_combo
    )

    # Membuat classification report
    report = simpan_classification_report(
        y_true,
        y_pred,
        labels,
        safe_combo
    )

    # Menghitung jumlah prediksi benar dan salah
    jumlah_data = len(df)

    jumlah_benar = int(
        np.sum(np.array(y_true) == np.array(y_pred))
    )

    jumlah_salah = jumlah_data - jumlah_benar

    # Rekapitulasi evaluasi
    hasil = {
        "combo": combo,
        "jumlah_data_test": jumlah_data,
        "jumlah_prediksi_benar": jumlah_benar,
        "jumlah_prediksi_salah": jumlah_salah,
        "accuracy": metrik["accuracy"],
        "precision_macro": metrik["precision_macro"],
        "recall_macro": metrik["recall_macro"],
        "f1_macro": metrik["f1_macro"]
    }

    # Rekapitulasi metrik setiap kelas
    hasil_per_kelas = []

    for kelas in labels:

        data_kelas = report[kelas]

        hasil_per_kelas.append({
            "combo": combo,
            "kelas": kelas,
            "precision": data_kelas["precision"],
            "recall": data_kelas["recall"],
            "f1_score": data_kelas["f1-score"],
            "support": int(data_kelas["support"])
        })

    # Menghitung jumlah kesalahan untuk setiap pasangan kelas
    hasil_kesalahan = []

    for i, kelas_aktual in enumerate(labels):

        for j, kelas_prediksi in enumerate(labels):

            if i != j and cm[i, j] > 0:

                hasil_kesalahan.append({
                    "combo": combo,
                    "kelas_aktual": kelas_aktual,
                    "kelas_prediksi": kelas_prediksi,
                    "jumlah_kesalahan": int(cm[i, j])
                })

    # Mengumpulkan sampel yang salah diklasifikasikan
    detail_salah = analisis_sampel_salah(
        df,
        safe_combo
    )

    waktu = time.time() - mulai

    hasil["waktu_evaluasi_detik"] = waktu

    print(f"Kombinasi       : {combo}")
    print(f"Jumlah data     : {jumlah_data}")
    print(f"Prediksi benar  : {jumlah_benar}")
    print(f"Prediksi salah  : {jumlah_salah}")
    print(f"Accuracy        : {metrik['accuracy']:.4f}")
    print(f"Precision Macro : {metrik['precision_macro']:.4f}")
    print(f"Recall Macro    : {metrik['recall_macro']:.4f}")
    print(f"F1-Score Macro  : {metrik['f1_macro']:.4f}")
    print(f"Waktu evaluasi  : {waktu:.2f} detik")

    return (
        hasil,
        hasil_per_kelas,
        hasil_kesalahan,
        detail_salah
    )


# ============================================================
# MENYIMPAN SELURUH HASIL EVALUASI
# ============================================================

def simpan_rekap(
    semua_hasil,
    semua_per_kelas,
    semua_kesalahan,
    semua_detail_salah
):

    # Rekap seluruh kombinasi
    rekap = pd.DataFrame(semua_hasil)

    if not rekap.empty:

        rekap = rekap.sort_values(
            by="f1_macro",
            ascending=False
        ).reset_index(drop=True)

        rekap.insert(
            0,
            "peringkat",
            range(1, len(rekap) + 1)
        )

        rekap.to_csv(
            REKAP_FILE,
            index=False
        )

    # Rekap performa setiap kelas
    if semua_per_kelas:

        pd.DataFrame(
            semua_per_kelas
        ).to_csv(
            REKAP_PER_KELAS_FILE,
            index=False
        )

    # Rekap pasangan kelas yang tertukar
    if semua_kesalahan:

        pd.DataFrame(
            semua_kesalahan
        ).to_csv(
            REKAP_ERROR_FILE,
            index=False
        )

    # Detail sampel yang salah diklasifikasikan
    if semua_detail_salah:

        detail = pd.concat(
            semua_detail_salah,
            ignore_index=True
        )

        detail.to_csv(
            ERROR_DETAIL_FILE,
            index=False
        )

    print("\n" + "=" * 65)
    print("REKAPITULASI EVALUASI SELESAI")
    print("=" * 65)

    print(f"Rekap evaluasi       : {REKAP_FILE}")
    print(f"Rekap per kelas      : {REKAP_PER_KELAS_FILE}")
    print(f"Rekap kesalahan      : {REKAP_ERROR_FILE}")
    print(f"Detail sampel salah  : {ERROR_DETAIL_FILE}")

    if not rekap.empty:

        print("\nKOMBINASI DENGAN F1-SCORE MACRO TERTINGGI")
        print("-" * 65)

        print(
            rekap[
                [
                    "peringkat",
                    "combo",
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro"
                ]
            ].head(10).to_string(index=False)
        )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 65)
    print("TAHAP 7: EVALUASI AKHIR KLASIFIKASI SVM")
    print("=" * 65)

    buat_folder()

    if not PREDICTION_DIR.exists():

        raise FileNotFoundError(
            f"Folder prediksi tidak ditemukan: {PREDICTION_DIR}"
        )

    daftar_file = sorted(
        PREDICTION_DIR.glob("prediksi_test_*.csv")
    )

    if not daftar_file:

        raise FileNotFoundError(
            "Tidak ditemukan file prediksi_test_*.csv "
            f"di folder: {PREDICTION_DIR}"
        )

    print(f"\nJumlah file prediksi ditemukan: {len(daftar_file)}")

    semua_hasil = []
    semua_per_kelas = []
    semua_kesalahan = []
    semua_detail_salah = []

    for nomor, file_path in enumerate(daftar_file, start=1):

        print(
            f"\nProses {nomor}/{len(daftar_file)}"
        )

        (
            hasil,
            per_kelas,
            kesalahan,
            detail_salah
        ) = evaluasi_per_kombinasi(file_path)

        semua_hasil.append(hasil)

        semua_per_kelas.extend(per_kelas)

        semua_kesalahan.extend(kesalahan)

        if not detail_salah.empty:
            semua_detail_salah.append(detail_salah)

    simpan_rekap(
        semua_hasil,
        semua_per_kelas,
        semua_kesalahan,
        semua_detail_salah
    )

    print("\n" + "=" * 65)
    print("SELURUH PROSES TAHAP 7 BERHASIL")
    print("=" * 65)


if __name__ == "__main__":
    main()
