from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd

# experiment_output
INPUT_DIR = Path("dataset_mc_unet/experiment_output")
OUTPUT_DIR = Path("dataset_mc_unet/svm_output")
OUTPUT_CSV = OUTPUT_DIR / "fitur_glcm_semua_kombinasi.csv"

DISTANCES = [1, 2, 3]
ANGLES = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]  # 0°, 45°, 90°, 135°
GLCM_PROPS = [
    "contrast",
    "ASM",
    "energy",
    "correlation",
    "homogeneity",
    "dissimilarity",
]


def hitung_glcm_8_fitur(img_path: Path, levels: int = 256) -> np.ndarray:
    """Menghitung 8 fitur statistik GLCM per kombinasi jarak dan sudut."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Gagal membaca gambar: {img_path}")

    if levels < 256:
        img = np.floor(img.astype(np.float32) / 256.0 * levels).astype(np.uint8)
        img = np.clip(img, 0, levels - 1)

    # skimage graycomatrix menghitung matriks co-occurrence per (distance, angle)
    # dengan symmetric=True & normed=True sesuai langkah simetri + normalisasi jurnal
    from skimage.feature import graycomatrix, graycoprops

    glcm = graycomatrix(
        img,
        distances=DISTANCES,
        angles=ANGLES,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    fitur_bagian = [graycoprops(glcm, prop).ravel() for prop in GLCM_PROPS]

    entropy_vals = []
    autocorr_vals = []
    idx_grid = np.arange(levels, dtype=np.float64)
    i_mat, j_mat = np.meshgrid(idx_grid, idx_grid, indexing="ij")

    for d_idx in range(len(DISTANCES)):
        for a_idx in range(len(ANGLES)):
            P = glcm[:, :, d_idx, a_idx]
            mask = P > 0
            entropy_vals.append(-np.sum(P[mask] * np.log(P[mask])))
            autocorr_vals.append(np.sum(i_mat * j_mat * P))

    fitur_bagian.append(np.array(entropy_vals, dtype=np.float64))
    fitur_bagian.append(np.array(autocorr_vals, dtype=np.float64))

    return np.concatenate(fitur_bagian)


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Folder input tidak ditemukan: {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    rows = []
    image_files = sorted(INPUT_DIR.rglob("*.png"))

    for img_path in image_files:
        rel_parts = img_path.relative_to(INPUT_DIR).parts
        # Asumsi struktur: <combo>/<split>/<label>/nama_file.png
        if len(rel_parts) < 4:
            continue

        combo, split, label = rel_parts[0], rel_parts[1], rel_parts[2]
        fitur = hitung_glcm_8_fitur(img_path, levels=256)

        row = {
            "combo": combo,
            "split": split,
            "label": label,
            "file": img_path.name,
        }
        for idx, val in enumerate(fitur):
            row[f"glcm_{idx}"] = float(val)
        rows.append(row)

    if not rows:
        raise RuntimeError(
            "Tidak ada gambar .png yang cocok dengan pola <combo>/<split>/<label>/*.png. "
            "Cek kembali struktur folder di dalam experiment_output."
        )

    df_fitur = pd.DataFrame(rows)
    df_fitur.to_csv(OUTPUT_CSV, index=False)

    elapsed = time.perf_counter() - start_time
    print(f"Ekstraksi selesai dalam {elapsed:.2f} detik.")
    print(f"Total data tersimpan: {len(df_fitur)} baris -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()