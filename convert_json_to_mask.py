import os
import json
import cv2
import numpy as np

# 1. Tentukan path folder
image_dir = 'dataset_mc_unet/images'
json_dir = 'dataset_mc_unet/labels_json'
output_mask_dir = 'dataset_mc_unet/masks_2d'

os.makedirs(output_mask_dir, exist_ok=True)

# 2. Pemetaan nama label ke angka piksel (ID Kelas)
# Sesuaikan nama kelas di bawah ini dengan 'label' yang ada di dalam file JSON Anda
CLASS_MAP = {
    "background": 0,
    "leaf": 1,        # Contoh: daun sehat
    "disease": 2,     # Contoh: area penyakit
    "spot": 3         # Tambahkan kelas lain jika ada
}

def convert_json_to_mask(json_path, img_shape):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Buat kanvas hitam 2D (nilai 0 = background) seukuran tinggi & lebar gambar asli
    mask = np.zeros((img_shape[0], img_shape[1]), dtype=np.uint8)
    
    # Iterasi setiap poligon/anotasi di dalam file JSON
    for shape in data.get('shapes', []):
        label_name = shape['label']
        points = np.array(shape['points'], dtype=np.int32)
        
        # Ambil ID kelas (default ke 1 jika nama label tidak terdaftar di CLASS_MAP)
        class_id = CLASS_MAP.get(label_name, 1)
        
        # Gambar poligon terisi ke dalam mask 2D
        cv2.fillPoly(mask, [points], color=class_id)
        
    return mask

# 3. Proses semua file di folder
for filename in os.listdir(image_dir):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        base_name = os.path.splitext(filename)[0]
        img_path = os.path.join(image_dir, filename)
        json_path = os.path.join(json_dir, base_name + '.json')
        
        if not os.path.exists(json_path):
            print(f"[SKIP] File JSON tidak ditemukan untuk: {filename}")
            continue
            
        # Import gambar untuk mendapatkan dimensi (Height, Width)
        image = cv2.imread(img_path)
        h, w = image.shape[:2]
        
        # Konversi JSON ke 2D label image
        mask_2d = convert_json_to_mask(json_path, (h, w))
        
        # Simpan hasil mask dalam format PNG (wajib PNG agar tidak terkompresi/rusak)
        output_path = os.path.join(output_mask_dir, base_name + '.png')
        cv2.imwrite(output_path, mask_2d)

print("Selesai! Semua file JSON berhasil dikonversi menjadi 2D label image.")