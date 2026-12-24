import numpy as np

MESSAGES = {
    "Normal": ("success", "Kondisi terindikasi normal."),
    "Mulai Lelah": ("warning", "Peringatan: terdapat indikasi mulai lelah."),
    "Indikasi Kelelahan Tinggi": ("error", "Peringatan: terdapat indikasi kelelahan tinggi."),
}
RATE = 22050
TONE = 0.5 * np.sin(2 * np.pi * 1500 * np.arange(RATE // 2) / RATE)
