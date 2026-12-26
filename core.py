"""Inti aplikasi: praproses, pemisahan biji, model CNN (ONNX), dan metrik."""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

UKURAN = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

NAMA_KELAS = {
    "pure": "Normal / utuh",
    "broken": "Pecah / rusak",
    "silkcut": "Retak kulit (silkcut)",
    "discolored": "Berubah warna",
}


def praproses(bgr):
    """HARUS sama persis dengan fungsi di notebook pelatihan."""
    h, w = bgr.shape[:2]
    s = max(h, w)
    atas, kiri = (s - h) // 2, (s - w) // 2
    kotak = cv2.copyMakeBorder(bgr, atas, s - h - atas, kiri, s - w - kiri, cv2.BORDER_REPLICATE)
    kotak = cv2.resize(kotak, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(kotak, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


def cek_mutu_foto(bgr):
    """Peringatan kualitas foto (heuristik, tidak mengubah prediksi)."""
    abu = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = 800 / max(abu.shape)
    if k < 1:
        abu = cv2.resize(abu, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    pesan = []
    if abu.mean() < 60:
        pesan.append("Foto terlalu gelap.")
    if (abu > 250).mean() > 0.6:
        pesan.append("Foto sangat terang; periksa apakah detail biji masih terlihat.")
    if cv2.Laplacian(abu, cv2.CV_64F).var() < 15:
        pesan.append("Foto mungkin buram. Tahan kamera agar stabil.")
    return pesan


def pisahkan_biji(bgr):
    """Cari biji pada foto nampan (latar polos, biji tidak bersentuhan).

    Mengembalikan daftar dict: kotak=(x, y, w, h) pada foto asli, menempel=bool.
    """
    skala = min(1.0, 1600 / max(bgr.shape[:2]))
    kecil = cv2.resize(bgr, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(kecil, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    tepi = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3),
                           lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    latar = np.median(tepi, axis=0)
    beda = (lab - latar) * np.array([0.5, 1.0, 1.0], np.float32)  # redam pengaruh bayangan
    jarak = np.clip(np.linalg.norm(beda, axis=2), 0, 255).astype(np.uint8)
    ambang, _ = cv2.threshold(jarak, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(jarak, max(ambang, 14), 255, cv2.THRESH_BINARY)
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, el)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, el, iterations=2)
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    luas_foto = mask.size
    kandidat = [c for c in kontur if cv2.contourArea(c) > luas_foto * 0.0004]
    if not kandidat:
        return []
    median = float(np.median([cv2.contourArea(c) for c in kandidat]))
    hasil = []
    for c in kandidat:
        luas = cv2.contourArea(c)
        if luas < median * 0.25:
            continue
        x, y, w, h = cv2.boundingRect(c)
        padat = luas / max(cv2.contourArea(cv2.convexHull(c)), 1)
        menempel = luas > median * 1.8 or (padat < 0.8 and luas > median * 1.3)
        hasil.append({"kotak": tuple(int(round(v / skala)) for v in (x, y, w, h)),
                      "menempel": bool(menempel)})
    # urut baris demi baris agar nomor mudah dicari di nampan
    if hasil:
        tinggi = float(np.median([d["kotak"][3] for d in hasil]))
        hasil.sort(key=lambda d: (int((d["kotak"][1] + d["kotak"][3] / 2) // max(tinggi, 1)), d["kotak"][0]))
    return hasil


def potong(bgr, kotak, margin=0.2):
    x, y, w, h = kotak
    m = int(max(w, h) * margin)
    return bgr[max(0, y - m):y + h + m, max(0, x - m):x + w + m].copy()


class Model:
    """Memuat model.onnx + labels.json (+ model_config.json) dari folder model/."""

    def __init__(self, folder):
        folder = Path(folder)
        berkas, label = folder / "model.onnx", folder / "labels.json"
        if not berkas.exists() or not label.exists():
            raise FileNotFoundError("Model belum dipasang.")
        data = berkas.read_bytes()
        self.kelas = json.loads(label.read_text(encoding="utf-8"))
        if not isinstance(self.kelas, list) or len(self.kelas) < 2 or not all(isinstance(k, str) for k in self.kelas):
            raise ValueError("labels.json harus berupa daftar nama kelas.")
        self.id = hashlib.sha256(data).hexdigest()[:10]

        # tanpa model_config.json (model lama): keluaran logit dan TTA aktif
        berkas_atur = folder / "model_config.json"
        atur = json.loads(berkas_atur.read_text(encoding="utf-8")) if berkas_atur.exists() else {}
        if atur:
            if atur.get("model_id") != self.id:
                raise ValueError("model_config.json bukan milik model.onnx ini.")
            if (atur.get("kelas") != self.kelas or atur.get("ukuran_input") != [UKURAN, UKURAN, 3]
                    or not np.allclose(atur.get("mean"), MEAN) or not np.allclose(atur.get("std"), STD)):
                raise ValueError("Praproses atau urutan kelas di model_config.json tidak cocok dengan aplikasi.")
        self.probabilitas = atur.get("keluaran") == "probabilitas"
        self.tta = bool(atur.get("tta", True))
        self.ambang = float(atur.get("ambang_keyakinan", 0.80))

        self.sesi = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
        self.masukan = self.sesi.get_inputs()[0].name
        uji = self._maju(praproses(np.zeros((UKURAN, UKURAN, 3), np.uint8))[None])
        if uji.size != len(self.kelas):
            raise ValueError(f"Keluaran model {uji.size} kelas, tetapi labels.json berisi {len(self.kelas)}.")

    def _maju(self, x):
        z = self.sesi.run(None, {self.masukan: np.ascontiguousarray(x)})[0].reshape(-1)
        if self.probabilitas:
            return z
        p = np.exp(z - z.max())
        return p / p.sum()

    def prediksi(self, bgr):
        """Probabilitas per kelas. TTA (rata-rata 4 orientasi) mengikuti model_config.json."""
        x = praproses(bgr)[None]
        # balik tensor setelah praproses, sama seperti evaluasi di notebook
        varian = [x, x[..., ::-1], x[..., ::-1, :], x[..., ::-1, ::-1]] if self.tta else [x]
        p = sum(self._maju(v) for v in varian) / len(varian)
        return {k: float(x) for k, x in zip(self.kelas, p)}


def wilson(berhasil, n, z=1.96):
    """Selang kepercayaan 95% untuk proporsi."""
    if n == 0:
        return None
    p = berhasil / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - r) / d), min(1.0, (c + r) / d)


def metrik(matriks, kelas):
    """matriks[i][j] = jumlah label asli i yang diprediksi j."""
    n = sum(map(sum, matriks))
    if n == 0:
        return None
    benar = sum(matriks[i][i] for i in range(len(kelas)))
    rinci = []
    for i, k in enumerate(kelas):
        tp = matriks[i][i]
        asli = sum(matriks[i])
        pred = sum(b[i] for b in matriks)
        presisi = tp / pred if pred else 0.0
        recall = tp / asli if asli else 0.0
        f1 = 2 * presisi * recall / (presisi + recall) if presisi + recall else 0.0
        rinci.append({"kelas": k, "presisi": presisi, "recall": recall, "f1": f1, "jumlah": asli})
    ada = [r for r in rinci if r["jumlah"]]
    return {"n": n, "benar": benar, "akurasi": benar / n, "selang": wilson(benar, n),
            "f1_makro": sum(r["f1"] for r in ada) / len(ada), "rinci": rinci,
            "matriks": matriks, "kelas": kelas, "kelas_kosong": len(rinci) - len(ada)}
