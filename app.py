"""CornVision - aplikasi penyortiran benih jagung berbasis citra."""
import csv
import hashlib
import io
import json
import os
import shutil
import sqlite3
import tempfile
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from flask import (Flask, Response, abort, flash, g, redirect, render_template,
                   request, send_from_directory, url_for)

import core

AKAR = Path(__file__).resolve().parent
DATA = Path(os.environ.get("CORNVISION_DATA", AKAR / "data"))
DIR_MODEL = Path(os.environ.get("CORNVISION_MODEL", AKAR / "model"))
GAMBAR = DATA / "gambar"
GAMBAR.mkdir(parents=True, exist_ok=True)
DIR_MODEL.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
app.secret_key = os.urandom(24)

SKEMA = """
CREATE TABLE IF NOT EXISTS sesi(id INTEGER PRIMARY KEY, waktu TEXT, lot TEXT, jenis TEXT,
  mode TEXT, model_id TEXT, ambang REAL);
CREATE TABLE IF NOT EXISTS foto(id INTEGER PRIMARY KEY, sesi_id INTEGER, nama TEXT, berkas TEXT, catatan TEXT);
CREATE TABLE IF NOT EXISTS biji(id INTEGER PRIMARY KEY, sesi_id INTEGER, foto_id INTEGER, nomor INTEGER,
  berkas TEXT, sidik TEXT, prediksi TEXT, keyakinan REAL, probabilitas TEXT, keputusan TEXT, asli TEXT);
CREATE TABLE IF NOT EXISTS tumbuh(id INTEGER PRIMARY KEY, tanggal TEXT, lot TEXT, kelompok TEXT,
  ditanam INTEGER, tumbuh INTEGER, hari INTEGER, media TEXT);
CREATE TABLE IF NOT EXISTS atur(kunci TEXT PRIMARY KEY, nilai TEXT);
"""
KELOMPOK = {"tanpa": "Belum dipilah", "layak": "Lolos (layak tanam)", "ditolak": "Disisihkan"}
KEPUTUSAN = {"layak": "Layak tanam", "tidak": "Sisihkan", "periksa": "Cek sendiri"}


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DATA / "cornvision.db")
        g.db.row_factory = sqlite3.Row
        g.db.executescript(SKEMA)
    return g.db


@app.teardown_appcontext
def tutup(_):
    if "db" in g:
        g.db.close()


@app.before_request
def asal_sama():
    # tolak kiriman formulir dari situs lain
    asal = request.headers.get("Origin")
    if request.method == "POST" and asal and urlparse(asal).netloc != request.host:
        abort(403)


_cache = {"kunci": None, "model": None, "galat": None}


def muat_model():
    berkas = [DIR_MODEL / n for n in ("model.onnx", "labels.json", "model_config.json")]
    kunci = tuple(b.stat().st_mtime_ns if b.exists() else 0 for b in berkas)
    if kunci != _cache["kunci"]:
        _cache.update(kunci=kunci, model=None, galat=None)
        try:
            _cache["model"] = core.Model(DIR_MODEL)
        except FileNotFoundError:
            pass
        except Exception as e:  # model rusak / tidak cocok
            _cache["galat"] = str(e)
    return _cache["model"]


def pengaturan():
    isi = {r["kunci"]: json.loads(r["nilai"]) for r in db().execute("SELECT * FROM atur")}
    model = muat_model()
    return {"ambang": isi.get("ambang", model.ambang if model else 0.80), "layak": isi.get("layak", ["pure"])}


def nama(k):
    return core.NAMA_KELAS.get(k, k)


@app.context_processor
def umum():
    return {"nama": nama, "model_aktif": muat_model(), "KEPUTUSAN": KEPUTUSAN, "KELOMPOK": KELOMPOK}


app.template_filter("persen")(lambda x: "-" if x is None else f"{x * 100:.1f}%")
app.template_filter("rupiah")(lambda x: "Rp " + f"{x:,.0f}".replace(",", "."))


def baca_gambar(data):
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # orientasi EXIF diterapkan


def simpan(bgr, maks=1600):
    k = min(1.0, maks / max(bgr.shape[:2]))
    if k < 1:
        bgr = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    nm = uuid.uuid4().hex + ".jpg"
    if not cv2.imwrite(str(GAMBAR / nm), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        # path dengan karakter non-ASCII di Windows
        (GAMBAR / nm).write_bytes(cv2.imencode(".jpg", bgr)[1].tobytes())
    return nm


def putuskan(pred, yakin, atur):
    if yakin < atur["ambang"]:
        return "periksa"
    return "layak" if pred in atur["layak"] else "tidak"


def nilai_biji(model, potongan, atur):
    p = model.prediksi(potongan)
    pred = max(p, key=p.get)
    return pred, p[pred], p, putuskan(pred, p[pred], atur)


def tambah_biji(sesi, foto, nomor, potongan, sidik, hasil, asli=None):
    pred, yakin, p, kep = hasil
    db().execute("INSERT INTO biji(sesi_id,foto_id,nomor,berkas,sidik,prediksi,keyakinan,probabilitas,keputusan,asli)"
                 " VALUES(?,?,?,?,?,?,?,?,?,?)",
                 (sesi, foto, nomor, simpan(potongan, 600), sidik, pred, yakin, json.dumps(p), kep, asli))


def sesi_baru(lot, jenis, mode, model, atur):
    return db().execute("INSERT INTO sesi(waktu,lot,jenis,mode,model_id,ambang) VALUES(?,?,?,?,?,?)",
                        (datetime.now().strftime("%Y-%m-%d %H:%M"), lot, jenis, mode, model.id, atur["ambang"])).lastrowid


@app.get("/")
def beranda():
    model = muat_model()
    r = db().execute("SELECT COUNT(b.id) total, SUM(b.keputusan='layak') layak FROM biji b "
                     "JOIN sesi s ON s.id=b.sesi_id WHERE s.jenis='sortir'").fetchone()
    catat = {"total": r["total"], "layak": r["layak"] or 0, "akurasi": None, "uji": 0}
    try:  # hanya angka milik model yang sedang terpasang
        m = json.loads((DIR_MODEL / "metrics.json").read_text(encoding="utf-8"))
        if model and m["model_id"] == model.id:
            h = core.metrik(m["pipeline_final"]["matriks_uji"], m["kelas"])
            catat.update(akurasi=h["akurasi"], uji=h["n"])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return render_template("beranda.html", catat=catat, galat=None if model else _cache["galat"])


@app.post("/sortir")
def sortir():
    model = muat_model()
    if not model:
        flash("Modelnya belum ada. Pasang dulu di halaman ini.")
        return redirect(url_for("halaman_model"))
    berkas = [f for f in request.files.getlist("foto") if f.filename]
    lot = request.form.get("lot", "").strip()
    mode = request.form.get("mode", "nampan")
    if not berkas or not lot:
        flash("Isi nama kelompok benih dan pilih minimal satu foto.")
        return redirect(url_for("beranda"))
    atur = pengaturan()
    sid = sesi_baru(lot, "sortir", mode, model, atur)
    nomor = 0
    for f in berkas:
        data = f.read()
        bgr = baca_gambar(data)
        if bgr is None:
            flash(f"{f.filename}: tidak bisa dibuka. Pakai foto JPG atau PNG (bukan HEIC).")
            continue
        catatan = core.cek_mutu_foto(bgr)
        if mode == "satu":
            daftar = [{"kotak": None, "menempel": False}]
        else:
            daftar = core.pisahkan_biji(bgr)
            if not daftar:
                catatan.append("Bijinya tidak ketemu. Coba latar polos yang warnanya beda jauh dari jagung.")
        fid = db().execute("INSERT INTO foto(sesi_id,nama,berkas,catatan) VALUES(?,?,?,'')",
                           (sid, f.filename, "")).lastrowid
        anotasi = bgr.copy()
        tebal = max(2, max(bgr.shape[:2]) // 500)
        menempel = 0
        for d in daftar:
            if d["menempel"]:
                menempel += 1
                x, y, w, h = d["kotak"]
                cv2.rectangle(anotasi, (x, y), (x + w, y + h), (160, 0, 160), tebal)
                cv2.putText(anotasi, "?", (x, y + h), cv2.FONT_HERSHEY_SIMPLEX, tebal * 0.5, (160, 0, 160), tebal)
                continue
            nomor += 1
            potongan = bgr if d["kotak"] is None else core.potong(bgr, d["kotak"])
            hasil = nilai_biji(model, potongan, atur)
            tambah_biji(sid, fid, nomor, potongan, hashlib.sha256(potongan.tobytes()).hexdigest(), hasil)
            if d["kotak"]:
                x, y, w, h = d["kotak"]
                warna = {"layak": (40, 150, 40), "tidak": (30, 30, 220), "periksa": (0, 150, 240)}[hasil[3]]
                cv2.rectangle(anotasi, (x, y), (x + w, y + h), warna, tebal)
                cv2.putText(anotasi, str(nomor), (x, max(y - tebal * 2, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                            tebal * 0.35, warna, tebal)
        if menempel:
            catatan.append(f"{menempel} tumpukan biji yang menempel (kotak ungu) belum diperiksa. Renggangkan lalu foto lagi.")
        db().execute("UPDATE foto SET berkas=?, catatan=? WHERE id=?", (simpan(anotasi), " ".join(catatan), fid))
    if nomor == 0:
        db().rollback()
        flash("Belum ada biji yang bisa diperiksa. Cek latar, jarak antarbiji, dan format fotonya.")
        return redirect(url_for("beranda"))
    db().commit()
    return redirect(url_for("hasil", sid=sid))


def ambil_sesi(sid):
    s = db().execute("SELECT * FROM sesi WHERE id=?", (sid,)).fetchone()
    if not s:
        abort(404)
    return s


@app.get("/hasil/<int:sid>")
def hasil(sid):
    s = ambil_sesi(sid)
    foto = db().execute("SELECT * FROM foto WHERE sesi_id=?", (sid,)).fetchall()
    biji = db().execute("SELECT * FROM biji WHERE sesi_id=? ORDER BY nomor", (sid,)).fetchall()
    hitung = {k: sum(b["keputusan"] == k for b in biji) for k in KEPUTUSAN}
    per_kelas = {}
    for b in biji:
        per_kelas[b["prediksi"]] = per_kelas.get(b["prediksi"], 0) + 1
    kelas = list(json.loads(biji[0]["probabilitas"])) if biji else []
    return render_template("hasil.html", s=s, foto=foto, biji=biji, hitung=hitung,
                           per_kelas=per_kelas, kelas=kelas, total=len(biji))


@app.post("/verifikasi/<int:sid>")
def verifikasi(sid):
    ambil_sesi(sid)
    for b in db().execute("SELECT id, probabilitas FROM biji WHERE sesi_id=?", (sid,)).fetchall():
        v = request.form.get(f"asli_{b['id']}")
        if v is None:
            continue
        if v and v != "abaikan" and v not in json.loads(b["probabilitas"]):
            abort(400)
        db().execute("UPDATE biji SET asli=? WHERE id=?", (v or None, b["id"]))
    db().commit()
    flash("Jawaban Anda sudah disimpan. Ketepatannya bisa dilihat di menu Cek ketepatan.")
    return redirect(url_for("hasil", sid=sid))


@app.route("/riwayat")
def riwayat():
    baris = db().execute("""SELECT s.*, COUNT(b.id) total, SUM(b.keputusan='layak') layak,
        SUM(b.keputusan='tidak') tidak, SUM(b.keputusan='periksa') periksa, COUNT(b.asli) verif
        FROM sesi s LEFT JOIN biji b ON b.sesi_id=s.id GROUP BY s.id ORDER BY s.id DESC""").fetchall()
    return render_template("riwayat.html", baris=baris)


@app.post("/hapus/<int:sid>")
def hapus(sid):
    ambil_sesi(sid)
    for tabel in ("biji", "foto"):
        for r in db().execute(f"SELECT berkas FROM {tabel} WHERE sesi_id=?", (sid,)).fetchall():
            if r["berkas"]:
                (GAMBAR / r["berkas"]).unlink(missing_ok=True)
        db().execute(f"DELETE FROM {tabel} WHERE sesi_id=?", (sid,))
    db().execute("DELETE FROM sesi WHERE id=?", (sid,))
    db().commit()
    return redirect(url_for("riwayat"))


@app.get("/ekspor.csv")
def ekspor():
    keluaran = io.StringIO()
    w = csv.writer(keluaran)
    w.writerow(["sesi", "waktu", "lot", "jenis", "model", "ambang", "nomor", "prediksi", "keyakinan",
                "keputusan", "label_asli"])
    aman = lambda t: "'" + t if t.startswith(("=", "+", "-", "@")) else t  # cegah rumus di Excel
    for r in db().execute("""SELECT s.id, s.waktu, s.lot, s.jenis, s.model_id, s.ambang, b.nomor, b.prediksi,
            b.keyakinan, b.keputusan, b.asli FROM biji b JOIN sesi s ON s.id=b.sesi_id ORDER BY s.id, b.nomor"""):
        v = list(r)
        v[2] = aman(v[2])
        w.writerow(v)
    return Response("﻿" + keluaran.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=cornvision.csv"})


@app.route("/pengujian")
def pengujian():
    model = muat_model()
    sumber = request.args.get("sumber", "uji")
    if sumber not in ("uji", "sortir"):
        sumber = "uji"
    lapangan = biner = None
    total = diabaikan = 0
    if model:
        kelas = model.kelas
        atur = pengaturan()
        baris = db().execute("SELECT b.prediksi, b.asli, b.keputusan FROM biji b JOIN sesi s ON s.id=b.sesi_id "
                             "WHERE s.model_id=? AND s.jenis=?", (model.id, sumber)).fetchall()
        total = len(baris)
        m = [[0] * len(kelas) for _ in kelas]
        biner = {"layak": {"layak": 0, "tidak": 0, "periksa": 0}, "tidak": {"layak": 0, "tidak": 0, "periksa": 0}}
        for r in baris:
            if r["asli"] == "abaikan":
                diabaikan += 1
            elif r["asli"] in kelas:
                m[kelas.index(r["asli"])][kelas.index(r["prediksi"])] += 1
                biner["layak" if r["asli"] in atur["layak"] else "tidak"][r["keputusan"]] += 1
        lapangan = core.metrik(m, kelas)
    latih = galat = None
    berkas = DIR_MODEL / "metrics.json"
    if model and berkas.exists():
        try:
            latih = json.loads(berkas.read_text(encoding="utf-8"))
            if latih.get("model_id") != model.id:
                latih, galat = None, "metrics.json bukan milik model yang terpasang, jadi tidak ditampilkan."
            else:
                for v in latih["model"].values():
                    v["hasil"] = core.metrik(v["matriks_uji"], latih["kelas"])
                if "pipeline_final" in latih:
                    latih["final"] = core.metrik(latih["pipeline_final"]["matriks_uji"], latih["kelas"])
        except (ValueError, KeyError, TypeError, IndexError):
            latih, galat = None, "metrics.json tidak bisa dibaca."
    return render_template("pengujian.html", sumber=sumber, lapangan=lapangan, biner=biner, total=total,
                           diabaikan=diabaikan, latih=latih, galat=galat,
                           kurva=latih is not None and (DIR_MODEL / "kurva.png").exists())


@app.post("/uji")
def uji():
    """Pengujian dengan foto berlabel yang tidak dipakai saat pelatihan."""
    model = muat_model()
    label = request.form.get("label")
    if not model or label not in model.kelas:
        abort(400)
    atur = pengaturan()
    sudah = {r[0] for r in db().execute("SELECT b.sidik FROM biji b JOIN sesi s ON s.id=b.sesi_id "
                                        "WHERE s.jenis='uji' AND s.model_id=?", (model.id,))}
    sid, n, lewat = None, 0, 0
    for f in request.files.getlist("foto"):
        data = f.read()
        bgr = baca_gambar(data)
        sidik = hashlib.sha256(data).hexdigest()
        if bgr is None or sidik in sudah:
            lewat += 1
            continue
        if sid is None:
            sid = sesi_baru(f"Uji: {nama(label)}", "uji", "satu", model, atur)
        sudah.add(sidik)
        n += 1
        tambah_biji(sid, None, n, bgr, sidik, nilai_biji(model, bgr, atur), label)
    db().commit()
    flash(f"{n} foto sudah diuji. {lewat} dilewati karena sudah pernah diuji atau bukan gambar.")
    return redirect(url_for("pengujian", sumber="uji"))


@app.route("/daya-tumbuh", methods=["GET", "POST"])
def daya_tumbuh():
    if request.method == "POST":
        f = request.form
        try:
            ditanam, tumbuh, hari = int(f["ditanam"]), int(f["tumbuh"]), int(f["hari"])
            datetime.strptime(f["tanggal"], "%Y-%m-%d")
            assert 0 <= tumbuh <= ditanam and ditanam > 0 and hari > 0
            assert f["kelompok"] in KELOMPOK and f["lot"].strip()
        except (KeyError, ValueError, AssertionError):
            flash("Coba cek lagi angkanya. Yang tumbuh tidak mungkin lebih banyak dari yang disemai.")
        else:
            db().execute("INSERT INTO tumbuh(tanggal,lot,kelompok,ditanam,tumbuh,hari,media) VALUES(?,?,?,?,?,?,?)",
                         (f["tanggal"], f["lot"].strip(), f["kelompok"], ditanam, tumbuh, hari, f.get("media", "").strip()))
            db().commit()
        return redirect(url_for("daya_tumbuh"))
    baris = db().execute("SELECT * FROM tumbuh ORDER BY id DESC").fetchall()
    lots = sorted({r["lot"] for r in baris})
    pilih = request.args.get("lot", "")
    ringkas = {}
    for k in KELOMPOK:
        d = [r for r in baris if r["kelompok"] == k and (not pilih or r["lot"] == pilih)]
        n, t = sum(r["ditanam"] for r in d), sum(r["tumbuh"] for r in d)
        if n:
            ringkas[k] = {"n": n, "t": t, "db": t / n, "selang": core.wilson(t, n)}
    rugi, isi = None, request.args
    if isi.get("harga"):
        try:
            luas, kg, harga = float(isi["luas"]), float(isi["kg"]), float(isi["harga"])
            a, b = float(isi["db_tanpa"]) / 100, float(isi["db_layak"]) / 100
            assert min(luas, kg, harga) > 0 and 0 <= a <= 1 and 0 <= b <= 1
        except (KeyError, ValueError, AssertionError):
            flash("Isi semua kotak hitungan dengan angka yang masuk akal.")
        else:
            modal = luas * kg * harga
            rugi = {"modal": modal, "tanpa": modal * (1 - a), "layak": modal * (1 - b), "selisih": modal * (b - a)}
    return render_template("tumbuh.html", baris=baris, lots=lots, pilih=pilih, ringkas=ringkas,
                           rugi=rugi, isi=isi, hari_ini=datetime.now().strftime("%Y-%m-%d"))


@app.post("/daya-tumbuh/hapus/<int:i>")
def hapus_tumbuh(i):
    db().execute("DELETE FROM tumbuh WHERE id=?", (i,))
    db().commit()
    return redirect(url_for("daya_tumbuh"))


@app.route("/model", methods=["GET", "POST"])
def halaman_model():
    if request.method == "POST":
        if request.form.get("aksi") == "atur":
            try:
                ambang = float(request.form["ambang"]) / 100
                assert 0 <= ambang <= 1
            except (KeyError, ValueError, AssertionError):
                abort(400)
            for k, v in (("ambang", ambang), ("layak", request.form.getlist("layak"))):
                db().execute("REPLACE INTO atur VALUES(?,?)", (k, json.dumps(v)))
            db().commit()
            flash("Sudah disimpan. Dipakai mulai pemeriksaan berikutnya.")
        else:
            pasang_model(request.files.get("zip"))
        return redirect(url_for("halaman_model"))
    muat_model()
    return render_template("model.html", atur=pengaturan(), galat=_cache["galat"])


def pasang_model(f):
    """Pasang hasil_model.zip. Model lama hanya diganti jika yang baru lolos uji muat."""
    wajib, pilihan = ["model.onnx", "labels.json"], ["model_config.json", "metrics.json", "kurva.png"]
    try:
        with zipfile.ZipFile(io.BytesIO(f.read())) as z, tempfile.TemporaryDirectory() as t:
            ada = [n for n in wajib + pilihan if n in z.namelist()]
            if not set(wajib) <= set(ada):
                raise ValueError("zip harus berisi model.onnx dan labels.json")
            for n in ada:  # hanya nama yang dikenal yang diekstrak
                if z.getinfo(n).file_size > 300 * 1024 * 1024:
                    raise ValueError("berkas di dalam zip terlalu besar")
                Path(t, n).write_bytes(z.read(n))
            core.Model(t)
            for n in wajib + pilihan:
                (DIR_MODEL / n).unlink(missing_ok=True)
                if n in ada:
                    shutil.copy(Path(t, n), DIR_MODEL / n)
    except Exception as e:
        flash(f"Model belum bisa dipasang: {e}")
    else:
        _cache["kunci"] = None
        flash("Model sudah terpasang.")


@app.get("/panduan")
def panduan():
    return render_template("panduan.html")


@app.get("/gambar/<path:nm>")
def gambar(nm):
    return send_from_directory(GAMBAR, nm)


@app.get("/kurva.png")
def kurva():
    return send_from_directory(DIR_MODEL, "kurva.png")


if __name__ == "__main__":
    host = os.environ.get("CORNVISION_HOST", "127.0.0.1")
    port = int(os.environ.get("CORNVISION_PORT", 5000))
    print(f"Buka http://127.0.0.1:{port} di browser")
    app.run(host=host, port=port, debug=False, threaded=False)
