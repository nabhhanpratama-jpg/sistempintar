import time
import uuid
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB

from utils import history
from utils.alert import MESSAGES, RATE, TONE
from utils.preprocessing import to_model_input

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "naive_bayes.pkl"

st.set_page_config(page_title="Deteksi Kelelahan Pengemudi", layout="wide")
st.title("Sistem Deteksi Kelelahan Pengemudi")
st.caption("Prototipe akademik, bukan diagnosis medis atau alat keselamatan. "
           "Jangan diuji sambil berkendara.")

if not MODEL_PATH.exists():
    st.error("Model belum ada. Jalankan dulu: python train_model.py")
    st.stop()
session = st.session_state.setdefault("sesi", uuid.uuid4().hex)
saved = joblib.load(MODEL_PATH)
model, features = saved["model"], saved["features"]

page = st.sidebar.radio("Menu", ["Pemantauan Kamera", "Prediksi Manual",
                                 "Riwayat Deteksi", "Evaluasi Model"])


def show_result(box, label):
    kind, text = MESSAGES[label]
    getattr(box, kind)(f"**{label}**: {text}")


def monitor():
    from streamlit_webrtc import webrtc_streamer
    from camera.camera import FatigueProcessor

    threshold = st.sidebar.slider("Ambang EAR mata tertutup", 0.10, 0.30, 0.21, 0.01)
    calibrate = st.sidebar.checkbox("Kalibrasi EAR (5 detik awal)", True)
    sound = st.sidebar.checkbox("Bunyi peringatan", True)
    save = st.sidebar.checkbox("Simpan riwayat", True)
    if not st.checkbox("Saya setuju video wajah saya diproses di server (tidak disimpan)."):
        return
    owner = session if save else None

    left, right = st.columns([3, 2])
    with left:
        ctx = webrtc_streamer(
            key="kamera",
            video_processor_factory=lambda: FatigueProcessor(
                model, features, threshold, calibrate, owner),
            media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
            async_processing=True)
    status, alarm, info, player = (right.empty() for _ in range(4))
    last_beep = 0.0
    while ctx.state.playing:
        if ctx.video_processor:
            message, v, label = ctx.video_processor.result
            if label:
                show_result(status, label)
            else:
                status.info(message)
            long_closed = bool(v) and v["current_closure"] >= 1.5
            if long_closed:
                alarm.error("Peringatan: mata tertutup lama!")
            risky = long_closed or label not in (None, "Normal")
            if sound and risky and time.monotonic() - last_beep > 4:
                player.audio(TONE, sample_rate=RATE, autoplay=True)
                last_beep = time.monotonic()
            elif not long_closed:
                alarm.empty()
            if v:
                info.table(pd.DataFrame({
                    "Indikator": ["EAR", "MAR", "Durasi mata tertutup (dtk)", "Kedipan/menit"],
                    "Nilai": [f"{v[f]:.3f}" for f in features]}))
        time.sleep(0.5)


if page == "Pemantauan Kamera":
    monitor()
elif page == "Prediksi Manual":
    fields = [("Nilai EAR", 0.28), ("Nilai MAR", 0.20),
              ("Durasi mata tertutup (detik)", 0.2), ("Kedipan per menit", 17.0)]
    values = {f: st.number_input(n, 0.0, value=d, format="%.3f")
              for f, (n, d) in zip(features, fields)}
    if st.button("Prediksi"):
        data = to_model_input(values, features)
        show_result(st, model.predict(data)[0])
        st.bar_chart(pd.Series(model.predict_proba(data)[0], index=model.classes_))
elif page == "Riwayat Deteksi":
    df = history.load(session)
    if df.empty:
        st.info("Belum ada riwayat.")
    else:
        st.dataframe(df, hide_index=True)
        st.download_button("Unduh CSV", df.to_csv(index=False), "riwayat.csv")
        if st.checkbox("Konfirmasi hapus") and st.button("Hapus riwayat"):
            history.clear(session)
            st.rerun()
else:
    data = pd.read_csv(BASE / "dataset" / "dataset_demo_kelelahan_pengemudi.csv")
    X, y = data[features], data["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pred = GaussianNB().fit(Xtr, ytr).predict(Xte)
    cv = cross_val_score(GaussianNB(), X, y,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42))
    st.warning("Dataset bersifat sintetis: angka ini tidak menunjukkan akurasi di dunia nyata.")
    a, b = st.columns(2)
    a.metric("Akurasi data uji", f"{accuracy_score(yte, pred):.1%}")
    b.metric("Akurasi 5-fold", f"{cv.mean():.1%}")
    st.subheader("Precision, recall, F1-score")
    st.dataframe(pd.DataFrame(classification_report(
        yte, pred, output_dict=True, zero_division=0)).T.round(2))
    st.subheader("Confusion matrix (baris: asli, kolom: prediksi)")
    labels = list(model.classes_)
    st.dataframe(pd.DataFrame(confusion_matrix(yte, pred, labels=labels), labels, labels))
