import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Rakam Tanıma Stüdyosu", page_icon="🔢", layout="wide")


@st.cache_resource(show_spinner="Model eğitiliyor (tarayıcıda, ilk açılışta birkaç saniye sürer)...")
def load_all():
    """Model tarayıcıda (GitHub Pages sunucu çalıştırmadığı için) açılışta eğitilir."""
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([("scaler", StandardScaler()),
                      ("svc", SVC(kernel="rbf", C=10, gamma=0.001, probability=True, random_state=42))])
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {"dataset": {"n_samples": len(X)}, "accuracy": accuracy_score(y_te, pred),
               "macro_f1": f1_score(y_te, pred, average="macro")}
    return model, metrics, X_te, y_te


model, metrics, X_test, y_test = load_all()
COLS = [str(i) for i in range(1, 9)]


def to_df(vec):
    return pd.DataFrame(np.asarray(vec, dtype=float).reshape(8, 8), columns=COLS, index=COLS)


def set_grid(vec):
    st.session_state.grid = to_df(vec)
    st.session_state.ver += 1  # editörü yeni değerle yeniden oluştur


if "grid" not in st.session_state:
    st.session_state.grid = to_df(np.zeros(64))
    st.session_state.ver = 0

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Model bilgisi")
    st.write(f"**Veri seti:** sklearn Digits ({metrics['dataset']['n_samples']} örnek)")
    st.write("**Özellik:** 64 (8×8 piksel, 0-16)")
    st.write("**Model:** StandardScaler + SVC (RBF)")
    st.metric("Test doğruluğu", f"%{metrics['accuracy'] * 100:.1f}")
    st.metric("Makro F1", f"%{metrics['macro_f1'] * 100:.1f}")
    st.caption("Abdullah Zainel · 23181616408")
    st.caption("Eğitim amaçlı bir demodur. Rakam 8×8 çözünürlükte olduğundan kaba çizimler yanlış tanınabilir.")

st.title("🔢 Rakam Tanıma Stüdyosu")
st.caption("Hazırlayan: Abdullah Zainel · Öğrenci No: 23181616408 · BMT436 Yapay Zekaya Giriş · Ödev 2")
st.write("8×8 ızgarayı kendiniz doldurun (0 = boş, 16 = en koyu mürekkep). Model hangi rakamı çizdiğinizi tahmin etsin.")

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("1. Izgara")
    b1, b2 = st.columns(2)
    if b1.button("🎲 Test kümesinden rastgele örnek", use_container_width=True):
        set_grid(X_test[np.random.randint(len(X_test))])
        st.rerun()
    if b2.button("🧹 Izgarayı temizle", use_container_width=True):
        set_grid(np.zeros(64))
        st.rerun()
    c1, c2 = st.columns([2, 1])
    digit = c1.selectbox("Belirli bir rakamın örneği", list(range(10)))
    c2.write("")
    if c2.button("Yükle", use_container_width=True):
        idx = np.flatnonzero(y_test == digit)
        set_grid(X_test[np.random.choice(idx)])
        st.rerun()

    edited = st.data_editor(
        st.session_state.grid,
        key=f"editor_{st.session_state.ver}",
        use_container_width=True,
        column_config={c: st.column_config.NumberColumn(c, min_value=0, max_value=16, step=1) for c in COLS},
    )

with right:
    st.subheader("2. Önizleme")
    arr = edited.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    shown = np.nan_to_num(np.clip(arr, 0, 16)) / 16.0
    st.image(np.kron(1 - shown, np.ones((36, 36))), clamp=True, width=288)

st.subheader("3. Tahmin")
if st.button("🔍 Tahmin Et", type="primary"):
    errors = []
    if np.isnan(arr).any():
        n = int(np.isnan(arr).sum())
        errors.append(f"{n} hücre boş veya sayı değil. Tüm 64 hücreye 0-16 arası bir sayı girin.")
    elif ((arr < 0) | (arr > 16)).any():
        errors.append("Piksel değerleri 0 ile 16 arasında olmalı. Geçersiz değerleri düzeltin.")
    elif (arr == 0).all():
        errors.append("Henüz hiç piksel boyamadınız. Izgarayı doldurun veya bir örnek yükleyin.")
    if errors:
        for e in errors:
            st.error(e)
    else:
        if (arr > 0).sum() < 5:
            st.warning("Çok az piksel dolu (5'ten az). Tahmin güvenilir olmayabilir.")
        proba = model.predict_proba(arr.reshape(1, -1))[0]
        order = np.argsort(proba)[::-1]
        m1, m2 = st.columns(2)
        m1.metric("Tahmin edilen rakam", int(model.classes_[order[0]]))
        m2.metric("Güven", f"%{proba[order[0]] * 100:.1f}")
        if proba[order[0]] < 0.5:
            st.warning("Model bu çizimden emin değil (güven %50'nin altında).")
        st.write("**Tüm rakamların olasılığı**")
        st.bar_chart(pd.DataFrame({"Olasılık (%)": proba * 100}, index=[str(c) for c in model.classes_]))
        st.write("**İlk 3 tahmin:** " + " · ".join(f"{model.classes_[i]} (%{proba[i] * 100:.1f})" for i in order[:3]))
