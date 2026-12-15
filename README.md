# Ödev 2 – Rakam Tanıma Stüdyosu

**Hazırlayan:** Abdullah Zainel · Öğrenci No: 23181616408

**Ders:** BMT436 Yapay Zekaya Giriş – Ödev 2

Canlı demo: https://odev-2.abdullahzeynel.dev

8×8 piksel ızgarasını kullanıcının doldurduğu, scikit-learn SVM (RBF) tabanlı rakam tanıma web uygulaması.

- **Veri seti:** `sklearn.datasets.load_digits` (1797 örnek, 64 özellik, 10 sınıf)
- **Model:** StandardScaler + SVC (RBF, C=10, gamma=0.001, olasılıklı) — test doğruluğu ≈ %98.9
- **Arayüz:** Streamlit. GitHub Pages sunucu çalıştırmadığı için uygulama [stlite](https://github.com/whitphx/stlite) ile tarayıcıda (Pyodide/WebAssembly) çalışır; model ilk açılışta tarayıcıda eğitilir (~20 sn).

## Dosyalar
| Dosya | Açıklama |
|---|---|
| `index.html` | stlite ile `app.py`'yi tarayıcıda çalıştıran sayfa (GitHub Pages girişi) |
| `app.py` | Streamlit uygulaması |
| `train.py` | Modeli yerelde eğitip `model.joblib` / `metrics.json` üretir |
| `rapor/Rapor.docx` | 1-2 sayfalık rapor |
| `video/demo_video.mp4` | Sessiz tanıtım videosu |

## Yerelde çalıştırma
```bash
pip install -r requirements.txt
streamlit run app.py
```
