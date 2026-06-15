import streamlit as st
import re, joblib, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import scipy.sparse as sp
import nltk
from nltk.tokenize import word_tokenize
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

st.set_page_config(
    page_title="Sentimen PILDUN",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS (minimal, targeted, high-contrast) ───────────────────────────────────
st.markdown("""
<style>
/* remove default top gap */
.block-container { padding-top: 1rem !important; }

/* topbar */
.topbar {
    background: #1e293b;
    color: #fff;
    padding: 14px 20px;
    border-radius: 10px;
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.topbar h1 { color: #fff !important; font-size: 20px !important; margin: 0 !important; }
.topbar p  { color: #94a3b8; font-size: 12px; margin: 0; }

/* metric card */
.mcard {
    background: #fff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 12px;
}
.mcard .label { font-size: 12px; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: .5px; }
.mcard .value { font-size: 26px; font-weight: 800; color: #1e293b; margin: 4px 0 2px; }
.mcard .sub   { font-size: 11px; color: #94a3b8; }

/* result card */
.rcard {
    border-radius: 14px;
    border: 2px solid;
    padding: 28px 20px;
    text-align: center;
}
.rcard .emoji { font-size: 56px; display: block; }
.rcard .lbl   { font-size: 26px; font-weight: 800; margin-top: 8px; }
.rcard .mdl   { font-size: 12px; color: #64748b; margin-top: 4px; }

/* step */
.step { display: flex; gap: 14px; margin-bottom: 16px; align-items: flex-start; }
.sdot {
    min-width: 30px; height: 30px; border-radius: 50%;
    background: #4f46e5; color: #fff;
    font-size: 13px; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0; margin-top: 2px;
}
.stitle { font-size: 14px; font-weight: 700; color: #1e293b; }
.sdesc  { font-size: 13px; color: #475569; margin-top: 2px; line-height: 1.5; }

/* progress bar */
.prow { display: flex; justify-content: space-between; font-size: 13px;
        font-weight: 600; color: #1e293b; margin-bottom: 4px; }
.pbg  { height: 10px; background: #e2e8f0; border-radius: 99px; overflow: hidden; margin-bottom: 10px; }
.pfill{ height: 100%; border-radius: 99px; }

/* chip */
.chip  { display:inline-block; padding:2px 10px; border-radius:99px;
         font-size:12px; font-weight:600; margin:2px; }
.chip-b{ background:#eff6ff; color:#1d4ed8; border:1px solid #bfdbfe; }
.chip-g{ background:#f0fdf4; color:#15803d; border:1px solid #bbf7d0; }
.chip-r{ background:#fef2f2; color:#b91c1c; border:1px solid #fecaca; }
</style>
""", unsafe_allow_html=True)

# ─── NLTK ─────────────────────────────────────────────────────────────────────
@st.cache_resource
def download_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
download_nltk()

# ─── load artifacts ───────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    le    = joblib.load("label_encoder.pkl")
    mdls  = {
        "Random Forest":       joblib.load("random_forest_model.pkl"),
        "Logistic Regression": joblib.load("logistic_regression_model.pkl"),
        "SVM (Linear)":        joblib.load("svm_model.pkl"),
        "LDA":                 joblib.load("lda_model.pkl"),
    }
    return tfidf, le, mdls

tfidf, le, models = load_artifacts()

# ─── preprocessing ────────────────────────────────────────────────────────────
@st.cache_resource
def build_stopwords():
    sw   = StopWordRemoverFactory().get_stop_words()
    keep = {"tidak","bukan","belum","kurang","lebih","baik","benar",
            "pasti","tepat","sangat","amat","paling"}
    extra= {"yg","dgn","dr","kalo","nya","krl","commuterline","min"}
    return {w for w in sw if w not in keep} | extra

@st.cache_resource
def build_stemmer():
    return StemmerFactory().create_stemmer()

STOPWORDS = build_stopwords()
STEMMER   = build_stemmer()

def preprocess(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\@\w+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in word_tokenize(text) if w not in STOPWORDS]
    return STEMMER.stem(" ".join(tokens))

def run_predict(text, model_name):
    clean    = preprocess(text)
    X_vec    = tfidf.transform([clean])
    model    = models[model_name]
    label_id = model.predict(X_vec)[0]
    label    = le.inverse_transform([label_id])[0]
    proba    = model.predict_proba(X_vec)[0] if hasattr(model, "predict_proba") else None
    return label, proba, clean

# ─── data ─────────────────────────────────────────────────────────────────────
LCOLOR = {"Positif": "#059669", "Negatif": "#dc2626", "Netral": "#2563eb"}
LEMOJI = {"Positif": "😊",      "Negatif": "😠",      "Netral": "😐"}

MODEL_METRICS = {
    "Random Forest": {
        "accuracy": 0.5913, "f1": 0.5920, "cv_mean": 0.6020, "cv_std": 0.0123,
        "report": {
            "Negatif": {"precision":0.61,"recall":0.64,"f1-score":0.62,"support":319},
            "Netral":  {"precision":0.51,"recall":0.58,"f1-score":0.54,"support":223},
            "Positif": {"precision":0.66,"recall":0.55,"f1-score":0.60,"support":258},
        },
        "cm": [[204,61,54],[41,129,53],[65,52,141]], "cm_img": "confusion_matrix.png",
    },
    "Logistic Regression": {
        "accuracy": 0.6462, "f1": 0.6470, "cv_mean": 0.6020, "cv_std": 0.0123,
        "report": {
            "Negatif": {"precision":0.71,"recall":0.68,"f1-score":0.70,"support":319},
            "Netral":  {"precision":0.50,"recall":0.52,"f1-score":0.51,"support":223},
            "Positif": {"precision":0.70,"recall":0.71,"f1-score":0.70,"support":258},
        },
        "cm": [[217,59,43],[42,116,65],[56,20,182]], "cm_img": "confusion_matrix.png",
    },
    "SVM (Linear)": {
        "accuracy": 0.6412, "f1": 0.6404, "cv_mean": 0.6480, "cv_std": 0.0082,
        "report": {
            "Negatif": {"precision":0.70,"recall":0.70,"f1-score":0.70,"support":319},
            "Netral":  {"precision":0.50,"recall":0.48,"f1-score":0.49,"support":223},
            "Positif": {"precision":0.68,"recall":0.71,"f1-score":0.70,"support":258},
        },
        "cm": [[223,56,40],[50,107,66],[55,20,183]], "cm_img": "confusion_matrix_svm.png",
    },
    "LDA": {
        "accuracy": 0.6088, "f1": 0.6077, "cv_mean": 0.5837, "cv_std": 0.0056,
        "report": {
            "Negatif": {"precision":0.63,"recall":0.71,"f1-score":0.67,"support":319},
            "Netral":  {"precision":0.50,"recall":0.50,"f1-score":0.50,"support":223},
            "Positif": {"precision":0.68,"recall":0.58,"f1-score":0.62,"support":258},
        },
        "cm": [[226,58,35],[58,112,53],[65,44,149]], "cm_img": "confusion_matrix_lda.png",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚽ PILDUN Sentimen")
    st.markdown("Analisis sentimen tweet Bahasa Indonesia seputar **Piala Dunia**.")
    st.divider()

    st.markdown("### 🤖 Pilih Model")
    selected_model = st.selectbox(
        "Model",
        list(models.keys()),
        index=1,
        label_visibility="collapsed",
    )

    m = MODEL_METRICS[selected_model]
    st.markdown(f"""
    <div class="mcard">
        <div class="label">Akurasi (Test)</div>
        <div class="value">{m['accuracy']*100:.2f}%</div>
        <div class="sub">F1-Score: {m['f1']:.4f}</div>
    </div>
    <div class="mcard">
        <div class="label">CV Mean (5-Fold)</div>
        <div class="value">{m['cv_mean']*100:.2f}%</div>
        <div class="sub">Std: ±{m['cv_std']*100:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 📊 Dataset")
    st.markdown("""
    | Label | Jumlah |
    |-------|--------|
    | 😠 Negatif | 1.596 |
    | 😊 Positif | 1.291 |
    | 😐 Netral  | 1.113 |
    | **Total**  | **4.000** |
    """)
    st.divider()
    st.caption("NLP · Bahasa Indonesia · scikit-learn")

# ─────────────────────────────────────────────────────────────────────────────
# TOPBAR
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="topbar">
    <span style="font-size:28px">⚽</span>
    <div>
        <h1>Analisis Sentimen Twitter PILDUN</h1>
        <p>NLP · Bahasa Indonesia · Piala Dunia</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["💬 Prediksi Sentimen", "📊 Dataset & Model", "📈 Evaluasi Model"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — PREDIKSI
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### Prediksi Sentimen Tweet")
    st.markdown(
        f"Model aktif: **{selected_model}** · "
        f"Akurasi {m['accuracy']*100:.2f}% · F1 {m['f1']:.4f}"
    )

    with st.form("pred_form"):
        user_text = st.text_area(
            "Masukkan teks tweet:",
            placeholder="Contoh: Timnas main bagus banget tadi malam, bangga jadi orang Indonesia!",
            height=130,
        )
        submitted = st.form_submit_button("🔍 Analisis Sentimen", use_container_width=True, type="primary")

    if submitted:
        if not user_text.strip():
            st.warning("Silakan masukkan teks terlebih dahulu.")
        else:
            with st.spinner("Memproses..."):
                label, proba, clean_text = run_predict(user_text, selected_model)

            color = LCOLOR[label]
            emoji = LEMOJI[label]

            st.divider()
            col_result, col_prob = st.columns([1, 2])

            with col_result:
                st.markdown(
                    f"<div class='rcard' style='border-color:{color};background:{color}11'>"
                    f"<span class='emoji'>{emoji}</span>"
                    f"<div class='lbl' style='color:{color}'>{label}</div>"
                    f"<div class='mdl'>via {selected_model}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with col_prob:
                st.markdown("**Distribusi Probabilitas**")
                if proba is not None:
                    html = ""
                    for i in np.argsort(proba)[::-1]:
                        cls = le.classes_[i]
                        pct = proba[i] * 100
                        html += (
                            f"<div class='prow'><span>{LEMOJI[cls]} {cls}</span>"
                            f"<span style='color:{LCOLOR[cls]}'>{pct:.1f}%</span></div>"
                            f"<div class='pbg'><div class='pfill' "
                            f"style='width:{pct}%;background:{LCOLOR[cls]}'></div></div>"
                        )
                    st.markdown(html, unsafe_allow_html=True)
                else:
                    st.info("LinearSVC tidak menghasilkan probabilitas.")

            with st.expander("🔍 Detail pre-processing"):
                a, b = st.columns(2)
                a.markdown("**Teks asli:**");              a.code(user_text, language=None)
                b.markdown("**Setelah pre-processing:**"); b.code(clean_text or "(kosong)", language=None)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — DATASET & MODEL
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### 📊 Informasi Dataset")

    # stat columns
    d1, d2, d3, d4 = st.columns(4)
    for col, lbl, val, sub, clr in [
        (d1, "Total Tweet",  "4.000",  "Setelah cleaning",  "#1e293b"),
        (d2, "😠 Negatif",   "1.596",  "39,9%",             "#dc2626"),
        (d3, "😊 Positif",   "1.291",  "32,3%",             "#059669"),
        (d4, "😐 Netral",    "1.113",  "27,8%",             "#2563eb"),
    ]:
        col.markdown(
            f"<div class='mcard'>"
            f"<div class='label'>{lbl}</div>"
            f"<div class='value' style='color:{clr}'>{val}</div>"
            f"<div class='sub'>{sub}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    ch1, ch2 = st.columns([1, 1.6])
    with ch1:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        wedges, texts, autos = ax.pie(
            [1596, 1291, 1113],
            labels=["Negatif", "Positif", "Netral"],
            colors=[LCOLOR["Negatif"], LCOLOR["Positif"], LCOLOR["Netral"]],
            autopct="%1.1f%%", startangle=140,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
            textprops={"fontsize": 11, "fontweight": "bold"},
        )
        for at in autos:
            at.set_color("white"); at.set_fontsize(10); at.set_fontweight("bold")
        ax.set_title("Distribusi Label", fontsize=13, fontweight="bold", color="#1e293b")
        st.pyplot(fig, use_container_width=True)

    with ch2:
        st.markdown("#### Tentang Dataset")
        st.markdown(
            "Data dikumpulkan dari **Twitter/X** dengan kata kunci seputar Piala Dunia (PILDUN). "
            "Pelabelan dilakukan secara otomatis menggunakan **Lexicon-Based** — "
            "setiap token dicocokkan terhadap kamus sentimen Bahasa Indonesia."
        )
        st.markdown("**Aturan labeling:**")
        for cond, res, cls in [
            ("Skor > 1",       "→ Positif", "chip-g"),
            ("Skor < −1",      "→ Negatif", "chip-r"),
            ("−1 ≤ Skor ≤ 1", "→ Netral",  "chip-b"),
        ]:
            st.markdown(
                f'<span class="chip chip-b">{cond}</span>'
                f' <span class="chip {cls}">{res}</span>',
                unsafe_allow_html=True,
            )
        st.markdown("<br>**Sumber kamus:**", unsafe_allow_html=True)
        st.markdown(
            '<span class="chip chip-g">positive1.tsv</span>'
            '<span class="chip chip-r">negative1.tsv</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### 🔧 Pipeline Pre-processing")

    for i, (title, desc) in enumerate([
        ("Cleaning & Case Folding",
         "Huruf kecil, hapus URL, mention @user, tanda baca, simbol, dan angka."),
        ("Tokenisasi",
         "Memecah kalimat menjadi token kata menggunakan nltk.word_tokenize."),
        ("Stopword Removal",
         "Hapus kata umum (Sastrawi). Kata negasi seperti tidak, bukan, sangat dipertahankan."),
        ("Stemming",
         "Reduksi kata ke bentuk dasar menggunakan Sastrawi Stemmer (Bahasa Indonesia)."),
        ("TF-IDF Vectorization",
         "Konversi ke vektor numerik: 5.000 fitur, unigram + bigram, sublinear_tf=True."),
    ], 1):
        st.markdown(
            f"<div class='step'>"
            f"<div class='sdot'>{i}</div>"
            f"<div><div class='stitle'>{title}</div><div class='sdesc'>{desc}</div></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### 🤖 Model yang Digunakan")
    st.dataframe(
        pd.DataFrame({
            "Model":         ["Random Forest", "Logistic Regression", "SVM (Linear)", "LDA"],
            "Akurasi":       ["59.13%", "64.62% ⭐", "64.12%", "60.88%"],
            "F1 (weighted)": ["0.5920",  "0.6470 ⭐", "0.6404",  "0.6077"],
            "Konfigurasi":   [
                "n_estimators=200, balanced",
                "C=5, max_iter=1000, balanced",
                "C=1.0, max_iter=2000, balanced",
                "TruncatedSVD(300) + LDA",
            ],
        }),
        use_container_width=True,
        hide_index=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — EVALUASI
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### 📈 Evaluasi & Perbandingan Model")
    st.caption("800 data uji · split 80/20 · stratified · 5-Fold Cross Validation")

    # overview cards
    ov = st.columns(4)
    for col, (name, mm) in zip(ov, MODEL_METRICS.items()):
        best        = name == "Logistic Regression"
        val_color   = "#4f46e5" if best else "#1e293b"
        bdr_color   = "#4f46e5" if best else "#e2e8f0"
        badge       = " ⭐" if best else ""
        col.markdown(
            f"<div class='mcard' style='border-color:{bdr_color}'>"
            f"<div class='label'>{name}{badge}</div>"
            f"<div class='value' style='color:{val_color}'>{mm['accuracy']*100:.2f}%</div>"
            f"<div class='sub'>F1: {mm['f1']:.4f} · CV: {mm['cv_mean']:.4f}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # bar chart
    st.markdown("#### Perbandingan Akurasi & F1-Score")
    names = list(MODEL_METRICS.keys())
    accs  = [v["accuracy"] * 100 for v in MODEL_METRICS.values()]
    f1s   = [v["f1"] * 100       for v in MODEL_METRICS.values()]
    x = np.arange(len(names)); w = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("white")
    b1 = ax.bar(x - w/2, accs, w, label="Akurasi (%)",
                color=["#4f46e5" if n == "Logistic Regression" else "#a5b4fc" for n in names],
                edgecolor="white", linewidth=1.5)
    b2 = ax.bar(x + w/2, f1s,  w, label="F1-Score (×100)",
                color=["#059669" if n == "Logistic Regression" else "#6ee7b7" for n in names],
                edgecolor="white", linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11, rotation=10, ha="right")
    ax.set_ylim(0, 80)
    ax.set_ylabel("Nilai (%)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.spines[["top", "right", "left"]].set_visible(False)
    for bar in [*b1, *b2]:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    st.pyplot(fig, use_container_width=True)

    st.divider()

    # per-model detail
    st.markdown("#### Detail Per Model")
    m3 = MODEL_METRICS[selected_model]
    st.markdown(f"**Model dipilih:** {selected_model}")

    k1, k2, k3 = st.columns(3)
    k1.metric("Akurasi (Test Set)",   f"{m3['accuracy']*100:.2f}%")
    k2.metric("F1-Score (weighted)",  f"{m3['f1']:.4f}")
    k3.metric("CV Mean (5-Fold)",     f"{m3['cv_mean']:.4f} ± {m3['cv_std']:.4f}")

    t1, t2 = st.columns([1, 1.2])
    with t1:
        st.markdown("**Classification Report**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Kelas":     cls,
                    "Precision": f"{v['precision']:.2f}",
                    "Recall":    f"{v['recall']:.2f}",
                    "F1-Score":  f"{v['f1-score']:.2f}",
                    "Support":   int(v["support"]),
                }
                for cls, v in m3["report"].items()
            ]),
            use_container_width=True,
            hide_index=True,
        )

        # per-class f1 bar
        cls_list = list(m3["report"].keys())
        f1_cls   = [m3["report"][c]["f1-score"] for c in cls_list]
        fig3, ax3 = plt.subplots(figsize=(4.5, 2.8))
        fig3.patch.set_facecolor("white")
        bars3 = ax3.barh(cls_list, f1_cls, color=[LCOLOR[c] for c in cls_list],
                         edgecolor="white", height=0.45)
        ax3.set_xlim(0, 1); ax3.set_xlabel("F1-Score", fontsize=10)
        ax3.set_title("F1 per Kelas", fontsize=11, fontweight="bold")
        for bar, val in zip(bars3, f1_cls):
            ax3.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{val:.2f}", va="center", fontsize=10, fontweight="bold")
        ax3.spines[["top", "right", "bottom"]].set_visible(False)
        ax3.grid(axis="x", alpha=0.2, linestyle="--")
        st.pyplot(fig3, use_container_width=True)

    with t2:
        st.markdown("**Confusion Matrix**")
        try:
            st.image(Image.open(m3["cm_img"]), use_container_width=True)
        except FileNotFoundError:
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                np.array(m3["cm"]), annot=True, fmt="d",
                cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=ax_cm, linewidths=0.5, linecolor="white",
                annot_kws={"size": 12, "weight": "bold"},
            )
            ax_cm.set_ylabel("Label Aktual"); ax_cm.set_xlabel("Label Prediksi")
            ax_cm.set_title(f"Confusion Matrix — {selected_model}", fontsize=11, fontweight="bold")
            st.pyplot(fig_cm, use_container_width=True)

    if selected_model == "Random Forest":
        st.divider()
        st.markdown("#### Top 20 Fitur Terpenting (TF-IDF)")
        try:
            st.image(Image.open("feature_importance.png"), use_container_width=True)
        except FileNotFoundError:
            st.info("File feature_importance.png tidak ditemukan.")

