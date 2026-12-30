import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="Linguora | Beyond the words",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent

# ==========================================
# DESIGN SYSTEM
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background: #FAF6EE;
    color: #173F35;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
h1, h2, h3 {
    font-family: 'Playfair Display', Georgia, serif !important;
    color: #173F35 !important;
}
[data-testid="stSidebar"] {
    background: #173F35;
}
[data-testid="stSidebar"] * {
    color: #F6EBD9 !important;
}
[data-testid="stSidebar"] hr {
    border-color: #527267;
}
.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}
.hero {
    background-color: #173F35;
    background-image: repeating-linear-gradient(
        135deg, transparent 0px,
        transparent 35px,
        #ffffff09 35px,
        #ffffff09 37px
    );
    padding: 55px 45px;
    border-radius: 28px;
    border: 1px solid #B99A5D;
    margin-bottom: 30px;
    box-shadow: 0 18px 40px #173F3520;
}
.hero h1 {
    color: #FFF6E5 !important;
    font-size: clamp(32px, 5vw, 58px);
    line-height: 1.15;
}
.hero p {
    color: #E7DFCB;
    font-size: 18px;
    max-width: 650px;
}
.eyebrow {
    color: #DCA44C;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 4px;
}
.feature {
    border-radius: 24px;
    padding: 28px;
    min-height: 260px;
    margin-bottom: 12px;
    transition: transform .25s ease;
    border: 1px solid #173F3512;
}
.feature:hover {
    transform: translateY(-5px);
}
.feature h3 {
    font-size: 26px;
}
.feature p {
    color: #40564D;
    line-height: 1.7;
}
.feature-icon {
    font-size: 42px;
}
.tag {
    display: inline-block;
    padding: 6px 13px;
    background: #FFFFFF80;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    color: #173F35;
}
.stButton > button {
    border-radius: 14px;
    background: #173F35;
    color: #FFF6E5;
    border: 1px solid #173F35;
    font-weight: 600;
    min-height: 45px;
    transition: all .2s ease;
}
.stButton > button:hover {
    background: #DCA44C;
    color: #173F35;
    border-color: #DCA44C;
}
[data-testid="stTextArea"] textarea {
    background: #FFFCF5;
    color: #173F35;
    border-radius: 18px;
    font-size: 17px;
    padding: 18px;
}
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #E7DFCB;
}
.result {
    padding: 28px;
    border-radius: 22px;
    text-align: center;
    margin: 20px 0;
}
.footer {
    text-align: center;
    color: #827C6C;
    padding: 30px 0;
    font-size: 13px;
    letter-spacing: 1px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# CONFIGURATION DES MODELES
# ==========================================

MODELS = {
    "sentiment": {
        "model": "sentiment_bigru.keras",
        "tokenizer": "tokenizer_sentiment.json",
        "config": "config_sentiment.json"
    },
    "francais": {
        "model": "french_lstm.keras",
        "tokenizer": "tokenizer_french.json",
        "config": "config_french.json"
    },
    "wolof": {
        "model": "wolof_lstm_final.keras",
        "tokenizer": "tokenizer_wolof.json",
        "config": "config_wolof.json"
    }
}

@st.cache_resource(show_spinner=False)
def load_resources(language):
    folder = BASE / "models" / language
    files = MODELS[language]

    model = tf.keras.models.load_model(
        folder / files["model"],
        compile=False
    )

    tokenizer = tokenizer_from_json(
        (folder / files["tokenizer"]).read_text(
            encoding="utf-8-sig"
        )
    )

    config = json.loads(
        (folder / files["config"]).read_text(
            encoding="utf-8-sig"
        )
    )

    return model, tokenizer, config


def prepare_text(text, model, tokenizer, config):
    sequence = tokenizer.texts_to_sequences([text])

    if not sequence[0]:
        raise ValueError(
            "Aucun mot reconnu dans le vocabulaire du modele."
        )

    length = int(model.input_shape[-1])

    return pad_sequences(
        sequence,
        maxlen=length,
        padding=config.get("padding", "pre"),
        truncating=config.get("truncating", "pre")
    )


def predict_sentiment(text):
    model, tokenizer, config = load_resources("sentiment")

    x = prepare_text(text, model, tokenizer, config)

    result = np.asarray(
        model.predict(x, verbose=0)
    ).reshape(-1)

    if result.size == 1:
        negative = float(result[0])
        positive = 1 - negative
    elif result.size == 2:
        positive, negative = map(float, result)
    else:
        raise ValueError("Format de sortie inattendu.")

    return positive, negative


def predict_words(text, language, count):
    model, tokenizer, config = load_resources(language)

    x = prepare_text(text, model, tokenizer, config)

    probabilities = np.asarray(
        model.predict(x, verbose=0)
    ).reshape(-1)

    indices = np.argsort(probabilities)[::-1]

    suggestions = []

    for index in indices:
        word = tokenizer.index_word.get(int(index))

        if not word or word == tokenizer.oov_token:
            continue

        suggestions.append(
            (word, float(probabilities[index]))
        )

        if len(suggestions) == count:
            break

    return suggestions

# ==========================================
# NAVIGATION
# ==========================================

PAGES = [
    "Accueil",
    "Sentiment Analysis",
    "Autocompletion francaise",
    "Autocompletion Wolof",
    "Laboratoire IA"
]

if "navigation" not in st.session_state:
    st.session_state.navigation = "Accueil"


def navigate(page):
    st.session_state.navigation = page


with st.sidebar:
    st.markdown("""
    <div style="padding:25px 5px;">
        <div style="color:#DCA44C;font-size:35px;">&#9672;</div>
        <div style="font-family:Georgia;font-size:38px;">
            linguora.
        </div>
        <div style="font-size:10px;letter-spacing:3px;">
            BEYOND THE WORDS
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "EXPLORER",
        PAGES,
        key="navigation"
    )

    st.divider()

    st.markdown("**Intelligence artificielle**")
    st.caption("Deep Learning · NLP · 2026-2027")
    st.caption("Master Data Science & Génie Logiciel")
    st.caption("Streamlit Cloud · CPU")
    st.divider()

    st.markdown("""
    <div style="padding:15px 0;">
        <div style="font-size:10px;letter-spacing:2px;color:#DCA44C;">
            CONÇU ET DÉVELOPPÉ PAR
        </div>
        <div style="font-family:Georgia;font-size:23px;margin-top:12px;">
            Ndeye Kewe Ndiaye
        </div>
        <div style="font-size:13px;margin-top:8px;">
            Data Science & Génie Logiciel
        </div>
        <div style="font-size:12px;margin-top:8px;">
            Année académique 2026-2027
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# ACCUEIL
# ==========================================

if page == "Accueil":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">AFRICAN IDENTITY · ARTIFICIAL INTELLIGENCE</div>
        <h1>Le langage n'a<br>pas de frontières.</h1>
        <p>Comprenez les émotions, explorez les mots
        et découvrez la richesse des langues grâce
        à l'intelligence artificielle.</p>
        <div style="color:#DCA44C;font-size:25px;">
            &#9670; &#9671; &#9670; &#9671; &#9670;
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Choisissez votre expérience")

    features = [
        (
            "01", "🇬🇧", "Comprendre les émotions",
            "Analysez le sentiment exprimé dans un texte anglais.",
            "Bidirectional GRU", "#E2EBE0",
            "Sentiment Analysis"
        ),
        (
            "02", "🇫🇷", "L'art des mots",
            "Commencez une phrase en français et découvrez sa suite.",
            "LSTM", "#F3DCCE",
            "Autocompletion francaise"
        ),
        (
            "03", "🇸🇳", "Waxal sa làkk",
            "Explorez le wolof avec notre modèle de prédiction.",
            "LSTM", "#F2E4BC",
            "Autocompletion Wolof"
        )
    ]

    cols = st.columns(3)

    for col, feature in zip(cols, features):
        number, flag, title, desc, arch, color, target = feature

        with col:
            st.markdown(f"""
            <div class="feature" style="background:{color};">
                <div style="font-size:12px;letter-spacing:3px;">
                    EXPERIENCE {number}
                </div>
                <div class="feature-icon">{flag}</div>
                <h3>{title}</h3>
                <p>{desc}</p>
                <span class="tag">{arch}</span>
            </div>
            """, unsafe_allow_html=True)

            st.button(
                "Explorer cette experience",
                key=f"open_{number}",
                use_container_width=True,
                on_click=navigate,
                args=(target,)
            )

    st.divider()

    a, b, c = st.columns(3)
    a.metric("Modèles intelligents", "03")
    b.metric("Langues", "03")
    c.metric("Architectures", "02")

# ==========================================
# SENTIMENT ANALYSIS
# ==========================================

elif page == "Sentiment Analysis":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">01 / SENTIMENT ANALYSIS</div>
        <h1>Au-delà des émotions.</h1>
        <p>Découvrez comment un réseau neuronal
        interprète le sentiment d'un texte anglais.</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption("ENGLISH · BIDIRECTIONAL GRU")

    if "sentiment_text" not in st.session_state:
        st.session_state.sentiment_text = ""

    def set_example(text):
        st.session_state.sentiment_text = text

    c1, c2 = st.columns(2)

    c1.button(
        "Exemple positif",
        on_click=set_example,
        args=("I love this wonderful day!",),
        use_container_width=True
    )

    c2.button(
        "Exemple negatif",
        on_click=set_example,
        args=("I hate this terrible experience.",),
        use_container_width=True
    )

    text = st.text_area(
        "Votre texte en anglais",
        key="sentiment_text",
        height=180,
        placeholder="Write something here..."
    )

    if st.button(
        "Analyser le sentiment",
        use_container_width=True
    ):
        if not text.strip():
            st.warning("Veuillez saisir un texte.")
        else:
            try:
                with st.spinner("Analyse en cours..."):
                    positive, negative = predict_sentiment(text)

                is_positive = positive >= negative
                label = "Positive" if is_positive else "Negative"
                emoji = "😊" if is_positive else "😔"
                color = "#DDEDE2" if is_positive else "#F5D9CE"
                score = max(positive, negative)

                st.markdown(f"""
                <div class="result" style="background:{color};">
                    <div style="font-size:50px;">{emoji}</div>
                    <h2>{label}</h2>
                    <div style="font-size:38px;font-weight:700;">
                        {score:.1%}
                    </div>
                    Score de prediction
                </div>
                """, unsafe_allow_html=True)

                st.write(f"Positive : {positive:.2%}")
                st.progress(float(np.clip(positive, 0, 1)))

                st.write(f"Negative : {negative:.2%}")
                st.progress(float(np.clip(negative, 0, 1)))

            except Exception as error:
                st.error(str(error))

# ==========================================
# AUTOCOMPLETION
# ==========================================

elif page in [
    "Autocompletion francaise",
    "Autocompletion Wolof"
]:

    french = page == "Autocompletion francaise"
    language = "francais" if french else "wolof"

    title = (
        "Chaque mot ouvre un horizon."
        if french else
        "Waxal sa làkk."
    )

    subtitle = (
        "Écrivez librement et laissez notre IA "
        "vous proposer le prochain mot."
        if french else
        "Explorez la richesse du wolof et "
        "construisez vos phrases avec notre IA."
    )

    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">AUTOCOMPLETION / LSTM</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

    text_key = f"text_{language}"
    result_key = f"results_{language}"

    if text_key not in st.session_state:
        st.session_state[text_key] = ""

    if result_key not in st.session_state:
        st.session_state[result_key] = []

    def choose_example(value):
        st.session_state[text_key] = value
        st.session_state[result_key] = []

    def append_word(word):
        current = st.session_state[text_key].rstrip()
        st.session_state[text_key] = current + " " + word
        st.session_state[result_key] = []

    examples = (
        ["Je suis", "Il était une fois", "Nous avons"]
        if french else
        ["Dama bëgg", "Maa ngi", "Naka nga"]
    )

    st.write("**Essayez un exemple**")

    for col, example in zip(st.columns(3), examples):
        col.button(
            example,
            key=f"{language}_{example}",
            on_click=choose_example,
            args=(example,),
            use_container_width=True
        )

    text = st.text_area(
        "Votre espace d'ecriture",
        key=text_key,
        height=200,
        placeholder="Commencez votre phrase..."
    )

    count = st.slider(
        "Nombre de suggestions",
        min_value=1,
        max_value=10,
        value=5
    )

    left, right = st.columns([3, 1])

    generate = left.button(
        "Predire le prochain mot",
        use_container_width=True
    )

    right.button(
        "Effacer",
        on_click=choose_example,
        args=("",),
        use_container_width=True
    )

    if generate:
        if not text.strip():
            st.warning("Veuillez commencer une phrase.")
        else:
            try:
                with st.spinner("Recherche des prochains mots..."):
                    st.session_state[result_key] = (
                        predict_words(text, language, count)
                    )
            except Exception as error:
                st.session_state[result_key] = []
                st.error(str(error))

    suggestions = st.session_state[result_key]

    if suggestions:
        st.subheader("Les prochains mots possibles")
        st.caption("Cliquez sur un mot pour continuer votre phrase.")

        for i, (word, score) in enumerate(suggestions):
            c1, c2 = st.columns([1, 2])

            c1.button(
                word,
                key=f"word_{language}_{i}",
                on_click=append_word,
                args=(word,),
                use_container_width=True
            )

            c2.write(f"Score : {score:.2%}")
            c2.progress(float(np.clip(score, 0, 1)))

    if not french:
        st.info(
            "Le modele Wolof est experimental. "
            "Ses suggestions peuvent manquer de coherence."
        )

# ==========================================
# LABORATOIRE IA
# ==========================================

elif page == "Laboratoire IA":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">RESEARCH & DEEP LEARNING</div>
        <h1>Le laboratoire.</h1>
        <p>Découvrez les architectures neuronales
        qui donnent vie à Linguora.</p>
    </div>
    """, unsafe_allow_html=True)

    for language, title in [
        ("sentiment", "Sentiment Analysis"),
        ("francais", "LSTM Francais"),
        ("wolof", "LSTM Wolof")
    ]:
        with st.expander(title):
            if st.button(
                "Inspecter le modele",
                key=f"inspect_{language}"
            ):
                try:
                    model, tokenizer, config = (
                        load_resources(language)
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Parametres",
                        f"{model.count_params():,}"
                    )
                    c2.metric(
                        "Vocabulaire",
                        len(tokenizer.word_index)
                    )
                    c3.metric(
                        "Longueur entree",
                        model.input_shape[-1]
                    )

                    st.json(config)

                    st.dataframe([
                        {
                            "Couche": layer.name,
                            "Type": type(layer).__name__,
                            "Parametres": layer.count_params()
                        }
                        for layer in model.layers
                    ], use_container_width=True)

                except Exception as error:
                    st.error(str(error))

    st.subheader("Performances documentées du modèle Wolof")

    a, b = st.columns(2)
    a.metric("Accuracy entrainement", "71.31 %")
    b.metric("Accuracy validation", "10.79 %")

    st.warning(
        "L'ecart entre les deux scores indique "
        "un probleme de generalisation du modele Wolof."
    )

    st.caption(
        "Les scores des autres modeles seront ajoutes "
        "apres verification des resultats des notebooks."
    )

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    LINGUORA &middot; BEYOND THE WORDS<br>
    African identity. Artificial intelligence. Human creativity.
    <br><br>2026 &middot; Deep Learning & NLP
</div>
""", unsafe_allow_html=True)


