from pathlib import Path
from datetime import datetime

import joblib
import streamlit as st
import streamlit.components.v1 as components


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Spam Shield AI | SMS Protection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

# Models are stored directly beside app.py in the GitHub repository.
# The first filename in each tuple is the preferred filename you mentioned.
MODEL_FILES = {
    "Naive Bayes Model": [
        BASE_DIR / "naive_bayes_model.pkl",
        BASE_DIR / "naive_bayes_spam_model.pkl",  # uploaded filename fallback
    ],
    "SMS Spam Detection Model": [
        BASE_DIR / "sms spam detection.pkl",
        BASE_DIR / "sms_spam_model.pkl",  # uploaded filename fallback
    ],
}


# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #edf4ff;
        --muted: #9aabc5;
        --cyan: #55e6d0;
        --blue: #5d8cff;
        --line: rgba(148, 180, 225, .16);
    }

    .stApp {
        background:
          radial-gradient(circle at 8% 2%, rgba(40, 120, 180, .22), transparent 28%),
          radial-gradient(circle at 92% 10%, rgba(92, 75, 190, .20), transparent 30%),
          linear-gradient(145deg, #07111f 0%, #0a1528 52%, #101b35 100%);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(5, 12, 24, .55); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b172a 0%, #101d35 100%);
        border-right: 1px solid var(--line);
    }
    .block-container { max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.035em; }
    p, label, .stMarkdown { color: var(--ink); }

    .hero {
        position: relative; overflow: hidden; padding: 2.2rem 2.25rem;
        border: 1px solid rgba(113, 177, 255, .24); border-radius: 25px;
        background: linear-gradient(120deg, rgba(20, 49, 82, .94), rgba(29, 35, 79, .88));
        box-shadow: 0 24px 70px rgba(0,0,0,.24); margin-bottom: 1.4rem;
    }
    .hero:after {
        content: ""; position: absolute; width: 260px; height: 260px;
        right: -80px; top: -130px; border-radius: 50%;
        background: rgba(85, 230, 208, .12); filter: blur(2px);
    }
    .eyebrow {
        color: #7fe8dc; text-transform: uppercase; letter-spacing: .18em;
        font-size: .72rem; font-weight: 800; margin-bottom: .7rem;
    }
    .hero h1 { color: #f5f8ff; font-size: clamp(2rem, 4vw, 3.3rem); margin: 0; }
    .hero p { color: #c0cee4; max-width: 700px; font-size: 1.02rem; margin: .8rem 0 0; line-height: 1.65; }
    .section-kicker {
        color: #7fe8dc; font-size: .72rem; font-weight: 800;
        letter-spacing: .16em; text-transform: uppercase; margin: .2rem 0 .35rem;
    }
    .panel {
        background: rgba(16, 29, 53, .78); border: 1px solid var(--line);
        border-radius: 20px; padding: 1.2rem 1.3rem; box-shadow: 0 14px 38px rgba(0,0,0,.15);
    }
    .result-spam {
        background: linear-gradient(120deg, rgba(115, 35, 54, .45), rgba(60, 25, 54, .5));
        border: 1px solid rgba(255, 104, 130, .42); border-radius: 20px; padding: 1.35rem;
    }
    .result-ham {
        background: linear-gradient(120deg, rgba(15, 91, 81, .42), rgba(20, 62, 75, .48));
        border: 1px solid rgba(85, 230, 208, .42); border-radius: 20px; padding: 1.35rem;
    }
    .result-title { font-family: 'Space Grotesk'; font-size: 1.65rem; font-weight: 700; margin-bottom: .3rem; }
    .muted { color: #a9bad3; font-size: .9rem; }
    .small-note { color: #91a4c0; font-size: .78rem; line-height: 1.5; }
    .stTextArea textarea {
        background: rgba(7, 17, 32, .78) !important; color: #f4f8ff !important;
        border: 1px solid rgba(120, 160, 220, .3) !important;
        border-radius: 15px !important; min-height: 155px;
    }
    .stTextArea textarea:focus {
        border: 1px solid #55e6d0 !important;
        box-shadow: 0 0 0 2px rgba(85,230,208,.12) !important;
    }
    .stButton > button {
        border: 0 !important; border-radius: 12px !important;
        background: linear-gradient(100deg, #55e6d0, #69a5ff) !important;
        color: #071525 !important; font-weight: 800 !important;
        padding: .68rem 1.2rem !important; transition: transform .18s ease, filter .18s ease;
    }
    .stButton > button:hover { transform: translateY(-2px); filter: brightness(1.08); }
    div[data-testid="stMetric"] {
        background: rgba(18, 34, 59, .72); border: 1px solid var(--line);
        padding: 12px 15px; border-radius: 14px;
    }
    hr { border-color: rgba(148, 180, 225, .14) !important; }
    a { color: #75e8dc !important; }
    .footer { text-align:center; color:#8195b3; font-size:.8rem; padding:1.4rem 0 .3rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# MODEL LOADING
# =========================================================
@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


def locate_model(candidates):
    """Return the first model file that exists and loads successfully."""
    errors = []
    for path in candidates:
        if path.exists():
            try:
                return load_model(str(path)), path.name, None
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
    if not errors:
        expected = " or ".join(path.name for path in candidates)
        return None, None, f"Model file not found. Expected: {expected}"
    return None, None, " | ".join(errors)


def get_models():
    loaded = {}
    for display_name, candidates in MODEL_FILES.items():
        model, filename, error = locate_model(candidates)
        loaded[display_name] = {
            "model": model,
            "filename": filename,
            "error": error,
            "available": model is not None,
        }
    return loaded


def predict_message(model, message):
    prediction = int(model.predict([message])[0])
    score = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([message])[0]
        classes = list(model.classes_)
        if prediction in classes:
            score = float(probabilities[classes.index(prediction)])

    return prediction, score


models = get_models()
available_models = [name for name, item in models.items() if item["available"]]


# =========================================================
# SESSION STATE AND CALLBACKS
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []
if "message_input" not in st.session_state:
    st.session_state.message_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "compare_text" not in st.session_state:
    st.session_state.compare_text = ""


def load_sample(text):
    st.session_state.message_input = text


def clear_message():
    st.session_state.message_input = ""
    st.session_state.last_result = None


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## 🛡️ Spam Shield AI")
    st.caption("Machine-learning message intelligence")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Message Scanner", "Model Comparison", "Scan History", "About"],
        label_visibility="visible",
    )

    st.divider()
    st.markdown("**SYSTEM STATUS**")
    if available_models:
        st.success(f"{len(available_models)} of 2 model files loaded")
    else:
        st.error("No model could be loaded")

    for model_name, item in models.items():
        if item["available"]:
            st.caption(f"✓ {model_name} · `{item['filename']}`")
        else:
            st.caption(f"✕ {model_name}: {item['error']}")

    st.divider()
    st.markdown("**DEVELOPER**")
    st.markdown("### Franklin Ifeanyichukwu")
    st.caption("Machine Learning Project · SMS Spam Detection")
    st.markdown(
        '<div class="small-note">Built with Python, Scikit-learn and Streamlit.</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# HERO AND JAVASCRIPT CLOCK
# =========================================================
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Powered by Spam Shield AI</div>
      <h1>Know what’s in your inbox.</h1>
      <p>Analyse an SMS message with a machine-learning model and identify
      whether it looks like spam or a legitimate message.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

components.html(
    """
    <div style="font-family:Arial,sans-serif;color:#9aabc5;font-size:12px;text-align:right;">
      <span style="color:#55e6d0;">●</span> SYSTEM READY &nbsp;·&nbsp;
      <span id="local-clock">Checking local time…</span>
    </div>
    <script>
      const clock = document.getElementById("local-clock");
      function updateClock() {
        if (clock) {
          clock.textContent = new Date().toLocaleString([], {
            weekday: "short", hour: "2-digit", minute: "2-digit"
          });
        }
      }
      updateClock();
      setInterval(updateClock, 30000);
    </script>
    """,
    height=28,
)


# =========================================================
# MESSAGE SCANNER
# =========================================================
if page == "Message Scanner":
    st.markdown('<div class="section-kicker">01 / Message analysis</div>', unsafe_allow_html=True)
    st.subheader("Scan an SMS message")
    st.markdown(
        '<p class="muted">Paste a message below. The selected model will analyse its text and return a classification.</p>',
        unsafe_allow_html=True,
    )

    if not available_models:
        st.error("No model is available. Upload the model files directly beside app.py in your GitHub repository.")
        st.markdown(
            """
            Expected root-level filenames:
            - `naive_bayes_model.pkl` (or `naive_bayes_spam_model.pkl`)
            - `sms spam detection.pkl` (or `sms_spam_model.pkl`)
            """
        )
        st.stop()

    default_model = available_models[0]
    selected_model = st.selectbox("MODEL", available_models, index=0)
    st.caption(f"Loaded file: `{models[selected_model]['filename']}`")

    examples = {
        "Choose an example…": "",
        "Possible spam message": "Congratulations! You have won a free iPhone. Claim your prize now!",
        "Normal personal message": "Hey, are we still meeting tomorrow?",
        "Normal everyday message": "Please call me when you arrive.",
    }
    example_choice = st.selectbox("TRY A SAMPLE MESSAGE", list(examples.keys()))
    st.button(
        "Load sample",
        key="load_sample_button",
        on_click=load_sample,
        args=(examples[example_choice],),
    )

    message = st.text_area(
        "YOUR MESSAGE",
        key="message_input",
        placeholder="Paste or type the SMS message you want to check…",
        help="Your message is processed by the selected saved model.",
    )

    col_scan, col_clear, col_info = st.columns([1.15, 1, 2.2])
    with col_scan:
        scan_clicked = st.button("✦ Analyse message", type="primary", use_container_width=True)
    with col_clear:
        st.button("Clear", use_container_width=True, on_click=clear_message)
    with col_info:
        st.markdown(
            '<div class="small-note" style="padding-top:10px;">Tip: include the complete message for a more useful analysis.</div>',
            unsafe_allow_html=True,
        )

    if scan_clicked:
        if not message.strip():
            st.warning("Please enter an SMS message before starting the scan.")
        else:
            try:
                prediction, score = predict_message(
                    models[selected_model]["model"], message.strip()
                )
                label = "SPAM" if prediction == 1 else "HAM"
                result = {
                    "message": message.strip(),
                    "label": label,
                    "score": score,
                    "model": selected_model,
                    "filename": models[selected_model]["filename"],
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                st.session_state.last_result = result
                st.session_state.history.insert(0, result.copy())
                st.session_state.history = st.session_state.history[:50]
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    result = st.session_state.last_result
    if result is not None:
        st.markdown("---")
        st.markdown('<div class="section-kicker">02 / Scan result</div>', unsafe_allow_html=True)

        if result["label"] == "SPAM":
            st.markdown(
                '<div class="result-spam"><div class="result-title">🚨 Potential spam detected</div>'
                '<div class="muted">The model classified this message as SPAM.</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result-ham"><div class="result-title">✓ Looks like a legitimate message</div>'
                '<div class="muted">The model classified this message as HAM.</div></div>',
                unsafe_allow_html=True,
            )

        c1, c2, c3 = st.columns(3)
        c1.metric("Classification", result["label"])
        c2.metric(
            "Model score",
            f"{result['score'] * 100:.1f}%" if result["score"] is not None else "Unavailable",
        )
        c3.metric("Characters", f"{len(result['message']):,}")

        st.caption(
            f"Model used: {result['model']} (`{result['filename']}`) · Scanned: {result['time']}"
        )
        if result["score"] is not None:
            st.progress(max(0.0, min(1.0, result["score"])))
            st.caption(
                "This is the model's estimated probability for its predicted class, "
                "not a guarantee of real-world certainty."
            )

        with st.expander("View the analysed message"):
            st.write(result["message"])

        if result["label"] == "SPAM":
            st.warning("Safety tip: avoid opening unexpected links or sharing passwords, PINs, or banking details.")
        else:
            st.info("A HAM prediction does not guarantee that a message is safe. Check unexpected requests carefully.")


# =========================================================
# MODEL COMPARISON
# =========================================================
elif page == "Model Comparison":
    st.markdown('<div class="section-kicker">03 / Model laboratory</div>', unsafe_allow_html=True)
    st.subheader("Compare the two supplied models")

    comparison = []
    for display_name, item in models.items():
        model = item["model"]
        if model is None:
            continue
        tfidf = model.named_steps.get("tfidf") if hasattr(model, "named_steps") else None
        classifier = model.named_steps.get("classifier") if hasattr(model, "named_steps") else None
        comparison.append({
            "Model": display_name,
            "File": item["filename"],
            "Max features": getattr(tfidf, "max_features", "Unknown"),
            "N-grams": getattr(tfidf, "ngram_range", "Unknown"),
            "Min document frequency": getattr(tfidf, "min_df", "Unknown"),
            "Naive Bayes alpha": getattr(classifier, "alpha", "Unknown"),
        })

    if comparison:
        st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.info(
        "The supplied notebook has five cells covering imports, dataset loading, basic inspection, "
        "summary statistics and an unfinished EDA plot. It does not contain training, tuning or "
        "evaluation results, so these settings alone cannot establish which model is more accurate."
    )

    st.markdown("#### Compare predictions on a message")
    compare_text = st.text_area(
        "Enter a message to compare both models",
        key="compare_text",
        placeholder="Type a message here…",
    )
    if st.button("Compare predictions", disabled=len(available_models) < 2):
        if not compare_text.strip():
            st.warning("Enter a message first.")
        else:
            compare_cols = st.columns(len(available_models))
            for col, model_name in zip(compare_cols, available_models):
                pred, score = predict_message(models[model_name]["model"], compare_text.strip())
                with col:
                    st.markdown(f"**{model_name}**")
                    st.metric("Prediction", "SPAM" if pred == 1 else "HAM")
                    if score is not None:
                        st.caption(f"Model score: {score:.1%}")

    st.caption(
        "Comparing predictions on one message is not a performance benchmark. To select a winner, "
        "evaluate both models on the same held-out test set using precision, recall, F1-score "
        "and a confusion matrix."
    )


# =========================================================
# SCAN HISTORY
# =========================================================
elif page == "Scan History":
    st.markdown('<div class="section-kicker">04 / Recent activity</div>', unsafe_allow_html=True)
    st.subheader("Your scan history")
    history = st.session_state.history

    if not history:
        st.info("No messages have been scanned in this session yet.")
    else:
        st.caption(f"{len(history)} recent scan(s) in this session.")
        for item in history:
            icon = "🚨" if item["label"] == "SPAM" else "✓"
            with st.expander(f"{icon} {item['label']} · {item['time']}"):
                st.write(item["message"])
                st.caption(f"Model: {item['model']} · File: {item['filename']}")
                if item["score"] is not None:
                    st.caption(f"Model score: {item['score']:.1%}")

        if st.button("Clear scan history"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()


# =========================================================
# ABOUT
# =========================================================
elif page == "About":
    st.markdown('<div class="section-kicker">05 / Project information</div>', unsafe_allow_html=True)
    st.subheader("About Spam Shield AI")
    st.markdown(
        """
        <div class="panel">
          <h3>Project purpose</h3>
          <p class="muted">Spam Shield AI is a machine-learning application that classifies text messages
          into two categories: spam and ham (legitimate). It uses TF-IDF text features and
          a Multinomial Naive Bayes classifier.</p>
          <h3>Developer</h3>
          <p><b>Franklin Ifeanyichukwu</b></p>
          <p class="muted">Machine Learning · Python · Applied AI</p>
          <h3>Technology stack</h3>
          <p class="muted">Python · Streamlit · Scikit-learn · TF-IDF · Multinomial Naive Bayes · Joblib</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### How it works")
    st.markdown(
        """
        1. You enter an SMS message.
        2. The saved TF-IDF transformer converts the text into numerical features.
        3. The Naive Bayes classifier predicts the message category.
        4. The app displays the prediction and model score, when available.
        """
    )
    st.warning(
        "This is an educational classifier, not a security guarantee. Do not use its output "
        "as the only basis for deciding whether a message, link or sender is trustworthy."
    )


# =========================================================
# FOOTER
# =========================================================
st.markdown(
    """
    <div class="footer">
      SPAM SHIELD AI &nbsp;·&nbsp; Built by Franklin Ifeanyichukwu<br/>
      Machine Learning project · Predictions can be wrong; stay alert.
    </div>
    """,
    unsafe_allow_html=True,
)
