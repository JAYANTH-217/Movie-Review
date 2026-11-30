import re
from pathlib import Path
import joblib
import streamlit as st

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="IMDb Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(135deg, #080d18, #171d2b, #080d18);
    color: white;
}

.main .block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    text-align: center;
    padding: 35px 10px;
}

.hero h1 {
    font-size: 43px;
    font-weight: 800;
    color: white;
    margin-bottom: 15px;
}

.hero h1 span {
    color: #ffc107;
}

.hero p {
    font-size: 18px;
    color: #d0d5df;
    margin-top: 15px;
}

.stTextArea textarea {
    background-color: #111827;
    color: white;
    border: 1px solid #566176;
    border-radius: 10px;
}

.stButton button {
    width: 100%;
    background: #ffc107;
    color: black;
    font-size: 18px;
    font-weight: bold;
    border-radius: 10px;
    border: none;
    height: 50px;
}

.stButton button:hover {
    background: #ffda44;
    color: black;
}

.positive {
    background: #103528;
    border: 2px solid #20d879;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
    margin-top: 25px;
}

.positive h2 {
    color: #20d879;
}

.negative {
    background: #3b1b25;
    border: 2px solid #ff5263;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
    margin-top: 25px;
}

.negative h2 {
    color: #ff5263;
}

.footer {
    text-align: center;
    color: #8993a5;
    margin-top: 50px;
    padding: 20px;
    font-size: 14px;
    border-top: 1px solid #394356;
}

.footer p {
    margin: 8px 0;
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================
# LOAD MODEL AND VECTORIZER
# =====================================

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
  model = joblib.load(BASE_DIR / "sentiment_model.pkl")
  bow = joblib.load(BASE_DIR / "bow_vectorizer.pkl")
  return model, bow


try:
  model, bow = load_model()
except Exception as e:
  st.error("Unable to load model files.")
  st.write("Please check:")
  st.write("- sentiment_model.pkl")
  st.write("- bow_vectorizer.pkl")
  st.exception(e)
  st.stop()


# =====================================
# TEXT PREPROCESSING
# =====================================


def preprocess_text(text):
  text = text.lower()
  text = re.sub(r"[^a-zA-Z\s]", "", text)
  words = text.split()
  return " ".join(words)


# =====================================
# HEADER
# =====================================

st.markdown(
    """
<div class="hero">
<h1>🎬 IMDb Movie Review<br><span>Sentiment Analysis</span></h1>
<p>Discover whether a movie review expresses Positive or Negative sentiment.</p>
</div>
""",
    unsafe_allow_html=True,
)

st.divider()


# =====================================
# REVIEW INPUT
# =====================================

st.markdown("### ✍️ Enter Your Movie Review")

review = st.text_area(
    "Write your review below:",
    placeholder=(
        "Example: This movie was absolutely amazing! The acting and storyline"
        " were excellent..."
    ),
    height=160,
    label_visibility="collapsed",
)


# =====================================
# PREDICTION
# =====================================

if st.button("▶ Predict Sentiment"):
  if not review.strip():
    st.warning("Please enter a movie review first.")
  else:
    cleaned_review = preprocess_text(review)

    if not cleaned_review.strip():
      st.warning("Please enter a valid movie review.")
    else:
      review_vector = bow.transform([cleaned_review])
      prediction = model.predict(review_vector)[0]

      if str(prediction) == "1" or str(prediction).lower() == "positive":
        st.markdown(
            """
<div class="positive">
<h2>😊 Positive Review</h2>
<p>This review expresses a positive sentiment.</p>
</div>
""",
            unsafe_allow_html=True,
        )
      else:
        st.markdown(
            """
<div class="negative">
<h2>😞 Negative Review</h2>
<p>This review expresses a negative sentiment.</p>
</div>
""",
            unsafe_allow_html=True,
        )


# =====================================
# FOOTER
# =====================================

st.markdown(
    """
<div class="footer">
<p>IMDb Movie Review Sentiment Analysis</p>
<p>NLP | Bag of Words | Linear SVC</p>
</div>
""",
    unsafe_allow_html=True,
)
