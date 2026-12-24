"""Beginner-friendly Streamlit app for the NLP Language Detection project.

This app uses the two files exported from the Jupyter notebook:
    - language_model.pkl
    - vectorizer.pkl

No sklearn Pipeline is used. The prediction steps are kept explicit so a
student can explain them in an interview.
"""

from pathlib import Path

import joblib
import streamlit as st


# ------------------------------------------------------------
# 1. Basic page settings
# ------------------------------------------------------------
st.set_page_config(
    page_title="Language Detection | NLP Project",
    page_icon="🌍",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "language_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


# ------------------------------------------------------------
# 2. Load the trained model and vectorizer
# ------------------------------------------------------------
@st.cache_resource
def load_model_files():
    """Load model artifacts once and reuse them between Streamlit reruns."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        missing_files = []
        if not MODEL_PATH.exists():
            missing_files.append("language_model.pkl")
        if not VECTORIZER_PATH.exists():
            missing_files.append("vectorizer.pkl")

        raise FileNotFoundError(", ".join(missing_files))

    trained_model = joblib.load(MODEL_PATH)
    trained_vectorizer = joblib.load(VECTORIZER_PATH)
    return trained_model, trained_vectorizer


# ------------------------------------------------------------
# 3. Simple page styling
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.35rem;
        font-weight: 750;
        margin-bottom: 0.15rem;
    }
    .sub-title {
        color: #64748b;
        font-size: 1.02rem;
        margin-bottom: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# 4. Sidebar: project information
# ------------------------------------------------------------
with st.sidebar:
    st.title("🌍 Language Detection")
    st.caption("A beginner-friendly NLP classification project")

    st.divider()
    st.subheader("Project information")
    st.write("**Task:** Multilingual language classification")
    st.write("**Feature extraction:** CountVectorizer")
    st.write("**ML algorithm:** Multinomial Naive Bayes")
    st.write("**Classes:** 22 languages")

    st.divider()
    st.subheader("Model evaluation")
    st.metric("Test accuracy", "95.69%")
    st.caption(
        "Result recorded in the project notebook using a 67:33 train-test split. "
        "Actual results depend on the same saved model and test data."
    )

    st.divider()
    st.subheader("How to use")
    st.write("1. Enter a sentence or paragraph.")
    st.write("2. Click **Detect Language**.")
    st.write("3. Read the predicted language.")


# ------------------------------------------------------------
# 5. Main webpage
# ------------------------------------------------------------
st.markdown('<div class="main-title">🌐 Multilingual Language Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Enter text below and the trained Machine Learning model will predict its language.</div>',
    unsafe_allow_html=True,
)

# Load files after displaying the project introduction.
try:
    model, vectorizer = load_model_files()
except FileNotFoundError as error:
    st.error("Trained model files were not found.")
    st.write("Missing file(s):", str(error))
    st.info(
        "First run the final cells of your Jupyter Notebook to create "
        "'language_model.pkl' and 'vectorizer.pkl'. Then place both files "
        "in the same folder as app.py."
    )
    with st.expander("Notebook code to save the model files"):
        st.code(
            "import joblib\n\n"
            "joblib.dump(model, 'language_model.pkl')\n"
            "joblib.dump(C_v, 'vectorizer.pkl')",
            language="python",
        )
    st.stop()
except Exception as error:
    st.error("The model files could not be loaded.")
    st.write("Error details:", str(error))
    st.warning(
        "Use the same compatible scikit-learn environment in which you trained "
        "and saved the model."
    )
    st.stop()


# Text input area
user_text = st.text_area(
    "Enter text",
    placeholder="For example: Hello, how are you today?",
    height=170,
    help="You can enter a short sentence or a longer paragraph.",
)

# Predict button
if st.button("🔎 Detect Language", type="primary", use_container_width=True):
    cleaned_input = user_text.strip()

    if not cleaned_input:
        st.warning("Please enter some text before clicking Detect Language.")
    else:
        try:
            # Step 1: Convert the new text using the already-fitted vectorizer.
            # Do not use fit() or fit_transform() on new user input.
            text_vector = vectorizer.transform([cleaned_input])

            # Step 2: Predict the language using the trained classifier.
            predicted_language = model.predict(text_vector)[0]

            with st.container(border=True):
                st.success("Language detected successfully")
                st.subheader(str(predicted_language))

            # Helpful information for a student demo.
            word_count = len(cleaned_input.split())
            character_count = len(cleaned_input)
            non_zero_features = text_vector.nnz

            col1, col2, col3 = st.columns(3)
            col1.metric("Characters", f"{character_count:,}")
            col2.metric("Words", f"{word_count:,}")
            col3.metric("Matched features", f"{non_zero_features:,}")

        except Exception as error:
            st.error("Prediction could not be completed for this input.")
            st.caption(f"Technical details: {error}")


# ------------------------------------------------------------
# 6. Beginner-friendly explanation for an interview demo
# ------------------------------------------------------------
with st.expander("How does this project work? (Beginner explanation)"):
    st.write("**1. Text input:** The user enters a sentence or paragraph.")
    st.write(
        "**2. CountVectorizer:** It converts the text into numerical features "
        "using the vocabulary learned from the training data."
    )
    st.write(
        "**3. Multinomial Naive Bayes:** The trained classifier uses those "
        "features to predict one of the language labels."
    )
    st.write(
        "**4. Output:** The webpage displays the predicted language."
    )

    st.code(
        "text_vector = vectorizer.transform([user_text])\n"
        "predicted_language = model.predict(text_vector)[0]",
        language="python",
    )
    st.caption(
        "The vectorizer and classifier are loaded separately. This app does not "
        "use sklearn Pipeline and does not train the model again."
    )

st.divider()
st.caption("NLP Student Project • Built with Python, Scikit-learn and Streamlit")
