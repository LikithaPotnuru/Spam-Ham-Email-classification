import streamlit as st
import re
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

max_len = 50

# ==========================
# Load Model & Tokenizer once
# ==========================
if 'model' not in st.session_state:
    st.session_state.model = tf.keras.models.load_model("spam_bilstm_model.h5")

if 'tokenizer' not in st.session_state:
    with open("tokenizer.pkl", "rb") as f:
        st.session_state.tokenizer = pickle.load(f)

# ==========================
# Preprocessing
# ==========================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r"[^a-zA-Z0-9\s]", '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ==========================
# Prediction
# ==========================
def predict_message(message):
    cleaned = clean_text(message)
    seq = st.session_state.tokenizer.texts_to_sequences([cleaned])
    pad_seq = pad_sequences(seq, maxlen=max_len, padding='post')
    pred = st.session_state.model.predict(pad_seq, verbose=0)[0][0]
    return "Spam" if pred > 0.5 else "Ham", float(pred)

# ==========================
# Streamlit UI
# ==========================
st.title("📧 Spam or Ham Classifier (BiLSTM)")
user_input = st.text_area("Enter your message here:", height=120)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message!")
    else:
        label, confidence = predict_message(user_input)
        if label == "Spam":
            st.error(f" Prediction: {label} ({confidence*100:.2f}% confidence)")
        else:
            st.success(f" Prediction: {label} ({confidence*100:.2f}% confidence)")
