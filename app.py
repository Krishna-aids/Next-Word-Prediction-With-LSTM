from pathlib import Path
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    model = load_model(str(BASE_DIR / "next_word_lstm.h5"), compile=False)
    with open(BASE_DIR / "tokenizer.pkl", "rb") as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer


def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding="pre")
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = int(np.argmax(predicted, axis=1)[0])
    word = tokenizer.index_word.get(predicted_word_index)
    if word is not None:
        return word
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None


model, tokenizer = load_artifacts()

st.title("Next Word Prediction With LSTM")
input_text = st.text_input("Enter the sequence of Words", "To be or not to")
if st.button("Predict Next Word"):
    if not input_text.strip():
        st.warning("Please enter a sequence of words.")
    else:
        max_sequence_len = model.input_shape[1] + 1  # Retrieve the max sequence length from the model input shape
        next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
        st.write(f"Next word: {next_word}")
