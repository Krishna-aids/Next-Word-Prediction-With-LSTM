from pathlib import Path
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.layers import Dense, Dropout, Embedding, Input, LSTM
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
MAX_CONTEXT_TOKENS = 20
MAX_CUSTOM_WORDS = 10000


@st.cache_resource
def load_pretrained_artifacts():
    model = load_model(str(BASE_DIR / "next_word_lstm.h5"), compile=False)
    with open(BASE_DIR / "tokenizer.pkl", "rb") as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer


def build_training_sequences(text: str):
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([text.lower()])
    total_words = len(tokenizer.word_index) + 1

    input_sequences = []
    for line in text.lower().splitlines():
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            start = max(0, i - (MAX_CONTEXT_TOKENS - 1))
            input_sequences.append(token_list[start : i + 1])

    if not input_sequences:
        return None, None, None, None

    max_sequence_len = max(len(seq) for seq in input_sequences)
    padded = np.array(
        pad_sequences(input_sequences, maxlen=max_sequence_len, padding="pre"),
        dtype=np.int32,
    )
    x_train, y_train = padded[:, :-1], padded[:, -1]
    return tokenizer, total_words, max_sequence_len, (x_train, y_train)


def train_custom_model(text: str, epochs: int):
    words = text.split()
    if len(words) > MAX_CUSTOM_WORDS:
        text = " ".join(words[:MAX_CUSTOM_WORDS])

    tokenizer, total_words, max_sequence_len, dataset = build_training_sequences(text)
    if dataset is None:
        return None, None, None

    x_train, y_train = dataset
    model = Sequential(
        [
            Input(shape=(max_sequence_len - 1,)),
            Embedding(total_words, 64),
            LSTM(100, return_sequences=True),
            Dropout(0.2),
            LSTM(64),
            Dense(total_words, activation="softmax"),
        ]
    )
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    batch_size = min(32, max(1, len(x_train)))
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    return model, tokenizer, max_sequence_len


def predict_next_word(model, tokenizer, text: str, max_sequence_len: int):
    token_list = tokenizer.texts_to_sequences([text.lower()])[0]
    if not token_list:
        return None
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1) :]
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


def get_or_train_custom_model(text: str, epochs: int):
    config = (text.strip(), epochs)
    cached = st.session_state.get("custom_lstm")
    if cached and cached["config"] == config:
        return cached

    with st.spinner("Training LSTM model on your text..."):
        model, tokenizer, max_sequence_len = train_custom_model(text, epochs)
    if model is None:
        return None

    cached = {
        "config": config,
        "model": model,
        "tokenizer": tokenizer,
        "max_sequence_len": max_sequence_len,
    }
    st.session_state["custom_lstm"] = cached
    return cached


st.title("Next Word Prediction With LSTM")

mode = st.radio(
    "Choose Model Source",
    ["Pre-trained Hamlet Model", "Custom Text (Train Your Own)"],
    horizontal=True,
)

if mode == "Pre-trained Hamlet Model":
    model, tokenizer = load_pretrained_artifacts()
    max_sequence_len = model.input_shape[1] + 1
    input_text = st.text_input("Enter the sequence of Words", "To be or not to")

    if st.button("Predict Next Word", key="predict_pretrained"):
        if not input_text.strip():
            st.warning("Please enter a sequence of words.")
        else:
            next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
            if next_word:
                st.write(f"Next word: **{next_word}**")
            else:
                st.info("Could not predict a next word from the given input.")
else:
    default_corpus = (
        "Machine learning is transforming the world.\n"
        "Deep learning models learn patterns from data.\n"
        "Neural networks can predict the next word in a sentence.\n"
        "Natural language processing helps computers understand text."
    )
    custom_text = st.text_area(
        "Paste or enter your own text corpus",
        value=default_corpus,
        height=180,
        help="The LSTM model will learn word sequences from the text you provide here.",
    )
    epochs = st.slider("Training epochs", min_value=10, max_value=100, value=40, step=10)

    if st.button("Train on My Text", key="train_custom"):
        if len(custom_text.split()) < 3:
            st.warning("Please enter at least a few words across your text so the model can learn sequences.")
        else:
            trained = get_or_train_custom_model(custom_text, epochs)
            if trained is None:
                st.warning("Could not build training sequences. Try adding a longer sentence.")
            else:
                st.success(f"Model trained! Vocabulary size: {len(trained['tokenizer'].word_index)} words.")

    prompt_text = st.text_input("Enter a starting sequence from your text", "Machine learning is")

    if st.button("Predict Next Word", key="predict_custom"):
        if not prompt_text.strip():
            st.warning("Please enter a starting sequence of words.")
        elif len(custom_text.split()) < 3:
            st.warning("Please provide custom training text above first.")
        else:
            trained = get_or_train_custom_model(custom_text, epochs)
            if trained is None:
                st.warning("Could not build training sequences. Try adding a longer sentence.")
            else:
                next_word = predict_next_word(
                    trained["model"],
                    trained["tokenizer"],
                    prompt_text,
                    trained["max_sequence_len"],
                )
                if next_word:
                    st.write(f"Next word: **{next_word}**")
                else:
                    st.info("Could not predict a next word. Try words that appear in your custom text.")
