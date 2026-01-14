import gradio as gr
import tensorflow as tf
import numpy as np
import pickle
import re
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.sequence import pad_sequences

nltk.download('stopwords')
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = text.lower()

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    cleaned_words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(cleaned_words)

def load_model():
    try:
        model = tf.keras.models.load_model('./model/LSTM/model.keras', custom_objects=None, compile=True, safe_mode=True)
        print("Model Loaded")
        return model
    except Exception as e:
        print("Cannot find model: {e}")
        exit()
    
def load_tokenizer():
    try:
        with open('./model/LSTM/tokenizer.pickle', 'rb') as handle:
            tokenizer = pickle.load(handle)
            return(tokenizer)
        print("Tokenizer loaded.")
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        exit()

def predict_sentiment(raw_text):

    text = clean_text(raw_text)
    model = load_model()
    tokenizer = load_tokenizer()

    # empty input
    if not text:
        return None

    # tokenize
    sequences = tokenizer.texts_to_sequences([text])
    
    # pad
    padded = pad_sequences(sequences, maxlen=120, truncating='post')
    
    # predict
    prediction = model.predict(padded, verbose=0)[0][0]
    
    pos_score = float(prediction)
    neg_score = 1 - pos_score
    
    return {"Positive": pos_score, "Negative": neg_score}


interface = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=2, placeholder="Type a movie review here..."),
    outputs="label",
    title="Movie Sentiment Analyzer",
    description="Uses Bidirectional LSTM Neural Network to detect sentiment.",
    theme="default",
    # examples=[
    #     ["The movie was fantastic! I loved the acting."],
    #     ["Honestly, it was a waste of time. Boring plot."],
    #     ["I thought it would be bad, but I was surprisingly impressed!"]
    # ]
)

if __name__ == "__main__":
    interface.launch()