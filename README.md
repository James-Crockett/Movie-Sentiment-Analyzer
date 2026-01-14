## Movie Sentiment Analyzer

A Deep Learning application that classifies movie reviews as **Positive** or **Negative**.

This project uses a Bidirectional LSTM (Long Short-Term Memory) neural network built with TensorFlow/Keras to understand the context of review text. It features a web-based user interface powered by Gradio.

## Demo

https://github.com/user-attachments/assets/2e9907b6-a6a5-48b2-92b1-85209a1bf0bd

## Features
* **Deep Learning Model:** Uses Bi-LSTM to capture context from both directions.
* **Text Preprocessing:** Implements NLTK-based cleaning (Stemming, Stopword removal).
* **Web Interface:** Real-time sentiment analysis UI via Gradio.
* **Deployment Ready:** Includes inference pipeline for standalone usage.

## Tech Stack
* **Language:** Python 3.x
* **Deep Learning:** TensorFlow (Keras)
* **NLP:** NLTK (PorterStemmer, Stopwords)
* **UI Framework:** Gradio
* **Package Manager:** uv / pip

## Model Architecture
The model processes text sequences of length 120.
* **Embedding Layer:** Converts integers to dense vectors.
* **Bidirectional LSTM:** 64 units processing text forward and backward.
* **Dense Layer:** 64 units (ReLU) + Dropout (0.5).
* **Output Layer:** 1 unit (Sigmoid) for binary classification.

## Known Limitations
* **Double Negatives:** The model sometimes struggles with complex negation (e.g., "not bad at all").
* **Vocabulary:** Words outside the top 10,000 most frequent words are treated as <OOV>. 
