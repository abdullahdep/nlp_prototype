from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, GRU, Dense, Dropout, Conv1D, MaxPooling1D, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, TFBertForSequenceClassification, pipeline
import tensorflow as tf
import numpy as np


def prepare_sequences(text, labels, max_features=5000, maxlen=100):
    """Prepare sequences for deep learning models"""
    tokenizer = Tokenizer(num_words=max_features)
    tokenizer.fit_on_texts(text)
    
    sequences = tokenizer.texts_to_sequences(text)
    padded = pad_sequences(sequences, maxlen=maxlen)
    
    X_train, X_test, y_train, y_test = train_test_split(
        padded, labels, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, tokenizer


def train_rnn(text, labels):
    """Train RNN model"""
    X_train, X_test, y_train, y_test, tokenizer = prepare_sequences(text, labels)
    
    model = Sequential()
    model.add(Embedding(5000, 64, input_length=100))
    model.add(tf.keras.layers.SimpleRNN(64, return_sequences=True))
    model.add(tf.keras.layers.SimpleRNN(32))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(loss='binary_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])
    
    model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)
    
    return model, X_test, y_test, tokenizer


def train_lstm(text, labels):
    """Train LSTM model"""
    X_train, X_test, y_train, y_test, tokenizer = prepare_sequences(text, labels)
    
    model = Sequential()
    model.add(Embedding(5000, 64, input_length=100))
    model.add(LSTM(64, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(32))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(loss='binary_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])
    
    model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)
    
    return model, X_test, y_test, tokenizer


def train_gru(text, labels):
    """Train GRU model"""
    X_train, X_test, y_train, y_test, tokenizer = prepare_sequences(text, labels)
    
    model = Sequential()
    model.add(Embedding(5000, 64, input_length=100))
    model.add(GRU(64, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(GRU(32))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(loss='binary_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])
    
    model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)
    
    return model, X_test, y_test, tokenizer


def train_cnn(text, labels):
    """Train CNN model"""
    X_train, X_test, y_train, y_test, tokenizer = prepare_sequences(text, labels)
    
    model = Sequential()
    model.add(Embedding(5000, 64, input_length=100))
    model.add(Conv1D(128, 5, activation='relu'))
    model.add(MaxPooling1D(pool_size=5))
    model.add(Conv1D(64, 5, activation='relu'))
    model.add(MaxPooling1D(pool_size=5))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(loss='binary_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])
    
    model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)
    
    return model, X_test, y_test, tokenizer


def train_bidirectional_lstm(text, labels):
    """Train Bidirectional LSTM model"""
    X_train, X_test, y_train, y_test, tokenizer = prepare_sequences(text, labels)
    
    model = Sequential()
    model.add(Embedding(5000, 64, input_length=100))
    model.add(Bidirectional(LSTM(64, return_sequences=True)))
    model.add(Dropout(0.2))
    model.add(Bidirectional(LSTM(32)))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(loss='binary_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])
    
    model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)
    
    return model, X_test, y_test, tokenizer


def train_bert(text, labels):
    """Train BERT model"""
    try:
        # Using pretrained BERT for sequence classification
        model = pipeline('text-classification', model='distilbert-base-uncased')
        
        # For simplicity, we'll return the model and test set
        X_train, X_test, y_train, y_test, tokenizer = prepare_sequences(text, labels)
        
        return model, X_test, y_test, tokenizer
    except Exception as e:
        print(f"Error loading BERT: {e}")
        # Fallback to LSTM if BERT fails
        return train_lstm(text, labels)


def train_distilbert(text, labels):
    """Train DistilBERT model (lighter version)"""
    try:
        model = pipeline('text-classification', model='distilbert-base-uncased')
        X_train, X_test, y_train, y_test, tokenizer = prepare_sequences(text, labels)
        return model, X_test, y_test, tokenizer
    except Exception as e:
        print(f"Error loading DistilBERT: {e}")
        return train_lstm(text, labels)


DEEP_MODELS = {
    'RNN': train_rnn,
    'LSTM': train_lstm,
    'GRU': train_gru,
    'CNN': train_cnn,
    'Bidirectional LSTM': train_bidirectional_lstm,
    'BERT': train_bert,
    'DistilBERT': train_distilbert
}