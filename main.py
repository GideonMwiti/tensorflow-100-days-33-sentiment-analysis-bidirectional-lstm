import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import re
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

def generate_synthetic_imdb_data(num_samples=2000, num_words=10000):
    """Generates synthetic pre-tokenized sequence data representing movie reviews.
    
    Vocabulary mapping:
    - 0: <PAD>
    - 1: <START>
    - 2: <UNK>
    - 3: <UNUSED>
    - Positive words (5-14): great, love, like, awesome, excellent, good, perfect, amazing, beautiful, wonderful
    - Negative words (15-24): bad, hate, terrible, awful, worse, worst, boring, waste, rubbish, poor
    - Common/neutral words (25-50): movie, film, story, actor, plot, director, scene, the, a, it, was, is, they, we
    """
    print("Generating synthetic movie reviews dataset...")
    x_data = []
    y_data = []
    
    np.random.seed(42)
    
    for _ in range(num_samples // 2):
        # Positive review (label 1)
        length = np.random.randint(15, 35)
        seq = [1] # Start
        for _ in range(length):
            # 70% chance of neutral words, 30% chance of positive keywords
            if np.random.rand() < 0.7:
                seq.append(np.random.randint(25, 51))
            else:
                seq.append(np.random.randint(5, 15))
        x_data.append(seq)
        y_data.append(1)
        
        # Negative review (label 0)
        length = np.random.randint(15, 35)
        seq = [1] # Start
        for _ in range(length):
            # 70% chance of neutral words, 30% chance of negative keywords
            if np.random.rand() < 0.7:
                seq.append(np.random.randint(25, 51))
            else:
                seq.append(np.random.randint(15, 25))
        x_data.append(seq)
        y_data.append(0)
        
    # Shuffle dataset
    indices = np.arange(len(x_data))
    np.random.shuffle(indices)
    
    x_shuffled = [x_data[i] for i in indices]
    y_shuffled = np.array([y_data[i] for i in indices], dtype=np.int32)
    
    # Simple synthetic word index for tokenizing custom test strings
    synthetic_word_index = {
        "great": 5, "love": 6, "like": 7, "awesome": 8, "excellent": 9,
        "good": 10, "perfect": 11, "amazing": 12, "beautiful": 13, "wonderful": 14,
        "bad": 15, "hate": 16, "terrible": 17, "awful": 18, "worse": 19,
        "worst": 20, "boring": 21, "waste": 22, "rubbish": 23, "poor": 24,
        "movie": 25, "film": 26, "story": 27, "actor": 28, "plot": 29,
        "director": 30, "scene": 31, "the": 32, "a": 33, "it": 34,
        "was": 35, "is": 36, "they": 37, "we": 38
    }
    
    return x_shuffled, y_shuffled, synthetic_word_index

def encode_sentence(sentence, word_index, is_synthetic):
    """Tokenizes a custom string into a sequence of integer IDs using the vocabulary index."""
    words = re.sub(r'[^\w\s]', '', sentence.lower()).split()
    encoded = [1] # Start token
    for w in words:
        if is_synthetic:
            idx = word_index.get(w, 2) # default to UNK
        else:
            # Keras indices are shifted by 3
            idx = word_index.get(w, 2)
            if idx != 2:
                idx = idx + 3
                if idx >= 10000:
                    idx = 2
        encoded.append(idx)
    return encoded

def main():
    print("====================================================")
    print("Project 33: Bidirectional LSTM for Sentiment Analysis")
    print("Goal: Train binary sentiment classifier on movie reviews using Bi-LSTM")
    print("====================================================\n")

    num_words = 10000
    maxlen = 150
    is_synthetic = False

    # 1. Load Dataset
    try:
        # Limit vocabulary to 10k words
        (x_train_raw, y_train), (x_test_raw, y_test) = tf.keras.datasets.imdb.load_data(num_words=num_words)
        word_index = tf.keras.datasets.imdb.get_word_index()
        print(f"Loaded real IMDB dataset. Train: {len(x_train_raw)}, Test: {len(x_test_raw)}")
    except Exception as e:
        print(f"Could not load standard IMDB dataset ({e}). Triggering fallback...")
        x_train_raw, y_train, word_index = generate_synthetic_imdb_data(num_samples=4000, num_words=num_words)
        # Split synthetic into train and test
        x_test_raw = x_train_raw[3000:]
        y_test = y_train[3000:]
        x_train_raw = x_train_raw[:3000]
        y_train = y_train[:3000]
        is_synthetic = True
        print(f"Generated synthetic dataset. Train: {len(x_train_raw)}, Test: {len(x_test_raw)}")

    # 2. Pad Sequences
    print("\nPadding sequences to max length of 150...")
    x_train = tf.keras.preprocessing.sequence.pad_sequences(x_train_raw, maxlen=maxlen, padding='post', truncating='post')
    x_test = tf.keras.preprocessing.sequence.pad_sequences(x_test_raw, maxlen=maxlen, padding='post', truncating='post')
    print(f"Padded train shape: {x_train.shape}")
    print(f"Padded test shape: {x_test.shape}")

    # 3. Build Model
    print("\nBuilding Bidirectional LSTM classifier...")
    model = tf.keras.Sequential([
        layers.Input(shape=(maxlen,)),
        layers.Embedding(input_dim=num_words, output_dim=64),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.summary()

    # 4. Compile and Train
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Note: Train for fewer epochs if using fallback to speed up run time
    epochs = 5
    batch_size = 64
    print(f"\nTraining sentiment classification model (Epochs: {epochs}, Batch Size: {batch_size})...")
    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )

    # 5. Evaluate Custom Reviews
    print("\nEvaluating custom review strings...")
    test_reviews = [
        "This movie was absolutely amazing and wonderful! I loved it.",
        "What a terrible waste of time. The acting was awful and boring.",
        "An excellent film with a great story and perfect acting.",
        "Worst director and poor plot. I hated this movie."
    ]

    encoded_reviews = [encode_sentence(r, word_index, is_synthetic) for r in test_reviews]
    padded_reviews = tf.keras.preprocessing.sequence.pad_sequences(encoded_reviews, maxlen=maxlen, padding='post', truncating='post')
    
    predictions = model.predict(padded_reviews).flatten()

    # 6. Save Plot Visualizations & Table
    print("\nGenerating metrics curves and output table...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot Loss
    axes[0].plot(history.history['loss'], label='Train Loss', color='#e74c3c', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Val Loss', color='#e67e22', linewidth=2, linestyle='--')
    axes[0].set_title("Binary Crossentropy Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot Accuracy
    axes[1].plot(history.history['accuracy'], label='Train Acc', color='#2ecc71', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Val Acc', color='#3498db', linewidth=2, linestyle='--')
    axes[1].set_title("Classification Accuracy", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.25, 1, 1])

    # Draw inference results table at the bottom of the figure
    table_data = []
    for r, p in zip(test_reviews, predictions):
        sentiment = "Positive" if p >= 0.5 else "Negative"
        confidence = p if p >= 0.5 else (1.0 - p)
        table_data.append([r[:60] + "...", f"{p:.4f}", sentiment, f"{confidence*100:.2f}%"])

    col_labels = ["Review Text", "Raw Sigmoid Value", "Predicted Sentiment", "Confidence"]
    
    # Add table to bottom
    the_table = plt.table(
        cellText=table_data,
        colLabels=col_labels,
        loc='bottom',
        bbox=[0.0, -0.65, 1.0, 0.5]
    )
    the_table.auto_set_font_size(False)
    the_table.set_fontsize(9)

    output_filename = "lstm_sentiment_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"\nSuccess! Results panel saved as '{output_filename}'.")
    print("====================================================")

if __name__ == "__main__":
    main()
