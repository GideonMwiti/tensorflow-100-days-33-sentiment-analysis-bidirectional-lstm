# Project 33: Bidirectional LSTM for Sentiment Analysis

This project builds a **Bidirectional Long Short-Term Memory (LSTM)** network using TensorFlow 2 to perform binary sentiment classification on movie reviews (predicting positive or negative sentiment).

## Theoretical Overview

### Recurrent Neural Networks & LSTMs
Standard Feed-forward Neural Networks assume all inputs and outputs are independent of one another. In contrast, Recurrent Neural Networks (RNNs) process sequence data sequentially by maintaining a hidden state (memory) that is passed forward across time steps. However, standard RNNs suffer from the vanishing gradient problem, making it difficult to capture long-range dependencies.

Long Short-Term Memory (LSTM) networks address this issue by introducing a memory cell and gate mechanisms (input, forget, and output gates) that selectively regulate the flow of information, allowing gradient propagation over much longer sequences.

### Bidirectional LSTMs
A standard LSTM processes a sequence from left to right (forward in time). In many NLP tasks, such as sentiment analysis or translation, the context of a word depends not only on the words that precede it but also on the words that follow it. 

A **Bidirectional LSTM (Bi-LSTM)** processes input sequences using two independent LSTM layers:
1. **Forward LSTM**: Computes hidden states from the beginning to the end of the sequence ($t = 1 \rightarrow T$).
2. **Backward LSTM**: Computes hidden states in reverse order, from the end to the beginning of the sequence ($t = T \rightarrow 1$).

Their outputs are concatenated (or summed) at each time step, combining both left-to-right and right-to-left contexts to make predictions.

```
                  [ Output / Sentiment Classification ]
                                   ^
                                   |
                  [ Concatenated Hidden States: (h_f, h_b) ]
                   ^                                    ^
                   |                                    |
          [ Forward LSTM ]                        [ Backward LSTM ]
          (t=1 -> t=T)                            (t=T -> t=1)
                   ^                                    ^
                   +-----------------+------------------+
                                     |
                             [ Token Sequence ]
```

---

## Model Architecture

The classification pipeline is structured as follows:
1. **Input Layer**: Accepts padded token index sequences of length `150`.
2. **Embedding Layer**: Translates sparse integer IDs into a dense `64`-dimensional continuous vector space.
3. **Bidirectional LSTM Layer**: Employs two parallel LSTMs (each with `64` units) to model sequences, producing a combined output of `128` features.
4. **Dense Layer**: Fully-connected feedforward layer with `64` units and a ReLU activation function to learn non-linear combinations.
5. **Dense Output Layer**: A single output neuron with a Sigmoid activation function generating a sentiment probability score in the range `[0, 1]`.

---

## How to Run

### 1. Execute the Pipeline
Run the script to train the model and output results:
```powershell
python main.py
```

### 2. Output
*   **Console Logs**: Prints the training progress across epochs.
*   **Visual Panel (`lstm_sentiment_results.png`)**: A high-quality Matplotlib visual containing:
    *   Binary Crossentropy loss curves (train vs. validation).
    *   Classification Accuracy curves (train vs. validation).
    *   A results table showcasing model predictions and confidence percentages on custom, out-of-vocabulary review strings.

![LSTM Sentiment Results](lstm_sentiment_results.png)
