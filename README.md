# Text_Sentiment_Analysis_using_RNN-LSTM

## Overview
This project uses a Long Short-Term Memory (LSTM) neural network to classify IMDB movie reviews as **positive** or **negative**.

The model learns patterns in review text and predicts the sentiment of a review.

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- LSTM (Recurrent Neural Network)

## Dataset
The project uses the IMDB movie review dataset provided by `tensorflow.keras.datasets`.

- 25,000 training reviews
- 25,000 testing reviews
- Labels: `0` = Negative, `1` = Positive

The dataset is downloaded automatically the first time the program runs. You do not need to upload the dataset to GitHub.

## Model Architecture
```text
Movie Review
     |
  Embedding
     |
    LSTM
     |
   Dense
     |
  Sigmoid
     |
Positive / Negative
```

## Project Configuration
| Parameter | Value |
|---|---:|
| Vocabulary size | 10,000 words |
| Maximum review length | 200 words |
| Embedding output dimension | 32 |
| LSTM units | 64 |
| Epochs | 3 |
| Batch size | 64 |
| Optimizer | Adam |
| Loss function | Binary cross-entropy |

## Project Structure
```text
sentiment-analysis-lstm/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

After training, the program also creates `sentiment_lstm_model.keras`. This generated model file is excluded from Git by `.gitignore`.

## Setup and Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR-USERNAME/sentiment-analysis-lstm.git
cd sentiment-analysis-lstm
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
```

macOS / Linux:
```bash
source venv/bin/activate
```

Windows:
```bash
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the project
```bash
python main.py
```

The first run may take some time because TensorFlow downloads the IMDB dataset and the model trains for three epochs.

## Output
The program:
1. Loads the IMDB movie review dataset.
2. Displays a few sample reviews.
3. Pads reviews to a fixed length.
4. Builds and trains an LSTM model.
5. Evaluates the model on the test dataset.
6. Predicts the sentiment of a test review.
7. Saves the trained model as `sentiment_lstm_model.keras`.

## Notes
- This is a binary sentiment classifier: positive or negative.
- The prediction threshold is `0.5`.
- Test accuracy can vary depending on the environment and training run.
- Do not commit virtual environments, downloaded datasets, or generated model files to GitHub unless you intentionally want to publish them.
