# Fake News Detection System

A comprehensive machine learning and deep learning project for classifying news articles as real or fake using Natural Language Processing (NLP) techniques.

## 📋 Project Overview

This project implements multiple classification algorithms to detect fake news articles with high accuracy. It processes text data through various NLP preprocessing steps and compares the performance of traditional machine learning models against deep learning approaches.

## 🎯 Key Features

- **Multiple Model Comparison**: Implements and compares three different approaches:
  - Logistic Regression
  - Decision Tree Classifier
  - Feed-Forward Neural Network (FNN)
  
- **Comprehensive NLP Pipeline**:
  - Text cleaning and normalization
  - Tokenization
  - Stop word removal
  - Lemmatization
  - TF-IDF vectorization

- **Robust Evaluation**:
  - Train-test split validation
  - K-fold cross-validation
  - Multiple performance metrics (Accuracy, Precision, Recall, F1-Score)
  - Confusion matrix visualization

## 📊 Dataset

The project uses two CSV files:
- `Fake.csv`: Collection of fake news articles
- `True.csv`: Collection of real news articles

**Dataset Size**: 400 samples (200 fake + 200 real articles)

## 🛠️ Technologies & Libraries

- **Python 3.13+**
- **Core Libraries**:
  - pandas
  - numpy
  - nltk
  - scikit-learn
  - matplotlib
  - tensorflow/keras

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/SufianDev20/Fake_News_Processing.git
cd fake-news-detection
```

2. Install required dependencies:
```bash
pip install pandas numpy nltk scikit-learn matplotlib tensorflow
```

3. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')
```

## 📁 Project Structure

```
fake-news-detection/
│
├── Fake_New_Preprocessing.ipynb   # Main notebook with all implementations
├── Fake.csv                        # Fake news dataset
├── True.csv                        # Real news dataset
├── README.md                       # Project documentation
```

## 💻 Usage

1. Open the Jupyter notebook:
```bash
jupyter notebook Fake_New_Preprocessing.ipynb
```

2. Run all cells sequentially to:
   - Load and preprocess the data
   - Train multiple models
   - Evaluate performance
   - Test on custom examples

3. **Testing Custom Articles**:
```python
test_article = "Your news article text here..."
# Models will predict: Real or Fake
```

## Model performance

Evaluation uses 5-fold cross-validation on 400 articles (200 fake, 200 real). TF-IDF is fit inside a scikit-learn Pipeline, so each fold fits it on training data only.

| Model | Mean F1 (5-fold) | Std |
|---|---|---|
| Logistic Regression | 0.9703 | 0.0202 |
| Decision Tree | 0.9877 | 0.0077 |

The Keras feed-forward network was trained and compared, but has no cross-validated score.

Limitation: 400 articles is a small sample. Scores will differ on larger or different news sources.

### Cross-Validation Results
- **Logistic Regression**: Mean F1 = 0.9703 (±0.0202)
- **Decision Tree**: Mean F1 = 0.9877 (±0.0077)

## 🔍 Key Implementation Details

### Preprocessing Steps
1. Text lowercasing
2. Removal of special characters and numbers
3. Tokenization using NLTK
4. Stop word filtering
5. Lemmatization for word normalization
6. TF-IDF vectorization (5000 features)

### Neural Network Architecture
- **Input Layer**: 5000 features
- **Hidden Layer 1**: 128 neurons (ReLU) + 50% Dropout
- **Hidden Layer 2**: 64 neurons (ReLU) + 50% Dropout
- **Output Layer**: 1 neuron (Sigmoid activation)
- **Optimizer**: Adam (learning rate: 0.001)
- **Early Stopping**: Patience of 3 epochs

## 📊 Visualization

The project includes:
- Performance metric bar charts for each model
- Confusion matrices showing prediction accuracy
- Cross-validation score distributions

## 🧪 Test Cases

Two example articles are provided:

**Real News Example**:
> "WASHINGTON (Reuters) - The U.S. Congress approved a new federal spending bill on Friday, narrowly averting a government shutdown..."

**Fake News Example**:
> "SHOCK REPORT: This insane president just passed a CRAZY law that will destroy freedom! You won't BELIEVE what happens next!..."

## 🔮 Future Improvements

- [ ] Expand dataset size for better generalization
- [ ] Implement additional models (Random Forest, SVM, BERT)
- [ ] Add sentiment analysis features
- [ ] Deploy as web application
- [ ] Implement real-time news verification API
- [ ] Add multilingual support

## 📝 License

- This project is licensed for educational use only.

## 🤝 Contributors

- Sufian Shaikh

## 🙏 Acknowledgments

- Dataset sources
- NLTK library contributors
- scikit-learn documentation
- TensorFlow/Keras team
  
# Fake_News_Processing
This educational project demonstrates preprocessing techniques for fake news detection using Python. It cleans, labels, and prepares real and fake news datasets for NLP and machine learning tasks. The project is strictly for academic learning and research purposes only.
