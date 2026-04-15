# sentiment-analysis-project
# Sentiment Analysis with Traditional Machine Learning and BERT

## Project Overview
This project performs sentiment analysis on the IMDb movie reviews dataset using both traditional machine learning models and a transformer-based large language model. The goal is to classify reviews as either positive or negative and compare the performance of classical NLP methods with a fine-tuned BERT model.

The project was developed in Google Colab as part of an NLP and sentiment analysis assignment.

## Objectives
- Load and preprocess a publicly available sentiment analysis dataset
- Transform text data into numerical features using Bag of Words, TF-IDF, and word embeddings
- Train and evaluate at least two traditional machine learning classifiers
- Fine-tune a pre-trained BERT model for sentiment classification
- Compare model performance using standard evaluation metrics and visualizations
- Summarize the findings in a concise PDF report

## Dataset
This project uses the **IMDb Movie Reviews** dataset from the Hugging Face `datasets` library.

- Total samples: 50,000
- Classes:
  - `0` = Negative
  - `1` = Positive
- Columns:
  - `text`: Movie review text
  - `label`: Sentiment class

The dataset is balanced and contains no missing values.

## Methods

### 1. Data Preprocessing
The following preprocessing steps were applied:
- Converted text to lowercase
- Removed HTML tags
- Removed punctuation and non-letter characters
- Removed extra whitespace

### 2. Feature Engineering
Three text representation methods were explored:
- **Bag of Words (BoW)**
- **TF-IDF**
- **Word Embeddings** using SpaCy

PCA was used to reduce embedding dimensions for visualization.

### 3. Traditional Machine Learning Models
The following models were trained for sentiment classification:
- Logistic Regression
- Support Vector Machine / Linear SVM

Grid search and cross-validation can be added to optimize hyperparameters if needed.

### 4. Transformer Model
A pre-trained **BERT** model (`bert-base-uncased`) from Hugging Face Transformers was fine-tuned for binary sentiment classification.

## Evaluation Metrics
The models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Additional visualizations include:
- Confusion matrices
- ROC curves
- PCA plot of word embeddings
- Model comparison chart

## Project Structure
```text
sentiment-analysis-project/
│
├── Lesson_10_assignment.ipynb      # Main Google Colab / Jupyter notebook
├── README.md                       # Project documentation
├── report.pdf                      # Final 2-page report
└── requirements.txt                # Optional: package dependencies
How to Run the Project
Option 1: Run in Google Colab
Open the notebook in Google Colab
Install required packages
Run all cells in order
Option 2: Run locally
Clone this repository
Install dependencies
Run the notebook in Jupyter Notebook or JupyterLab
Installation

Install the required Python libraries:

pip install pandas numpy matplotlib seaborn scikit-learn datasets transformers evaluate spacy
python -m spacy download en_core_web_md
Example Dataset Loading Code
from datasets import load_dataset
import pandas as pd

dataset = load_dataset("imdb")

df = pd.concat([
    pd.DataFrame(dataset['train']),
    pd.DataFrame(dataset['test'])
], ignore_index=True)
Key Findings
Traditional models such as Logistic Regression and SVM provide strong baseline performance for sentiment classification.
TF-IDF is an effective feature representation for classical text classifiers.
BERT generally performs better because it captures contextual meaning more effectively than traditional models.
Word embeddings help reveal semantic relationships in the text data.
Deployment Idea

This project can be deployed as a simple sentiment analysis web application using:

Streamlit
Flask
FastAPI

A user could enter a review, and the model would predict whether the sentiment is positive or negative.

Future Improvements
Perform full hyperparameter tuning with GridSearchCV
Train BERT for more epochs on GPU
Compare with additional transformer models such as RoBERTa or DistilBERT
Add model explainability tools
Deploy the best-performing model as a web app
Author

Emem Nkereuwem

License

This project is for educational purposes.


One small fix before you paste it into GitHub: keep the fenced code block for the folder struc
