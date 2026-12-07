# Epigenetics Text Classification – Artificial Intelligence Homework

## Project Title
**Automatic Classification of Epigenetic Abstracts Using Machine Learning**

## Project Overview
This project demonstrates a simple but complete artificial intelligence pipeline applied to biomedical literature. PubMed abstracts related to epigenetics are collected and automatically classified as:

- Cancer-related epigenetics research
- Non-cancer epigenetics research

The project combines bioinformatics data collection with natural language processing and machine learning techniques.

## Aim of the Project
The goal is to build a machine learning model that can analyze scientific text and determine whether an epigenetics-related abstract is associated with cancer research.

This is achieved through:
- Automated data retrieval from PubMed  
- Text preprocessing  
- Feature extraction using TF-IDF  
- Training a Naive Bayes classifier  
- Evaluating model performance  

## Technologies Used
- Python 3  
- Biopython (Entrez API)  
- NLTK  
- Scikit-learn  
- Natural Language Processing  
- Machine Learning  

## Methodology

1. **Data Collection**
   - Abstracts are retrieved from PubMed using specific queries.
   - Two classes are created:
     - Cancer-related epigenetic studies
     - Non-cancer epigenetic studies

2. **Preprocessing**
   - Text data is cleaned and tokenized.
   - Converted into numerical format using TF-IDF vectorization.

3. **Model Training**
   - A Multinomial Naive Bayes classifier is trained on the dataset.

4. **Evaluation**
   - The model is tested using unseen data.
   - Performance metrics such as accuracy, precision, recall, and F1-score are reported.

## How to Run the Project

### Install required packages:

pip install biopython nltk scikit-learn

### Run the program:

python epigenetic_classifier.py

## Expected Output
- Total number of collected abstracts  
- Trained machine learning model  
- Performance report including:
  - Accuracy
  - Precision
  - Recall
  - F1-score

## Educational Purpose
This project was developed as an introductory example of applying artificial intelligence methods to bioinformatics and biomedical literature mining.
