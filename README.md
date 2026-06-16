# Arabic NLP Text Classification using SANAD Dataset

This project was developed for **ENCS5141 – Intelligent Systems Laboratory, Assignment 2**.
The main objective is to apply Arabic Natural Language Processing techniques for multi-class text classification using the **SANAD Arabic News Dataset**.

## Project Overview

This project focuses on classifying Arabic news articles into seven categories:

* Culture
* Finance
* Medical
* Politics
* Religion
* Sports
* Tech

The work includes Arabic text preprocessing, feature representation, traditional machine learning models, deep learning models, and transformer-based classification using AraBERT.

## Dataset

The dataset used in this project is the **SANAD Arabic News Dataset**.

Dataset link:
https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset

The dataset contains **45,500 Arabic news articles**, equally distributed across seven categories.
Each category contains **6,500 articles**, making the dataset balanced.

The dataset files are not uploaded to this repository due to size considerations. The dataset can be downloaded directly from the Kaggle link above.

## Preprocessing

Arabic text preprocessing was applied before model training. The preprocessing pipeline included:

* Removing Arabic diacritics
* Normalizing Arabic letters
* Normalizing different forms of Alef
* Converting Alef Maksura to Ya
* Converting Ta Marbuta
* Removing Tatweel
* Removing English letters
* Removing numbers
* Removing punctuation and symbols
* Removing non-Arabic characters
* Removing extra spaces
* Stop-word removal
* Light stemming using ISRIStemmer

## Feature Representation

Two main feature representation approaches were used:

### TF-IDF

TF-IDF was used to convert Arabic articles into numerical feature vectors based on word importance.
The resulting vectors were used to train an SVM classifier.

### Word2Vec Static Embeddings

A Word2Vec model was trained on the Arabic training corpus.
Each article was represented by averaging the word vectors of its tokens.
The averaged document embeddings were then used with an SVM classifier.

## Models Implemented

The following models were implemented and evaluated:

1. TF-IDF + SVM
2. Word2Vec + SVM
3. Simple RNN
4. LSTM
5. CNN
6. CNN-LSTM
7. AraBERT

## Results

All models were evaluated using Accuracy, Precision, Recall, and F1-score.

| Model          | Accuracy | Precision | Recall | F1-score |
| -------------- | -------: | --------: | -----: | -------: |
| TF-IDF + SVM   |   0.9768 |    0.9769 | 0.9768 |   0.9769 |
| Word2Vec + SVM |   0.9657 |    0.9658 | 0.9657 |   0.9657 |
| Simple RNN     |   0.2782 |    0.3894 | 0.2782 |   0.2158 |
| LSTM           |   0.6646 |    0.7642 | 0.6646 |   0.6441 |
| CNN            |   0.9666 |    0.9666 | 0.9666 |   0.9666 |
| CNN-LSTM       |   0.9556 |    0.9557 | 0.9556 |   0.9555 |
| AraBERT        |   0.9782 |    0.9783 | 0.9782 |   0.9782 |

## Best Model

AraBERT achieved the best overall performance, with the highest accuracy and F1-score.
This is expected because AraBERT is a transformer-based model pre-trained on large Arabic corpora and can capture contextual meaning better than traditional and basic deep learning models.

TF-IDF + SVM also achieved very strong performance and is considered an efficient traditional baseline for Arabic news classification.

## Repository Contents

* `Assigment2.ipynb`: Jupyter Notebook containing the full implementation.
* `Assignment2_1220481_Report.pdf`: Technical report explaining the methodology, models, results, and analysis.
* `README.md`: Project description and usage information.

## Tools and Libraries

The project was implemented using Python and Google Colab.
Main libraries used:

* pandas
* numpy
* matplotlib
* scikit-learn
* nltk
* gensim
* TensorFlow / Keras
* HuggingFace Transformers
* HuggingFace Datasets


