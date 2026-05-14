# Machine Learning Course Project — Assignment 2: Text Data

## 1. General Information
- **Course:** Machine Learning (CO3037)
- **Academic Year:** HK252 - 2025–2026
- **Department:** Computer Science, Ho Chi Minh City University of Technology (VNU-HCM)
- **Supervisor:** Trương Vĩnh Lân

## 2. Team Members
| No. | Full Name | Student ID | Email | Contribution (%) |
|---|---|---|---|---|
| 1 | [Member 1] | [ID 1] | [Email 1] | ...% |
| 2 | [Member 2] | [ID 2] | [Email 2] | ...% |
| 3 | [Member 3] | [ID 3] | [Email 3] | ...% |
| 4 | [Member 2] | [ID 2] | [Email 2] | ...% |
| 5 | [Member 3] | [ID 3] | [Email 3] | ...% |


## 3. Project Objectives
This project implements **Assignment 2: Machine Learning with Text Data** as part of the course requirements. The specific objectives achieved are:
- Build a complete traditional ML pipeline for text classification (EDA → Preprocessing → Feature Extraction → Model Training → Evaluation).
- Perform comprehensive Exploratory Data Analysis (EDA) on the **Twitter Financial News Sentiment** dataset from HuggingFace.
- Extract text features using **traditional methods** (TF-IDF with unigrams and bigrams) and **modern deep learning methods** (BERT contextual embeddings).
- Save extracted features/embeddings in `.npy` format for reproducibility.
- Train and evaluate multiple traditional classifiers (Naive Bayes, Logistic Regression) on both TF-IDF and BERT-based features.
- Compare pipeline configurations and analyze the strengths and limitations of each approach.
- Implement a **deep learning pipeline** (BERT fine-tuning) and compare it with the traditional pipeline for bonus credit.

## 4. Dataset
- **Name:** Twitter Financial News Sentiment
- **Source:** [HuggingFace](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
- **Classes:** Bearish (0), Bullish (1), Neutral (2)
- **Size:** ~11,000 samples (train + validation)
- Data is automatically downloaded from public HuggingFace URLs — no personal cloud storage (Google Drive, Dropbox, etc.) is used.

## 5. Project Structure
```text
.
├── README.md                          # Project information and instructions
├── notebooks/                         # Source code as Colab Notebooks
│   ├── eda_textbook.ipynb             # Exploratory Data Analysis (EDA)
│   ├── Traditional_ML.ipynb           # Traditional ML Pipeline (TF-IDF + NB/LR)
│   ├── Pipeline_Comparision.ipynb     # Pipeline Configuration Comparison
│   └── BERT-finetuning.ipynb          # Deep Learning Pipeline (BERT fine-tuning)
├── features/                          # Extracted feature files (.npy)
│   ├── tfidf_train.npy                # TF-IDF features — training set
│   ├── tfidf_test.npy                 # TF-IDF features — test set
│   ├── tfidf_val.npy                  # TF-IDF features — validation set
│   ├── bert_train_embeddings.npy      # BERT embeddings — training set
│   ├── bert_test_embeddings.npy       # BERT embeddings — test set
│   └── bert_val_embeddings.npy        # BERT embeddings — validation set
├── reports/                           # Project report (PDF)
│   └── Report.pdf                     # Final report
└── modules/                           # Supporting Python modules (if any)
```

## 6. How to Run

All notebooks are designed to run seamlessly on **Google Colab**.

### Prerequisites
- Google Colab (free tier is sufficient)
- No additional local setup required

### Steps
1. Go to [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook** and upload the `.ipynb` files from the `notebooks/` directory.
3. In Colab, select **Runtime → Run all**.
4. The dataset will be automatically downloaded from HuggingFace (no Google Drive mount required).
5. Required libraries (`transformers`, `torch`, `plotly`, `sklearn`, etc.) are either pre-installed on Colab or will be installed automatically within the notebook.
6. After execution, the `.npy` feature files will be generated in the Colab environment. You can download them and place them in the `features/` directory.

### Notebook Descriptions
| Notebook | Description |
|---|---|
| `eda_textbook.ipynb` | EDA: word count statistics, text length distribution, word frequency analysis, class distribution, top TF-IDF terms per class, bigram analysis, cosine similarity heatmap |
| `Traditional_ML.ipynb` | Traditional pipeline: TF-IDF vectorization → Naive Bayes & Logistic Regression → evaluation with accuracy, precision, recall, F1-score, confusion matrices |
| `Pipeline_Comparision.ipynb` | Systematic comparison of multiple pipeline configurations (different feature extractors, dimensionality reduction methods, and classifiers) |
| `BERT-finetuning.ipynb` | Deep learning pipeline: BERT fine-tuning with mean pooling → end-to-end training → BERT embedding extraction → Logistic Regression on BERT features |

## 7. Results Summary

### Traditional ML Pipeline (TF-IDF)
- **Feature Extraction:** TF-IDF with unigrams + bigrams (max 5000 features)
- **Classifiers:** Multinomial Naive Bayes, Logistic Regression
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-Score

### Deep Learning Pipeline (BERT)
- **Model:** `bert-base-uncased` with mean pooling
- **Fine-tuning:** 3 epochs, AdamW optimizer, linear warmup scheduler
- **Embedding Dimension:** 768
- **Downstream Classifier:** Logistic Regression on BERT embeddings

*(Detailed results and analysis are presented in the PDF report)*

## 8. Links
- **PDF Report:** [Available in `reports/` directory]
- **Colab Notebook:** [Share link — if available]
