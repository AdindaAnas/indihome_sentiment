from src.preprocessing import load_data, prepare_labels, split_data
from src.feature_engineering import tfidf_vectorize
from src.modeling_nb_svm import train_naive_bayes, train_svm
from src.resampling import apply_smote
from src.evaluation import evaluate_model
from src.wordcloud_generator import generate_wordcloud

from src.utils import set_seed
from src.bert_preprocessing import load_tokenizer, encode_texts
from src.bert_model import BertClassifier
from src.bert_training import train_model
from src.bert_evaluation import evaluate, predict_all

import config
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
import pandas as pd
from transformers.utils import logging
logging.set_verbosity_error()
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

import random
import numpy as np
import torch

set_seed(config.RANDOM_STATE)

# ================= LOAD DATA =================
print("Loading data...")
data = load_data(config.DATA_PATH)
data = prepare_labels(data)

X_train, X_test, y_train, y_test = split_data(
    data,
    test_size=config.TEST_SIZE,
    random_state=config.RANDOM_STATE
)

# ================= TF-IDF =================
print("\n=== TF-IDF Processing ===")
tfidf, X_train_tfidf, X_test_tfidf = tfidf_vectorize(X_train, X_test)

# ================= NAIVE BAYES =================
print("\n=== Naive Bayes ===")
nb_model = train_naive_bayes(X_train_tfidf, y_train)
pred_nb = evaluate_model(nb_model, X_test_tfidf, y_test, "Naive Bayes")

# ================= NB + SMOTE =================
print("\n=== Naive Bayes + SMOTE ===")
X_resampled, y_resampled = apply_smote(X_train_tfidf, y_train)
nb_smote = train_naive_bayes(X_resampled, y_resampled)
pred_nb_smote = evaluate_model(nb_smote, X_test_tfidf, y_test, "NB SMOTE")

# # ================= SVM =================
# print("\n=== SVM ===")
# svm_model = train_svm(X_train_tfidf, y_train)
# pred_svm = evaluate_model(svm_model, X_test_tfidf, y_test, "SVM")

# # ================= SVM + SMOTE =================
# print("\n=== SVM + SMOTE ===")
# svm_smote = train_svm(X_resampled, y_resampled)
# pred_svm_smote = evaluate_model(svm_smote, X_test_tfidf, y_test, "SVM SMOTE")

# # ================= SVM BALANCED =================
# print("\n=== SVM Balanced ===")
# svm_balanced = train_svm(X_train_tfidf, y_train, class_weight='balanced')
# pred_svm_balanced = evaluate_model(svm_balanced, X_test_tfidf, y_test, "SVM Balanced")

# ================= INDOBERT =================
print("\n=== IndoBERT ===")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# generator = torch.Generator(device='cpu')
# generator.manual_seed(config.RANDOM_STATE)

tokenizer = load_tokenizer()

train_inputs, train_masks = encode_texts(X_train.values, tokenizer, config.MAX_LEN)
test_inputs, test_masks = encode_texts(X_test.values, tokenizer, config.MAX_LEN)

train_labels = torch.tensor(y_train.values)
test_labels = torch.tensor(y_test.values)

train_data = TensorDataset(train_inputs, train_masks, train_labels)
test_data = TensorDataset(test_inputs, test_masks, test_labels)

train_loader = DataLoader(train_data, sampler=RandomSampler(train_data), batch_size=config.BATCH_SIZE)
test_loader = DataLoader(test_data, sampler=SequentialSampler(test_data), batch_size=config.BATCH_SIZE)

train_inputs = train_inputs.cpu()
train_masks = train_masks.cpu()
train_labels = train_labels.cpu()

# ================= INDOBERT DEFAULT =================
print("\n=== IndoBERT ===")
set_seed(config.RANDOM_STATE)

model = BertClassifier(dropout_rate=config.DROPOUT)

model = train_model(
    model,
    train_loader,
    device,
    lr=config.LR,
    epochs=config.EPOCHS,
    labels=train_labels,
    use_class_weights=False
)

pred_bert, true_bert = evaluate(model, test_loader, device, title="IndoBERT")

# ================= INDOBERT WEIGHTED =================
print("\n=== IndoBERT + Class Weight ===")
set_seed(config.RANDOM_STATE)

model_weighted = BertClassifier(dropout_rate=config.DROPOUT)

model_weighted = train_model(
    model_weighted,
    train_loader,
    device,
    lr=config.LR,
    epochs=config.EPOCHS,
    labels=train_labels,
    use_class_weights=True
)

pred_bert_weighted, true_bert_weighted = evaluate(
    model_weighted,
    test_loader,
    device,
    title="IndoBERT_Weighted"
)

# ================= SAVE RESULTS =================
# print("\nSaving predictions...")

# results = pd.DataFrame({
#     "text": X_test.values,
#     "true_label": y_test.values,
#     "nb": pred_nb,
#     "nb_smote": pred_nb_smote,
#     "svm": pred_svm,
#     "svm_smote": pred_svm_smote,
#     "svm_balanced": pred_svm_balanced,
#     "bert": pred_bert,
#     "bert_weighted": pred_bert_weighted
# })

# results.to_csv("results_predictions.csv", index=False)

# print("Done! All models executed successfully")


# ================= PREDICT FULL DATASET WITH INDOBERT WEIGHTED =================
print("\n=== Predict Full Dataset (IndoBERT Weighted) ===")

all_preds = predict_all(
    model_weighted,
    data['clean_text'].values,
    tokenizer,
    config.MAX_LEN,
    device,
    config.BATCH_SIZE
)

data['pred_label'] = all_preds
data['pred_sentimen'] = data['pred_label'].map({0: 'Negative', 1: 'Positive'})

data.to_excel("outputs/all_predictions_indobert_weighted.xlsx", index=False)

# ================= WORDCLOUD =================
generate_wordcloud(
    data,
    "stopwords/stopword_positive.txt",
    "stopwords/stopword_negative.txt"
)