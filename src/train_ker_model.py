import os
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. LOAD SEQUENCES DIRECTLY
# ==========================================
def read_fasta():
    base_dir = "data"
    all_sequences = []
    labels = []
    for label in ["Control", "nonT2D", "T2D"]:
        folder = os.path.join(base_dir, label)
        if not os.path.exists(folder):
            continue
        for file in os.listdir(folder):
            if file.endswith(".fasta"):
                path = os.path.join(folder, file)
                record = next(SeqIO.parse(path, "fasta"))
                all_sequences.append(str(record.seq))
                labels.append(label)
    return all_sequences, labels

sequences, labels = read_fasta()

# ==========================================
# 2. CONVERT DNA TO SEPARATED K-MERS
# ==========================================
def sequence_to_kmers(seq, k=6):
    return [seq[i:i+k] for i in range(len(seq) - k + 1)]

kmer_sentences = [" ".join(sequence_to_kmers(seq, k=6)) for seq in sequences]

# ==========================================
# 3. NUMERICAL EMBEDDING (TF-IDF)
# ==========================================
vectorizer = TfidfVectorizer(ngram_range=(1, 1))
X_kmers = vectorizer.fit_transform(kmer_sentences).toarray()

# Encode target classes
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(labels)

print(f"Total Samples: {len(sequences)}")
print(f"Total Raw K-mer Features: {X_kmers.shape[1]}")

# ==========================================
# 4. STRATIFIED CROSS-VALIDATION PIPELINE
# ==========================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
accuracies = []

print("\n--- Running Optimized 5-Fold K-Mer Cross Validation ---")
for fold, (train_idx, test_idx) in enumerate(cv.split(X_kmers, y_encoded), 1):
    X_train, X_test = X_kmers[train_idx], X_kmers[test_idx]
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
    
    # NEW: Feature Selection (Keep only the top 150 most predictive K-mers)
    # This prevents overfitting on the 4091 features
    selector = SelectKBest(score_func=f_classif, k=150)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    # Correct minority class limitations using SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_selected, y_train)
    
    # Classify with slightly adjusted hyperparameters for optimal tree learning
    model = XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        learning_rate=0.08,
        max_depth=3,            # Kept shallow to avoid memorization
        n_estimators=100,
        subsample=0.8,          # Uses 80% of rows per tree to generalize better
        colsample_bytree=0.8,   # Uses 80% of features per tree
        random_state=42,
        eval_metric='mlogloss'
    )
    
    model.fit(X_train_res, y_train_res)
    preds = model.predict(X_test_selected)
    
    fold_acc = accuracy_score(y_test, preds)
    accuracies.append(fold_acc)
    print(f"Fold {fold} Accuracy: {fold_acc * 100:.2f}%")

print("\n==========================================")
print(f"Feature-Selected K-mer Model Accuracy: {np.mean(accuracies) * 100:.2f}%")
print("==========================================")