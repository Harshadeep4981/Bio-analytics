import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. LOAD THE STRUCTURED SNP DATASET
# ==========================================
df = pd.read_csv("output/snp_dataset.csv")

# Extract only the SNP columns in correct positional order
snp_columns = [col for col in df.columns if col.startswith("SNP_")]
# Sort columns numerically so sequence context is maintained (e.g., SNP_1, SNP_2...)
snp_columns.sort(key=lambda x: int(x.split('_')[1]))

# Combine the individual SNP letters into a single continuous sequence string per patient
ordered_sequences = []
for idx, row in df.iterrows():
    seq_str = "".join([str(row[col]) for col in snp_columns])
    ordered_sequences.append(seq_str)

y = df['Class']

# ==========================================
# 2. EXTRACT K-MERS FROM ALIGNED SNP MATRIX
# ==========================================
def sequence_to_kmers(seq, k=3): # Shorter k-length handles targeted variations better
    return [seq[i:i+k] for i in range(len(seq) - k + 1)]

kmer_sentences = [" ".join(sequence_to_kmers(seq, k=3)) for seq in ordered_sequences]

# Convert sequence contexts to numeric vectors
vectorizer = TfidfVectorizer(ngram_range=(1, 2)) # Captures single k-mers and pairs
X_hybrid = vectorizer.fit_transform(kmer_sentences).toarray()

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"Total Patient Samples: {len(df)}")
print(f"Engineered Genomic Context Features: {X_hybrid.shape[1]}")

# ==========================================
# 3. STRATIFIED CROSS-VALIDATION
# ==========================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
accuracies = []

print("\n--- Running 5-Fold Aligned Hybrid Cross Validation ---")
for fold, (train_idx, test_idx) in enumerate(cv.split(X_hybrid, y_encoded), 1):
    X_train, X_test = X_hybrid[train_idx], X_hybrid[test_idx]
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
    
    # Correct class imbalances for minority populations (nonT2D)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # Using Random Forest as an ensemble baseline to securely process engineered context blocks
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=5,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    
    model.fit(X_train_res, y_train_res)
    preds = model.predict(X_test)
    
    fold_acc = accuracy_score(y_test, preds)
    accuracies.append(fold_acc)
    print(f"Fold {fold} Accuracy: {fold_acc * 100:.2f}%")

print("\n==========================================")
print(f"Final Aligned Hybrid Model Accuracy: {np.mean(accuracies) * 100:.2f}%")
print("==========================================")