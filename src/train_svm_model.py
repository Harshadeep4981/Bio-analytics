import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. LOAD AND STRUCTURE DATA
# ==========================================
# Read your actual dataset output file
df = pd.read_csv("output/snp_dataset.csv")

# Separate your target class column from the SNP sequence feature map
X_raw = df.drop(columns=['Class'])
y = df['Class']

# ==========================================
# 2. ONE-HOT ENCODING (NATIVELY DESIGNED FOR GENOTYPES)
# ==========================================
# Ordinal mapping (0,1,2,3) implies sequence distance weight (e.g. T is further than A).
# One-Hot Encoding removes fake order bias and separates clean feature logic matrices.
X_encoded = pd.get_dummies(X_raw, columns=X_raw.columns, drop_first=True)

# Convert boolean flags to integers (0 or 1)
X_features = X_encoded.astype(int).values

# Map textual labels to continuous integers safely
class_mapping = {label: idx for idx, label in enumerate(np.unique(y))}
inverse_mapping = {idx: label for label, idx in class_mapping.items()}
y_encoded = np.array([class_mapping[label] for label in y])

print(f"Total Cohort Size: {X_features.shape[0]} samples")
print(f"One-Hot Transformed Genomic Space: {X_features.shape[1]} dimensional dimensions")
print(f"Target Labels Map: {class_mapping}\n")

# ==========================================
# 3. ROBUST CROSS-VALIDATION VIA SVM SPACE MAPPING
# ==========================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
accuracies = []
all_y_test = []
all_y_pred = []

print("--- Running 5-Fold Stratified Vector Cross-Validation ---")
for fold, (train_idx, test_idx) in enumerate(cv.split(X_features, y_encoded), 1):
    X_train, X_test = X_features[train_idx], X_features[test_idx]
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
    
    # Mathematical Oversampling to balance the 23 minority nonT2D rows safely
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # Scale data feature dimensions to clear standard unit variances
    scaler = StandardScaler()
    X_train_res = scaler.fit_transform(X_train_res)
    X_test = scaler.transform(X_test)
    
    # Train Support Vector Machine with balanced configuration
    # The 'rbf' kernel maps complex polygenic variant combinations natively
    model = SVC(
        kernel='rbf', 
        C=1.5,                 # Regularization factor to avoid background structural overfitting
        gamma='scale', 
        class_weight='balanced', 
        random_state=42
    )
    
    model.fit(X_train_res, y_train_res)
    preds = model.predict(X_test)
    
    fold_acc = accuracy_score(y_test, preds)
    accuracies.append(fold_acc)
    
    all_y_test.extend(y_test)
    all_y_pred.extend(preds)
    print(f"Fold {fold} Classification Accuracy: {fold_acc * 100:.2f}%")

# ==========================================
# 4. FINAL CLASSIFICATION SCORE PROFILE
# ==========================================
print("\n==========================================")
print(f"Final Support Vector Classification Accuracy: {np.mean(accuracies) * 100:.2f}%")
print("==========================================\n")

print("--- Detailed Population Metrics ---")
target_names = [inverse_mapping[i] for i in range(len(class_mapping))]
print(classification_report(all_y_test, all_y_pred, target_names=target_names))

print("--- Confusion Matrix Breakdown ---")
print(confusion_matrix(all_y_test, all_y_pred))