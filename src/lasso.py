import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# 1. LOAD & ENCODE
df = pd.read_csv("output/snp_dataset.csv")
X_raw = df.drop(columns=['Class'])
y = df['Class']

X_encoded = pd.get_dummies(X_raw, columns=X_raw.columns, drop_first=True)
X_features = X_encoded.astype(int).values

class_mapping = {label: idx for idx, label in enumerate(np.unique(y))}
inverse_mapping = {idx: label for label, idx in class_mapping.items()}
y_encoded = np.array([class_mapping[label] for label in y])

# 2. CROSS VALIDATION
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
accuracies = []
all_y_test = []
all_y_pred = []

print("--- Running Sample-Similarity Ensemble CV Loop ---")
for fold, (train_idx, test_idx) in enumerate(cv.split(X_features, y_encoded), 1):
    X_train, X_test = X_features[train_idx], X_features[test_idx]
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
    
    # SMOTE balancing
    smote = SMOTE(random_state=42, k_neighbors=2)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    scaler = StandardScaler()
    X_train_res = scaler.fit_transform(X_train_res)
    X_test = scaler.transform(X_test)
    
    # Define an ensemble of models that evaluate patterns differently
    clf1 = KNeighborsClassifier(n_neighbors=5, metric='cosine') # Neighborhood context
    clf2 = LogisticRegression(penalty='l2', C=0.1, class_weight='balanced', random_state=42) # Global trend
    
    ensemble = VotingClassifier(estimators=[('knn', clf1), ('lr', clf2)], voting='soft')
    
    ensemble.fit(X_train_res, y_train_res)
    preds = ensemble.predict(X_test)
    
    fold_acc = accuracy_score(y_test, preds)
    accuracies.append(fold_acc)
    
    all_y_test.extend(y_test)
    all_y_pred.extend(preds)
    print(f"Fold {fold} Accuracy: {fold_acc * 100:.2f}%")

print("\n==========================================")
print(f"Ensemble Voting Model Accuracy: {np.mean(accuracies) * 100:.2f}%")
print("==========================================\n")

print(classification_report(all_y_test, all_y_pred, target_names=[inverse_mapping[i] for i in range(len(class_mapping))], zero_division=0))
print(confusion_matrix(all_y_test, all_y_pred))