import pandas as pd

from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

df = pd.read_csv("output/snp_dataset.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

X = pd.get_dummies(X)

print("Dataset Shape:", X.shape)

model = SVC(
    kernel="rbf",
    class_weight="balanced"
)

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nFold Accuracies:")
print(scores)

print("\nAverage Accuracy:")
print(scores.mean())

print("\nStandard Deviation:")
print(scores.std())