import pickle
import pandas as pd

from read_fasta import read_fasta

# Load sequences and labels
all_sequences, labels = read_fasta()

# Load SNP positions
with open("output/snp_positions.pkl", "rb") as f:
    snp_positions = pickle.load(f)

dataset = []

for sequence, label in zip(all_sequences, labels):

    row = {}

    for pos in snp_positions:
        row[f"SNP_{pos}"] = sequence[pos]

    row["Class"] = label

    dataset.append(row)

df = pd.DataFrame(dataset)

df.to_csv("output/snp_dataset.csv", index=False)

print("Dataset Shape:", df.shape)