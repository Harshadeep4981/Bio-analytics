from read_fasta import read_fasta
import pickle
import os

# Load sequences
all_sequences, labels = read_fasta()

if not all_sequences:
    raise ValueError("No sequences loaded.")

sequence_length = len(all_sequences[0])

snp_positions = []

for pos in range(sequence_length):

    bases = set()

    for seq in all_sequences:
        bases.add(seq[pos])

    if len(bases) > 1:
        snp_positions.append(pos)

# Create output directory
os.makedirs("output", exist_ok=True)

# Save human-readable SNP positions
with open("output/snp_positions.txt", "w") as f:
    for pos in snp_positions:
        f.write(f"{pos}\n")

# Save Python object for later use
with open("output/snp_positions.pkl", "wb") as f:
    pickle.dump(snp_positions, f)

print(f"Identified {len(snp_positions)} variable positions.")