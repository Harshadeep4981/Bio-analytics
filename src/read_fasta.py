from Bio import SeqIO
import os

def read_fasta():
    base_dir = "data"

    all_sequences = []
    labels = []

    for label in ["Control","nonT2D","T2D"]:

        folder = os.path.join(base_dir, label)

        for file in os.listdir(folder):

            if file.endswith(".fasta"):

                path = os.path.join(folder, file)

                record = next(SeqIO.parse(path, "fasta"))

                sequence = str(record.seq)

                all_sequences.append(sequence)
                labels.append(label)

    return all_sequences,labels