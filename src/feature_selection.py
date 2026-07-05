import pandas as pd

# Load original dataset
df = pd.read_csv("output/snp_dataset.csv")

# Top SNPs obtained from Random Forest
top_snps = [
    "SNP_139435",
    "SNP_912",
    "SNP_67432",
    "SNP_191237",
    "SNP_1045",
    "SNP_84755",
    "SNP_139389",
    "SNP_215893",
    "SNP_215644",
    "SNP_22918",
    "SNP_177254",
    "SNP_11604",
    "SNP_201115",
    "SNP_14509",
    "SNP_206035",
    "SNP_177053",
    "SNP_111285",
    "SNP_93343",
    "SNP_197091",
    "SNP_129752"
]

# Keep only important SNPs and class label
reduced_df = df[top_snps + ["Class"]]

# Save reduced dataset
reduced_df.to_csv(
    "output/reduced_dataset.csv",
    index=False
)

print("Original Shape :", df.shape)
print("Reduced Shape  :", reduced_df.shape)