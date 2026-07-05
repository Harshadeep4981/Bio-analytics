import pandas as pd 
# Load dataset 
df = pd.read_csv("output/snp_dataset.csv") 
# SNP columns
snp_columns = [col for col in df.columns if col.startswith("SNP_")] 
profiles = [] 
for snp in snp_columns: 
    row = {"SNP": snp} 
    for disease_class in ["Control", "nonT2D", "T2D"]:
        subset = df[df["Class"] == disease_class] 
        consensus_base = subset[snp].mode()[0] 
        row[disease_class] = consensus_base 
    profiles.append(row) 
consensus_df = pd.DataFrame(profiles) 
consensus_df.to_csv( "output/consensus_profiles.csv", index=False ) 
print(consensus_df.head())