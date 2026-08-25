import pandas as pd

# Read the Parquet file
df = pd.read_parquet("data/features/HCLTECH.parquet")

# Fetch column names
print("Column Names:\n", df.columns.tolist(), "\n")

# Head
print("Head:\n", df.head(), "\n")

# Tail
print("Tail:\n", df.tail(), "\n")

# Sample
print("Sample:\n", df.sample(5), "\n")

# Describe
print("Describe:\n", df.describe(include="all"), "\n")

# Info
print("Info:")
df.info()
print("\n")

# Duplicated rows count
print("Duplicated:\n", df.duplicated().sum(), " rows duplicated\n")

# Missing values per column
print("Isnull:\n", df.isnull().sum(), "\n")
