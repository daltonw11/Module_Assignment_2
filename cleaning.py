import os
import pandas as pd

def load_and_clean_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")

    file_path = os.path.join(data_dir, "contestant_table.csv")
    df = pd.read_csv(file_path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    # Keep only needed columns
    use_cols = ["contestant_name", "num_season", "num_appearance"]
    data = df[use_cols].copy()

    # Basic cleaning
    data["contestant_name"] = data["contestant_name"].astype(str).str.strip()
    data["num_season"] = pd.to_numeric(data["num_season"], errors="coerce")

    # Remove bad rows
    data = data.dropna(subset=["contestant_name", "num_season"])
    data["num_season"] = data["num_season"].astype(int)

    # Remove duplicate contestant-season rows
    data = data.drop_duplicates(subset=["contestant_name", "num_season"])

    print("\nCleaned data shape:", data.shape)
    print("\nUnique contestants:", data["contestant_name"].nunique())
    print("Unique seasons:", data["num_season"].nunique())

    return df, data

if __name__ == "__main__":
    original_df, cleaned_data = load_and_clean_data()
    print("\nCleaning complete.")