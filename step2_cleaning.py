
import pandas as pd


def clean_and_engineer_data(filepath):
    # 1. Load the raw data
    df = pd.read_csv(filepath)
    print("Initial shape:", df.shape)
    
    # 2. Drop unique identifiers and leakage columns
    # TWF, HDF, PWF, OSF, RNF leak the answer to the model. We must remove them.
    columns_to_drop = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    df_cleaned = df.drop(columns=columns_to_drop)
    print(f"Dropped identifier and leakage columns. New shape: {df_cleaned.shape}")
    
    # 3. One-Hot Encode categorical columns
    # The 'Type' column (L, M, H) becomes numerical features
    df_encoded = pd.get_dummies(df_cleaned, columns=['Type'], drop_first=True)
    print(f"Encoded categorical 'Type' column. Final shape: {df_encoded.shape}")
    
    # 4. View final cleaned columns
    print("\n--- Final Cleaned Features for Machine Learning ---")
    print(df_encoded.columns.tolist())
    
    # Save this cleaned data to a new CSV file so Step 3 can use it
    output_path = "cleaned_pdm.csv"
    df_encoded.to_csv(output_path, index=False)
    print(f"\nCleaned dataset successfully saved to: {output_path}")
    
    return df_encoded

if __name__ == "__main__":
    dataset_path = "pdm.csv"
    clean_and_engineer_data(dataset_path)


