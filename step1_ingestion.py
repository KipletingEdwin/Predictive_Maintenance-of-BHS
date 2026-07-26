
import pandas as pd


def load_and_explore_data(filepath):
    # Load the dataset from the CSV file
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    
    #Check the size and shape of the data
    print("\n--- Dataset Shape ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    #View the columns and data types
    print("\n--- Columns and Data Types ---")
    print(df.dtypes)
    
    #View the first 5 rows to see what it looks like
    print("\n--- First 5 Rows of Data ---")
    print(df.head())
    
    #Crucial for your project: Check the class imbalance
    print("\n--- Target Variable Distribution (Machine Failure) ---")
    failure_counts = df['Machine failure'].value_counts()
    failure_percentages = df['Machine failure'].value_counts(normalize=True) * 100
    
    for val, count in failure_counts.items():
        print(f"Class {val}: {count} rows ({failure_percentages[val]:.2f}%)")
        
    return df

if __name__ == "__main__":
    # Define the path to your dataset file
    dataset_path = "pdm.csv" 
    
    try:
        data = load_and_explore_data(dataset_path)
    except FileNotFoundError:
        print(f"Error: Could not find '{dataset_path}'. Please make sure it is in the same folder as this script.")
