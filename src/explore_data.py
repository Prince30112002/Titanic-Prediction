# src/explore_data.py

import pandas as pd

# Load the train and test datasets using absolute paths
train_df = pd.read_csv("C:/Users/P.R/TitanicPrediction/data/raw/train.csv")
test_df = pd.read_csv("C:/Users/P.R/TitanicPrediction/data/raw/test.csv")

# Display basic information about train dataset
print("Train Dataset Head:\n", train_df.head())
print("\nTrain Dataset Info:")
print(train_df.info())
print("\nTrain Dataset Description:")
print(train_df.describe())
print("\nMissing Values in Train Dataset:")
print(train_df.isnull().sum())

# Display basic information about test dataset
print("\nTest Dataset Head:\n", test_df.head())
print("\nTest Dataset Info:")
print(test_df.info())
print("\nMissing Values in Test Dataset:")
print(test_df.isnull().sum())
