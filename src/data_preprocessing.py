import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

# 1️⃣ Get absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(BASE_DIR, "..", "data", "raw", "train.csv")
test_path = os.path.join(BASE_DIR, "..", "data", "raw", "test.csv")

# 2️⃣ Load datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# 3️⃣ Fill missing values
train_df['Age'].fillna(train_df['Age'].median(), inplace=True)
test_df['Age'].fillna(test_df['Age'].median(), inplace=True)

train_df['Embarked'].fillna(train_df['Embarked'].mode()[0], inplace=True)
test_df['Embarked'].fillna(test_df['Embarked'].mode()[0], inplace=True)

train_df['Fare'].fillna(train_df['Fare'].median(), inplace=True)
test_df['Fare'].fillna(test_df['Fare'].median(), inplace=True)

# 4️⃣ Drop columns not needed for model
drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
train_df.drop(columns=drop_cols, inplace=True)
test_df.drop(columns=drop_cols, inplace=True)

# 5️⃣ Encode categorical columns
cat_cols = ['Sex', 'Embarked']
for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_df[col], test_df[col]], axis=0))
    train_df[col] = le.transform(train_df[col])
    test_df[col] = le.transform(test_df[col])

# 6️⃣ Save processed data
processed_dir = os.path.join(BASE_DIR, "..", "data", "processed")
os.makedirs(processed_dir, exist_ok=True)

train_df.to_csv(os.path.join(processed_dir, "train_processed.csv"), index=False)
test_df.to_csv(os.path.join(processed_dir, "test_processed.csv"), index=False)

print("✅ Data Preprocessing Fixed! Processed files saved in 'data/processed/'.")
