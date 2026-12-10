# AI & ML Internship - Task 1
# Data Cleaning and Preprocessing

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# --------------------------------
# 1. Load the dataset
# --------------------------------

df = pd.read_csv("Titanic-Dataset.csv")

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

# --------------------------------
# 2. Explore the dataset
# --------------------------------

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# --------------------------------
# 3. Handle missing values
# --------------------------------

# Fill missing Age values with the median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with the mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin because it contains many missing values
df = df.drop(columns=["Cabin"])

# --------------------------------
# 4. Drop unnecessary columns
# --------------------------------

df = df.drop(columns=["PassengerId", "Name", "Ticket"])

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# --------------------------------
# 5. Visualize outliers before removal
# --------------------------------

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df["Age"])
plt.title("Age - Before Outlier Removal")

plt.subplot(1, 2, 2)
sns.boxplot(y=df["Fare"])
plt.title("Fare - Before Outlier Removal")

plt.tight_layout()
plt.savefig("boxplots_before.png")
plt.show()

# --------------------------------
# 6. Remove outliers using IQR
# --------------------------------

for column in ["Age", "Fare"]:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[
        (df[column] >= lower_bound) &
        (df[column] <= upper_bound)
    ]

print("\nDataset Shape After Outlier Removal:", df.shape)

# --------------------------------
# 7. Visualize outliers after removal
# --------------------------------

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df["Age"])
plt.title("Age - After Outlier Removal")

plt.subplot(1, 2, 2)
sns.boxplot(y=df["Fare"])
plt.title("Fare - After Outlier Removal")

plt.tight_layout()
plt.savefig("boxplots_after.png")
plt.show()

# --------------------------------
# 8. Encode categorical variables
# --------------------------------

df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True,
    dtype=int
)

# --------------------------------
# 9. Standardize numerical features
# --------------------------------

numerical_columns = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare"
]

scaler = StandardScaler()

df[numerical_columns] = scaler.fit_transform(
    df[numerical_columns]
)

# --------------------------------
# 10. Save the preprocessed dataset
# --------------------------------

df.to_csv("Titanic-preprocessed.csv", index=False)

print("\nPreprocessing Completed Successfully!")

print("\nFinal Dataset Shape:", df.shape)

print("\nFinal Dataset:")
print(df.head())

print("\nFinal Missing Values:")
print(df.isnull().sum())

print("\nSaved: Titanic-preprocessed.csv")
print("Saved: boxplots_before.png")
print("Saved: boxplots_after.png")