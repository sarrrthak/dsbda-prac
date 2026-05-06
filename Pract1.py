import pandas as pd
import numpy as np


# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Display first 5 rows
print(df.head())

# Dataset dimensions
print("Shape of Dataset:", df.shape)

# Variable data types
print(df.dtypes)

# Statistical summary
print(df.describe())

# Missing values before cleaning
print("Missing Values Before Cleaning:")
print(df.isnull().sum())

# Drop Cabin column because too many missing values
df.drop("Cabin", axis=1, inplace=True)

# Fill missing values
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Convert data types
df['Survived'] = df['Survived'].astype('category')
df['Pclass'] = df['Pclass'].astype('category')

# Normalize Fare column
df['Fare'] = (df['Fare'] - df['Fare'].min()) / (df['Fare'].max() - df['Fare'].min())

# Convert categorical columns to numeric
df = pd.get_dummies(df, columns=['Sex', 'Embarked'])

# Final info
print("Missing Values After Cleaning:")
print(df.isnull().sum())

print(df.info())

print(df.head())