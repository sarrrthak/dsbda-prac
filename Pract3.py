#Part A

import pandas as pd

df = pd.read_csv("Titanic-Dataset.csv")
print(df.head())

# Fill missing values in Age
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Dataset info
print(df.info())

# Group by categorical variable Pclass and numeric variable Age
grouped = df.groupby('Pclass')['Age']

# Summary statistics
summary = grouped.agg(['mean', 'median', 'min', 'max', 'std'])
print("Summary Statistics of Age grouped by Passenger Class:")
print(summary)

# List of Age values for each class
age_list = grouped.apply(list)
print("Age list grouped by Pclass:")
print(age_list)

#Part B

# Upload Iris dataset

iris = pd.read_csv("iris.csv")
print(iris.head())

print("Unique Species:")
print(iris['species'].unique())

grouped = iris.groupby('species')

# Descriptive statistics
print("Mean Values:")
print(grouped.mean())

print("Standard Deviation:")
print(grouped.std())

print("Percentiles:")
print(grouped.quantile([0.25,0.5,0.75]))

print("Complete Description:")
print(grouped.describe())