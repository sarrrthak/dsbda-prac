import pandas as pd
import numpy as np

data = {
    'Student_ID': [1,2,3,4,5,6,7,8,9,10],
    'Name': ['A','B','C','D','E','F','G','H','I','J'],
    'Maths': [85, 90, np.nan, 40, 95, 100, 35, 60, 200, 75],
    'Science': [80, 85, 78, np.nan, 92, 88, 30, 65, 85, 70],
    'English': [75, 88, 82, 45, np.nan, 90, 40, 70, 88, 65],
    'Attendance': [90, 95, 85, 60, 98, 100, 50, np.nan, 92, 88]
}

df = pd.DataFrame(data)
print(df)

# Missing values
print("Missing Values:")
print(df.isnull().sum())

# Check inconsistency (marks >100 invalid)
print("Inconsistent Records:")
print(df[df['Maths'] > 100])

# Replace inconsistent value with NaN
df.loc[df['Maths'] > 100, 'Maths'] = np.nan

# Fill missing values with mean
df['Maths'] = df['Maths'].fillna(df['Maths'].mean())
df['Science'] = df['Science'].fillna(df['Science'].mean())
df['English'] = df['English'].fillna(df['English'].mean())
df['Attendance'] = df['Attendance'].fillna(df['Attendance'].mean())

# Summary statistics
print(df.describe())

# Outlier detection using IQR
Q1 = df['Maths'].quantile(0.25)
Q3 = df['Maths'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

print("Outliers:")
print(df[(df['Maths'] < lower) | (df['Maths'] > upper)])

# Handle outliers by capping
df['Maths'] = np.where(df['Maths'] > upper, upper, df['Maths'])
df['Maths'] = np.where(df['Maths'] < lower, lower, df['Maths'])

# Log Transformation
df['Maths_log'] = np.log(df['Maths'])

print("Final Cleaned Dataset:")
print(df)