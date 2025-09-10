import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


df = pd.read_csv('medical_insurance.csv')
#print(df.head())
#print(df.isnull().sum())

# Data Preprocessing
# Convert categorical variables to numerical variables
#smoker
#sex
#region
print(df['region'].value_counts())

smoker = df['smoker'].replace({'yes': 1, 'no': 0}, inplace=True)
sex = df['sex'].replace({'male': 1, 'female': 0}, inplace=True)
region = df['region'].replace({'southeast': 1, 'southwest': 2, 'northwest': 3, 'northeast': 4}, inplace=True)

sns.set()
plt.figure(figsize=(10,10))
sns.displot(df['age'])
plt.title('Age Distribution')
plt.show()

plt.figure(figsize=(10,10))
sns.displot(df['bmi'])
plt.title('BMI Distribution')
plt.show()

plt.figure(figsize=(10,10))
sns.displot(df['charges'])
plt.title('Charges Distribution')
plt.show()

plt.figure(figsize=(10,10))
sns.displot(df['children'])
plt.title('Children Distribution')
plt.show()

plt.figure(figsize=(10,10))
sns.displot(df['smoker'])
plt.title('Smoker Distribution')
plt.show()

plt.figure(figsize=(10,10))
sns.displot(df['sex'])
plt.title('Sex Distribution')
plt.show()

plt.figure(figsize=(10,10))
sns.displot(df['region'])
plt.title('Region Distribution')
plt.show()

# Split the data into training and testing sets
X = df.drop('charges', axis=1)
y = df['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
r2 = r2_score(y_test, y_pred)
print('R2 Score:', r2)


sns.scatterplot(x=y_test, y=y_pred)
plt.show()


