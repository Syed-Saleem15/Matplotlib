import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('Diabetes.csv')

print("\nFirst 5 Rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())

le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

df = df.fillna(df.mean())


df.hist(bins=20, figsize=(12, 10))
plt.suptitle('Univariate Analysis')
plt.show()

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

sns.pairplot(df)
plt.suptitle('Bivariate Relationships')
plt.show()

print("\n Diabetes Dataset Analysis Completed.")
