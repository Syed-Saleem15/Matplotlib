import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('Mall_Customers.csv')

print("\n Dataset Info:")
print(df.info())

from sklearn.preprocessing import LabelEncoder
if 'Gender' in df.columns:
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])


print("\n Summary Statistics:")
print(df.describe())

sns.histplot(df['Age'], kde=True)
plt.title('Age Distribution')
plt.show()

sns.boxplot(x='Gender', y='Spending Score (1-100)', data=df)
plt.title('Spending Score by Gender')
plt.show()


sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=df)
plt.title('Income vs Spending Score')
plt.show()

print("\n EDA Completed for Mall_Customers Dataset.")
