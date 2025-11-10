import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
df = pd.read_csv('Social_Network_Ads.csv')

print("\n Dataset Info:")
print(df.info())

le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

print("\n Categorical Data Encoded")

sns.histplot(df['Age'], kde=True)
plt.title('Age Distribution')
plt.show()

sns.histplot(df['EstimatedSalary'], kde=True)
plt.title('Salary Distribution')
plt.show()

sns.scatterplot(x='Age', y='EstimatedSalary', hue='Purchased', data=df)
plt.title('Age vs Salary (Purchase Decision)')
plt.show()

print("\n EDA Completed for Social_Network_Ads Dataset.")
