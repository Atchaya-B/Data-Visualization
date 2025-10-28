import pandas as pd
import zipfile

# Unzip the file
with zipfile.ZipFile("/content/train.csv (1).zip", 'r') as zip_ref:
    zip_ref.extractall("/content/")

# Load CSV
df = pd.read_csv("/content/train.csv")
df.head()
df.info()
df.describe()
df.isnull().sum()
import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(df['State'], kde=True)
plt.title('Distribution of State')
plt.show()
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()
sns.countplot(x='Category', data=df)
plt.title('Category Distribution')
plt.show()
import plotly.express as px

fig = px.scatter(df, x='Sales', y='City', color='Segment')
fig.show()
df['Region'].value_counts().plot.pie(autopct='%1.1f%%')
plt.title('Region Distribution')
plt.ylabel('')
plt.show()
sns.lineplot(x='State', y='Sales', data=df)
plt.title('Sales Trend Over Time')
plt.show()
