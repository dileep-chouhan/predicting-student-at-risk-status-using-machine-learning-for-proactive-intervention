import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
num_students = 200
data = {
    'Attendance': np.random.randint(70, 101, num_students),
    'Homework_Scores': np.random.randint(60, 101, num_students),
    'Test_Scores': np.random.randint(50, 101, num_students),
    'Grade': np.random.choice(['A', 'B', 'C', 'D', 'F'], size=num_students, p=[0.2, 0.25, 0.25, 0.15, 0.15])
}
df = pd.DataFrame(data)
# Convert Grade to numerical for modeling (0: At-risk, 1: Not at-risk)
df['At_Risk'] = np.where(df['Grade'].isin(['D', 'F']), 0, 1)
df = df.drop('Grade', axis=1)
# --- 2. Data Cleaning and Preparation ---
# (In a real-world scenario, this would involve handling missing values, outliers, etc.)
# --- 3. Model Training ---
X = df[['Attendance', 'Homework_Scores', 'Test_Scores']]
y = df['At_Risk']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
# --- 4. Model Evaluation ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
print(classification_report(y_test, y_pred))
# --- 5. Visualization ---
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix of Student Performance Factors')
plt.savefig('correlation_matrix.png')
print("Plot saved to correlation_matrix.png")
plt.figure(figsize=(8,6))
sns.countplot(x='At_Risk', data=df)
plt.title('Distribution of At-Risk Students')
plt.savefig('at_risk_distribution.png')
print("Plot saved to at_risk_distribution.png")