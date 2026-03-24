# Fix for graph display
import matplotlib
matplotlib.use('TkAgg')

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("train.csv")

# Fix column names (IMPORTANT)
df.columns = df.columns.str.strip()

print("Columns:", df.columns)

# -------------------------------
# DATA CLEANING
# -------------------------------

# Fill Age safely
if 'Age' in df.columns:
    df['Age'] = df['Age'].fillna(df['Age'].mean())
else:
    print("⚠️ 'Age' column not found")

# Drop Cabin if exists
if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

# Drop remaining null values
df.dropna(inplace=True)

# -------------------------------
# GRAPHS
# -------------------------------

# 1. Survival Count
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.show()
plt.close()

# 2. Survival by Gender
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.savefig("gender_survival.png")
plt.show()
plt.close()

# 3. Survival by Class
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Class")
plt.savefig("class_survival.png")
plt.show()
plt.close()

# 4. Age Distribution
if 'Age' in df.columns:
    plt.hist(df['Age'], bins=30)
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.savefig("age_distribution.png")
    plt.show()
    plt.close()

# 5. Fare Distribution
if 'Fare' in df.columns:
    plt.hist(df['Fare'], bins=30)
    plt.title("Fare Distribution")
    plt.savefig("fare_distribution.png")
    plt.show()
    plt.close()

# -------------------------------
# DATA PREPROCESSING
# -------------------------------
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

if 'Embarked' in df.columns:
    df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# -------------------------------
# FEATURE SELECTION
# -------------------------------
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']

# Keep only available columns
features = [col for col in features if col in df.columns]

X = df[features]
y = df['Survived']

# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# MODEL TRAINING
# -------------------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# -------------------------------
# PREDICTION
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# EVALUATION
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# -------------------------------
# CONFUSION MATRIX GRAPH
# -------------------------------
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.show()
plt.close()

# ============================================
# END
# ============================================