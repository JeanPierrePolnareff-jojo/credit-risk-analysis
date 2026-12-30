"""Credit card default prediction using class-level pandas and sklearn methods."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Read the UCI Excel file supplied next to this script.
# In Colab, install xlrd first with: !pip install xlrd
df = pd.read_excel("credit_default_data.xls", header=1)
df.columns = df.columns.str.strip()
df = df.rename(columns={"default payment next month": "DEFAULT"})

print("Dataset shape:", df.shape)
print("Column names:", df.columns.tolist())
print("Missing values in each column:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

# Keep currency units manageable for the logistic-regression calculation.
# These columns now represent NT$10,000 units; repayment-status codes and age
# remain in their original units.
amount_columns = [
    "LIMIT_BAL", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
    "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]
for column in amount_columns:
    df[column] = df[column] / 10000

# The demographic columns are integer category labels, not measured amounts.
# This simple model uses age and the financial/payment-history variables.
# ID is a row identifier, so it is not used as a predictor.
feature_columns = [
    "LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5",
    "PAY_6", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
    "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]
x = df[feature_columns]
y = df["DEFAULT"]

print("\nDefault counts (0 = no default, 1 = default):\n", y.value_counts().sort_index())
print("Default percentage:", round(y.mean() * 100, 2), "%")
print("\nSummary statistics:\n", x.describe().round(2))

# 1. Show how many clients defaulted in the data.
plt.figure(figsize=(6, 4))
sb.countplot(x=y, color="skyblue")
plt.title("Number of Clients by Default Status")
plt.xlabel("Default next month (0 = No, 1 = Yes)")
plt.ylabel("Number of clients")
plt.tight_layout()
plt.savefig("outcome_distribution.png", dpi=180)
plt.show()

# 2. Correlation and heatmap, following the class example.
# A smaller set keeps the heatmap labels and values readable.
heatmap_columns = [
    "LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3", "BILL_AMT1",
    "BILL_AMT2", "PAY_AMT1", "PAY_AMT2", "DEFAULT",
]
correlation = df[heatmap_columns].corr()
print("\nCorrelation matrix:\n", correlation.round(2))
plt.figure(figsize=(14, 11))
sb.heatmap(correlation, annot=True, cmap="YlOrBr", fmt=".2f")
plt.title("Correlation HeatMap of Predictors and Default")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=180)
plt.show()

# 3. A simple bar chart showing the observed default share by latest repayment status.
default_by_status = df.groupby("PAY_0")["DEFAULT"].mean()
plt.figure(figsize=(8, 4))
plt.bar(default_by_status.index.astype(str), default_by_status, color="skyblue")
plt.title("Observed Default Share by September Repayment Status")
plt.xlabel("PAY_0 repayment status code")
plt.ylabel("Share who defaulted next month")
plt.tight_layout()
plt.savefig("default_rate_by_status.png", dpi=180)
plt.show()

# 4. Split into training and test data, as in the class example.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Logistic regression predicts a binary outcome.
model = LogisticRegression(max_iter=500)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
classification_text = classification_report(
    y_test, y_pred, target_names=["No default", "Default"], zero_division=0
)
print("\nAccuracy:", round(accuracy, 4))
print("\nClassification Report:")
print(classification_text)

# 5. The confusion matrix shows correct predictions and the two error types.
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No default", "Default"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=180)
plt.show()

