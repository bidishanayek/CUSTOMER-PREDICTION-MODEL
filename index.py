
# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve

# ==============================================
# STEP 1: LOAD DATA
# ==============================================

# Load dataset (replace with your actual file path)
df = pd.read_csv("customer_conversion_data.csv")

print("First 5 rows of dataset:")
print(df.head())

# ==============================================
# STEP 2: DATA CLEANING
# ==============================================

# Remove duplicates
df.drop_duplicates(inplace=True)

# Fill missing numerical values with median
df.fillna(df.median(numeric_only=True), inplace=True)

# Fill missing categorical values
df.fillna("Unknown", inplace=True)

# ==============================================
# STEP 3: ENCODE CATEGORICAL VARIABLES
# ==============================================

# Convert categorical variables to numeric using Label Encoding
categorical_cols = ['Gender', 'Location', 'Campaign_Source']

le = LabelEncoder()

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# ==============================================
# STEP 4: FEATURE SELECTION
# ==============================================

# Define input features (X) and target variable (y)
features = [
    'Age',
    'Income',
    'Website_Visits',
    'Time_Spent_On_Site',
    'Pages_Viewed',
    'Email_Clicks',
    'Previous_Purchases',
    'Ad_Click',
    'Discount_Offered',
    'Gender',
    'Location',
    'Campaign_Source'
]

X = df[features]
y = df['Converted']

# ==============================================
# STEP 5: FEATURE SCALING
# ==============================================

# Scale features so model performs better
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================================
# STEP 6: TRAIN-TEST SPLIT
# ==============================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ==============================================
# STEP 7: MODEL TRAINING (LOGISTIC REGRESSION)
# ==============================================

model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# ==============================================
# STEP 8: MODEL PREDICTION
# ==============================================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of conversion

# ==============================================
# STEP 9: MODEL EVALUATION
# ==============================================

print("\nModel Evaluation Results:\n")

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ROC-AUC Score
roc_score = roc_auc_score(y_test, y_prob)
print("\nROC-AUC Score:", roc_score)

# ==============================================
# STEP 10: ROC CURVE VISUALIZATION
# ==============================================

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1])  # Diagonal line
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

# ==============================================
# STEP 11: SAVE MODEL OUTPUT
# ==============================================

# Add predicted probabilities to test dataset
test_results = pd.DataFrame(X_test)
test_results['Actual'] = y_test.values
test_results['Predicted'] = y_pred
test_results['Conversion_Probability'] = y_prob

test_results.to_csv("conversion_predictions_output.csv", index=False)

print("\nCustomer conversion prediction completed successfully.")
