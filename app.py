import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("students.csv")

# Features and target
X = df[["study_hours", "attendance", "internal_marks"]]
y = df["result"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

print("\n--- Student Performance Predictor ---")
study_hours = float(input("Enter study hours per day (0-10): "))
attendance = float(input("Enter attendance percentage (0-100): "))
internal_marks = float(input("Enter internal marks (0-50): "))

import pandas as pd

new_data = pd.DataFrame(
    [[study_hours, attendance, internal_marks]],
    columns=["study_hours", "attendance", "internal_marks"]
)

prediction = model.predict(new_data)[0]

if prediction == 1:
    print("✅ Prediction: PASS")
else:
    print("❌ Prediction: FAIL")