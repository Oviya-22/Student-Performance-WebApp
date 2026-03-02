import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")

st.title("🎓 Student Performance Predictor")
st.write("Predict PASS/FAIL based on Study Hours, Attendance, and Internal Marks.")

# Load and train model (same as your app.py)
df = pd.read_csv("students.csv")
X = df[["study_hours", "attendance", "internal_marks"]]
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

st.subheader("Enter Student Details")

study_hours = st.slider("Study Hours per day", 0.0, 10.0, 5.0, 0.5)
attendance = st.slider("Attendance (%)", 0.0, 100.0, 75.0, 1.0)
internal_marks = st.slider("Internal Marks (out of 50)", 0.0, 50.0, 25.0, 1.0)

if st.button("Predict"):
    new_data = pd.DataFrame([[study_hours, attendance, internal_marks]],
                            columns=["study_hours", "attendance", "internal_marks"])
    proba = model.predict_proba(new_data)[0]
    pass_prob = proba[1] * 100
    pred = model.predict(new_data)[0]

    st.write(f"✅ Pass Chance: **{pass_prob:.2f}%**")

    if pred == 1:
        st.success("Prediction: PASS ✅")
    else:
        st.error("Prediction: FAIL ❌")