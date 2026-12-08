
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
h1 {
    color: #183153;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #64748b;
    margin-bottom: 30px;
}
.stButton > button {
    width: 100%;
    background-color: #183153;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)

st.title("🚢 Titanic Survival Predictor")
st.markdown(
    '<p class="subtitle">Enter passenger details to predict survival probability.</p>',
    unsafe_allow_html=True
)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Please place model.joblib in the project folder.")
    st.stop()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()

st.subheader("Passenger Information")

with st.form("prediction_form"):

    passenger_class = st.selectbox(
        "Passenger Class",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "1st Class",
            2: "2nd Class",
            3: "3rd Class"
        }[x]
    )

    sex = st.radio(
        "Sex",
        options=["Female", "Male"],
        horizontal=True
    )

    age = st.slider(
        "Passenger Age",
        min_value=1,
        max_value=80,
        value=25
    )

    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        max_value=500.0,
        value=30.0,
        step=1.0
    )

    predict_button = st.form_submit_button("Predict Survival")

if predict_button:

    sex_value = 1 if sex == "Female" else 0

    passenger_data = pd.DataFrame(
        [[passenger_class, sex_value, age, fare]],
        columns=["pclass", "sex", "age", "fare"]
    )

    try:
        prediction = model.predict(passenger_data)[0]
        probabilities = model.predict_proba(passenger_data)[0]

        survival_index = list(model.classes_).index(1)
        survival_probability = probabilities[survival_index] * 100

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Prediction: Passenger is likely to survive.")
        else:
            st.error("Prediction: Passenger is unlikely to survive.")

        st.metric(
            "Estimated Survival Probability",
            f"{survival_probability:.2f}%"
        )

        st.progress(float(survival_probability / 100))

        st.caption(
            "This is a model-based estimate, not a guarantee of the actual outcome."
        )

    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")
