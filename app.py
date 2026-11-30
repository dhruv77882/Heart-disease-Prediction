import joblib
import numpy as np
import streamlit as st

# Page config
st.set_page_config(
    page_title='Heart Disease Risk Predictor', page_icon='❤️', layout='centered'
)

# Load trained model
model = joblib.load('heart_model.pkl')

st.title('Heart Disease Prediction System')
st.write(
    'Enter the patient’s clinical parameters below to assess heart disease risk.'
)

st.divider()

# Layout in two columns for clean UI
col1, col2 = st.columns(2)

with col1:
  age = st.number_input('Age (years)', min_value=1, max_value=120, value=34)

  sex_label = st.selectbox('Sex', ['Female', 'Male'])
  sex = 1 if sex_label == 'Male' else 0

  cp_options = {
      '0: Typical Angina': 0,
      '1: Atypical Angina': 1,
      '2: Non-anginal Pain': 2,
      '3: Asymptomatic': 3,
  }
  cp = cp_options[st.selectbox('Chest Pain Type (cp)', list(cp_options.keys()))]

  trestbps = st.number_input(
      'Resting Blood Pressure (mm Hg)', min_value=50, max_value=250, value=118
  )

  chol = st.number_input(
      'Serum Cholesterol (mg/dl)', min_value=100, max_value=600, value=210
  )

  fbs_label = st.selectbox('Fasting Blood Sugar > 120 mg/dl', ['No', 'Yes'])
  fbs = 1 if fbs_label == 'Yes' else 0

  restecg_options = {
      '0: Normal': 0,
      '1: ST-T Wave Abnormality': 1,
      '2: Left Ventricular Hypertrophy': 2,
  }
  restecg = restecg_options[
      st.selectbox('Resting ECG Results', list(restecg_options.keys()))
  ]

with col2:
  thalach = st.number_input(
      'Max Heart Rate Achieved (thalach)', min_value=50, max_value=250, value=192
  )

  exang_label = st.selectbox('Exercise Induced Angina', ['No', 'Yes'])
  exang = 1 if exang_label == 'Yes' else 0

  oldpeak = st.number_input(
      'ST Depression (oldpeak)',
      min_value=0.0,
      max_value=10.0,
      value=0.7,
      step=0.1,
  )

  slope_options = {'0: Upsloping': 0, '1: Flat': 1, '2: Downsloping': 2}
  slope = slope_options[
      st.selectbox('Peak Exercise ST Slope', list(slope_options.keys()))
  ]

  ca = st.selectbox('Major Vessels Colored by Fluoroscopy (0-3)', [0, 1, 2, 3])

  thal_options = {
      '1: Normal': 1,
      '2: Fixed Defect': 2,
      '3: Reversible Defect': 3,
  }
  thal = thal_options[
      st.selectbox('Thalassemia (thal)', list(thal_options.keys()))
  ]

st.divider()

# Prediction logic
if st.button('Predict Heart Disease Risk', type='primary', use_container_width=True):
  input_data = np.array([[
      age,
      sex,
      cp,
      trestbps,
      chol,
      fbs,
      restecg,
      thalach,
      exang,
      oldpeak,
      slope,
      ca,
      thal,
  ]])

  prediction = model.predict(input_data)
  probability = model.predict_proba(input_data)[0][1]

  if prediction[0] == 0:
    st.success(
        '**Result: Low Risk (No Heart Disease Detected)**\n\nEstimated'
        f' probability of heart disease: **{probability:.1%}**'
    )
  else:
    st.error(
        '**Result: High Risk (Heart Disease Detected)**\n\nEstimated'
        f' probability of heart disease: **{probability:.1%}**'
    )

st.caption(
    'Disclaimer: This tool is for educational/portfolio demonstration only and'
    ' is not a substitute for professional medical diagnosis.'
)