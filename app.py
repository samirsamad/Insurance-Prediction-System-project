import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Insurance Prediction System')


@st.cache_resource
def load_saved():
    return joblib.load('insurance_model.joblib')


def predict_charges(age, sex, bmi, children, smoker, region):
    saved = load_saved()
    bmi = int(bmi)
    numbers = pd.DataFrame([[age, bmi, children]], columns=['age', 'bmi', 'children'])
    age_s, bmi_s, children_s = saved['scaler'].transform(numbers)[0]
    is_smoker = int(smoker == 'yes')
    obese = int(bmi >= 30)
    row = pd.DataFrame([{
        'age': age_s,
        'is_female': int(sex == 'female'),
        'bmi': bmi_s,
        'children': children_s,
        'is_smoker': is_smoker,
        'region_southeast': int(region == 'southeast'),
        'bmi_category_Obese': obese,
        'region_northwest': int(region == 'northwest'),
        'smoker_obese': is_smoker * obese,
    }])
    return saved['model'].predict(row[saved['columns']])[0]


st.title('Insurance Prediction System')
st.write('Enter the details to estimate medical insurance charges.')

age = st.number_input('Age', 18, 64, 30)
sex = st.selectbox('Sex', ['female', 'male'])
bmi = st.number_input('BMI', 15.0, 54.0, 25.0)
children = st.number_input('Children', 0, 5, 0)
smoker = st.selectbox('Smoker', ['no', 'yes'])
region = st.selectbox('Region', ['northeast', 'northwest', 'southeast', 'southwest'])

if st.button('Predict charges'):
    cost = predict_charges(age, sex, bmi, children, smoker, region)
    st.success(f'Estimated insurance charges: {max(cost, 0):,.2f}')
