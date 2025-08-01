import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model
try:
    model = joblib.load('easyvisa_xgb_model.pkl')
except FileNotFoundError:
    st.error("Model file 'easyvisa_xgb_model.pkl' not found.")
    st.stop()

# Get ACTUAL feature names from the model
try:
    TRAIN_COLUMNS = model.get_booster().feature_names
except AttributeError:
    # Fallback to corrected hardcoded list if needed
    TRAIN_COLUMNS = [
        'no_of_employees', 'prevailing_wage', 'company_age',
        'continent_Asia', 'continent_Europe', 'continent_North America', 
        'continent_Oceania', 'continent_South America',
        'education_of_employee_Doctorate', 'education_of_employee_High School',
        "education_of_employee_Master's", "education_of_employee_Bachelor's",  # ADDED
        'has_job_experience_Y',
        'requires_job_training_Y', 'region_of_employment_Midwest',
        'region_of_employment_Northeast', 'region_of_employment_South',
        'region_of_employment_West', 'unit_of_wage_Month',
        'unit_of_wage_Week', 'unit_of_wage_Year', 'full_time_position_Y'
    ]

def preprocess_input(inputs):
    """Convert user inputs to model-ready features"""
    # Start with all zeros in correct order
    features = pd.DataFrame(0, index=[0], columns=TRAIN_COLUMNS)
    
    # Set numerical features
    features['no_of_employees'] = inputs['no_of_employees']
    features['prevailing_wage'] = inputs['prevailing_wage']
    features['company_age'] = inputs['company_age']
    
    # Set categorical features (handle spaces and special characters)
    continent_col = f"continent_{inputs['continent'].replace(' ', '_')}"
    if continent_col in features.columns:
        features[continent_col] = 1
        
    education_col = f"education_of_employee_{inputs['education_of_employee'].replace(' ', '_')}"
    # Handle Bachelor's apostrophe
    education_col = education_col.replace("Bachelor's", "Bachelor's").replace(" ", "_")
    if education_col in features.columns:
        features[education_col] = 1
    
    region_col = f"region_of_employment_{inputs['region_of_employment']}"
    if region_col in features.columns:
        features[region_col] = 1
        
    wage_col = f"unit_of_wage_{inputs['unit_of_wage']}"
    if wage_col in features.columns:
        features[wage_col] = 1
    
    # Set binary flags
    features['has_job_experience_Y'] = 1 if inputs['has_job_experience'] == 'Y' else 0
    features['requires_job_training_Y'] = 1 if inputs['requires_job_training'] == 'Y' else 0
    features['full_time_position_Y'] = 1 if inputs['full_time_position'] == 'Y' else 0
    
    return features

# Streamlit UI (unchanged from original)
st.title('EasyVisa Approval Predictor')
st.markdown("Predict the likelihood of visa approval based on applicant and employer details.")

with st.form("input_form"):
    # Numerical Inputs
    st.subheader("Company Information")
    col1, col2, col3 = st.columns(3)
    no_of_employees = col1.number_input("Number of Employees", min_value=0, step=10, value=287)
    prevailing_wage = col2.number_input("Prevailing Wage ($)", min_value=0.0, step=1000.0, value=72215.46)
    company_age = col3.number_input("Company Age (Years)", min_value=0, step=1, value=5)
    
    # Categorical Inputs
    st.subheader("Applicant Details")
    continent = st.selectbox("Continent", 
        ['Asia', 'Europe', 'North America', 'Oceania', 'South America', 'Africa'],
        index=0)  # Default to Asia
        
    education = st.selectbox("Education Level", 
        ["High School", "Master's", "Doctorate", "Bachelor's"],
        index=3)  # Default to Bachelor's
        
    region = st.selectbox("Employment Region", 
        ['Midwest', 'Northeast', 'South', 'West', 'Island'],
        index=2)  # Default to South
        
    unit_wage = st.selectbox("Wage Unit", 
        ['Year', 'Month', 'Week', 'Home'],
        index=0)  # Default to Year
    
    # Binary Choices
    st.subheader("Employment Details")
    exp_col, train_col, fulltime_col = st.columns(3)
    job_experience = exp_col.radio("Job Experience", ['Y', 'N'], index=0)
    job_training = train_col.radio("Job Training Required", ['Y', 'N'], index=0)
    full_time = fulltime_col.radio("Full-Time Position", ['Y', 'N'], index=0)
    
    # Submit button
    submitted = st.form_submit_button("Predict Approval")
    
    if submitted:
        # Collect inputs
        user_inputs = {
            'no_of_employees': no_of_employees,
            'prevailing_wage': prevailing_wage,
            'company_age': company_age,
            'continent': continent,
            'education_of_employee': education,
            'region_of_employment': region,
            'unit_of_wage': unit_wage,
            'has_job_experience': job_experience,
            'requires_job_training': job_training,
            'full_time_position': full_time
        }
        
        # Preprocess and predict
        features = preprocess_input(user_inputs)
        
        try:
            prediction = model.predict(features)
            probability = model.predict_proba(features)[0][1]
            
            # Display results
            st.subheader("Prediction Result")
            if prediction[0] == 1:
                st.success(f"✅ Approved (Probability: {probability:.1%})")
            else:
                st.error(f"❌ Denied (Probability: {probability:.1%})")
                
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            with st.expander("Debug Details"):
                st.write("Input Features:", features)
                st.write("Expected Columns:", TRAIN_COLUMNS)
                st.write("Actual Columns:", features.columns.tolist())

