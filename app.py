
import streamlit as st
# Importing Pandas library
# It is used to read and work with datasets.
import pandas as pd
# Importing Joblib library
# It is used to load the saved machine learning model and other files.
import joblib 
# Load the trained Machine Learning model
model = joblib.load("LR_ford_car.pkl")
# Load the StandardScaler object
scaler = joblib.load("scaler.pkl")
# Load the encoded column names
encoded_columns = joblib.load("columns.pkl")
st.set_page_config(page_title="Ford Car Price Predictor",layout="centered")
# Display the main title of the application
st.title("Ford Car Price Predictor")
# Display a short description below the title
st.write("Enter the car details below to predict its selling price.")
#INPUT FIELDS
year = st.number_input( "Manufacturing Year", min_value=1990, max_value=2025, value=2020
)
mileage = st.number_input( "Mileage", min_value=0, max_value=300000, value=50000
)
tax = st.number_input( "Road Tax", min_value=0, max_value=600, value=150
)
mpg = st.number_input( "MPG",
min_value=0.0, max_value=100.0, value=50.0
)

engineSize = st.number_input( "Engine Size", min_value=0.0, max_value=10.0,
value=2.0
)

transmission = st.selectbox( "Select Transmission",
["Automatic", "Manual", "Semi-Auto"]
)


fuelType = st.selectbox( "Select Fuel Type",
["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
)
# Text input allows the user to enter the car model name manually. model_name = st.text_input("Enter Car Model Name")

# Button is used to trigger the price prediction only after all inputs are provided. predict_button = st.button("Predict Price")
# Text input for Car Model Name
model_name = st.text_input("Enter Car Model Name")
# Create a Predict Price button
predict_button = st.button("Predict Price")

if predict_button:

    # Create a DataFrame from user input
    input_data = pd.DataFrame({
        "model": [model_name],
        "year": [year],
        "transmission": [transmission],
        "mileage": [mileage],
        "fuelType": [fuelType],
        "tax": [tax],
        "mpg": [mpg],
        "engineSize": [engineSize]
    })

    # Display the original input data
    st.subheader("User Input Data")
    st.write(input_data)

    # Perform One-Hot Encoding
    input_encoded = pd.get_dummies(input_data)

    # Align the columns with the training columns
    input_encoded = input_encoded.reindex(columns=encoded_columns, fill_value=0)

    # Display the encoded data
    st.subheader("Encoded Input Data")
    st.write(input_encoded)

    # Scale numerical columns
    numeric_columns = ["year", "mileage", "tax", "mpg", "engineSize"]
    input_encoded[numeric_columns] = scaler.transform(input_encoded[numeric_columns])

    # Predict the price
    prediction = model.predict(input_encoded)

    # Display the prediction
    st.success(f"Predicted Car Price: £{prediction[0]:,.2f}")

    