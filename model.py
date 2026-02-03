import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import pickle
import os

# Load the dataset
csv_file = 'regression_home_prices.csv'

if os.path.exists(csv_file):
    df = pd.read_csv(csv_file)
    
    # Prepare features and target
    # Columns: area_sqr_ft, price_lakhs, bedrooms
    
    X = df.drop('price_lakhs', axis=1)  # Features
    y = df['price_lakhs']  # Target variable
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Save both the model and scaler
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print("Model trained and saved successfully!")
    print(f"Model Score: {model.score(X_test_scaled, y_test):.4f}")
else:
    print(f"CSV file '{csv_file}' not found!")
