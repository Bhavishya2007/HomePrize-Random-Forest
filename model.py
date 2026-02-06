import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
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
    
    # Scale features (no need to split since we want to match exact data)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train KNN model - uses nearest neighbors for prediction
    # k=1 returns the exact price from the closest matching data point
    model = KNeighborsRegressor(n_neighbors=1)
    model.fit(X_scaled, y)
    
    # Save both the model and scaler
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print("Model trained and saved successfully!")
    print(f"KNN Model with k=1 for exact predictions")
    
    # Test with known data point
    test_features = np.array([[656.0, 2]])
    test_scaled = scaler.transform(test_features)
    prediction = model.predict(test_scaled)[0]
    print(f"Test: 656 sq ft, 2 bedrooms -> ₹{prediction:.1f} Lakhs")
else:
    print(f"CSV file '{csv_file}' not found!")

