"""
Home Price Predictor - Streamlit App
Predict home prices based on area and bedrooms using a trained ML model
"""

import streamlit as st
import pickle
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Home Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Load the trained model and scaler
@st.cache_resource
def load_model_and_scaler():
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except FileNotFoundError:
        return None, None

def main():
    # Load model and scaler
    model, scaler = load_model_and_scaler()
    
    # App title and description
    st.title("🏠 Home Price Predictor")
    st.divider()
    
    # Check if model loaded successfully
    if model is None or scaler is None:
        st.error("❌ Model not found! Please make sure model.pkl and scaler.pkl exist.")
        st.info("Run `python model.py` to train and save the model first.")
        return
    
    # Input form
    st.subheader("📝 Enter Property Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        area_sqr_ft = st.number_input(
            "Area (Square Feet)",
            min_value=1,
            value=1500,
            step=1,
            help="Enter the total area of the property in square feet"
        )
    
    with col2:
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            value=3,
            step=1,
            help="Enter the number of bedrooms in the property"
        )
    
    # Prediction button
    st.divider()
    
    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        try:
            # Prepare features
            features = np.array([[area_sqr_ft, bedrooms]])
            
            # Scale features using the same scaler
            features_scaled = scaler.transform(features)
            
            # Make prediction
            prediction = model.predict(features_scaled)[0]
            
            # Display result
            st.success("🎉 Prediction Complete!")
            
            st.markdown("### 📊 Estimated Home Price")
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 20px;
                border-radius: 10px;
                text-align: center;
                margin: 20px 0;
            ">
                <h2 style="color: white; margin: 0;">₹{prediction:,.2f} Lakhs</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Additional insights
            st.info(f"""
            💡 **Details:**
            - Area: **{area_sqr_ft:,} sq ft**
            - Bedrooms: **{bedrooms}**
            - Price per sq ft: **₹{(prediction * 100000) / area_sqr_ft:,.0f}**
            """)
            
        except Exception as e:
            st.error(f"❌ Error during prediction: {str(e)}")
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: gray;">
        <small>Powered by Machine Learning | Linear Regression Model</small>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

