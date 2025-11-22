import streamlit as st
import pandas as pd
import joblib
import json
import os
from io import BytesIO

st.set_page_config(page_title='Customer Spending Class Prediction', layout='wide')
st.title('🎯 NATA Supermarket Customer Spending Class Prediction System')

MODEL_FILE = 'rf_spending_classifier.pkl'
FEATURE_FILE = 'feature_columns.json'

# Load model
model, feature_cols = None, None
if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
    st.success('✅ Model loaded successfully')
else:
    st.error('❌ Model file not found')

# Load feature list
if os.path.exists(FEATURE_FILE):
    with open(FEATURE_FILE, 'r') as f:
        feature_cols = json.load(f)
else:
    st.error('❌ Feature list not found')

# Create tabs
tab1, tab2 = st.tabs(["👤 Single Prediction", "📊 Batch Prediction"])

# ========== TAB 1: SINGLE PREDICTION ==========
with tab1:
    st.header('Enter Customer Information')

    inputs = {}
    # Define inputs with sensible defaults according to feature types
    for feature in feature_cols:
        if feature == 'Income':
            inputs[feature] = st.number_input(feature, min_value=0, max_value=200000, value=50000)
        elif feature in ['NumCatalogPurchases', 'NumStorePurchases', 'NumWebPurchases', 'NumDealsPurchases']:
            inputs[feature] = st.number_input(feature, min_value=0, max_value=100, value=5)
        elif feature == 'Tenure':
            inputs[feature] = st.number_input(feature, min_value=0, max_value=5000, value=1000)
        else:
            # For unforeseen features, add generic numeric input
            inputs[feature] = st.number_input(feature, value=0)

    if st.button('🔮 Predict Spending Class', type='primary'):
        if model is None or feature_cols is None:
            st.error('❌ Model or feature list not loaded')
        else:
            input_df = pd.DataFrame([inputs])
            input_df = input_df[feature_cols]  # Ensure correct column order

            prediction = model.predict(input_df)[0]
            class_labels = ['Low', 'Medium', 'High', 'Very High']  # Adjust if your classes differ
            predicted_class = class_labels[prediction]

            st.markdown("---")
            st.subheader('Predicted Spending Class')
            st.write(f"**{predicted_class}**")

# ========== TAB 2: BATCH PREDICTION ==========
with tab2:
    st.header('📁 Batch Prediction - Upload CSV File')
    st.info('Upload a CSV file with customer data to get spending class predictions for multiple customers.')

    # Download template button
    if st.button('📥 Download CSV Template'):
        sample_data = {col: [0] for col in feature_cols}
        # Provide sample reasonable values if you want here
        sample_df = pd.DataFrame(sample_data)
        csv_buffer = BytesIO()
        sample_df.to_csv(csv_buffer, index=False)
        csv_buffer.seek(0)

        st.download_button(
            label="⬇️ Download Template CSV",
            data=csv_buffer,
            file_name="nata_spending_template.csv",
            mime="text/csv"
        )

    st.markdown("---")

    # File uploader
    uploaded_file = st.file_uploader("📤 Upload Your Customer Data CSV", type=['csv'])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)

            st.success(f'✅ File uploaded! Found **{len(batch_df)}** records.')

            with st.expander("👀 Preview Uploaded Data"):
                st.dataframe(batch_df.head(10), use_container_width=True)

            # Check for required columns
            missing_cols = set(feature_cols) - set(batch_df.columns)

            if missing_cols:
                st.error(f'❌ Missing columns: {", ".join(missing_cols)}')
                st.warning('Please ensure your CSV includes all required columns. Download the template above.')
            else:
                if st.button('🚀 Run Batch Predictions', type='primary'):
                    if model is None:
                        st.error('❌ Model not loaded')
                    else:
                        with st.spinner('Processing predictions...'):
                            batch_df_ordered = batch_df[feature_cols]
                            predictions = model.predict(batch_df_ordered)

                            results_df = batch_df.copy()
                            results_df.insert(0, 'Predicted_Spending_Class', predictions)
                            class_labels = ['Low', 'Medium', 'High', 'Very High']  # Consistent class label ordering
                            results_df['Predicted_Spending_Class'] = results_df['Predicted_Spending_Class'].map(
                                dict(enumerate(class_labels))
                            )

                            st.success('✅ Predictions completed!')

                            st.subheader('📋 Prediction Results')
                            st.dataframe(results_df, use_container_width=True)

                            # Download results button
                            csv_output = BytesIO()
                            results_df.to_csv(csv_output, index=False)
                            csv_output.seek(0)

                            st.download_button(
                                label="⬇️ Download Results CSV",
                                data=csv_output,
                                file_name="spending_class_predictions.csv",
                                mime="text/csv",
                                type="primary"
                            )

        except Exception as e:
            st.error(f'❌ Error processing file: {str(e)}')
            st.info('Please ensure your CSV file matches the template format')
            