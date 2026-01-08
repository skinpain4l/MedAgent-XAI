import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
from PIL import Image

# Import verified utilities
from medagent_xai.utils.model_utils import load_chest_xray_model
from medagent_xai.utils.image_utils import preprocess_image
from medagent_xai.utils.label_utils import get_chest_xray_labels

# Configuration
WEIGHTS_PATH = "/content/MedAgent-XAI/src/medagent_xai/models/densenet.hdf5"

st.set_page_config(page_title="MedAgent-XAI", layout="wide")

# 1. Sidebar Status
with st.sidebar:
    st.header("System Status")
    if os.path.exists(WEIGHTS_PATH):
        st.success("✅ Model Weights Found")
    else:
        st.error("❌ Weights Missing at Path")
    
    @st.cache_resource
    def get_model():
        return load_chest_xray_model(WEIGHTS_PATH)
    
    model = get_model()
    if model:
        st.info("AI Engine Ready")

# 2. Main Title
st.title("🩺 MedAgent-XAI")
st.markdown("### AI-Powered Chest X-Ray Interpretation")
st.write("---")

# 3. HIGH-VISIBILITY UPLOADER
# We removed the 'label_visibility="collapsed"' and custom CSS div to ensure it renders
uploaded_file = st.file_uploader(
    label="STEP 1: Upload a Chest X-Ray Image (PNG, JPG, JPEG)", 
    type=["png", "jpg", "jpeg"],
    help="Drag and drop or click to select a file from your computer."
)

if uploaded_file is not None:
    # 4. Results Dashboard
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Patient X-Ray")
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)
        
        # Action Button
        run_analysis = st.button("🔍 Run Diagnostic Analysis", type="primary", use_container_width=True)

    if run_analysis:
        with st.spinner("Analyzing scan..."):
            # Save and Process
            temp_path = "temp_xray.png"
            image.save(temp_path)
            processed_tensor = preprocess_image(temp_path)
            preds = model.predict(processed_tensor)
            labels = get_chest_xray_labels()
            os.remove(temp_path)
            
            # Format Results
            results_df = pd.DataFrame({
                "Pathology": labels,
                "Confidence": preds[0]
            }).sort_values(by="Confidence", ascending=False)

        with col2:
            st.subheader("Diagnostic Results")
            
            # Show Top Findings with progress bars
            for _, row in results_df.head(5).iterrows():
                st.write(f"**{row['Pathology']}**")
                st.progress(float(row['Confidence']))
                st.caption(f"Confidence Level: {row['Confidence']:.2%}")
            
            # Interactive Chart
            fig = px.bar(results_df.head(8), x='Confidence', y='Pathology', 
                         orientation='h', color='Confidence',
                         color_continuous_scale='RdBu_r')
            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Please upload an image above to begin.")
