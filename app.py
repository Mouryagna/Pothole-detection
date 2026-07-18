import streamlit as st
import requests

API="http://127.0.0.1:8000/predict"

st.title("Road Prediction")

st.markdown("Upload Image: ")

file=st.file_uploader("Upload Image",type=['jpg','jpeg','png','webp'])

if st.button("Predict"):
    if file is None:
        st.warning("Please Upload an Image")

    else:
        st.image(file, caption="Uploaded Image", use_container_width=True)
        files = {
            "file": (file.name, file, file.type)
        }
        try:
            with st.spinner("Predicting..."):
                response=requests.post(API,files=files,timeout=30)
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"Prediction: {result['prediction']}")
                    st.info(f"Confidence: {result['confidence']}")
                else:
                    st.error(f"API Error: {response.status_code}")
        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")