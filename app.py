import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open('model.pkl', 'rb'))

st.set_page_config(page_title="Breast Cancer Predictor")

st.title("🧬 Breast Cancer Predictor")

st.write("Enter values (1 = normal, 10 = highly abnormal):")

# Inputs
a = st.slider("Clump Thickness", 1, 10, 5)
b = st.slider("Uniformity of Cell Size", 1, 10, 5)
c = st.slider("Uniformity of Cell Shape", 1, 10, 5)
d = st.slider("Marginal Adhesion", 1, 10, 5)
e = st.slider("Single Epithelial Cell Size", 1, 10, 5)
f = st.slider("Bare Nuclei", 1, 10, 5)
g = st.slider("Bland Chromatin", 1, 10, 5)
h = st.slider("Normal Nucleoli", 1, 10, 5)
i = st.slider("Mitoses", 1, 10, 5)
j = st.slider("Additional Feature", 1, 10, 5)

# Predict
if st.button("🔍 Predict"):
    features = np.array([[a,b,c,d,e,f,g,h,i,j]])

    prob = model.predict_proba(features)[0][1]

    st.subheader(f"📊 Cancer Probability: {round(prob*100,2)}%")

    if prob >= 0.75:
        st.error("⚠️ Cancer Detected")
    elif prob <= 0.35:
        st.success("✅ No Cancer")
    else:
        st.warning("⚠️ Uncertain : Please concern the Doctor")

# Footer
st.markdown("---")
st.info("This app is for educational purposes only.")
