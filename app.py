import streamlit as st
import joblib

# Page Configuration
st.set_page_config(page_title="AI Ticket Classifier", layout="wide")

st.title("🎫 AI-Powered Support Ticket Classifier")
st.markdown("Enter the customer query below to classify it automatically.")

# Load Model
@st.cache_resource
def load_assets():
    model = joblib.load('ticket_model.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    return model, tfidf

model, tfidf = load_assets()

# Sidebar for Stats
st.sidebar.header("System Metrics")
st.sidebar.info("Model: Linear SVC\nAccuracy: 92%")

# User Input
ticket_text = st.text_area("Customer Query:", placeholder="Type here...")

if st.button("Classify Ticket"):
    if ticket_text:
        # Prediction
        text_vector = tfidf.transform([ticket_text])
        prediction = model.predict(text_vector)[0]
        
        # Display Results
        st.subheader(f"Predicted Category: **{prediction}**")
        
        if prediction == "Technical":
            st.warning("Assigned to: **Network Team**")
        elif prediction == "Billing":
            st.error("Assigned to: **Accounts Team**")
        else:
            st.success("Assigned to: **General Support**")
    else:
        st.error("Please enter some text.")
