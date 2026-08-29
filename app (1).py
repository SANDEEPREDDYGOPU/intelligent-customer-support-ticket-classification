
import streamlit as st
import joblib
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Customer Support Ticket Classifier",
    page_icon="🎫"
)

st.title("🎫 Customer Support Ticket Classifier")
st.write("Enter a customer query and predict its support category.")

@st.cache_resource
def load_models():
    classifier = joblib.load("ticket_classifier.pkl")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return classifier, embedding_model

classifier, model = load_models()

query = st.text_area(
    "Enter Customer Query",
    placeholder="Example: My payment was deducted but my order was not confirmed"
)

if st.button("Predict Category"):

    if query.strip():
        # Convert query into an embedding
        query_embedding = model.encode([query])

        # Predict category
        prediction = classifier.predict(query_embedding)[0]

        # Calculate confidence
        probabilities = classifier.predict_proba(query_embedding)[0]
        confidence = probabilities.max() * 100

        st.success(f"Predicted Category: {prediction}")
        st.info(f"Confidence: {confidence:.2f}%")

    else:
        st.warning("Please enter a customer query.")
