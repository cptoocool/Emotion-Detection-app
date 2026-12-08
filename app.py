import pickle
import streamlit as st

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("emotions.pkl", "rb") as f:
    id_to_emotion = pickle.load(f)

st.title("Emotion Detection")
text = st.text_input("Enter a sentence:")

if st.button("Predict"):
    if text.strip():
        vec = vectorizer.transform([text])
        pred = model.predict(vec)[0]
        st.success(f"Emotion: {id_to_emotion[pred]}")
    else:
        st.warning("Please enter some text.")
