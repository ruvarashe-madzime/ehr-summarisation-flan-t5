import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_PATH = "model"

st.set_page_config(page_title="EHR Summarisation", layout="centered")


@st.cache_resource
def load_model():
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    return model, tokenizer


model, tokenizer = load_model()

st.title("EHR Summarisation")
st.write("Paste a clinical note and ask about the part you want summarised.")
st.caption("Research prototype, not for clinical use. Don't paste real patient data.")

ehr_context = st.text_area("Clinical note", height=200)
question = st.text_input("Question", placeholder="Why was the medication changed?")

if st.button("Get summary"):
    if ehr_context and question:
        # same prompt format as train.py
        prompt = f"question: {question} context: {ehr_context}"
        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        output = model.generate(**inputs, max_new_tokens=256)
        st.write(tokenizer.decode(output[0], skip_special_tokens=True))
    else:
        st.error("Please fill in both the note and the question.")
