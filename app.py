from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).parent / "saved_complaint_model"

# Same order as the notebook's LabelEncoder (alphabetical)
CATEGORIES = [
    "Checking or savings account",
    "Credit card",
    "Credit reporting or other personal consumer reports",
    "Debt collection",
    "Money transfer, virtual currency, or money service",
    "Payday loan, title loan, personal loan, or advance loan",
    "Student loan",
    "Vehicle loan or lease",
]


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


def predict(issue, sub_issue):
    tokenizer, model = load_model()
    text = f"Issue: {issue}. Sub-issue: {sub_issue}"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=1)[0].tolist()


def get_priority(issue):
    issue = issue.lower()
    if "fraud" in issue or "unauthorized" in issue:
        return "High"
    if "incorrect" in issue or "error" in issue or "billing" in issue:
        return "Medium"
    return "Low"


def get_resolution(issue):
    issue = issue.lower()
    if "fraud" in issue or "unauthorized" in issue:
        return "Escalate to the fraud or security team."
    if "incorrect" in issue or "error" in issue:
        return "Verify the details and forward to the support team."
    if "billing" in issue or "payment" in issue:
        return "Check the payment and billing records."
    return "Create a support ticket for further investigation."


st.set_page_config(page_title="Complaint Classifier", page_icon="📨")

if st.sidebar.radio("Page", ["Classify", "Data analysis"]) == "Data analysis":
    st.title("Complaint data analysis")
    image = Path(__file__).parent / "confusion_matrix.png"
    if image.exists():
        st.subheader("Model confusion matrix")
        st.image(str(image))
    file = st.file_uploader("Upload complaints.csv", type="csv")
    if file:
        df = pd.read_csv(file, low_memory=False)
        a, b = st.columns(2)
        a.metric("Complaints", f"{len(df):,}")
        b.metric("Columns", df.shape[1])
        for col in ["Product", "Issue", "State", "Company"]:
            if col in df.columns:
                st.subheader(f"Top 10 by {col.lower()}")
                st.bar_chart(df[col].value_counts().head(10), horizontal=True)
    st.stop()

st.title("Customer complaint classifier")
st.write("Enter the complaint details to get its product category and next step.")

if not MODEL_DIR.is_dir():
    st.error(
        "Model not found. Train the notebook, then put the "
        "'saved_complaint_model' folder next to app.py."
    )
    st.stop()

with st.form("complaint"):
    issue = st.text_input("Issue", "Fraud or scam")
    sub_issue = st.text_input("Sub-issue", "Unauthorized transaction on my account")
    left, right = st.columns(2)
    state = left.text_input("State", "California")
    company = right.text_input("Company", "Example Company")
    submitted = st.form_submit_button("Analyze complaint", type="primary")

if submitted:
    if not issue.strip():
        st.warning("Enter an issue first.")
        st.stop()

    with st.spinner("Analyzing..."):
        probs = predict(issue.strip(), sub_issue.strip() or "Not specified")
    best = max(range(len(probs)), key=probs.__getitem__)

    st.subheader("Predicted category")
    st.success(CATEGORIES[best])
    st.caption(f"Model score: {probs[best]:.1%}")

    priority = get_priority(issue)
    show = {"High": st.error, "Medium": st.warning, "Low": st.info}[priority]
    show(f"Priority: {priority}")
    st.write(f"**Suggested resolution:** {get_resolution(issue)}")
    st.write(f"**Location:** {state or 'Not specified'}")
    st.write(f"**Company:** {company or 'Not specified'}")

    st.subheader("Scores for all categories")
    for i in sorted(range(len(probs)), key=probs.__getitem__, reverse=True):
        st.progress(probs[i], text=f"{CATEGORIES[i]}: {probs[i]:.1%}")

    st.caption("Priority and resolution come from keyword rules, not from BERT.")
