import html
import os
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


# Online: set MODEL_ID to your Hugging Face model, e.g. "yourname/complaint-model"
MODEL_SOURCE = str(MODEL_DIR) if MODEL_DIR.is_dir() else os.getenv("MODEL_ID")


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_SOURCE)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_SOURCE)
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


st.set_page_config(page_title="ComplaintIQ", page_icon="📨", layout="wide")
st.markdown("""<style>
.block-container {max-width: 100%; padding: 3.5rem 2.5rem 1rem;}
.stApp {background:linear-gradient(160deg,#eef2ff,#fdf2f8 55%,#ecfeff);}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stForm"] {background:#fff; border:1px solid #d9d6fb; border-radius:14px;}
.hero {background:linear-gradient(110deg,#4f46e5,#a21caf 55%,#db2777); color:#fff; padding:1.6rem 2rem; border-radius:16px; margin-bottom:1.5rem;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2.1rem;}
.hero p {margin:.4rem 0 0; color:#fff;}
.slip {background:#fff; color:#17202a; border:1px solid #cfd8df; border-top:8px solid var(--tag);
       border-radius:4px; padding:1.3rem 1.5rem; margin-bottom:1rem;}
.slip h2 {color:#17202a; font-size:1.6rem; margin:.2rem 0 .8rem; padding:0;}
.slip .tag {display:inline-block; background:var(--tag); color:#fff; padding:.15rem .7rem; border-radius:3px; font-weight:600;}
.slip hr {border:0; border-top:2px dashed #cfd8df; margin:1rem 0;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:.8rem; margin-bottom:1rem;}
.card {background:var(--bg); color:#1e1b4b; border-left:6px solid var(--c); border-radius:12px; padding:.9rem 1rem;}
.card b {display:block; font-size:1.15rem;}
</style>""", unsafe_allow_html=True)

COLORS = [("#4f46e5", "#e0e7ff"), ("#db2777", "#fce7f3"), ("#0d9488", "#ccfbf1"), ("#d97706", "#fef3c7")]


def cards(items):
    body = "".join(
        f'<div class="card" style="--c:{COLORS[i % 4][0]};--bg:{COLORS[i % 4][1]}"><b>{title}</b>{text}</div>'
        for i, (title, text) in enumerate(items))
    st.markdown(f'<div class="grid">{body}</div>', unsafe_allow_html=True)


HELP = ["Account opening, closing, deposits", "Card charges, fees, disputes", "Wrong entries in a credit report",
        "Recovery calls, debt not owed", "Wallets, transfers, payments", "Short-term and personal loans",
        "Education loan repayment", "Car and bike loans, leases"]

EXAMPLES = {
    "Fraud or scam": ("Fraud or scam", ""),  # High
    "Debt not owed": ("Attempts to collect debt not owed", "Debt is not yours"),  # Low
    "Wrong report entry": ("Incorrect information on your report", "Account information incorrect"),  # Medium
}


STATES = ['Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado', 'Connecticut', 'Delaware', 'District of Columbia', 'Florida', 'Georgia', 'Hawaii', 'Idaho', 'Illinois', 'Indiana', 'Iowa', 'Kansas', 'Kentucky', 'Louisiana', 'Maine', 'Maryland', 'Massachusetts', 'Michigan', 'Minnesota', 'Mississippi', 'Missouri', 'Montana', 'Nebraska', 'Nevada', 'New Hampshire', 'New Jersey', 'New Mexico', 'New York', 'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'Oregon', 'Pennsylvania', 'Puerto Rico', 'Rhode Island', 'South Carolina', 'South Dakota', 'Tennessee', 'Texas', 'Utah', 'Vermont', 'Virginia', 'Washington', 'West Virginia', 'Wisconsin', 'Wyoming']


@st.cache_data
def load_companies():
    path = Path(__file__).parent / "companies.txt"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def fill(name):
    st.session_state.issue, st.session_state.sub = EXAMPLES[name]


st.markdown('<div class="hero"><h1>ComplaintIQ</h1><p>Sort a financial complaint into the right '
            'product category and see the next step.</p></div>', unsafe_allow_html=True)

cards([("8 categories", "Products the model can predict"), ("96,897 complaints", "Rows in the dataset"),
       ("DistilBERT", "Fine-tuned text classifier"), ("3 priority levels", "High, Medium and Low by rules")])

classify_tab, bulk_tab, data_tab = st.tabs(["Classify", "Bulk classify", "Data analysis"])

with bulk_tab:
    st.write("Upload a CSV with Issue and Sub-issue columns. The first 200 rows are classified.")
    bulk = st.file_uploader("Complaints to classify", type="csv", key="bulk")
    if bulk and MODEL_SOURCE:
        rows = pd.read_csv(bulk, nrows=200)
        if "Issue" not in rows.columns:
            st.error("This file has no 'Issue' column.")
        elif st.button("Classify all", type="primary"):
            rows = rows.dropna(subset=["Issue"])
            subs = rows.get("Sub-issue", pd.Series(index=rows.index, dtype=str)).fillna("Not specified")
            results = []
            bar = st.progress(0.0)
            for n, (issue_text, sub_text) in enumerate(zip(rows["Issue"].astype(str), subs.astype(str)), 1):
                probs = predict(issue_text, sub_text)
                best = max(range(len(probs)), key=probs.__getitem__)
                results.append({"Issue": issue_text, "Category": CATEGORIES[best],
                                "Score": round(probs[best], 3), "Priority": get_priority(issue_text),
                                "Next step": get_resolution(issue_text)})
                bar.progress(n / len(rows))
            table = pd.DataFrame(results)
            st.dataframe(table, hide_index=True)
            st.download_button("Download results", table.to_csv(index=False), "results.csv", "text/csv")

with data_tab:
    file = st.file_uploader("Upload complaints.csv to see charts", type="csv")
    local = Path(__file__).parent / "complaints.csv"
    file = file or (local if local.exists() else None)
    if file:
        df = pd.read_csv(file, low_memory=False)
        a, b = st.columns(2)
        a.metric("Complaints", f"{len(df):,}")
        b.metric("Columns", df.shape[1])
        cols = [c for c in ["Product", "Issue", "State", "Company"] if c in df.columns]
        if cols:
            for tab, col in zip(st.tabs(cols), cols):
                tab.bar_chart(df[col].value_counts().head(10), horizontal=True, color="#7c3aed")

with classify_tab:
    if not MODEL_SOURCE:
        st.error("Model not found. Put 'saved_complaint_model' next to app.py, or set MODEL_ID.")
        st.stop()

    form_col, result_col = st.columns([5, 6], gap="large")

    with form_col:
        st.write("Try an example, or type your own in English.")
        for column, name in zip(st.columns(3), EXAMPLES):
            column.button(name, on_click=fill, args=(name,))
        with st.form("complaint"):
            issue = st.text_input("Issue", key="issue", placeholder="What went wrong?")
            sub_issue = st.text_input("Sub-issue (optional)", key="sub", placeholder="More detail")
            left, right = st.columns(2)
            state = left.selectbox("US state (optional)", STATES, index=None, placeholder="Choose a state")
            company = right.selectbox("Company (optional)", load_companies(), index=None, placeholder="Search a company")
            submitted = st.form_submit_button("Analyze complaint", type="primary")

        st.write("**When is each priority used?**")
        boxes = "".join(
            f'<div class="slip" style="--tag:{color}; flex:1; padding:.8rem;">'
            f'<span class="tag">{level}</span><div>{rule}</div></div>'
            for level, color, rule in [
                ("High", "#b3261e", "Fraud, unauthorized"),
                ("Medium", "#9a5b00", "Incorrect, error, billing"),
                ("Low", "#1f6f50", "All other issues"),
            ])
        st.markdown(f'<div style="display:flex; gap:.6rem;">{boxes}</div>', unsafe_allow_html=True)

    with result_col:
        if not submitted:
            st.write("**What the model can detect.** Your result will appear here.")
            cards(list(zip(CATEGORIES, HELP)))
        elif not issue.strip():
            st.warning("Enter an issue, then analyze again.")
        else:
            probs = predict(issue.strip(), sub_issue.strip() or "Not specified")
            order = sorted(range(len(probs)), key=probs.__getitem__, reverse=True)
            priority = get_priority(issue)
            color = {"High": "#b3261e", "Medium": "#9a5b00", "Low": "#1f6f50"}[priority]
            st.markdown(f"""<div class="slip" style="--tag:{color}">
<span class="tag">{priority} priority</span>
<h2>{CATEGORIES[order[0]]}</h2>
<div>Model score: <b>{probs[order[0]]:.1%}</b></div><hr>
<div><b>Next step:</b> {get_resolution(issue)}</div>
<div><b>Company:</b> {html.escape(company or "Not specified")}</div>
<div><b>State:</b> {html.escape(state or "Not specified")}</div>
</div>""", unsafe_allow_html=True)
            st.write("**Closest categories**")
            for i in order[:3]:
                st.progress(probs[i], text=f"{CATEGORIES[i]}: {probs[i]:.1%}")
            st.caption("Priority and next step come from keyword rules, not from BERT.")
