<div align="center">

# 📨 ComplaintIQ

### Smart classification of financial customer complaints using DistilBERT

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-DistilBERT-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## 📌 Overview
Finance companies receive thousands of complaints. Sorting them by hand is slow. **ComplaintIQ** reads the **Issue** and **Sub-issue** of a complaint, predicts its **product category**, and suggests a **priority** and **next step**.

## ✨ Features
| Feature | Description |
|---|---|
| 🎯 Single complaint | Category, model score and top 3 matches |
| 📂 Bulk classify | First 200 rows of a CSV, with downloadable results |
| 🚦 Priority | High, Medium or Low |
| 📊 Data analysis | Top 10 products, issues, states and companies |

## 🔄 How it works
```mermaid
flowchart LR
    A[Issue + Sub-issue] --> B[Tokenizer] --> C[DistilBERT] --> D[Product category]
    A --> E[Keyword rules] --> F[Priority and next step]
```

## 🗂️ Categories
1. Checking or savings account
2. Credit card
3. Credit reporting or other personal consumer reports
4. Debt collection
5. Money transfer, virtual currency, or money service
6. Payday loan, title loan, personal loan, or advance loan
7. Student loan
8. Vehicle loan or lease

## 📁 Dataset
- **96,897** financial complaints, 15 columns
- Highly imbalanced: about 96% are credit reporting
- Training sample: top 8 categories, at most 500 rows each (**2,677 rows**)

## 🧠 Model
| Item | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Max length | 64 tokens |
| Epochs / batch size | 1 / 8 |
| Split | 1,813 train, 864 test, no identical text in both |
| Baseline | TF-IDF + Logistic Regression |
| Metrics | Accuracy, precision, recall, F1, confusion matrix |

## 📈 Results
| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 86.8% | 0.737 |
| DistilBERT | _add after Run All_ | _add after Run All_ |

## 🗃️ Project structure
```
ComplaintIQ/
├── ComplaintIQ.ipynb        # Cleaning, training, evaluation
├── app.py                   # Streamlit web app
├── companies.txt            # Company list
├── complaints.csv           # Dataset (add it yourself)
├── .streamlit/config.toml   # Theme
└── saved_complaint_model/   # Created by the notebook
```

## 🚀 Getting started
**1. Install**
```bash
python -m pip install pandas matplotlib scikit-learn torch transformers datasets accelerate streamlit ipykernel
```
**2. Train (once):** put `complaints.csv` in the folder, open `ComplaintIQ.ipynb`, click **Run All**.

**3. Run the app**
```bash
python -m streamlit run app.py
```

## 🚦 Priority rules
| Priority | When the Issue mentions |
|---|---|
| 🔴 High | fraud, unauthorized |
| 🟠 Medium | incorrect, error, billing |
| 🟢 Low | anything else |

These are simple rules, not model predictions.

## 🛠️ Troubleshooting
| Problem | Fix |
|---|---|
| Model not found | Run the notebook, or copy `saved_complaint_model` next to `app.py` |
| Dark theme | Keep `.streamlit/config.toml` in the project folder and restart |
| Company list is empty | Keep `companies.txt` next to `app.py` |

## ⚠️ Limitations
- No full complaint text, only Issue and Sub-issue
- Issue names are closely linked to products, so the task is easier
- Only 8 categories are covered

## 🔮 Future work
- Use full complaint descriptions
- Train on more balanced data
- Learn priority from labelled urgency data

## 👥 Team
- [DEVANSHIE JITENDRA PATEL](https://github.com/devanshiepatel)
- [MANSHA MANGLANI](https://github.com/mansha19)
- [TEJASWINI SHELAKE](https://github.com/Tejaswini3232)
