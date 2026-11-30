# 📶 Nile Connect — Telecom Customer Intelligence & GenAI Retention Suite

An end-to-end **Machine Learning, Unsupervised Segmentation, Market Basket Analysis, and Generative AI Copilot** platform built for **Nile Connect** (an Egyptian mobile and home-internet telecom operator).

This project transforms raw, noisy telecom operational data into an interactive **Streamlit** decision-support application powered by **Scikit-Learn / XGBoost**, **MLflow**, **Groq LLM (`openai/gpt-oss-120b` & `qwen/qwen3.8-27b`)**, and **Langfuse Cloud** observability.

---

## 🎯 Business Problems Solved

1. **Churn Prediction & Cost Optimization:** *"1 in 4 customers (25.35%) has left. Who is next?"*
   - Evaluated **7 classification algorithms** using a 5-Fold Stratified Cross-Validation pipeline with zero data leakage.
   - Optimized against real business costs (**1,500 EGP** per lost customer vs. **200 EGP** per retention offer).
   - **Tuned Balanced Logistic Regression** achieved **83.97% Recall**, reducing cohort financial loss from **234,000 EGP** to **79,900 EGP** (**154,100 EGP saved per cohort**).

2. **Billing Transparency:** *"Why does one customer pay 200 EGP and another 600 EGP?"*
   - **Multiple Linear Regression** explained **84.1% of billing variance ($R^2 = 0.841$, MAE = 28.4 EGP)**.
   - Quantified exact price drivers: Plan Tier (+174 EGP), Data Usage (+5.1 EGP/GB), Home Internet (+82 EGP), and Add-on Services (+22 EGP/service).

3. **Behavioral Micro-Segmentation & PCA:** *"Who are our customers, really?"*
   - Applied **KMeans ($k=5$)**, **Hierarchical Clustering (Ward linkage, ARI = 0.9985)**, **DBSCAN ($\text{eps}=1.5$, isolating 41 extreme super-users)**, and **PCA (5 components retaining 92.42% variance, ARI = 1.0000)**.
   - Identified **5 actionable personas**: *Night Gamers & Streamers (26.3%)*, *Budget / Light Users (22.7%)*, *Social Media Addicts (28.3%)*, *Business Jetsetters (20.9%)*, and *Extreme Night Power Users (1.9%, highest churn risk at 36.84%)*.

4. **Market Basket Bundling & Recommender System:** *"Which services do people buy together?"*
   - Mined **12,993 transactions across 4,500 baskets** using **Apriori** (`min_support=0.03`, `min_confidence=0.5`), discovering **112 association rules** (up to **13.39x Lift**).
   - Built a **Hybrid Recommender Engine** combining Apriori rules with **Item-Item Cosine Similarity** (`Home_Internet ↔ Router_Upgrade`: 0.852, `Intl_Calling ↔ Roaming_Pack`: 0.838, `Device_Installment ↔ Antivirus`: 0.746).

5. **GenAI Retention Copilot & CEO Data Agent (Groq + Langfuse):**
   - **Live Streaming Retention Copilot:** Combines ML risk scores, customer persona, bundle recommendations, and live call-center complaints to stream tailored Egyptian Arabic / English talking tracks and SMS pitches with **Human-in-the-Loop** CRM approval.
   - **Text-to-Pandas CEO Chat:** Translates natural-language Arabic/English executive questions into safe Pandas queries executed directly on the database.
   - **Batch CSV Scoring:** Bulk-scores new customer cohorts and streams an automated executive risk memo.
   - **LLM Observability & Evaluation:** Benchmarked models in `LLM_model/Groq_Langfuse_Evaluation.ipynb` with automated programmatic guardrails + LLM-as-a-Judge tracked in **Langfuse Cloud** (**93.36% accuracy** for `openai/gpt-oss-120b`, **90.68% accuracy / 648ms** for `qwen/qwen3.8-27b`).

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    Data["Raw Telecom CSVs<br/>(Customers, Usage, Transactions)"] --> NB["Notebooks (Parts 1–7)<br/>EDA, ML, Clustering, Apriori"]
    NB --> MLflow["MLflow Tracking<br/>(mlflow.db)"]
    NB --> Models["Serialized Pipelines<br/>(models/*.joblib)"]
    Models --> App["Streamlit Web App (app.py)<br/>5 Interactive Tabs"]
    LLM["Groq API + src/llm_copilot.py<br/>(Streaming + Text-to-Pandas)"] --> App
    App --> Langfuse["Langfuse Cloud<br/>(Traces & Accuracy Scores)"]
```

---

## 📁 Repository Structure

```text
├── app.py                                  # Production Streamlit Web Application (5 Tabs)
├── src/
│   └── llm_copilot.py                      # Groq Streaming, Text-to-Pandas & Langfuse Integration
├── models/                                 # Serialized scikit-learn/XGBoost/KMeans/Cosine pipelines
│   ├── churn_logistic_pipeline.joblib
│   ├── churn_xgboost_pipeline.joblib
│   ├── bill_regression_pipeline.joblib
│   ├── customer_segmentation_bundle.joblib
│   ├── service_recommender_bundle.joblib
│   └── model_metadata.json
├── Notebooks/
│   ├── Nile_Connect_ML_Capstone.ipynb      # Unified Master Notebook (Parts 1–8)
│   ├── Cleancustomer.ipynb                 # Parts 1–4: Audit, Regression, Churn ML & Tuning
│   ├── Cleanusage_behavior.ipynb           # Part 5: KMeans, HAC, DBSCAN & PCA
│   ├── Clean_service_transactions.ipynb    # Part 6: Apriori & Cosine Similarity Recommender
│   └── Part7_combine_supervised_unsupervised.ipynb  # Part 7: Merged Segment Churn Evaluation
├── LLM_model/
│   ├── Groq_Langfuse_Evaluation.ipynb      # 5-Scenario LLM Benchmark + Langfuse Scoring
│   ├── Colab_LoRA_Arabic_Finetune.ipynb    # QLoRA Fine-Tuning Notebook for Qwen2.5-1.5B
│   ├── nile_connect_arabic_train.jsonl     # Grounded Arabic Instruction Dataset (253 examples)
│   └── Test_model.ipynb                    # Local/Colab Streaming Latency Tests
├── Original_Data/                          # Project Brief PDF & Source CSVs
├── Nile_Connect_ML_Capstone_Report.pdf     # 2-Page Executive CEO Report
└── mlflow.db                               # Local MLflow Experiment Tracking Database
```

---

## 🚀 Quickstart

### 1. Configure Environment Variables
Create a `.env` file in the project root (never commit `.env`):
```env
GROQ_API_KEY=your_groq_api_key
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 2. Launch the Streamlit Application
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

### 3. View MLflow Experiments
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 🛠️ Tech Stack
- **Machine Learning:** `scikit-learn`, `xgboost`, `scipy`, `mlxtend`, `pandas`, `numpy`
- **GenAI & Observability:** `groq`, `langfuse`, `transformers`, `peft`, `trl`, `mlflow`
- **Frontend & Visualization:** `streamlit`, `matplotlib`, `seaborn`, `reportlab`
