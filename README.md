# 🏥 Hospital Readmission Risk Prediction App

## 📋 Project Overview
This Streamlit-based web app predicts the likelihood of a patient being readmitted within **30 days** of discharge using hospital data.  
The goal is to help hospitals identify **high-risk patients early**, enabling better post-discharge planning and resource allocation.

---

## 🎯 Objectives
- Predict patient readmission using historical health data.  
- Support medical staff in making informed follow-up decisions.  
- Improve healthcare outcomes through data-driven insights.  

---

## 🧠 Key Features
- Interactive **Streamlit UI** for model visualization.  
- **Automated data preprocessing** (missing value handling, encoding, etc.).  
- **Logistic Regression model** for readmission classification.  
- Displays **evaluation metrics**, **classification report**, and **confusion matrix**.  
- Ethical considerations and **fairness guidelines** integrated.  

---

## ⚙️ Tech Stack
| Category | Tools Used |
|-----------|-------------|
| **Programming Language** | Python |
| **Framework** | Streamlit |
| **Machine Learning** | Scikit-learn (Logistic Regression) |
| **Data Handling** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Version Control** | Git & GitHub |

---

## 📊 Workflow
1. **Data Loading** – Load and inspect the hospital dataset (`diabetic_data.csv`).  
2. **Data Cleaning** – Handle missing values, duplicates, and irrelevant columns.  
3. **Encoding** – Convert categorical data to numerical using `LabelEncoder`.  
4. **Splitting** – Divide data into training and testing sets.  
5. **Model Training** – Train Logistic Regression with class balancing.  
6. **Evaluation** – Use accuracy, precision, recall, and confusion matrix to assess performance.  
7. **Visualization** – Display metrics and heatmaps directly in Streamlit.  

---

## 🧩 Ethical & Regulatory Compliance
- **Data Privacy:** All patient identifiers are anonymized to ensure HIPAA compliance.  
- **Bias Mitigation:** Regularly check class balance and apply fairness-aware techniques.  
- **Transparency:** Model interpretability is prioritized for clinical trust.  

---

## 🚀 Deployment
### To run locally:
```bash
# Clone this repository
git clone  https://github.com/itsvickiey/Week-5-AI-Assignment-.git

# Navigate into the project folder
cd  Week-5-AI-Assignment-

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py
