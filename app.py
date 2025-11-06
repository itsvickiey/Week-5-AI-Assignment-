import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

st.sidebar.title("🏥 Project Overview")
st.sidebar.markdown("""
### Problem Scope
The hospital aims to predict patient readmission risk within 30 days of discharge using historical data.

**Objectives:**
- Identify high-risk patients early.
- Support better resource allocation and post-discharge planning.

**Stakeholders:**
- Doctors and nurses (decision-makers)
- Hospital management (policy and resource allocation)
- Patients (beneficiaries)
""")

# Set up Streamlit app
st.set_page_config(page_title="🏥 Hospital Readmission Predictor", page_icon="🩺")
st.title("🏥 Hospital Readmission Risk Prediction App")
st.write("Use this app to predict the likelihood of a patient being readmitted within 30 days of discharge.")

# Load and preprocess dataset
# Load dataset
data = pd.read_csv('diabetic_data.csv')
st.write("Dataset loaded successfully.")
st.write(data.head())

# Preprocess dataset
data.replace('?', np.nan, inplace=True)
data.fillna(method='ffill', inplace=True)
# Target variable: 1 if readmitted in <30 days, 0 otherwise
data['readmitted'] = data['readmitted'].apply(lambda x: 1 if x == '<30' else 0)

# Drop unnecessary columns
data.drop(columns=['weight', 'payer_code', 'medical_specialty','encounter_id','patient_nbr'], inplace=True)
# Remove duplicates
data.drop_duplicates(inplace=True)

# Display first few rows of the processed dataset
st.write("Processed Dataset")
st.write(data.head())

# Encode categorical variables
categorical_cols = data.select_dtypes(include=['object']).columns

encoder = LabelEncoder()
for col in categorical_cols:
    data[col] = encoder.fit_transform(data[col].astype(str))

st.subheader("💡 Data Strategy & Ethics")

st.markdown("""
**Data Sources:**  
- Electronic Health Records (EHR): demographics, lab results, diagnoses, medications.  
- Administrative discharge data.  

**Ethical Concerns:**  
1. **Patient Privacy:** Ensure all identifiable information (names, IDs) is anonymized.  
2. **Bias and Fairness:** Avoid over-representing specific patient groups, which can lead to biased predictions.  

**Preprocessing Pipeline:**  
- Missing value imputation.  
- Encoding categorical data (e.g., gender, race).  
- Normalization for numerical features.  
""")

# Step 2 Split dataset into features and target variable
X = data.drop('readmitted', axis=1)
y = data['readmitted']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a simple model
# Use class_weight='balanced' to handle the potential imbalance in readmission rates
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = sklearn.metrics.accuracy_score(y_test, y_pred)

# Display evaluation metrics
st.subheader("📊 Model Evaluation Metrics")
st.write(f"Model Accuracy: {accuracy:.2f}")

# Generate the classification report as a dictionary
report = classification_report(y_test, y_pred, output_dict=True)

# Convert it to a DataFrame for Streamlit display
report_df = pd.DataFrame(report).transpose()

# Round numeric values for readability
report_df = report_df.round(2)

# Display in Streamlit
st.subheader("📋 Classification Report ")
st.markdown("""


The Classification Report breaks down performance by class:
- **Precision:** Of all patients predicted as 'readmitted', how many actually were?
- **Recall:** Of all patients who were actually 'readmitted', how many did the model correctly identify?
- **F1-Score:** The harmonic mean of precision and recall.
""")
st.dataframe(report_df)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Readmission', 'Readmitted'], yticklabels=['No Readmission', 'Readmitted'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
st.pyplot(fig)

st.subheader("🔧 Optimization Strategy")
st.markdown("""

To prevent **overfitting**, the model uses **L2 regularization (Ridge penalty)** in Logistic Regression.
This adds a penalty equal to the square of the magnitude of coefficients, which encourages the model to use all features but keep the weights small, leading to a smoother, less complex decision boundary.

Other methods include:
- Cross-validation to assess model stability.
- Feature selection to eliminate redundant variables.
""")