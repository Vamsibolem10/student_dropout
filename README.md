# 🎓 Student Dropout Prediction System using Machine Learning

## 📌 Project Overview

The **Student Dropout Prediction System** is a machine learning web application built using **Python and Streamlit**. This system analyzes student demographic, academic, and financial data to predict whether a student is likely to **drop out or continue their education**.

The project implements a complete end-to-end machine learning pipeline including data preprocessing, visualization, model training, evaluation, and performance comparison using multiple classification algorithms.

This application helps educational institutions identify at-risk students early and take preventive measures to improve student retention.

---

## 🚀 Features

- Interactive web application using Streamlit
- Complete Exploratory Data Analysis (EDA)
- Feature Engineering using PCA (Principal Component Analysis)
- Feature Scaling using StandardScaler
- Training and evaluation of multiple ML models
- Hyperparameter tuning using GridSearchCV
- Model performance comparison dashboard
- Automatic best model selection
- Confusion Matrix visualization
- ROC Curve and AUC Score analysis
- Feature importance visualization
- Interactive charts using Plotly and Matplotlib

---

## 🧠 Machine Learning Models Used

The following supervised classification algorithms are implemented:

1. Logistic Regression  
2. Decision Tree Classifier  
3. Support Vector Machine (SVM)  
4. Random Forest Classifier (with hyperparameter tuning)  
5. K-Nearest Neighbors (KNN)  

---

## 📊 Machine Learning Pipeline

The project follows a structured ML pipeline:

1. Data Loading  
2. Data Cleaning  
3. Exploratory Data Analysis  
4. Feature Engineering using PCA  
5. Feature Scaling using StandardScaler  
6. Train-Test Split  
7. Model Training  
8. Hyperparameter Optimization  
9. Model Evaluation  
10. Model Comparison  
11. Best Model Selection  

---

## 📂 Project Structure

Student-Dropout-Prediction/
│
├── app.py
├── student's dropout dataset.csv
├── README.md
└── requirements.txt


---

## 📊 Dataset Description

The dataset contains student information including:

- Age at enrollment
- Gender
- Course enrolled
- Marital status
- Nationality
- Academic performance metrics
- Financial information (Scholarship, Debtor, Tuition fees)
- Curricular unit performance
- Economic indicators (GDP, Inflation, Unemployment rate)
- Target variable (Dropout / Not Dropout)

---

## 🛠️ Technologies Used

### Programming Language
- Python 3.8+

### Libraries
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Plotly
- Scikit-learn

### ML Techniques Used
- Classification
- Feature Scaling
- PCA (Dimensionality Reduction)
- Hyperparameter Tuning
- Model Evaluation Metrics

---

## ⚙️ Installation and Setup

### Step 1: Clone the repository

git clone https://github.com/Vamsibolem10/student_dropout.git
cd student_dropout


### Step 2: Install required dependencies

pip install -r requirements.txt


Or manually install:

pip install streamlit numpy pandas matplotlib plotly scikit-learn


### Step 3: Run the Streamlit application

streamlit run app.py


### Step 4: Open browser

http://localhost:8501


---

## 📈 Model Evaluation Metrics

The following evaluation metrics are used:

- Accuracy Score
- Confusion Matrix
- ROC Curve
- AUC Score
- Feature Importance
- Model Comparison Chart

---

## 🏆 Output

The system provides:

- Accuracy of all machine learning models
- Best performing model
- Confusion Matrix visualization
- ROC Curve and AUC Score
- Feature importance graphs
- Model ranking dashboard

---

## 🎯 Applications

- Educational institutions
- Colleges and Universities
- Academic research
- Student performance analysis
- Dropout risk prediction systems

---

## 🔮 Future Enhancements

- Add real-time student prediction form
- Deploy using Streamlit Cloud, AWS, or Azure
- Add Deep Learning models
- Improve prediction accuracy
- Add database integration
- Add user authentication

---

## 👨‍💻 Author

**Bolem Naga Mohana Vamsidhar**  
MCA Student | AI/ML Developer  
Python | Machine Learning | Full Stack Developer  

---

## 📜 License

This project is developed for educational and research purposes.

---

## ✅ Conclusion

This project demonstrates a complete real-world machine learning workflow from data analysis to model deployment using Streamlit. It compares multiple classification algorithms and identifies the best model for predicting student dropout, helping institutions make data-driven decisions.
