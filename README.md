# 🎓 Student Performance Analysis & Prediction 📈

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.0+-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Latest-150458?style=for-the-badge&logo=pandas&logoColor=white)

An end-to-end data science project that analyzes student performance data and predicts future scores using various machine learning algorithms. The project features a comprehensive analysis notebook and an interactive Flask-based dashboard for real-time predictions and insights.

---

## 🚀 Project Overview

This project focuses on identifying key factors that influence student performance in exams. By leveraging demographic data, parental background, and study habits, we built predictive models to estimate scores and cluster students into meaningful groups.

### ✨ Key Features
- **Data Preprocessing**: Handling categorical variables using Label Encoding and feature scaling.
- **Exploratory Data Analysis (EDA)**: Insightful visualizations using Matplotlib and Seaborn.
- **Machine Learning Models**:
  - **Regression**: Linear Regression, K-Nearest Neighbors (KNN), and Random Forest.
  - **Clustering**: K-Means Clustering (using the Elbow Method for optimal K).
- **Interactive Dashboard**: A modern Flask web application to visualize results and make predictions.

---

## 📂 Project Structure

```bash
project/
├── StudentsPerformance.csv     # Raw dataset
├── project.ipynb               # Main Analysis & Model Training Notebook
├── dashboard/                  # Flask Web Application
│   ├── app.py                  # Flask Backend
│   ├── train_model.py          # Script for training dashboard models
│   ├── templates/              # HTML Frontend
│   └── *.pkl                   # Trained model artifacts
└── README.md                   # Project Documentation
```

---

## 🛠️ Technical Stack

- **Languge**: Python
- **Data Manipulation**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-Learn
- **Web Framework**: Flask (for the dashboard)

---

## 📥 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/abo-amin/llm-project-.git
   cd llm-project-
   ```

2. **Install dependencies**:
   ```bash
   pip install pandas numpy scikit-learn flask matplotlib seaborn
   ```

3. **Run the Analysis**:
   Open `project.ipynb` in Jupyter Notebook or VS Code to see the full data science workflow.

4. **Launch the Dashboard**:
   ```bash
   cd dashboard
   python app.py
   ```
   Navigate to `http://127.0.0.1:5000` in your browser.

---

## 📊 Visualizations & Insights

The project provides deep insights into:
- The correlation between reading, writing, and math scores.
- Impact of **Parental Level of Education** on student success.
- Effectiveness of **Test Preparation Courses**.
- Student segmentation through **K-Means Clustering**.

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

---

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).

---
Developed by [abo-amin](https://github.com/abo-amin) 🚀
