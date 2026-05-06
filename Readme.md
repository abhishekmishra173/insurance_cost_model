# Medical Insurance Cost Prediction: End-to-End Machine Learning Pipeline

## 📌 Project Overview
This project demonstrates a complete machine learning pipeline designed to predict patient medical insurance costs based on demographic and health data. By utilizing a **Random Forest Regressor**, the model captures complex, non-linear relationships between patient attributes (like smoking status and BMI) and their resulting medical charges.

## 📂 Project Structure
For optimal organization, the repository is structured as follows:

```text
medical_insurance_prediction/
│
├── 01_insurance_random_forest.ipynb   # Main Jupyter Notebook with code
├── README.md                          # Project documentation
└── charts/                            # Directory containing generated visualizations
    ├── 1_smoker_vs_charges.png
    ├── 2_bmi_vs_charges.png
    ├── 3_correlation_heatmap.png
    ├── 4_actual_vs_predicted.png
    └── 5_feature_importance.png
```

## 📊 The Dataset
The project uses the publicly available **Medical Insurance Cost Dataset**. 
* **Source:** [stedy/Machine-Learning-with-R-datasets](https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv)
* **Features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`
* **Target Variable:** `charges` (in USD)
* **Size:** 1,338 records and 7 attributes.

---

## 📈 Pipeline Steps & Visualizations

### Step 1: Data Loading & Inspection
The dataset is ingested directly from the source URL using `pandas`. Initial inspections are performed to check for missing values, understand data types, and review the overall shape of the data.

### Step 2: Exploratory Data Analysis (EDA)
Before training the model, we analyze the dataset to uncover trends, distributions, and correlations.

**1. The Impact of Smoking on Medical Costs**
Smoking status is heavily tied to medical expenses. The boxplot below illustrates the stark difference in billing between smokers and non-smokers.
![Smoker vs Charges](charts/1_smoker_vs_charges.png)

**2. BMI and Smoking Intersection**
While higher BMI can increase costs, combining a high BMI with smoking drastically accelerates medical charges.
![BMI vs Charges](charts/2_bmi_vs_charges.png)

**3. Feature Correlation**
A heatmap helps us mathematically verify which numeric variables are most correlated with our target variable (`charges`).
![Correlation Heatmap](charts/3_correlation_heatmap.png)

### Step 3: Data Preprocessing & Feature Engineering
Machine learning models require numerical input. Text-based categorical variables (`sex`, `smoker`, `region`) are converted into numerical formats using **One-Hot Encoding** (dummy variables). This ensures the Random Forest algorithm can correctly interpret geographical and demographic data without assigning unintended hierarchical value to text categories.

### Step 4: Model Selection & Training
The preprocessed dataset is split into an **80% training set** and a **20% testing set**. We utilize a **Random Forest Regressor**, an ensemble learning method that operates by constructing a multitude of decision trees at training time and outputting the average prediction of the individual trees. This model was selected for its robustness against overfitting and its ability to handle non-linear relationships.

### Step 5: Model Evaluation
The model is evaluated on the unseen 20% test data to gauge its real-world predictive power. 

**Model Performance Metrics:**
* **Mean Squared Error (MSE):** ~$20,942,404.84
* **R-squared ($R^2$) Score:** **0.8651**
> *An $R^2$ score of ~0.865 means our model successfully explains 86.5% of the variance in patient medical charges.*

### Step 6: Visualizing Model Predictions
To understand how well our model performs, we visualize its outputs compared to the actual ground truth.

**1. Actual vs. Predicted Charges**
This chart compares what the model predicted a patient would be charged versus what they were actually charged, using a sample of 50 patients from the test set.
![Actual vs Predicted Charges](charts/4_actual_vs_predicted.png)

**2. Feature Importance**
Random Forests allow us to extract "Feature Importance" to see exactly which variables drove the model's decision-making process. As observed during EDA, smoking is the dominant factor in determining insurance costs, followed by age and BMI.
![Feature Importance](charts/5_feature_importance.png)

### Step 7: Conclusion & Future Work
The Random Forest model effectively predicts medical charges with high accuracy. Future iterations of this project could involve:
* **Hyperparameter Tuning:** Utilizing `GridSearchCV` or `RandomizedSearchCV` to optimize the number of trees and their maximum depth.
* **Model Comparison:** Testing the data against other algorithms like XGBoost or Gradient Boosting to compare performance metrics.
* **Deployment:** Creating a simple web interface (using Flask or Streamlit) where users can input their own health metrics to receive an estimated insurance cost.

---

## 🚀 How to Run the Project
1. Ensure you have Python installed along with the following libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`.
2. Open `01_insurance_random_forest.ipynb` in Jupyter Notebook.
3. Run all cells sequentially. The script will automatically download the dataset, process the data, train the model, and generate the `charts/` directory containing all visualizations.

---

## 👨‍💻 Author
**Abhishek Mishra**