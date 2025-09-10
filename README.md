# 🏥 Medical Insurance Cost Prediction with Linear Regression

This project applies **Linear Regression** to predict medical insurance charges based on personal and health-related features such as age, sex, BMI, smoking habits, and region.

---

## 📂 Project Structure

├── medical_pred.py # Main script (EDA, preprocessing, training, evaluation)
├── medical_insurance.csv # Dataset (insurance data with features and charges)
├── requirements.txt # Dependencies
└── README.md # Project documentation
---

## ⚙️ Requirements

Install dependencies using:

```bash
pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/omarfoud/medical-insurance-prediction.git

cd medical-insurance-prediction

Run the script:

python medical_pred.py

Outputs:

Console prints:

R² Score (model performance)

Visualization:

Distribution plots for age, BMI, charges, children, smoker status, sex, and region

Scatter plot of actual vs predicted charges

🔬 Approach

Data Preprocessing:

Converted categorical variables to numerical:

smoker → yes=1, no=0

sex → male=1, female=0

region → southeast=1, southwest=2, northwest=3, northeast=4

Exploratory Data Analysis (EDA):

Distribution plots for each feature

Visual inspection of data balance

Model:

Linear Regression

Evaluation:

R² Score

Scatter plot comparing actual vs predicted charges

📊 Example Output

R2 Score: 0.74

(Score may vary depending on train-test split.)

📌 Dataset

The dataset (medical_insurance.csv) contains the following features:

age: Age of the individual

sex: Gender (male/female)

bmi: Body Mass Index

children: Number of children/dependents

smoker: Smoking status (yes/no)

region: Residential region

charges: Insurance cost (target variable)

🤝 Contribution

Contributions are welcome! Open an issue or submit a pull request to improve the project.