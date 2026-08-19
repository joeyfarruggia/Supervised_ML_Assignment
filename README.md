# Supervised Machine Learning Classification

A Python machine-learning project demonstrating the complete workflow for training and evaluating a supervised classification model using **pandas** and **scikit-learn**.

The application loads structured data from a CSV file, separates features from the target variable, creates training and testing datasets, trains a Logistic Regression classifier, generates predictions, and reports model accuracy.

## Overview

This project demonstrates a foundational supervised machine-learning workflow.

The included dataset contains four numeric feature columns and a binary target variable. The Python program automatically treats the final column in the dataset as the target and uses the remaining columns as model features.

The dataset is divided into training and testing sets before a Logistic Regression model is trained and evaluated against previously unseen test data.

## Machine Learning Workflow

```text
CSV Dataset
    ↓
Load with pandas
    ↓
Separate Features and Target
    ↓
80% Training / 20% Testing Split
    ↓
Train Logistic Regression Model
    ↓
Generate Predictions
    ↓
Calculate Accuracy
```

## Features

- Loads structured CSV data with pandas
- Displays a dataset preview
- Reports available dataset columns
- Automatically separates features and target
- Uses an 80/20 train/test split
- Uses a fixed random state for reproducibility
- Trains a Logistic Regression classifier
- Generates predictions from test data
- Calculates classification accuracy
- Reports accuracy as both a decimal score and percentage

## Technologies

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)

**Additional concepts:** Supervised Learning • Classification • Logistic Regression • Model Evaluation • Train/Test Splitting

## Dataset

The included `exampledataset1.csv` contains five columns:

```text
Feature 1
Feature 2
Feature 3
Feature 4
Target
```

The four feature columns contain numeric values.

`Target` contains the binary classification label used to train and evaluate the model.

The program is written so that:

- Every column except the final column is treated as a feature
- The final column is treated as the target variable

This makes the basic workflow reusable with similarly structured numeric classification datasets.

## Project Structure

```text
supervised-ml-classification/
│
├── .gitattributes
├── exampledataset1.csv
├── supervised_ml.py
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/joeyfarruggia/supervised-ml-classification.git
cd supervised-ml-classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install pandas scikit-learn
```

### 4. Run the project

```bash
python supervised_ml.py
```

## How It Works

### Load the dataset

The program uses pandas to load the CSV file into a DataFrame.

```python
dataset = pd.read_csv("exampledataset1.csv")
```

It then displays the first several rows and available column names so the data can be verified before training.

### Separate features and target

The program uses all columns except the last as model features:

```python
X = dataset.iloc[:, :-1]
```

The final column becomes the target:

```python
y = dataset.iloc[:, -1]
```

### Split the data

The dataset is divided into:

- **80% training data**
- **20% testing data**

A fixed `random_state` is used so the split can be reproduced.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
```

### Train the model

The project uses scikit-learn's Logistic Regression classifier:

```python
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
```

### Evaluate the model

The trained model generates predictions using the test dataset.

```python
predictions = model.predict(X_test)
```

The predictions are compared with the known test labels using classification accuracy:

```python
accuracy = accuracy_score(y_test, predictions)
```

The final accuracy is displayed as both a decimal score and a percentage.

## What I Practiced

This project strengthened my understanding of:

- Supervised machine learning
- Classification problems
- Logistic Regression
- pandas DataFrames
- Separating features and target variables
- Training and testing datasets
- Reproducible data splitting
- Training scikit-learn models
- Generating model predictions
- Evaluating classification accuracy
- Structuring a basic machine-learning workflow in Python

## Future Improvements

Possible improvements include:

- Adding additional evaluation metrics such as precision, recall, and F1 score
- Generating a confusion matrix
- Comparing multiple classification algorithms
- Adding feature scaling
- Adding cross-validation
- Supporting command-line dataset selection
- Adding automated tests
- Creating visualizations of model performance
- Moving dependencies into a `requirements.txt` file

## Author

**Joey Farruggia**

Software Developer with interests in Python, artificial intelligence, machine learning, data processing, and practical software development.

🌐 [Portfolio](https://joeyfarruggia.github.io)  
💻 [GitHub](https://github.com/joeyfarruggia)  
💼 [LinkedIn](https://www.linkedin.com/in/joeyfarruggia/)
