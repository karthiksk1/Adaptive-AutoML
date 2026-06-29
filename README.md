# Adaptive AutoML

A no-code, adaptive machine learning web app built with **Streamlit** and **scikit-learn**. Upload a CSV or Excel dataset and the app handles the full ML pipeline automatically.

## Features

- **Auto-detects** problem type: classification or regression
- **Preprocesses** data: missing value imputation, one-hot encoding, outlier removal, minority class oversampling
- **Meta-selector**: extracts dataset meta-features and recommends the best algorithm using a Random Forest trained on OpenML benchmark datasets
- **Trains 4 models**: Logistic/Linear Regression, SVM, Random Forest, KNN
- **Optional hyperparameter tuning** via GridSearchCV
- **Rich evaluation**: confusion matrix, ROC curve, classification report, R², MAE, RMSE, residual plots, feature importances
- **Download** the best model (`.pkl`) and test predictions (`.csv`)

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
git clone https://github.com/karthiksk1/Adaptive-AutoML.git
cd Adaptive-AutoML
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

1. Upload a CSV or Excel file — the **last column** is treated as the target variable
2. Adjust training options in the sidebar (test split %, random state, oversampling, outlier removal, GridSearch)
3. Click **Train & Evaluate**
4. Review results, charts, and download the best model or predictions

## Tech Stack

- [Streamlit](https://streamlit.io/)
- [scikit-learn](https://scikit-learn.org/)
- [pandas](https://pandas.pydata.org/)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)
- [Seaborn](https://seaborn.pydata.org/)

## License

MIT
