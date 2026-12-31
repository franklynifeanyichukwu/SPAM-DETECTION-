# SMS Spam Detection Using Machine Learning

## Project Overview

This project uses machine learning to classify SMS messages as **Spam** or **Ham (legitimate)**. It uses a Multinomial Naive Bayes classifier with TF-IDF text features to learn patterns in messages and predict the category of a new SMS.

The project includes data inspection, cleaning, exploratory data analysis, text preprocessing, model training, evaluation, hyperparameter tuning with GridSearchCV, and a Streamlit web application for making predictions.

## Objective

To build a machine learning application that helps identify potentially unwanted or fraudulent SMS messages by classifying messages as spam or legitimate.

## Dataset

The project uses the **SMS Spam Collection** dataset, commonly named `SMSSpamCollection`.

- Source: [SMS Spam Collection dataset on Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- Labels: `ham` and `spam`
- Message text: the SMS content

The dataset file is tab-separated and has no header row. The notebook loads it using the column names `label` and `message`.

## Machine Learning Workflow

1. Load and inspect the dataset.
2. Check missing values, data types, class distribution, and duplicate records.
3. Remove duplicate records and prepare the target labels.
4. Clean the SMS text.
5. Split the data into training and testing sets.
6. Build a pipeline using TF-IDF vectorisation and Multinomial Naive Bayes.
7. Train and evaluate the baseline model.
8. Tune model and vectoriser hyperparameters using GridSearchCV.
9. Evaluate the tuned model on the held-out test set.
10. Save the selected trained pipeline for use in the Streamlit app.

## Model Evaluation

The notebook evaluates the model using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report

The notebook also compares the baseline model with the tuned model. Actual scores depend on the run and the selected hyperparameters; see the notebook output for the measured results.

## Project Structure

```text
SMS-Spam-Detection/
│
├── SMS_Spam_Detection_Complete_Notebook.ipynb
├── SMSSpamCollection
├── app.py
├── requirements.txt
├── README.md
│
└── models/
    └── sms_spam_model.pkl
```

The `SMSSpamCollection` dataset is required to run the notebook. The deployed Streamlit app only needs the saved model file and application dependencies, so the dataset does not need to be included in the deployment repository if the app does not load it.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SMS-Spam-Detection
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL.

### 2. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Jupyter Notebook

Open Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```

Open `SMS_Spam_Detection_Complete_Notebook.ipynb` and run the cells in order. Make sure the `SMSSpamCollection` file is in the location expected by the notebook.

After training and tuning, the notebook saves the selected model pipeline to:

```text
models/sms_spam_model.pkl
```

## Run the Streamlit Application

Make sure `app.py` and `models/sms_spam_model.pkl` are present. Then run:

```bash
streamlit run app.py
```

Enter an SMS message in the application and select the prediction button. The app returns either **SPAM** or **HAM (Legitimate)**.

## Deployment

The application can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/).

1. Push `app.py`, `requirements.txt`, and the `models` folder to a GitHub repository.
2. Sign in to Streamlit Community Cloud using GitHub.
3. Create a new app and select the repository and branch.
4. Set the main file path to `app.py`.
5. Deploy the application.

Ensure the saved model is committed to the repository and that the scikit-learn version used to load it is compatible with the version used to save it. For reproducible deployment, replace the unpinned scikit-learn entry in `requirements.txt` with the exact version used in the notebook.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- GridSearchCV
- Joblib
- Streamlit
- Jupyter Notebook

## Author

**Franklyn Ifeanyichukwu**

## Disclaimer

This project is an educational machine learning demonstration. A model prediction is not a guarantee that a message is safe or fraudulent. Avoid clicking suspicious links or sharing personal information in response to unexpected messages.
