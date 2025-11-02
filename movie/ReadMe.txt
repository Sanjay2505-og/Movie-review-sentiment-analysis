Reddit Sentiment Analysis Project

Follow these steps to set up, prepare the dataset, train the model, and run the Streamlit app.
------------------------------------------------------------------------------------------------
1. Create a Virtual Environment

Open a Command Prompt and run:

python -m venv myenv
------------------------------------------------------------------------------------------------
2. Activate the Virtual Environment

myenv\Scripts\activate

You should see (myenv) at the start of your command line.
------------------------------------------------------------------------------------------------
3. Install Required Packages

Install the necessary Python libraries:

pip install streamlit praw pandas scikit-learn matplotlib nltk joblib contractions
------------------------------------------------------------------------------------------------
4. Prepare the Dataset

Your model expects a CSV file (dataset.csv) with a text column and a sentiment label column.
Optional preprocessing is done via data_prep.py, which:

Cleans text (removes punctuation, stopwords, contractions)

Lemmatizes words

Outputs preprocessed.csv
------------------------------------------------------------------------------------------------
5. Train and Save the Model

Use model.py to train the Logistic Regression model on the preprocessed data. Running model.py will save:

sentiment_model.joblib → Trained model

tfidf_vectorizer.joblib → TF-IDF vectorizer

python model.py
------------------------------------------------------------------------------------------------
6. Run the Streamlit App

Once the model and vectorizer are saved, start the Streamlit application:

streamlit run app.py

The app allows you to:
Fetch Reddit posts
Predict sentiment
Visualize sentiment distribution with charts
------------------------------------------------------------------------------------------------
7. Deactivate the Virtual Environment (Optional)
deactivate