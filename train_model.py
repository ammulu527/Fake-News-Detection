import pandas as pd
import pickle
import nltk
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score

nltk.download('stopwords')
nltk.download('wordnet')

news = pd.read_csv('news.csv')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)

    words = text.split()

    cleaned_words = []

    for word in words:
        if word not in stop_words:
            cleaned_words.append(lemmatizer.lemmatize(word))

    return ' '.join(cleaned_words)


news['text'] = news['text'].apply(preprocess)

x = news['text']
y = news['label']

vectorizer = TfidfVectorizer(
    max_df=0.7,
    stop_words='english',
    ngram_range=(1,2)
)

x_vectorized = vectorizer.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(
    x_vectorized,
    y,
    test_size=0.25,
    random_state=42
)

model = PassiveAggressiveClassifier(max_iter=1000)

model.fit(x_train, y_train)

prediction = model.predict(x_test)

accuracy = accuracy_score(y_test, prediction)

print('Accuracy :', round(accuracy * 100, 2), '%')

pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

print('Advanced model trained successfully')
