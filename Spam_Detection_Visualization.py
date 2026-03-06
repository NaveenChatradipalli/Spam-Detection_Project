# Import Libraries
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Load the dataset
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
print('Dataset Shape: ', df.shape)
print(df.head())

# Convert labels to numeric
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Cleaning of text


def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r"http\S+", '', text)  # remove URLs
    text = re.sub(r"\d+", '', text)  # remove numbers
    text = text.translate(str.maketrans(
        '', '', string.punctuation))  # remove punctuations
    text = text.strip()
    return text


df['message'] = df['message'].apply(clean_text)

# Graph-1: Bar Graph - Class Distribution
label_counts = df['label'].value_counts()
plt.figure()
plt.bar(['Not Spam(0)', 'Spam(1)'], label_counts.values)
plt.title('Bar Graph-Class Distribution')
plt.xlabel('Class')
plt.ylabel('Count')
plt.show()

# Graph - 2: Pie-Chart - Class Distribution
plt.figure()
plt.pie(label_counts.values, labels=['Not Spam', 'Spam'], autopct='%1.1f%%')
plt.title('Pie-Chart - Spam vs Not Spam')
plt.show()

# Graph - 3: Histogram - Message length Distribution
df['message_length'] = df['message'].apply(len)
plt.figure()
plt.hist(df['message_length'], bins=50)
plt.title('Histogram - Message Length Distribution')
plt.xlabel('Message Lenght')
plt.ylabel('Frequency')
plt.show()

# Convert text to TF-IDF

vectorizer = TfidfVectorizer(stop_words='english')

X = vectorizer.fit_transform(df['message'])
y = df['label']
print('Feature Matrix Shape: ', X.shape)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train Logistics Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print('Model Training Completed')

# Evaluate Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print('\nModel Evaluation')
print('Accuracy: ', round(accuracy, 4))
print('F1-Score: ', round(f1, 4))
print('\nDetailed Classification report: ')
print(classification_report(y_test, y_pred))

# Graph - 4: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure()
plt.imshow(cm)
plt.title('Confusion Matrix')
plt.xlabel('Predictions')
plt.ylabel('Actual')
plt.colorbar()
plt.show()
print('Confusion matrix: \n', cm)

# Graph - 5: Top 20 Important Spam words
feature_names = np.array(vectorizer.get_feature_names_out())
coefficients = model.coef_[0]
top_indices = np.argsort(coefficients)[-20:]
top_words = feature_names[top_indices]
top_values = coefficients[top_indices]
plt.figure()
plt.barh(top_words, top_values)
plt.title('Top 20 words Indicating Spam')
plt.xlabel('Importance')
plt.ylabel('Words')
plt.show()

# Graph - 6: Accuracy vs F1 Score
plt.figure()
plt.bar(['Accuracy', 'F1 Score'], [accuracy, f1])
plt.title('Model Performance Comparision')
plt.ylabel('Score')
plt.show()

# Custom prediction Function
def predict_message(message):
    message = clean_text(message)
    message_vector = vectorizer.transform([message])
    prediction = model.predict(message_vector)[0]
    return 'Spam' if prediction == 1 else 'Not spam'


print('\nCustom Prediction Example: ')
print(predict_message('Congratulations! You won a free lottery ticket'))
