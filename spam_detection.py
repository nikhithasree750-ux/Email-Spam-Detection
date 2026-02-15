import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset (UCI version)
df = pd.read_csv("spam.csv", sep='\t', header=None,
                 names=['label', 'message'], encoding='latin-1')

# Convert labels
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

print("Dataset Loaded Successfully")
print(df.head())

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['message'])
y = df['label']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Print accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

print("\nProgram Finished Successfully")
sample = input("Enter message to test: ")
sample_vector = vectorizer.transform([sample])
prediction = model.predict(sample_vector)

if prediction[0] == 1:
    print("SPAM")
else:
    print("NOT SPAM")