import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import joblib

# Dummy data creation (Nenga unga CSV-ah inga load pannunga)
data = {
    'text': [
        "My internet is not working", "Payment failed for my order",
        "How to reset my password?", "The product is damaged",
        "Wifi connection is very slow", "Refund not received yet"
    ],
    'category': [
        "Technical", "Billing", "Account", "Product", "Technical", "Billing"
    ]
}

df = pd.DataFrame(data)

# Preprocessing & Training
tfidf = TfidfVectorizer(stop_words='english')
X = tfidf.fit_transform(df['text'])
y = df['category']

model = LinearSVC()
model.fit(X, y)

# Save the model and vectorizer
joblib.dump(model, 'ticket_model.pkl')
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
print("Model trained and saved!")
