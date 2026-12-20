from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = [
    "Win a free prize now",
    "Congratulations you won a lottery",
    "Claim your free gift",
    "Hello how are you",
    "Are you coming to class",
    "Please call me tomorrow",
    "Meeting is scheduled today",
    "Thank you for your message"
]

labels = [
    "Spam",
    "Spam",
    "Spam",
    "Not Spam",
    "Not Spam",
    "Not Spam",
    "Not Spam",
    "Not Spam"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)

model = MultinomialNB()
model.fit(X, labels)

print("Email Spam Detection System")
print("Model trained successfully!")

email = input("Enter your email message: ")

email_vector = vectorizer.transform([email])
prediction = model.predict(email_vector)

print("Result:", prediction[0])