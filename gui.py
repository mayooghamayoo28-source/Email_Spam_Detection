import tkinter as tk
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
    "Spam", "Spam", "Spam",
    "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)

model = MultinomialNB()
model.fit(X, labels)

def check_spam():
    message = email_entry.get()
    email_vector = vectorizer.transform([message])
    prediction = model.predict(email_vector)
    result_label.config(text="Result: " + prediction[0])

root = tk.Tk()
root.title("Email Spam Detection")
root.geometry("400x300")

title = tk.Label(root, text="Email Spam Detection System",
                 font=("Arial", 16))
title.pack(pady=20)

email_entry = tk.Entry(root, width=40)
email_entry.pack(pady=10)

check_button = tk.Button(root, text="Check Spam",
                         command=check_spam)
check_button.pack(pady=10)

result_label = tk.Label(root, text="")
result_label.pack(pady=20)

root.mainloop()