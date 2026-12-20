import streamlit as st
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

st.title("Email Spam Detection System")
st.write("Check whether an email message is Spam or Not Spam.")

email = st.text_area("Enter your email message:")

if st.button("Check Spam"):
    if email.strip():
        email_vector = vectorizer.transform([email])
        prediction = model.predict(email_vector)[0]
        st.success("Result: " + prediction)
    else:
        st.warning("Please enter a message.")