from flask import Flask, render_template, request
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

app = Flask(__name__)

analyzer = SentimentIntensityAnalyzer()


# 🧠 Advanced word + context aware sentiment function
def analyze_sentiment(text):
    text = text.lower()

    # 🔥 Step 1: handle simple negation patterns manually
    # This fixes cases like "not bad", "not good", etc.
    negation_words = ["not", "no", "never", "n't"]

    words = text.split()
    modified_words = []

    skip_next = False

    for i in range(len(words)):
        if skip_next:
            skip_next = False
            continue

        word = words[i]

        # Handle "not + adjective" pattern
        if word in negation_words and i + 1 < len(words):
            combined = word + " " + words[i + 1]

            # Convert common patterns manually
            if combined in ["not bad", "not sad", "not poor", "not terrible"]:
                modified_words.append("good")
                skip_next = True
                continue
            elif combined in ["not good", "not great", "not nice"]:
                modified_words.append("bad")
                skip_next = True
                continue

        modified_words.append(word)

    processed_text = " ".join(modified_words)

    # 🔥 Step 2: VADER scoring on processed text
    score = analyzer.polarity_scores(processed_text)
    compound = score['compound']

    # 🔥 Step 3: classification
    if compound >= 0.05:
        sentiment = "positive"
    elif compound <= -0.05:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return sentiment, compound


# 🌐 Home Page
@app.route('/')
def home():
    return render_template("index.html")


# ✅ Result Page
@app.route('/result', methods=['POST'])
def result():
    message = request.form['message']

    sentiment, confidence = analyze_sentiment(message)

    return render_template(
        "result.html",
        message=message,
        sentiment=sentiment,
        confidence=round(abs(confidence), 2)
    )


if __name__ == "__main__":
    app.run(debug=True)