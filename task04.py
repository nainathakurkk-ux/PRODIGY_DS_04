import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob

# Sample social media posts about a topic/brand
posts = [
    "I love this product, it works amazing!",
    "Terrible service, very disappointed.",
    "It's okay, nothing special about it.",
    "Best purchase I've made this year!",
    "Worst experience ever, do not buy.",
    "Pretty good, met my expectations.",
    "Absolutely fantastic quality and support.",
    "Not worth the price, regret buying it.",
    "Decent product for the price.",
    "I'm so happy with this, highly recommend!",
    "Customer service was unhelpful and rude.",
    "Average experience, could be better.",
    "Excellent! Will definitely buy again.",
    "Waste of money, very poor quality.",
    "It's fine, does what it says."
]

df = pd.DataFrame({'text': posts})

# Sentiment analysis using TextBlob
df['polarity'] = df['text'].apply(lambda t: TextBlob(t).sentiment.polarity)
df['sentiment'] = df['polarity'].apply(
    lambda p: 'Positive' if p > 0 else ('Negative' if p < 0 else 'Neutral')
)

print(df[['text', 'polarity', 'sentiment']])
print("\nSentiment Counts:\n", df['sentiment'].value_counts())

# Plot 1: Sentiment distribution bar chart
plt.figure(figsize=(6, 4))
df['sentiment'].value_counts().plot(kind='bar', color=['#3B6D11','#E24B4A','#888888'])
plt.title('Sentiment Distribution')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('sentiment_distribution.png', dpi=150)
plt.close()
print("sentiment_distribution.png saved!")

# Plot 2: Sentiment pie chart
plt.figure(figsize=(5, 5))
df['sentiment'].value_counts().plot(
    kind='pie', autopct='%1.0f%%', colors=['#3B6D11','#E24B4A','#888888']
)
plt.title('Sentiment Share')
plt.ylabel('')
plt.tight_layout()
plt.savefig('sentiment_pie.png', dpi=150)
plt.close()
print("sentiment_pie.png saved!")