
import os
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import joblib


# Load dataset
df = pd.read_csv("data/products.csv")

# Remove leading and trailing spaces from column names
df.columns = df.columns.str.strip()

# Remove rows with missing product titles or category labels
df = df.dropna(subset=["Product Title", "Category Label"])

# Standardize category labels
df["Category Label"] = df["Category Label"].replace({
    "fridge": "Fridges",
    "CPU": "CPUs",
    "Mobile Phone": "Mobile Phones"
})

# Define input features and target variable
X = df["Product Title"]
y = df["Category Label"]

# Create TF-IDF and Linear SVM pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )),
    ("classifier", LinearSVC(random_state=42))
])

# Train the model on the entire dataset
pipeline.fit(X, y)

# Create model directory if it does not exist
os.makedirs("model", exist_ok=True)

# Save the trained model
joblib.dump(pipeline, "model/product_classifier.pkl")

print("Model trained and saved successfully.")
print("Training samples:", len(X))
print("Number of categories:", y.nunique())
print("Model saved as: model/product_classifier.pkl")
