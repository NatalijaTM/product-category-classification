
import joblib

# Load the saved model
model = joblib.load("model/product_classifier.pkl")

print("Model loaded successfully!")
print("Type 'exit' at any point to stop.\n")

while True:
    title = input("Enter product title: ")

    if title.lower() == "exit":
        print("Exiting...")
        break

    # Predict product category
    prediction = model.predict([title])[0]

    print(f"Predicted category: {prediction}\n" + "-" * 40)
