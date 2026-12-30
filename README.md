# ML project - product category classification

## Description

This project uses machine learning to classify e-commerce products into predefined categories based on their product titles.

The goal is to develop a text classification model that can automatically predict the category of a product using its title as the only input feature.

The project includes data analysis, preprocessing, model comparison, final model training, and prediction testing.

## Project Structure

```
product-category-classification/
│
├── data/
│   └── products.csv
│
├── notebook/
│   └── product_category_analysis.ipynb
│
├── src/
│   ├── train_model.py
│   └── test_model.py
│
└── README.md
```

## Methodology

The project follows these main steps:
- Data Loading and Inspection – Loading the dataset and examining its structure and completeness.
- Data Cleaning – Removing incomplete records, standardizing category labels, and checking for duplicates.
- Exploratory Data Analysis – Examining category distribution and product title characteristics.
- Text Preprocessing – Converting product titles into numerical features using TF-IDF vectorization.
- Model Training and Comparison – Training and evaluating five classification algorithms:
    - Logistic Regression
    - Multinomial Naive Bayes
    - Decision Tree
    - Random Forest
    - Linear Support Vector Machine (LinearSVC)
- Final Model Training – Training the selected model on the entire cleaned dataset.
- Model Testing – Using the trained model to predict product categories for new product titles.

## Technologies and Libraries

- Python
- Pandas
- Scikit-learn
- Joblib
- Jupyter Notebook

## Usage

1. Data Analysis

Open and run the Jupyter Notebook:
jupyter notebook *product_category_analysis.ipynb*

2. Train the Model

Train the final Linear SVM model using the entire cleaned dataset:
*python train_model.py*
The trained model will be saved as:
*model/product_classifier.pkl*

3. Test the Model

Run the testing script:
python *test_model.py*

## Results

The final model uses TF-IDF vectorization with unigrams and bigrams, combined with Linear Support Vector Classification.

During evaluation, the model achieved 97.11% accuracy on the test dataset, demonstrating strong performance in predicting product categories from product titles.
