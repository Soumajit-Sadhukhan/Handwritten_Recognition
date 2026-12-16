# Handwritten Digit & Alphabet Recognition System

A Machine Learning and Image Processing based application that recognizes handwritten digits and English alphabet characters using the EMNIST Balanced dataset and Random Forest Classifier.

## 1. Project Overview

The Handwritten Digit & Alphabet Recognition System is a Python-based application designed to recognize handwritten English characters and numerical digits from uploaded images.

The system uses image preprocessing techniques and a Random Forest machine learning algorithm to classify handwritten characters into different categories.

The application provides an interactive web interface using Streamlit, allowing users to upload handwritten character images and view the predicted result.

## 2. Objectives

- To recognize handwritten English letters and digits.
- To preprocess handwritten images for better recognition.
- To train a Machine Learning classification model.
- To evaluate model performance using standard evaluation metrics.
- To develop a simple interactive web application.

## 3. Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Image Processing:** OpenCV
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Model Serialization:** Joblib
- **Web Application:** Streamlit
- **Dataset:** EMNIST Balanced

## 4. Dataset

This project uses the EMNIST Balanced dataset.

The dataset contains:
- 47 character classes.
- 112,800 training images.
- 18,800 testing images.
- Each image has a resolution of 28 × 28 pixels.

**Note:** EMNIST Balanced contains 47 classes, not 62 independently distinguishable uppercase and lowercase characters.

Dataset source: [Kaggle - EMNIST Dataset](https://www.kaggle.com/datasets/crawford/emnist)

## 5. Machine Learning Algorithm

**Random Forest Classifier**

Random Forest is a supervised machine learning algorithm that combines multiple Decision Trees to make classification predictions.

In this project:
- Number of Decision Trees: 50
- Random State: 42
- Parallel Processing: Enabled

## 6. Image Processing Techniques

The application uses the following preprocessing operations:

1. Image loading
2. Grayscale conversion
3. Gaussian Blur for noise reduction
4. Otsu's Thresholding for binarization
5. Character boundary detection
6. Cropping and centering
7. Resizing to 28 × 28 pixels

## 7. Project Structure

```text
Handwritten_Recognition/
│
├── dataset/
│   ├── emnist-balanced-train.csv
│   ├── emnist-balanced-test.csv
│   └── emnist-balanced-mapping.txt
│
├── models/
│   └── character_model.pkl
│
├── outputs/
│   ├── accuracy.png
│   └── confusion_matrix.png
│
├── app.py
├── train_model.py
├── preprocessing.py
├── explore_dataset.py
├── requirements.txt
└── README.md
```

## 8. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Handwritten_Recognition
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

## 9. Model Training

To train the Random Forest model, run:

```bash
python train_model.py
```

The trained model will be saved inside the `models/` directory.

Evaluation graphs and the confusion matrix will be saved inside the `outputs/` directory.

## 10. Run the Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

Upload an image containing a single handwritten digit or English character and click the **Recognize Character** button.

The application will display the predicted character and model score.

## 11. Model Performance

**Algorithm:** Random Forest Classifier

**Dataset:** EMNIST Balanced

**Test Accuracy:** 80.33%

Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The reported accuracy is based on the EMNIST Balanced test dataset. Performance on real-world handwritten images may vary.

## 12. Limitations

- The current application recognizes one character per uploaded image.
- It does not recognize complete handwritten words or sentences.
- Recognition performance depends on image quality and handwriting style.
- Some visually similar characters may be misclassified.
- The Balanced dataset does not represent all uppercase and lowercase letters as separate classes.

## 13. Future Scope

- Recognition of complete handwritten words and sentences.
- Improved image preprocessing techniques.
- Experimentation with different Machine Learning algorithms.
- Improved recognition accuracy on real-world handwritten images.
- Support for additional languages.

## 14. Author

**Soumajit Sadhukhan**

BCA (Honours)  
Brainware University

## 15. License

This project is developed for academic and educational purposes.
