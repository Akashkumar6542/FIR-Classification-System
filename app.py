
import os
import pytesseract
import numpy as np
from pdf2image import convert_from_path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

def load_pdf_file(pdf_path, poppler_path):
    try:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"File not found: {pdf_path}")

        images = convert_from_path(pdf_path, poppler_path=poppler_path)
        return images
    except Exception as e:
        print(f"Error loading PDF file: {e}")
        return None

def extract_text_from_image(image):
    try:
        img_cv = np.array(image)
        text = pytesseract.image_to_string(img_cv)
        return text
    except Exception as e:
        print(f"Error extracting text from image: {e}")
        return ""

def preprocess_text(text):
    if text:
        text = text.lower()
        text = text.replace('\n', ' ')
        return text
    return ""

def assign_label(text):
    if 'abuse' in text or 'kill' in text or 'harassed' in text:
        return 1
    elif 'disturbance' in text or 'annoying' in text:
        return 0
    return None

def train_model(texts, labels):
    try:
        vectorizer = TfidfVectorizer()
        X_tfidf = vectorizer.fit_transform(texts)

        clf = MultinomialNB()
        clf.fit(X_tfidf, labels)

        return clf, vectorizer
    except Exception as e:
        print(f"Error training model: {e}")
        return None, None

def classify_images(images, clf, vectorizer):
    classifications = []

    for image in images:
        try:
            text = extract_text_from_image(image)
            processed_text = preprocess_text(text)

            if processed_text.strip():
                text_tfidf = vectorizer.transform([processed_text])
                label = clf.predict(text_tfidf)[0]
                classifications.append(label)

        except Exception as e:
            print(f"Error classifying image: {e}")

    return classifications


if __name__ == "__main__":

    # Updated Poppler path
    poppler_path = r'C:\Program Files\poppler\poppler-24.02.0\Library\bin'

    # PDF file path
    pdf_path = r'C:\Users\akash\OneDrive\Desktop\FIR_Classification\FIR REPORTS.pdf'

    if os.path.exists(pdf_path):
        print("File exists.")
    else:
        print("File does not exist.")
        exit(1)

    images = load_pdf_file(pdf_path, poppler_path)

    if images:
        texts = []
        labels = []

        for image in images:
            text = extract_text_from_image(image)
            processed_text = preprocess_text(text)

            if processed_text.strip():
                label = assign_label(processed_text)

                if label is not None:
                    texts.append(processed_text)
                    labels.append(label)

        if len(texts) >= 2 and len(set(labels)) == 2:

            clf, vectorizer = train_model(texts, labels)

            if clf is not None and vectorizer is not None:
                predictions = classify_images(images, clf, vectorizer)

                label_mapping = {
                    0: "Minor",
                    1: "Major"
                }

                for i, prediction in enumerate(predictions):
                    print(f"Image {i+1}: {label_mapping[prediction]}")

            else:
                print("Error: Unable to train model.")

        else:
            print("Error: Need training documents from both Major and Minor categories.")

    else:
        print("Error: Unable to load PDF file.")
