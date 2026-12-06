import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pytesseract
from pdf2image import convert_from_path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


# Configure these paths according to your laptop
POPPLER_PATH = r"C:\Program Files\poppler\poppler-24.02.0\Library\bin"

# If Tesseract is not in your system PATH, uncomment and edit:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_text_from_image(image):
    try:
        return pytesseract.image_to_string(image)
    except Exception as e:
        raise RuntimeError(f"OCR error: {e}")


def preprocess_text(text):
    return text.lower().replace("\n", " ").strip()


def assign_label(text):
    if any(word in text for word in ["abuse", "kill", "harassed"]):
        return 1
    elif any(word in text for word in ["disturbance", "annoying"]):
        return 0
    return None


def classify_pdf(pdf_path):
    try:
        images = convert_from_path(
            pdf_path,
            poppler_path=POPPLER_PATH
        )

        texts = []
        labels = []

        # Extract text and prepare training data
        for image in images:
            text = extract_text_from_image(image)
            processed = preprocess_text(text)

            texts.append(processed)

            label = assign_label(processed)
            if processed and label is not None:
                labels.append(label)

        # Build training dataset
        training_texts = [
            texts[i] for i in range(len(texts))
            if texts[i] and assign_label(texts[i]) is not None
        ]

        if len(training_texts) < 2:
            raise ValueError(
                "Not enough labelled pages. "
                "Please provide pages containing the supported keywords."
            )

        training_labels = [assign_label(t) for t in training_texts]

        if len(set(training_labels)) != 2:
            raise ValueError(
                "Both Major and Minor examples are required "
                "to train the model."
            )

        vectorizer = TfidfVectorizer()
        X_train = vectorizer.fit_transform(training_texts)

        model = MultinomialNB()
        model.fit(X_train, training_labels)

        results = []

        for page_number, text in enumerate(texts, start=1):
            if not text:
                results.append((page_number, "No text extracted", ""))
                continue

            X = vectorizer.transform([text])
            prediction = model.predict(X)[0]

            label = "Major" if prediction == 1 else "Minor"
            results.append((page_number, label, text))

        return results

    except Exception as e:
        raise RuntimeError(str(e))


# ---------------- USER INTERFACE ----------------

class FIRApplication:

    def __init__(self, root):
        self.root = root
        self.root.title("FIR Classification System")
        self.root.geometry("850x650")
        self.root.minsize(700, 500)

        self.pdf_path = tk.StringVar()

        self.create_interface()

    def create_interface(self):

        title = tk.Label(
            self.root,
            text="FIR CLASSIFICATION SYSTEM",
            font=("Arial", 22, "bold"),
            fg="white",
            bg="#17365D",
            pady=20
        )
        title.pack(fill="x")

        subtitle = tk.Label(
            self.root,
            text="Automated FIR Analysis using Machine Learning",
            font=("Arial", 11),
            pady=12
        )
        subtitle.pack()

        file_frame = tk.Frame(self.root, pady=15)
        file_frame.pack(fill="x", padx=25)

        tk.Label(
            file_frame,
            text="Select FIR PDF:",
            font=("Arial", 11, "bold")
        ).pack(anchor="w")

        entry_frame = tk.Frame(file_frame)
        entry_frame.pack(fill="x", pady=8)

        tk.Entry(
            entry_frame,
            textvariable=self.pdf_path,
            font=("Arial", 10),
            state="readonly"
        ).pack(side="left", fill="x", expand=True, ipady=7)

        tk.Button(
            entry_frame,
            text="Browse PDF",
            command=self.browse_file,
            bg="#2874A6",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=15
        ).pack(side="right", padx=8)

        tk.Button(
            self.root,
            text="CLASSIFY FIR",
            command=self.run_classification,
            bg="#218838",
            fg="white",
            font=("Arial", 12, "bold"),
            padx=25,
            pady=10
        ).pack(pady=10)

        tk.Label(
            self.root,
            text="CLASSIFICATION RESULTS",
            font=("Arial", 13, "bold")
        ).pack(pady=8)

        columns = ("Page", "Classification")

        self.table = ttk.Treeview(
            self.root,
            columns=columns,
            show="headings",
            height=8
        )

        self.table.heading("Page", text="Page Number")
        self.table.heading("Classification", text="FIR Category")

        self.table.column("Page", width=120, anchor="center")
        self.table.column("Classification", width=250, anchor="center")

        self.table.pack(fill="x", padx=25, pady=5)

        tk.Label(
            self.root,
            text="EXTRACTED FIR TEXT",
            font=("Arial", 12, "bold")
        ).pack(pady=8)

        self.text_area = tk.Text(
            self.root,
            height=9,
            wrap="word",
            font=("Arial", 10)
        )
        self.text_area.pack(fill="both", expand=True, padx=25, pady=5)

        self.status = tk.Label(
            self.root,
            text="Ready - Select a PDF to begin",
            bg="#EAECEE",
            anchor="w",
            padx=15,
            pady=8
        )
        self.status.pack(fill="x", side="bottom")

    def browse_file(self):

        path = filedialog.askopenfilename(
            title="Select FIR PDF",
            filetypes=[("PDF Files", "*.pdf")]
        )

        if path:
            self.pdf_path.set(path)
            self.status.config(text="PDF selected successfully")

    def run_classification(self):

        path = self.pdf_path.get()

        if not path:
            messagebox.showwarning(
                "Missing PDF",
                "Please select an FIR PDF first."
            )
            return

        if not os.path.exists(path):
            messagebox.showerror("Error", "Selected PDF does not exist.")
            return

        self.status.config(text="Processing PDF... Please wait")
        self.root.update_idletasks()

        try:
            results = classify_pdf(path)

            for item in self.table.get_children():
                self.table.delete(item)

            self.text_area.delete("1.0", tk.END)

            for page, label, text in results:

                self.table.insert(
                    "",
                    tk.END,
                    values=(page, label)
                )

                self.text_area.insert(
                    tk.END,
                    f"\nPAGE {page}\n"
                    f"Classification: {label}\n"
                    f"{text}\n"
                    f"{'-' * 60}\n"
                )

            self.status.config(
                text=f"Completed successfully - {len(results)} pages processed"
            )

            messagebox.showinfo(
                "Success",
                "FIR classification completed!"
            )

        except Exception as e:

            self.status.config(text="Classification failed")

            messagebox.showerror(
                "Classification Error",
                str(e)
            )


if __name__ == "__main__":

    root = tk.Tk()
    app = FIRApplication(root)
    root.mainloop()
