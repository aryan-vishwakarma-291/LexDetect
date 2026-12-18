# LexDetect — AI Legal Document Detector

LexDetect is a Flask-based machine learning and OCR web application that classifies pasted text and uploaded documents as either a **Legal Document** or a **Non-Legal Document**, displays a confidence score and extracted text preview, generates downloadable PDF reports, and tracks prediction history in SQLite.

---

## Project Objectives

- Automate initial screening of legal vs. non-legal documents from both plain text and common office/image formats.
- Extract readable text reliably from digital PDFs, scanned PDFs, Word documents, text files, and images using OCR preprocessing.
- Provide transparent classification confidence, downloadable PDF analysis reports, and searchable prediction history.

---

## Main Features

- **Dual Input Modes:** Paste raw document text directly or upload files via drag-and-drop / file picker (up to 16 MB).
- **Multi-Format Text Extraction:**
  - **PDF (`.pdf`):** Page-wise text extraction with automatic OCR fallback on scanned/image-only pages.
  - **Word (`.docx`):** Extracts paragraphs, tables (including nested tables), and section headers/footers.
  - **Plain Text (`.txt`):** Decodes UTF-8 (with or without BOM), UTF-16, CP1252, and Latin-1 encodings while rejecting binary files.
  - **Images (`.png`, `.jpg`, `.jpeg`):** Pillow-based OCR preprocessing (EXIF orientation fix, grayscale, upscaling for small images, autocontrast, median noise filtering, and Otsu thresholding) followed by Tesseract OCR.
- **ML Classification & Confidence Scoring:** Uses a trained TF-IDF + Logistic Regression pipeline to predict `Legal Document` vs. `Non-Legal Document` along with probability confidence (`%`).
- **Downloadable PDF Reports:** Generates uniquely named PDF reports (`reports/prediction_report_<uuid>.pdf`) using ReportLab with XML-escaped content.
- **Prediction History:** Stores analyses in SQLite (`predictions.db`) with client-side filename search, prediction-type filtering, 10-per-page pagination, single-item deletion, and clear-all history.

---

## Technology Stack

- **Backend:** Python 3.14, Flask 3.1.3, Werkzeug 3.1.6
- **Machine Learning & NLP:** scikit-learn 1.8.0 (`TfidfVectorizer`, `LogisticRegression`), NumPy 2.4.3, NLTK 3.9.4, pandas 3.0.3 (notebooks)
- **Document Extraction & OCR:** `pdfplumber` 0.11.9, `pdfminer.six` 20251230, `pypdfium2` 5.6.0, `python-docx` 1.2.0, `Pillow` 12.1.1, `pytesseract` 0.3.13, Tesseract OCR
- **PDF Reporting & Storage:** ReportLab 5.0.0, SQLite (`sqlite3`)
- **Frontend:** HTML5, CSS3, Bootstrap 5.3.3 (CDN), Vanilla JavaScript

---

## Project Folder Structure

```text
LegalDocDetector/
├── app.py                     # Flask app, extraction, OCR, preprocessing, ML inference, PDF reports
├── database.py                # SQLite connection management and history CRUD functions
├── predictions.db             # SQLite database storing prediction history
├── requirements.txt           # Pinned Python dependencies
├── README.md                  # Project documentation
├── .gitignore                 # Git ignore rules
├── model/
│   ├── model.pkl              # Trained LogisticRegression classifier
│   └── vectorizer.pkl         # Fitted TfidfVectorizer (max_features=1000, ngram_range=(1, 2))
├── dataset/
│   ├── legal_dataset.csv      # Labeled training dataset (999 sentences)
│   ├── common_legal_words.txt # Reference list of common legal terms
│   └── Day3–Day7_*.ipynb      # Preprocessing, TF-IDF, and model training notebooks
├── templates/
│   ├── index.html             # Document upload & prediction UI
│   └── history.html           # Prediction history, search, filter, and pagination UI
├── static/
│   ├── css/
│   │   └── style.css          # Application styles
│   ├── images/                # Static image assets directory
│   └── js/
│       ├── index.js           # Upload dropzone & submit button behavior
│       └── history.js         # History table search, filter, and pagination
├── uploads/                   # Temporary UUID-prefixed uploaded files (git-ignored)
└── reports/                   # Generated PDF analysis reports (git-ignored)
```

---

## Installation Instructions

### 1. Clone the Repository

```powershell
git clone <your-repository-url>
cd LegalDocDetector
```

### 2. Virtual Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(In Command Prompt, activate with `.\.venv\Scripts\activate.bat`; on Linux/macOS, use `source .venv/bin/activate`.)*

### 3. Dependency Installation

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional (if NLTK stopwords are not yet downloaded locally; the app also includes a built-in fallback matching NLTK's English stopword set):

```powershell
python -c "import nltk; nltk.download('stopwords')"
```

### 4. Tesseract OCR Installation & Configuration (Windows)

1. Download and install Tesseract OCR for Windows (e.g., from UB-Mannheim Tesseract releases). Default installation path is typically `C:\Program Files\Tesseract-OCR\tesseract.exe`.
2. Make Tesseract discoverable by the app using **either** method:
   - **Option A — Add to `PATH`:** Add `C:\Program Files\Tesseract-OCR` to your Windows System/User `PATH` environment variable, then verify in a new terminal:
     ```powershell
     tesseract --version
     ```
   - **Option B — Set `TESSERACT_CMD`:** Point directly to the executable:
     ```powershell
     $env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
     ```

---

## Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `TESSERACT_CMD` | Optional (if `tesseract` is on `PATH`) | Auto-discovered via `shutil.which("tesseract")` | Full path or command name for the Tesseract OCR executable. |
| `FLASK_DEBUG` | Optional | Disabled (`False`) | Set to `1`, `true`, or `yes` to enable Flask debug mode during local development. |

---

## Running the Flask Application

```powershell
# Optional: enable debug mode locally
$env:FLASK_DEBUG = "1"

# Optional if Tesseract is not on PATH
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"

python app.py
```

Open your browser and visit:

- **Main Analyzer:** `http://127.0.0.1:5000/`
- **Prediction History:** `http://127.0.0.1:5000/history`

---

## Supported Document Formats

Max upload size: **16 MB** (extension check is case-insensitive).

| Format | Extensions | Extraction Method |
| --- | --- | --- |
| PDF | `.pdf` | Digital text extraction via `pdfplumber`, with automatic `pypdfium2` + Tesseract OCR fallback for scanned/low-text pages |
| Microsoft Word | `.docx` | Paragraphs, tables (including nested tables), and section headers/footers via `python-docx` |
| Plain Text | `.txt` | UTF-16 (BOM), UTF-8 (with/without BOM), CP1252, and Latin-1 decoding |
| Images | `.png`, `.jpg`, `.jpeg` | Pillow preprocessing (grayscale, EXIF orientation, upscaling, autocontrast, median denoise, Otsu threshold) + Tesseract OCR |

---

## How the ML Classification System Works

1. **Text Preprocessing (`clean_text`):** Converts input text to lowercase, strips ASCII punctuation (`string.punctuation`), splits on whitespace, and removes English stopwords so inference matches the training pipeline in `dataset/Day7_ModelTraining.ipynb`.
2. **Vectorization (`model/vectorizer.pkl`):** Transforms the cleaned text using a fitted `TfidfVectorizer` (`max_features=1000`, `ngram_range=(1, 2)`).
3. **Classification (`model/model.pkl`):** A `LogisticRegression` model predicts class `1` (`Legal Document`) or `0` (`Non-Legal Document`), and `model.predict_proba()` computes the percentage confidence score.
4. **Output & Persistence:** Displays the prediction, confidence bar, and extracted text preview (up to 1,000 characters), generates a unique PDF report in `reports/`, and saves the record to `predictions.db`.
