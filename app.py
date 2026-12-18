from datetime import datetime
import hmac
import os
import pickle
import secrets
import shutil
import string
import uuid
from xml.sax.saxutils import escape
import zipfile

import docx
from docx.opc.exceptions import PackageNotFoundError
from flask import (
    Flask,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
import numpy as np
import pdfplumber
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.pdfparser import PDFSyntaxError
from pdfplumber.utils.exceptions import PdfminerException
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
import pytesseract
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from database import (
    normalize_prediction_filter,
    clear_history,
    delete_prediction,
    get_history,
    get_prediction_stats,
    init_db,
    save_prediction,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
DEFAULT_REPORTS_FOLDER = os.path.join(BASE_DIR, "reports")
UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", "").strip() or DEFAULT_UPLOAD_FOLDER
REPORTS_FOLDER = os.environ.get("REPORTS_FOLDER", "").strip() or DEFAULT_REPORTS_FOLDER
IS_LOCAL_DEV = os.environ.get("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes"}
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "vectorizer.pkl")
SUBTYPE_MODEL_PATH = os.path.join(BASE_DIR, "model", "legal_subtype_model_6class.pkl")
SUBTYPE_ENCODER_PATH = os.path.join(BASE_DIR, "model", "legal_subtype_encoder_6class.pkl")
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MB
MIN_DIGITAL_PDF_CHARS = 20

# Heuristic review-advisory thresholds (LinearSVC decision_function outputs raw
# signed hyperplane margins, not calibrated probability or confidence percentages).
SUBTYPE_MARGIN_HEURISTIC_THRESHOLD = float(
    os.environ.get("SUBTYPE_MARGIN_THRESHOLD", "0.25")
)
SUBTYPE_MIN_WORDS_ADVISORY = int(
    os.environ.get("SUBTYPE_MIN_WORDS_ADVISORY", "40")
)

# Fallback matching NLTK's English stopword list if nltk_data is missing or inaccessible.
_FALLBACK_ENGLISH_STOPWORDS = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "you're",
    "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "she's", "her", "hers", "herself", "it",
    "it's", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "that'll", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "s", "t", "can", "will", "just", "don", "don't", "should",
    "should've", "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren",
    "aren't", "couldn", "couldn't", "didn", "didn't", "doesn", "doesn't", "hadn",
    "hadn't", "hasn", "hasn't", "haven", "haven't", "isn", "isn't", "ma", "mightn",
    "mightn't", "mustn", "mustn't", "needn", "needn't", "shan", "shan't", "shouldn",
    "shouldn't", "wasn", "wasn't", "weren", "weren't", "won", "won't", "wouldn",
    "wouldn't",
})


class DocumentExtractionError(Exception):
    """Raised when a document cannot be read or OCR dependencies are unavailable."""


def _load_stopwords():
    """Load NLTK English stopwords, falling back safely if NLTK resources are unavailable."""
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except (LookupError, OSError):
        return _FALLBACK_ENGLISH_STOPWORDS


STOP_WORDS = _load_stopwords()

# Create Flask app FIRST
app = Flask(__name__)
_env_secret_key = os.environ.get("SECRET_KEY", "").strip()
if _env_secret_key:
    app.config["SECRET_KEY"] = _env_secret_key
elif IS_LOCAL_DEV or not os.environ.get("RENDER"):
    # Local-only ephemeral fallback (per-process random secret, never hardcoded).
    # Production deployments (e.g. Render) must supply SECRET_KEY via environment.
    app.config["SECRET_KEY"] = secrets.token_hex(32)
else:
    raise RuntimeError(
        "SECRET_KEY environment variable must be set in production."
    )

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = bool(os.environ.get("RENDER")) or (
    os.environ.get("SESSION_COOKIE_SECURE", "").strip().lower() in {"1", "true", "yes"}
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["TEMPLATES_AUTO_RELOAD"] = IS_LOCAL_DEV
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)
init_db()  # Initialize the database


def get_csrf_token():
    """Return the session-bound CSRF token, generating one on first access."""
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def validate_csrf_token():
    """Verify submitted CSRF token matches the active session token or abort with 403."""
    session_token = session.get("_csrf_token")
    submitted_token = (
        request.form.get("csrf_token")
        or request.headers.get("X-CSRFToken")
        or ""
    )
    if (
        not session_token
        or not submitted_token
        or not hmac.compare_digest(str(session_token), str(submitted_token))
    ):
        abort(403)


@app.context_processor
def inject_csrf_token():
    """Expose csrf_token() helper cleanly across all templates."""
    return {"csrf_token": get_csrf_token}

# Load model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open(VECTORIZER_PATH, "rb") as f:
    vectorizer = pickle.load(f)


def load_subtype_classifier(
    model_path=SUBTYPE_MODEL_PATH, encoder_path=SUBTYPE_ENCODER_PATH
):
    """Safely load six-category subtype pipeline and label encoder from project paths."""
    try:
        with open(model_path, "rb") as model_file:
            loaded_model = pickle.load(model_file)
        with open(encoder_path, "rb") as encoder_file:
            loaded_encoder = pickle.load(encoder_file)
        return loaded_model, loaded_encoder
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ValueError) as exc:
        app.logger.warning("Six-category subtype classifier could not be loaded: %s", exc)
        return None, None


subtype_model, subtype_encoder = load_subtype_classifier()


def is_allowed_file(filename):
    """Validate uploaded file extension case-insensitively."""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def resolve_tesseract_cmd():
    """Resolve the Tesseract executable from TESSERACT_CMD env var or system PATH."""
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd:
        if os.path.isfile(env_cmd):
            return env_cmd
        resolved_env = shutil.which(env_cmd)
        if resolved_env:
            return resolved_env
        app.logger.warning("Configured TESSERACT_CMD path could not be resolved.")
        raise DocumentExtractionError(
            "OCR service is unavailable. Tesseract OCR configuration could not be verified."
        )

    path_cmd = shutil.which("tesseract")
    if path_cmd:
        return path_cmd

    raise DocumentExtractionError(
        "Tesseract OCR is unavailable. Install Tesseract OCR and add it to PATH, "
        "or set the TESSERACT_CMD environment variable."
    )


def _otsu_threshold(gray_array):
    """Compute Otsu binarization threshold for a grayscale uint8 numpy array."""
    hist = np.bincount(gray_array.ravel(), minlength=256).astype(np.float64)
    total = gray_array.size
    if total == 0:
        return 128

    sum_total = np.dot(np.arange(256, dtype=np.float64), hist)
    sum_bg = 0.0
    weight_bg = 0.0
    max_variance = -1.0
    best_threshold = 128

    for thresh in range(256):
        weight_bg += hist[thresh]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += thresh * hist[thresh]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        variance_between = weight_bg * weight_fg * ((mean_bg - mean_fg) ** 2)

        if variance_between > max_variance:
            max_variance = variance_between
            best_threshold = thresh

    return best_threshold


def preprocess_image_for_ocr(image):
    """Normalize orientation, grayscale, upscale small inputs, denoise, and threshold."""
    oriented = ImageOps.exif_transpose(image)
    gray = oriented.convert("L")

    width, height = gray.size
    if min(width, height) < 800 and max(width, height) < 2500:
        gray = gray.resize((width * 2, height * 2), Image.Resampling.LANCZOS)

    contrasted = ImageOps.autocontrast(gray, cutoff=1)
    denoised = contrasted.filter(ImageFilter.MedianFilter(size=3))

    arr = np.asarray(denoised, dtype=np.uint8)
    if arr.size > 0 and arr.min() < arr.max():
        threshold = _otsu_threshold(arr)
        binary = ((arr > threshold) * 255).astype(np.uint8)
        return Image.fromarray(binary, mode="L")

    return denoised


def run_ocr_on_image(image):
    """Run Tesseract OCR on a Pillow image after preprocessing."""
    tesseract_cmd = resolve_tesseract_cmd()
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    processed_image = preprocess_image_for_ocr(image)

    try:
        return pytesseract.image_to_string(processed_image)
    except pytesseract.TesseractNotFoundError as exc:
        raise DocumentExtractionError(
            "Tesseract OCR is unavailable. Please verify OCR is installed on the server."
        ) from exc
    except (pytesseract.TesseractError, OSError) as exc:
        app.logger.warning("OCR execution failed: %s", exc)
        raise DocumentExtractionError(
            "OCR processing failed for the uploaded document."
        ) from exc


# Generate PDF
def generate_report(filename, prediction, confidence, text, document_subtype=None):
    """Create a uniquely named PDF analysis report with XML-escaped content."""
    os.makedirs(REPORTS_FOLDER, exist_ok=True)

    report_filename = f"prediction_report_{uuid.uuid4().hex}.pdf"
    pdf_path = os.path.join(REPORTS_FOLDER, report_filename)

    doc = SimpleDocTemplate(pdf_path)
    styles = getSampleStyleSheet()

    safe_filename = escape(str(filename))
    safe_prediction = escape(str(prediction))
    safe_text = escape(str(text[:3000])).replace("\r\n", "\n").replace("\n", "<br/>")

    story = [
        Paragraph("<b>AI Legal Document Detector</b>", styles["Title"]),
        Paragraph(f"<b>Prediction:</b> {safe_prediction}", styles["Normal"]),
    ]

    if prediction == "Legal Document" and document_subtype:
        safe_subtype = escape(str(document_subtype))
        story.append(
            Paragraph(f"<b>Legal Document Category:</b> {safe_subtype}", styles["Normal"])
        )
        story.append(
            Paragraph(
                "<i>Note: Document category is an automated estimate and should be reviewed.</i>",
                styles["Normal"],
            )
        )

    story.extend([
        Paragraph(f"<b>Confidence:</b> {confidence:.2f}%", styles["Normal"]),
        Paragraph(f"<b>File:</b> {safe_filename}", styles["Normal"]),
        Paragraph(
            f"<b>Date:</b> {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            styles["Normal"],
        ),
        Paragraph("<br/><b>Extracted Text:</b>", styles["Heading2"]),
        Paragraph(safe_text, styles["BodyText"]),
    ])

    doc.build(story)

    return report_filename


# Cleaning function (aligned with Day7_ModelTraining.ipynb)
def clean_text(text):
    """Lowercase text, strip ASCII punctuation, and remove English stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS]
    return " ".join(words)


def predict_legal_subtype(cleaned_text, word_count=0):
    """Classify a Legal document into one of six categories using LinearSVC.

    Uses decision_function() top-two score separation strictly as a heuristic
    margin for review advisories, never as a calibrated probability percentage,
    and never hides a valid predicted category when the margin is small.
    """
    if subtype_model is None or subtype_encoder is None or not cleaned_text.strip():
        return {
            "category": None,
            "advisory": "Category prediction unavailable.",
            "unavailable": True,
        }

    try:
        pred_idx = subtype_model.predict([cleaned_text])[0]
        predicted_label = str(subtype_encoder.inverse_transform([pred_idx])[0])

        scores = np.asarray(
            subtype_model.decision_function([cleaned_text])[0], dtype=float
        )
        if scores.size >= 2:
            sorted_scores = np.sort(scores)
            margin = float(sorted_scores[-1] - sorted_scores[-2])
        else:
            margin = float("inf")

        if word_count < SUBTYPE_MIN_WORDS_ADVISORY:
            advisory = (
                "Short text extracted — automated category prediction is an estimate; "
                "please review the document."
            )
        elif margin < SUBTYPE_MARGIN_HEURISTIC_THRESHOLD:
            advisory = (
                "Automated category prediction (close margin between categories) — "
                "please review the document."
            )
        else:
            advisory = "Automated category prediction — please review the document."

        return {
            "category": predicted_label,
            "advisory": advisory,
            "unavailable": False,
        }
    except Exception as exc:
        app.logger.warning("Six-category subtype prediction failed: %s", exc)
        return {
            "category": None,
            "advisory": "Category prediction unavailable.",
            "unavailable": True,
        }


def _is_password_pdf_error(exc):
    """Return True if an exception or its wrapped cause indicates PDF password protection."""
    if isinstance(exc, PDFPasswordIncorrect):
        return True
    if isinstance(exc, PdfminerException):
        return any(isinstance(arg, PDFPasswordIncorrect) for arg in exc.args) or isinstance(
            exc.__cause__, PDFPasswordIncorrect
        )
    return False


def _extract_pdf_with_method(file_path):
    """Extract page-separated PDF text and report whether digital extraction or OCR ran."""
    pages_text = []
    ocr_error = None
    used_digital = False
    used_ocr = False

    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                digital_text = (page.extract_text() or "").strip()
                if len(digital_text) >= MIN_DIGITAL_PDF_CHARS:
                    pages_text.append(digital_text)
                    used_digital = True
                    continue

                try:
                    page_image = page.to_image(resolution=200).original
                    ocr_text = run_ocr_on_image(page_image).strip()
                except DocumentExtractionError as exc:
                    ocr_error = exc
                    ocr_text = ""
                except Exception:
                    ocr_text = ""

                if ocr_text:
                    pages_text.append(ocr_text)
                    used_ocr = True
                elif digital_text:
                    pages_text.append(digital_text)
                    used_digital = True
    except DocumentExtractionError:
        raise
    except Exception as exc:
        if _is_password_pdf_error(exc):
            raise DocumentExtractionError(
                "This PDF is password-protected and cannot be read."
            ) from exc
        if isinstance(exc, (PDFSyntaxError, PdfminerException, OSError, ValueError)):
            raise DocumentExtractionError(
                "Failed to read PDF file. The file may be corrupted or invalid."
            ) from exc
        raise DocumentExtractionError(
            "Failed to read PDF file. Please verify the file is valid and unencrypted."
        ) from exc

    if not pages_text and ocr_error is not None:
        raise ocr_error

    if used_digital and used_ocr:
        extraction_method = "PDF text extraction + PDF OCR"
    elif used_ocr:
        extraction_method = "PDF OCR"
    else:
        extraction_method = "PDF text extraction"

    return "\n\n".join(pages_text), extraction_method


def extract_text_from_pdf(file_path):
    """Extract page-separated PDF text, falling back to OCR on scanned pages."""
    text, _ = _extract_pdf_with_method(file_path)
    return text


def _extract_table_lines(table):
    """Extract unique cell text lines from a DOCX table and any nested tables."""
    lines = []
    seen_cells = set()

    for row in table.rows:
        row_values = []
        for cell in row.cells:
            cell_id = id(cell._tc)
            if cell_id in seen_cells:
                continue
            seen_cells.add(cell_id)

            cell_parts = [p.text.strip() for p in cell.paragraphs if p.text and p.text.strip()]
            for nested_table in cell.tables:
                cell_parts.extend(_extract_table_lines(nested_table))

            cell_text = " ".join(cell_parts).strip()
            if cell_text:
                row_values.append(cell_text)

        if row_values:
            lines.append(" | ".join(row_values))

    return lines


def _extract_docx_container_lines(container):
    """Extract paragraph and table lines from a DOCX document, header, or footer."""
    lines = [
        para.text.strip()
        for para in container.paragraphs
        if para.text and para.text.strip()
    ]
    for table in container.tables:
        lines.extend(_extract_table_lines(table))
    return lines


def extract_text_from_docx(file_path):
    """Extract paragraphs, tables, headers, and footers from a DOCX file."""
    try:
        document = docx.Document(file_path)
    except (zipfile.BadZipFile, PackageNotFoundError, KeyError, ValueError, OSError) as exc:
        raise DocumentExtractionError(
            "Failed to open DOCX file. The file may be empty or corrupted."
        ) from exc
    except Exception as exc:
        raise DocumentExtractionError(
            "Failed to read DOCX file."
        ) from exc

    header_lines = []
    footer_lines = []
    seen_parts = set()

    for section in document.sections:
        for header_attr in ("header", "first_page_header", "even_page_header"):
            header = getattr(section, header_attr, None)
            if header is None or header.is_linked_to_previous:
                continue
            part_id = id(header._element)
            if part_id not in seen_parts:
                seen_parts.add(part_id)
                header_lines.extend(_extract_docx_container_lines(header))

        for footer_attr in ("footer", "first_page_footer", "even_page_footer"):
            footer = getattr(section, footer_attr, None)
            if footer is None or footer.is_linked_to_previous:
                continue
            part_id = id(footer._element)
            if part_id not in seen_parts:
                seen_parts.add(part_id)
                footer_lines.extend(_extract_docx_container_lines(footer))

    body_lines = _extract_docx_container_lines(document)
    all_lines = header_lines + body_lines + footer_lines
    return "\n".join(all_lines)


def extract_text_from_txt(file_path):
    """Decode a plain text file supporting UTF-8 and common fallback encodings."""
    try:
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
    except OSError as exc:
        raise DocumentExtractionError("Failed to read text file.") from exc

    if not raw_bytes:
        return ""

    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw_bytes.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise DocumentExtractionError(
                "Failed to decode UTF-16 text file."
            ) from exc

    if b"\x00" in raw_bytes:
        raise DocumentExtractionError(
            "The uploaded .txt file appears to be binary or uses an unsupported encoding."
        )

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise DocumentExtractionError("Unable to decode text file encoding.")


def extract_text_from_image(file_path):
    """Open an image safely and extract text via preprocessed Tesseract OCR."""
    try:
        with Image.open(file_path) as image:
            image.load()
            return run_ocr_on_image(image)
    except DocumentExtractionError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise DocumentExtractionError(
            "Failed to read image file. The file may be corrupted or unsupported."
        ) from exc


def extract_document_content(file_path):
    """Extract text and track the exact extraction method used."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return _extract_pdf_with_method(file_path)

    if ext == ".docx":
        return extract_text_from_docx(file_path), "DOCX extraction"

    if ext == ".txt":
        return extract_text_from_txt(file_path), "TXT reading"

    if ext in IMAGE_EXTENSIONS:
        return extract_text_from_image(file_path), "Image OCR"

    return "", "Unknown"


# Function to extract text from uploaded files
def extract_text_from_file(file_path):
    """Extract text from PDF, DOCX, TXT, or image files using case-insensitive extensions."""
    text, _ = extract_document_content(file_path)
    return text


def render_index(**context):
    """Render index.html with fresh dashboard statistics from SQLite."""
    return render_template("index.html", stats=get_prediction_stats(), **context)


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(error):
    return (
        render_index(
            error_message="Uploaded file exceeds the 16 MB maximum size limit.",
        ),
        413,
    )


@app.errorhandler(403)
def handle_forbidden(error):
    return (
        render_index(
            error_message="Invalid or missing security token. Please refresh the page and try again.",
        ),
        403,
    )


@app.errorhandler(404)
def handle_not_found(error):
    return (
        render_index(
            error_message="The requested resource was not found.",
        ),
        404,
    )


@app.errorhandler(405)
def handle_method_not_allowed(error):
    return (
        render_index(
            error_message="Method not allowed for the requested action.",
        ),
        405,
    )


@app.errorhandler(500)
def handle_internal_error(error):
    app.logger.exception("Unhandled application error")
    return (
        render_index(
            error_message="An unexpected server error occurred. Please try again later.",
        ),
        500,
    )


@app.route("/health", methods=["GET"])
def health():
    """Lightweight health check endpoint for Render probes."""
    return jsonify({"status": "ok"}), 200


@app.route("/download-report")
@app.route("/download-report/<report_name>")
def download_report(report_name=None):
    if not report_name:
        return (
            render_index(
                error_message="No report specified. Please analyze a document first.",
            ),
            404,
        )

    safe_name = secure_filename(report_name)
    if not safe_name or safe_name != report_name or not safe_name.lower().endswith(".pdf"):
        abort(404)

    report_path = os.path.join(REPORTS_FOLDER, safe_name)
    if not os.path.isfile(report_path):
        return (
            render_index(
                error_message="Requested report file was not found.",
            ),
            404,
        )

    return send_file(
        report_path,
        as_attachment=True,
        download_name=safe_name,
    )


@app.route("/history")
def history():
    search_query = (request.args.get("q") or "").strip()
    raw_prediction = (request.args.get("prediction") or "all").strip()
    selected_prediction = normalize_prediction_filter(raw_prediction) or "all"

    history_data = get_history(
        search_query=search_query,
        prediction_filter=selected_prediction,
    )
    return render_template(
        "history.html",
        history=history_data,
        search_query=search_query,
        selected_prediction=selected_prediction,
    )


@app.route("/delete/<int:prediction_id>", methods=["POST"])
def delete(prediction_id):
    validate_csrf_token()
    delete_prediction(prediction_id)
    search_query = (request.form.get("q") or request.args.get("q") or "").strip()
    raw_prediction = (
        request.form.get("prediction") or request.args.get("prediction") or ""
    ).strip()
    selected_prediction = normalize_prediction_filter(raw_prediction)
    redirect_params = {}
    if search_query:
        redirect_params["q"] = search_query
    if selected_prediction:
        redirect_params["prediction"] = selected_prediction
    return redirect(url_for("history", **redirect_params))


@app.route("/clear-history", methods=["POST"])
def clear_history_route():
    validate_csrf_token()
    clear_history()
    return redirect(url_for("history"))


@app.route("/", methods=["GET", "POST"])
def home():
    prediction_result = None
    text_to_check = ""
    confidence = None
    report_filename = None
    error_message = None
    analysis_details = None
    document_subtype = None
    subtype_advisory = None
    subtype_unavailable = False

    if request.method == "POST":
        # OPTION 1 : TEXT INPUT
        user_text = request.form.get("document_text") or ""

        # OPTION 2 : FILE INPUT
        uploaded_file = request.files.get("file")
        has_uploaded_file = bool(
            uploaded_file and uploaded_file.filename and uploaded_file.filename.strip()
        )

        if has_uploaded_file:
            original_name = uploaded_file.filename.strip()
            safe_name = secure_filename(original_name)

            if not safe_name or not is_allowed_file(safe_name):
                error_message = (
                    "Unsupported or invalid file. Allowed formats: PDF, DOCX, TXT, PNG, JPG, JPEG."
                )
                return (
                    render_index(
                        error_message=error_message,
                        document_text=user_text,
                    ),
                    400,
                )

            os.makedirs(UPLOAD_FOLDER, exist_ok=True)
            unique_name = f"{uuid.uuid4().hex}_{safe_name}"
            filepath = os.path.join(UPLOAD_FOLDER, unique_name)

            try:
                uploaded_file.save(filepath)
                text_to_check, extraction_method = extract_document_content(filepath)
            except DocumentExtractionError as exc:
                return (
                    render_index(
                        error_message=str(exc),
                        document_text=user_text,
                    ),
                    400,
                )
            except Exception:
                error_message = (
                    "Failed to extract text from the uploaded file. Please verify the file is valid."
                )
                return (
                    render_index(
                        error_message=error_message,
                        document_text=user_text,
                    ),
                    400,
                )
            finally:
                if os.path.isfile(filepath):
                    try:
                        os.remove(filepath)
                    except OSError as cleanup_exc:
                        app.logger.warning(
                            "Failed to remove temporary upload '%s': %s",
                            filepath,
                            cleanup_exc,
                        )

            if not text_to_check or not text_to_check.strip():
                error_message = (
                    "No readable text could be extracted from the uploaded file."
                )
                return (
                    render_index(
                        error_message=error_message,
                        document_text=user_text,
                    ),
                    400,
                )

            display_filename = safe_name
            document_label = safe_name
            file_type = os.path.splitext(safe_name)[1].lstrip(".").upper()

        elif user_text.strip():
            text_to_check = user_text
            display_filename = (
                user_text[:30] + "..." if len(user_text) > 30 else user_text
            )
            document_label = "Pasted Text"
            file_type = "Text Input"
            extraction_method = "Direct text input"

        else:
            error_message = "Please enter text or upload a file."
            return (
                render_index(
                    error_message=error_message,
                ),
                400,
            )

        # Clean text
        cleaned = clean_text(text_to_check)

        # Convert text to vector
        vectorized = vectorizer.transform([cleaned])

        # Prediction
        prediction = model.predict(vectorized)

        # Confidence Score
        probability = model.predict_proba(vectorized)
        confidence = round(max(probability[0]) * 100, 2)

        # Result
        if prediction[0] == 1:
            prediction_result = "Legal Document"
        else:
            prediction_result = "Non-Legal Document"

        word_count = len(text_to_check.split())
        if prediction_result == "Legal Document":
            subtype_info = predict_legal_subtype(cleaned, word_count=word_count)
            document_subtype = subtype_info["category"]
            subtype_advisory = subtype_info["advisory"]
            subtype_unavailable = subtype_info["unavailable"]

        analysis_details = {
            "document_name": document_label,
            "file_type": file_type,
            "extraction_method": extraction_method,
            "word_count": word_count,
        }

        report_filename = generate_report(
            display_filename,
            prediction_result,
            confidence,
            text_to_check,
            document_subtype=document_subtype,
        )
        save_prediction(display_filename, prediction_result, confidence)

    return render_index(
        result=prediction_result,
        extracted_text=text_to_check,
        confidence=confidence,
        report_filename=report_filename,
        error_message=error_message,
        analysis_details=analysis_details,
        document_subtype=document_subtype,
        subtype_advisory=subtype_advisory,
        subtype_unavailable=subtype_unavailable,
    )


if __name__ == "__main__":
    app.run(debug=IS_LOCAL_DEV)