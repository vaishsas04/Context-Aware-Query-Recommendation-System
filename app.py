import os
import re
import uuid
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from document_reader import (
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS,
    extract_image_ocr_details,
    extract_text,
)
from evaluator import benchmark_intent_classifiers, benchmark_ranking_methods
from recommender import QuestionRecommender

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB
app.config["UPLOAD_FOLDER"] = "uploads"

ALLOWED_DOCUMENT_EXTENSIONS = {ext.lstrip(".") for ext in DOCUMENT_EXTENSIONS}
ALLOWED_IMAGE_EXTENSIONS = {ext.lstrip(".") for ext in IMAGE_EXTENSIONS}
VALID_TOOLS = {"predictor", "ocr", "analyzer", "evaluation"}
VALID_METHODS = {"hybrid_mmr", "tfidf", "semantic"}
KEYPHRASE_PALETTE = (
    "#4b2e1b",
    "#73492d",
    "#8c5835",
    "#a97142",
    "#c4915e",
    "#d8b384",
    "#e6cfa8",
    "#60422d",
    "#836249",
    "#a48368",
    "#c2a58b",
    "#dfd0be",
)

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
recommender = QuestionRecommender("data/questions.csv")


def allowed_file(filename, allowed_set):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_set


def save_uploaded_file(uploaded_file):
    safe_name = secure_filename(uploaded_file.filename)
    stored_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], stored_name)
    uploaded_file.save(saved_path)
    return saved_path, stored_name


def compute_text_stats(text):
    cleaned = (text or "").strip()
    if not cleaned:
        return {"characters": 0, "words": 0, "lines": 0, "sentences": 0}
    words = len(cleaned.split())
    lines = len([line for line in cleaned.splitlines() if line.strip()])
    sentence_parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if s.strip()]
    return {
        "characters": len(cleaned),
        "words": words,
        "lines": lines,
        "sentences": len(sentence_parts),
    }


def extract_document_content(uploaded_file):
    if not allowed_file(uploaded_file.filename, ALLOWED_DOCUMENT_EXTENSIONS):
        raise ValueError("Unsupported file type. Upload a TXT, PDF, or DOCX file.")
    saved_path, _ = save_uploaded_file(uploaded_file)
    return extract_text(saved_path)


def build_keyphrase_items(text, top_n=10):
    raw_phrases = recommender.extract_keyphrases(text, top_n=top_n)
    max_score = max((score for _, score in raw_phrases), default=1.0) or 1.0
    total_score = sum(score for _, score in raw_phrases) or 1.0
    return [
        {
            "phrase": phrase,
            "score": round(score, 3),
            "percent": round((score / max_score) * 100),
            "share": round((score / total_score) * 100, 1),
            "color": KEYPHRASE_PALETTE[idx % len(KEYPHRASE_PALETTE)],
        }
        for idx, (phrase, score) in enumerate(raw_phrases)
    ]


@app.route("/uploaded-image/<path:filename>")
def uploaded_image(filename):
    safe_name = secure_filename(filename)
    if safe_name != filename or not allowed_file(safe_name, ALLOWED_IMAGE_EXTENSIONS):
        abort(404)
    file_path = Path(app.config["UPLOAD_FOLDER"]) / safe_name
    if not file_path.is_file():
        abort(404)
    return send_from_directory(app.config["UPLOAD_FOLDER"], safe_name)


@app.route("/", methods=["GET"])
def index():
    requested_tool = request.args.get("tool")
    if requested_tool in VALID_TOOLS:
        return redirect(url_for(requested_tool))
    return render_template("index.html")


@app.route("/predictor", methods=["GET", "POST"])
def predictor():
    recommendations = []
    source_text = ""
    error = None
    method = "hybrid_mmr"
    top_k = 5

    if request.method == "POST":
        source_text = (request.form.get("conversation") or "").strip()
        method = request.form.get("method", "hybrid_mmr")
        if method not in VALID_METHODS:
            method = "hybrid_mmr"
        try:
            top_k = int(request.form.get("top_k", 5))
        except (TypeError, ValueError):
            top_k = 5
        top_k = min(10, max(3, top_k))

        uploaded = request.files.get("document")
        if uploaded and uploaded.filename:
            try:
                extracted = extract_document_content(uploaded)
                if extracted.strip():
                    source_text = (source_text + "\n" + extracted).strip()
                else:
                    error = "No readable text was found in the uploaded document."
            except Exception as exc:
                error = f"Could not read the document: {exc}"

        if not error:
            if len(source_text) < 20:
                error = "Enter at least 20 characters or upload a document containing text."
            else:
                recommendations = recommender.recommend(source_text, method=method, top_k=top_k)

    return render_template(
        "predictor.html",
        recommendations=recommendations,
        source_text=source_text,
        error=error,
        method=method,
        top_k=top_k,
    )


@app.route("/ocr", methods=["GET", "POST"])
def ocr():
    ocr_text = ""
    ocr_error = None
    ocr_warning = None
    ocr_notice = None
    ocr_method = "hybrid_mmr"
    ocr_image_filename = None
    ocr_stats = None
    ocr_telemetry = None
    ocr_keyphrases = []
    ocr_recommendations = []

    if request.method == "POST":
        ocr_method = request.form.get("ocr_method", "hybrid_mmr")
        if ocr_method not in VALID_METHODS:
            ocr_method = "hybrid_mmr"
        action = request.form.get("action", "extract")

        if action == "process":
            ocr_text = (request.form.get("ocr_text") or "").strip()
            existing_image = secure_filename(request.form.get("existing_image") or "")
            if existing_image and allowed_file(existing_image, ALLOWED_IMAGE_EXTENSIONS):
                if (Path(app.config["UPLOAD_FOLDER"]) / existing_image).is_file():
                    ocr_image_filename = existing_image

            if not ocr_text:
                ocr_warning = "No text was found to process. Please upload an image with readable text."
            else:
                ocr_stats = compute_text_stats(ocr_text)
                ocr_keyphrases = build_keyphrase_items(ocr_text, top_n=8)
                if len(ocr_text) >= 20:
                    ocr_recommendations = recommender.recommend(ocr_text, method=ocr_method, top_k=5)
                else:
                    ocr_notice = "Extracted text is under 20 characters; add more text to generate follow-up questions."
        else:
            uploaded = request.files.get("ocr_image")
            if not uploaded or not uploaded.filename:
                ocr_error = "Please choose an image file (PNG, JPG, JPEG, WEBP, BMP, TIFF, or GIF) to extract text."
            elif not allowed_file(uploaded.filename, ALLOWED_IMAGE_EXTENSIONS):
                ocr_error = "Unsupported image format. Upload PNG, JPG, JPEG, WEBP, BMP, TIFF, or GIF."
            else:
                try:
                    saved_path, stored_name = save_uploaded_file(uploaded)
                    ocr_image_filename = stored_name
                    details = extract_image_ocr_details(saved_path, lang="eng")
                    extracted_text = details["text"]
                    has_readable_text = bool(
                        extracted_text.strip() and any(ch.isalnum() for ch in extracted_text)
                    )
                    if not has_readable_text:
                        ocr_warning = (
                            "No text was found in the uploaded image. "
                            "Please upload an image that contains clear, readable text."
                        )
                    else:
                        ocr_text = extracted_text
                        ocr_telemetry = details
                        ocr_stats = compute_text_stats(ocr_text)
                        ocr_keyphrases = build_keyphrase_items(ocr_text, top_n=8)
                        if len(ocr_text.strip()) >= 20:
                            ocr_recommendations = recommender.recommend(
                                ocr_text, method=ocr_method, top_k=5
                            )
                        else:
                            ocr_notice = (
                                "Text was extracted, but fewer than 20 characters were found "
                                "for question generation. You can edit the text below and click Re-process Extracted Text."
                            )
                except Exception as exc:
                    ocr_error = f"OCR extraction failed: {exc}"

    return render_template(
        "ocr.html",
        ocr_text=ocr_text,
        ocr_error=ocr_error,
        ocr_warning=ocr_warning,
        ocr_notice=ocr_notice,
        ocr_method=ocr_method,
        ocr_image_filename=ocr_image_filename,
        ocr_stats=ocr_stats,
        ocr_telemetry=ocr_telemetry,
        ocr_keyphrases=ocr_keyphrases,
        ocr_recommendations=ocr_recommendations,
    )


@app.route("/analyzer", methods=["GET", "POST"])
def analyzer():
    analyzer_text = ""
    analyzer_error = None
    analyzer_stats = None
    analyzer_readability = None
    analyzer_summary = []
    analyzer_keyphrases = []
    analyzer_source_name = None

    if request.method == "POST":
        analyzer_text = (request.form.get("analyzer_text") or "").strip()
        uploaded = request.files.get("analyzer_file")

        if uploaded and uploaded.filename:
            try:
                extracted = extract_document_content(uploaded)
                analyzer_source_name = secure_filename(uploaded.filename)
                if extracted.strip():
                    analyzer_text = (analyzer_text + "\n" + extracted).strip()
                else:
                    analyzer_error = "No readable text was found in the uploaded document."
            except Exception as exc:
                analyzer_error = f"Could not read the document: {exc}"

        if not analyzer_error:
            if len(analyzer_text.split()) < 4:
                analyzer_error = "Enter at least 4 words or upload a document to analyze."
            else:
                analyzer_stats = compute_text_stats(analyzer_text)
                analyzer_readability = recommender.analyze_readability(analyzer_text)
                analyzer_summary = recommender.summarize_text(analyzer_text, top_n=3)
                analyzer_keyphrases = build_keyphrase_items(analyzer_text, top_n=12)

    return render_template(
        "analyzer.html",
        analyzer_text=analyzer_text,
        analyzer_error=analyzer_error,
        analyzer_stats=analyzer_stats,
        analyzer_readability=analyzer_readability,
        analyzer_summary=analyzer_summary,
        analyzer_keyphrases=analyzer_keyphrases,
        analyzer_source_name=analyzer_source_name,
    )


@app.route("/evaluation", methods=["GET", "POST"])
def evaluation():
    top_k = 5
    if request.method == "POST":
        try:
            top_k = int(request.form.get("top_k", 5))
        except (TypeError, ValueError):
            top_k = 5
        top_k = min(8, max(3, top_k))

    eval_error = None
    classifier_report = None
    ranking_report = None

    try:
        classifier_report = benchmark_intent_classifiers("data/questions.csv", n_splits=5)
        ranking_report = benchmark_ranking_methods(recommender, top_k=top_k)
    except Exception as exc:
        eval_error = f"Evaluation benchmark could not run: {exc}"

    return render_template(
        "evaluation.html",
        top_k=top_k,
        eval_error=eval_error,
        classifier_report=classifier_report,
        ranking_report=ranking_report,
    )


if __name__ == "__main__":
    app.run(debug=True)
