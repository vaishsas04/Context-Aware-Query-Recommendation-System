import csv
import io
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

DOCUMENT_EXTENSIONS = {".txt", ".pdf", ".docx"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp", ".gif"}
SUPPORTED_EXTENSIONS = DOCUMENT_EXTENSIONS | IMAGE_EXTENSIONS

COMMON_OCR_LANGUAGES = {
    "eng": "English",
    "hin": "Hindi",
    "spa": "Spanish",
    "fra": "French",
    "deu": "German",
    "ita": "Italian",
    "por": "Portuguese",
    "ara": "Arabic",
    "rus": "Russian",
    "jpn": "Japanese",
    "kor": "Korean",
    "chi_sim": "Chinese (Simplified)",
    "chi_tra": "Chinese (Traditional)",
    "tam": "Tamil",
    "tel": "Telugu",
    "mar": "Marathi",
    "ben": "Bengali",
    "guj": "Gujarati",
    "kan": "Kannada",
    "mal": "Malayalam",
    "pan": "Punjabi",
    "urd": "Urdu",
}


def find_tesseract_command():
    """Return the path to the Tesseract OCR executable if available."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd

    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd

    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ]
    for candidate in common_paths:
        if Path(candidate).is_file():
            return candidate

    return None


def get_available_ocr_languages():
    """Return a list of (code, label) tuples for installed Tesseract languages."""
    tesseract_cmd = find_tesseract_command()
    if not tesseract_cmd:
        return [("eng", "English (eng)")]

    try:
        result = subprocess.run(
            [tesseract_cmd, "--list-langs"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if result.returncode != 0:
            return [("eng", "English (eng)")]

        codes = []
        for line in result.stdout.splitlines():
            code = line.strip()
            if not code or code.startswith("List of available languages"):
                continue
            if code == "osd" or "\\" in code or "/" in code:
                continue
            codes.append(code)

        if not codes:
            return [("eng", "English (eng)")]

        preferred = [c for c in COMMON_OCR_LANGUAGES if c in codes]
        others = sorted(c for c in codes if c not in COMMON_OCR_LANGUAGES)
        ordered = preferred + others
        return [
            (c, f"{COMMON_OCR_LANGUAGES[c]} ({c})" if c in COMMON_OCR_LANGUAGES else c)
            for c in ordered
        ]
    except Exception:
        return [("eng", "English (eng)")]


def get_ocr_status():
    """Return availability details for Tesseract OCR."""
    cmd = find_tesseract_command()
    if not cmd:
        return {"available": False, "engine": "Tesseract OCR not found"}

    try:
        result = subprocess.run(
            [cmd, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        first_line = (result.stdout.splitlines() or ["Tesseract OCR"])[0].strip()
        return {"available": True, "engine": first_line}
    except Exception:
        return {"available": True, "engine": "Tesseract OCR"}


def _prepare_ocr_image(file_path):
    """
    Apply lightweight Pillow preprocessing (EXIF transpose, grayscale,
    autocontrast, and upscaling for small images) when Pillow is installed.
    Returns (path_to_scan, temp_path_to_cleanup_or_None, was_preprocessed).
    """
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return str(file_path), None, False

    try:
        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img)
            gray = ImageOps.grayscale(img)
            enhanced = ImageOps.autocontrast(gray, cutoff=1)
            width, height = enhanced.size
            if width > 0 and width < 900:
                scale = min(2.0, 900.0 / width)
                new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
                resampling = getattr(Image, "Resampling", Image).BICUBIC
                enhanced = enhanced.resize(new_size, resampling)

            fd, tmp_name = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            enhanced.save(tmp_name, format="PNG")
            return tmp_name, tmp_name, True
    except Exception:
        return str(file_path), None, False


def _parse_tesseract_tsv(tsv_output):
    """Reconstruct readable text and confidence telemetry from Tesseract TSV output."""
    reader = csv.DictReader(io.StringIO(tsv_output), delimiter="\t")
    lines_map = {}
    confidences = []
    low_conf_count = 0

    for row in reader:
        word = (row.get("text") or "").strip()
        if not word:
            continue
        try:
            conf = float(row.get("conf", -1))
        except (TypeError, ValueError):
            conf = -1.0

        if conf >= 0:
            confidences.append(conf)
            if conf < 60:
                low_conf_count += 1

        line_key = (
            row.get("block_num", "0"),
            row.get("par_num", "0"),
            row.get("line_num", "0"),
        )
        lines_map.setdefault(line_key, []).append(word)

    reconstructed_lines = []
    prev_par = None
    for (block_num, par_num, _line_num), words in lines_map.items():
        par_key = (block_num, par_num)
        if prev_par is not None and par_key != prev_par:
            reconstructed_lines.append("")
        reconstructed_lines.append(" ".join(words))
        prev_par = par_key

    text = "\n".join(reconstructed_lines).strip()
    mean_conf = round(sum(confidences) / len(confidences), 1) if confidences else 0.0
    return {
        "text": text,
        "mean_confidence": mean_conf,
        "recognized_words": len(confidences),
        "low_confidence_words": low_conf_count,
    }


def extract_image_ocr_details(file_path, lang="eng", psm="3"):
    """Extract text and word-level confidence metrics from an image via Tesseract OCR."""
    tesseract_cmd = find_tesseract_command()
    if not tesseract_cmd:
        raise RuntimeError(
            "Tesseract OCR executable was not found. Install Tesseract OCR or set TESSERACT_CMD."
        )

    safe_lang = (lang or "eng").strip()
    if not re.fullmatch(r"[a-zA-Z0-9_+]+", safe_lang):
        safe_lang = "eng"

    safe_psm = str(psm or "3").strip()
    if safe_psm not in {"3", "4", "6", "11", "12"}:
        safe_psm = "3"

    scan_path, tmp_path, preprocessed = _prepare_ocr_image(file_path)
    try:
        result = subprocess.run(
            [
                tesseract_cmd,
                scan_path,
                "stdout",
                "-l",
                safe_lang,
                "--psm",
                safe_psm,
                "tsv",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

    if result.returncode != 0:
        err_msg = result.stderr.strip() or "Tesseract OCR could not process the image."
        raise RuntimeError(err_msg)

    parsed = _parse_tesseract_tsv(result.stdout)
    parsed["preprocessed"] = preprocessed
    return parsed


def extract_text_from_image(file_path, lang="eng", psm="3"):
    """Extract text from an image file using Tesseract OCR."""
    return extract_image_ocr_details(file_path, lang=lang, psm=psm)["text"]


def extract_text(file_path, ocr_lang="eng", ocr_psm="3"):
    """Extract text from TXT, PDF, DOCX, or supported image files (via OCR)."""
    extension = Path(file_path).suffix.lower()

    if extension == ".txt":
        return Path(file_path).read_text(encoding="utf-8", errors="ignore")

    if extension == ".pdf":
        # pyrefly: ignore[missing-import]
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if extension == ".docx":
        # pyrefly: ignore[missing-import]
        from docx import Document
        document = Document(file_path)
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        # Also extract text from tables.
        for table in document.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(paragraphs)

    if extension in IMAGE_EXTENSIONS:
        return extract_text_from_image(file_path, lang=ocr_lang, psm=ocr_psm)

    raise ValueError("Unsupported file format.")
