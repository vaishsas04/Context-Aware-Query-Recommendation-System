# Context-Aware Next-Best-Question Predictor & NLP/OCR Studio

An M.Tech NLP & Machine Learning Flask workspace featuring four modular components:
1. **Next Best Question Predictor (`/predictor`)** — Dynamic question generation from typed text or TXT/PDF/DOCX documents with **TF-IDF + MMR Diversity**, **TF-IDF Baseline**, and **Semantic (Sentence-BERT / LSA TruncatedSVD) + MMR** ranking, plus per-question intent classification with confidence scores.
2. **Image OCR Extractor & Processor (`/ocr`)** — Extracts text from uploaded images (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, `TIFF`, `GIF`) via Tesseract OCR (`tsv` telemetry for mean word confidence and low-confidence word count, plus optional Pillow image preprocessing) and processes the extracted text into keyphrases and follow-up questions.
3. **Document & Keyphrase Analyzer (`/analyzer`)** — Computes text metrics, lexical diversity (TTR), average sentence length, estimated reading time, **TextRank Extractive Summary**, hybrid **TF-IDF + TextRank** keyphrases, and an interactive **SVG Pie Chart** visualization.
4. **Model Evaluation & Ablation Benchmark (`/evaluation`)** — Runs **5-Fold Stratified Cross-Validation** comparing four supervised intent classifiers (Logistic Regression, LinearSVC, Multinomial Naive Bayes, Random Forest) with confusion matrix inspection, plus an **IR Ranking Ablation Study** reporting **Precision@K**, **Concept Recall@K**, **MRR**, **NDCG@K**, and **Intra-List Diversity (ILD)**.

## 1. Requirements
- Python 3.9 or newer
- Tesseract OCR installed (for the `/ocr` component)

## 2. Setup
```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Core installation without Sentence-BERT:
```bash
pip install Flask scikit-learn pandas numpy pypdf python-docx Pillow pytesseract
```

## 3. Run
```bash
python app.py
```
Open the local URL printed in the terminal (usually `http://127.0.0.1:5000`).

## 4. Folder Structure
```text
nlp and ml/
├── app.py
├── recommender.py
├── document_reader.py
├── evaluator.py
├── requirements.txt
├── README.md
├── data/
│   └── questions.csv
├── templates/
│   ├── index.html
│   ├── predictor.html
│   ├── ocr.html
│   ├── analyzer.html
│   └── evaluation.html
├── static/
│   └── style.css
└── uploads/
```
