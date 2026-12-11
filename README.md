# HR Policy & Onboarding Assistant (Streamlit Cloud Edition)

Ultra-lightweight (<100 MB RAM) internal HR Policy chatbot designed specifically for **Streamlit Community Cloud** (100% crash-free without PyTorch or SQLite dependency issues).

## Features
- **Zero-Cost Local Search:** Uses `scikit-learn` TF-IDF n-gram cosine similarity + keyword overlap (works without any API key).
- **Optional Gemini AI Mode:** Add your free `GEMINI_API_KEY` in Streamlit Secrets or sidebar for conversational grounded answers.
- **Exact Citations & Guardrails:** Displays PDF filename, exact page number, match score, and blocks out-of-policy questions.
