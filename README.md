# HR Policy & Onboarding Assistant (Streamlit Cloud Edition)

Ultra-lightweight (<100 MB RAM) internal HR Policy chatbot designed specifically for **Streamlit Community Cloud** (100% crash-free without PyTorch or SQLite dependency issues).

## Features
- **Zero-Cost Local Search:** Uses `scikit-learn` TF-IDF n-gram cosine similarity + keyword overlap (works without any API key).
- **Optional Gemini AI Mode:** Add your free `GEMINI_API_KEY` in Streamlit Secrets or sidebar for conversational grounded answers.
- **Exact Citations & Guardrails:** Displays PDF filename, exact page number, match score, and blocks out-of-policy questions.

## How to Deploy on Streamlit Community Cloud (Free)
1. Push all files from this folder to a **GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repo and set **Main file path** to `streamlit_app.py`.
4. (Optional) Under **Advanced settings -> Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_free_gemini_key"
   ```
5. Click **Deploy**!
