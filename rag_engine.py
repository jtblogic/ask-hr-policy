import os
import re
import json
from typing import List, Dict, Any
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

STOPWORDS = {
    "what", "is", "the", "are", "for", "how", "many", "can", "i", "get",
    "in", "a", "an", "of", "to", "and", "or", "on", "with", "policy",
    "allowed", "kya", "hai", "kitne", "din", "ka", "ki", "ke", "mein",
    "mujhe", "milegi", "milega", "hota", "hoti", "kar", "sakte", "hain"
}

HINGLISH_HR_MAP = {
    "chutti": "leave casual sick privilege",
    "chuttiyan": "leave casual sick privilege holidays",
    "holiday": "public holidays leave",
    "bemar": "sick leave medical certificate",
    "bimar": "sick leave medical certificate",
    "tabiyat": "sick leave medical certificate",
    "ghar": "work from home wfh hybrid",
    "wfh": "work from home hybrid",
    "office": "working hours office collaboration",
    "timing": "working hours flexible window",
    "samay": "working hours",
    "late": "late arrival deduction",
    "der": "late arrival deduction",
    "tankhwah": "salary disbursement payroll",
    "salary": "salary disbursement payroll",
    "pagar": "salary disbursement payroll",
    "paisa": "reimbursement salary claims",
    "kharcha": "reimbursement travel meal claims",
    "notice": "notice period resignation buyout",
    "resign": "resignation notice period",
    "chhodne": "resignation notice period",
    "probation": "probation period confirmation",
    "permanent": "confirmation evaluation probation",
    "documents": "onboarding documentation pan aadhaar",
    "joining": "onboarding probation documentation",
    "laptop": "it asset allocation",
    "fnf": "full final settlement",
    "settlement": "full final settlement",
}


class LightweightHRPolicyRAG:
    def __init__(self, store_path: str = "./hr_index_store.json"):
        self.store_path = store_path
        self.chunks: List[Dict[str, Any]] = []
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.tfidf_matrix = None
        self.similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.18"))
        self._load_store()

    def _load_store(self):
        if os.path.exists(self.store_path):
            try:
                with open(self.store_path, "r", encoding="utf-8") as f:
                    self.chunks = json.load(f)
                self._rebuild_index()
            except Exception:
                self.chunks = []

    def _save_store(self):
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    def _rebuild_index(self):
        if not self.chunks:
            self.tfidf_matrix = None
            return
        corpus = [c["text"] for c in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def _chunk_text(self, text: str, chunk_size: int = 750, overlap: int = 150) -> List[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        chunks = []
        start = 0
        while start < len(cleaned):
            end = start + chunk_size
            chunks.append(cleaned[start:end])
            start += chunk_size - overlap
        return chunks

    def _expand_hinglish_query(self, query: str) -> str:
        words = re.findall(r"[a-zA-Z0-9]+", query.lower())
        expanded_terms = [HINGLISH_HR_MAP[w] for w in words if w in HINGLISH_HR_MAP]
        if expanded_terms:
            return f"{query} {' '.join(expanded_terms)}"
        return query

    def _extract_keywords(self, text: str) -> set:
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return {w for w in words if len(w) > 1 and w not in STOPWORDS}

    def ingest_pdf(self, file_path: str, filename: str) -> Dict[str, Any]:
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)

        # Remove old entries for the same file if re-uploaded
        self.chunks = [c for c in self.chunks if c["source"] != filename]

        new_count = 0
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            page_chunks = self._chunk_text(raw_text)
            for chunk_idx, chunk in enumerate(page_chunks):
                self.chunks.append({
                    "source": filename,
                    "page": page_idx,
                    "chunk": chunk_idx + 1,
                    "text": chunk,
                })
                new_count += 1

        self._rebuild_index()
        self._save_store()

        return {
            "filename": filename,
            "pages_processed": total_pages,
            "chunks_indexed": new_count,
        }

    def delete_document(self, filename: str):
        self.chunks = [c for c in self.chunks if c["source"] != filename]
        self._rebuild_index()
        self._save_store()

    def list_documents(self) -> List[Dict[str, Any]]:
        summary: Dict[str, set] = {}
        for c in self.chunks:
            summary.setdefault(c["source"], set()).add(c["page"])
        return [
            {"filename": src, "indexed_pages": len(pages)}
            for src, pages in sorted(summary.items())
        ]

    def query(self, question: str, api_key: str = "") -> Dict[str, Any]:
        if not self.chunks or self.tfidf_matrix is None:
            return {
                "answer": "Abhi tak koi bhi HR Policy PDF upload nahi ki gayi hai. Kripya pehle left sidebar se company policy PDF upload karein.",
                "citations": [],
                "guardrail_triggered": True,
                "reason": "NO_DOCUMENTS_INDEXED",
            }

        normalized_query = self._expand_hinglish_query(question)
        q_vec = self.vectorizer.transform([normalized_query])
        tfidf_scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        q_keywords = self._extract_keywords(normalized_query)
        scored_chunks = []

        for idx, chunk in enumerate(self.chunks):
            vec_sim = float(tfidf_scores[idx])
            doc_lower = chunk["text"].lower()

            kw_hits = sum(1 for kw in q_keywords if re.search(rf"\b{re.escape(kw)}\b", doc_lower))
            kw_ratio = (kw_hits / len(q_keywords)) if q_keywords else 0.0

            hybrid_score = round((0.60 * vec_sim) + (0.40 * kw_ratio), 3)

            if hybrid_score >= self.similarity_threshold and (kw_hits > 0 or vec_sim >= 0.25):
                scored_chunks.append({
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "similarity": min(0.99, hybrid_score),
                })

        scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)
        valid_chunks = scored_chunks[:3]

        if not valid_chunks:
            return {
                "answer": "Mujhe uploaded HR policy documents mein is sawal ka koi verified reference nahi mila. Kripya HR team se directly contact karein.",
                "citations": [],
                "guardrail_triggered": True,
                "reason": "LOW_HYBRID_SCORE",
            }

        citations = [
            {
                "id": idx + 1,
                "source": item["source"],
                "page": item["page"],
                "similarity": item["similarity"],
                "excerpt": item["text"][:260] + ("..." if len(item["text"]) > 260 else ""),
            }
            for idx, item in enumerate(valid_chunks)
        ]

        active_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if active_key and HAS_GENAI:
            try:
                answer_text = self._generate_grounded_answer(question, valid_chunks, active_key)
            except Exception:
                answer_text = self._extractive_grounded_answer(normalized_query, valid_chunks)
        else:
            answer_text = self._extractive_grounded_answer(normalized_query, valid_chunks)

        return {
            "answer": answer_text,
            "citations": citations,
            "guardrail_triggered": False,
            "reason": "GROUNDED_HYBRID_MATCH",
        }

    def _generate_grounded_answer(self, question: str, chunks: List[Dict[str, Any]], api_key: str) -> str:
        context_blocks = [
            f"[Citation {idx} | File: {c['source']} | Page: {c['page']}]\n{c['text']}"
            for idx, c in enumerate(chunks, start=1)
        ]
        context_str = "\n\n".join(context_blocks)

        system_instruction = (
            "You are a strict internal HR Policy & Onboarding Assistant. "
            "HALLUCINATION GUARDRAIL RULES:\n"
            "1. Answer ONLY using facts explicitly stated in the provided Context blocks.\n"
            "2. Every claim MUST include inline citation tags like [File: name.pdf, Page X].\n"
            "3. If the exact answer is not present in the Context, reply strictly: "
            "'Uploaded HR policy documents mein iski jankari uplabdh nahi hai.'\n"
            "4. Never guess, assume, or use outside HR knowledge."
        )

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"Context:\n{context_str}\n\nEmployee Question: {question}",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
            ),
        )
        return response.text.strip()

    def _extractive_grounded_answer(self, normalized_query: str, chunks: List[Dict[str, Any]]) -> str:
        q_keywords = self._extract_keywords(normalized_query)
        lines = ["Uploaded HR policy documents ke mutabik verified jankari:\n"]

        for c in chunks[:2]:
            sentences = re.split(r"(?<=[.!?])\s+", c["text"])
            matched_sents = [
                s for s in sentences
                if any(re.search(rf"\b{re.escape(kw)}\b", s.lower()) for kw in q_keywords)
            ]
            snippet = " ".join(matched_sents[:2]) if matched_sents else c["text"][:300]
            lines.append(f"• {snippet} [Source: {c['source']}, Page {c['page']}]")

        return "\n".join(lines)
