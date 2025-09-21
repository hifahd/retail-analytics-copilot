"""
Simple TF-IDF based document retrieval system.
Loads markdown docs from docs/ folder, chunks by paragraphs.
Returns top-k chunks with scores and source tracking.
"""

from typing import List, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import re

class SimpleRetriever:
    """TF-IDF based document retriever for local markdown files"""

    def __init__(self, docs_path: str = "docs/"):
        """Initialize with path to markdown documents"""
        self.docs_path = docs_path
        self.chunks = []  # List of {id, content, source, vector_idx}
        self.vectorizer = None
        self.tfidf_matrix = None

    def load_documents(self) -> None:
        """Load and chunk all markdown files in docs_path"""
        self.chunks = []

        if not os.path.exists(self.docs_path):
            return

        for filename in os.listdir(self.docs_path):
            if filename.endswith('.md'):
                filepath = os.path.join(self.docs_path, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()

                    source = filename[:-3]  # Remove .md extension
                    file_chunks = self.chunk_documents(content, source)
                    self.chunks.extend(file_chunks)
                except Exception as e:
                    print(f"Warning: Could not load {filename}: {e}")
                    continue

    def chunk_documents(self, text: str, source: str) -> List[Dict]:
        """Split document into paragraph-level chunks"""
        chunks = []

        # Split by double newlines (paragraphs)
        paragraphs = re.split(r'\n\s*\n', text)

        for i, paragraph in enumerate(paragraphs):
            # Clean and filter empty chunks
            content = paragraph.strip()
            if len(content) > 10:  # Minimum content length
                chunk = {
                    "id": f"{source}::chunk{i}",
                    "content": content,
                    "source": source,
                    "vector_idx": None  # Will be set during indexing
                }
                chunks.append(chunk)

        return chunks

    def build_index(self) -> None:
        """Build TF-IDF index from loaded chunks"""
        if not self.chunks:
            return

        # Extract content for vectorization
        chunk_contents = [chunk["content"] for chunk in self.chunks]

        # Create TF-IDF vectorizer with simple settings
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),  # Unigrams and bigrams
            lowercase=True
        )

        # Fit and transform
        self.tfidf_matrix = self.vectorizer.fit_transform(chunk_contents)

        # Update chunks with vector indices
        for i, chunk in enumerate(self.chunks):
            chunk["vector_idx"] = i

    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Return top-k relevant chunks with scores"""
        if not self.vectorizer or self.tfidf_matrix is None:
            return []

        if not query.strip():
            return []

        # Transform query to vector
        query_vector = self.vectorizer.transform([query])

        # Compute cosine similarities
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        # Get top-k indices
        top_indices = similarities.argsort()[-k:][::-1]

        # Build result list
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include non-zero similarities
                chunk = self.chunks[idx]
                result = {
                    "id": chunk["id"],
                    "content": chunk["content"],
                    "source": chunk["source"],
                    "score": float(similarities[idx])
                }
                results.append(result)

        return results

    def initialize(self) -> None:
        """Load documents and build index"""
        self.load_documents()
        self.build_index()