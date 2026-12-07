from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    spacy = importlib.import_module("spacy")
except ImportError:
    spacy = None


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using spaCy, with a regex fallback."""
    text = " ".join(text.split())
    if not text:
        return []

    if spacy is not None:
        try:
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]
        except Exception:
            pass

    import re

    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    return [piece.strip() for piece in pieces if piece.strip()]


def semantic_chunk(text: str, threshold: float = 0.75,
                   model_name: str = "all-MiniLM-L6-v2") -> list[str]:
    """
    Split text at sentence boundaries where semantic similarity drops.

    Lower thresholds create more, smaller chunks; higher thresholds create
    fewer, larger chunks.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []
    if len(sentences) == 1:
        return sentences

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)

    chunks: list[str] = []
    current = [sentences[0]]

    for i in range(1, len(sentences)):
        similarity = float(cosine_similarity([embeddings[i - 1]], [embeddings[i]])[0][0])
        if similarity >= threshold:
            current.append(sentences[i])
        else:
            chunks.append(" ".join(current))
            current = [sentences[i]]

    chunks.append(" ".join(current))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Perform semantic text chunking")
    parser.add_argument("input", type=Path, help="Path to a text file")
    parser.add_argument("--threshold", type=float, default=0.75,
                        help="Similarity threshold from -1 to 1 (default: 0.75)")
    parser.add_argument("--model", default="all-MiniLM-L6-v2",
                        help="SentenceTransformers model name")
    parser.add_argument("--output", type=Path, help="Optional output text file")
    args = parser.parse_args()

    if not -1 <= args.threshold <= 1:
        parser.error("--threshold must be between -1 and 1")

    text = args.input.read_text(encoding="utf-8")
    chunks = semantic_chunk(text, threshold=args.threshold, model_name=args.model)

    rendered = "\n\n".join(f"Chunk {i}:\n{chunk}" for i, chunk in enumerate(chunks, 1))
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
