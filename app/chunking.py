"""Word-window chunking with overlap. Page-aware: caller passes (page, text)."""
from . import config


def chunk_pages(pages, chunk_words=None, overlap=None):
    """pages: list[(page_number, text)] -> list[dict(page, position, text)]"""
    chunk_words = chunk_words or config.CHUNK_WORDS
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP_WORDS
    step = max(1, chunk_words - overlap)
    out, pos = [], 0
    for page, text in pages:
        words = (text or "").split()
        if not words:
            continue
        for start in range(0, len(words), step):
            piece = words[start:start + chunk_words]
            if len(piece) < 5 and out and out[-1]["page"] == page:
                out[-1]["text"] += " " + " ".join(piece)
                break
            out.append({"page": page, "position": pos, "text": " ".join(piece)})
            pos += 1
            if start + chunk_words >= len(words):
                break
    return out
