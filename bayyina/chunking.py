
"""Offset-preserving chunker."""
from __future__ import annotations

from bayyina.types import Chunk


def chunk_text(
    doc_id: str,
    text: str,
    max_chars: int = 500,
    overlap: int = 50,
) -> list[Chunk]:

    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Invalid max_chars or overlap")

    if not text or not text.strip():
        return []

    chunks = []
    n = len(text)
    start = 0

    # Skip leading whitespace
    while start < n and text[start].isspace():
        start += 1

    while start < n:

        # Final chunk: take the remaining text
        if n - start <= max_chars:
            raw_end = n

        else:
            window = text[start:start + max_chars]
            min_cut = max_chars // 2

            # Priority 1: paragraph break
            paragraph_cuts = [
                i + 2
                for i in range(min_cut, max_chars - 1)
                if window[i:i + 2] == "\n\n"
            ]

            if paragraph_cuts:
                cut = max(paragraph_cuts)

            else:
                # Priority 2: sentence endings
                sentence_marks = ".!?؟۔\n"
                sentence_cuts = [
                    i + 1
                    for i in range(min_cut, len(window))
                    if window[i] in sentence_marks
                ]

                if sentence_cuts:
                    cut = max(sentence_cuts)

                else:
                    # Priority 3: whitespace
                    space_cuts = [
                        i + 1
                        for i in range(min_cut, len(window))
                        if window[i].isspace()
                    ]

                    if space_cuts:
                        cut = max(space_cuts)
                    else:
                        # Priority 4: hard cut
                        cut = max_chars

            raw_end = start + cut

        # Remove trailing whitespace from the chunk
        end = raw_end
        while end > start and text[end - 1].isspace():
            end -= 1

        # Safety: skip empty chunks
        if end <= start:
            start = raw_end
            while start < n and text[start].isspace():
                start += 1
            continue

        chunk_text_value = text[start:end]

        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}#{len(chunks)}",
                start=start,
                end=end,
                text=chunk_text_value,
            )
        )

        if raw_end >= n:
            break

        # Was the cut in the middle of a word?
        mid_word_cut = (
            raw_end > 0
            and raw_end < n
            and not text[raw_end - 1].isspace()
            and not text[raw_end].isspace()
        )

        next_start = max(start + 1, end - overlap)

        if not mid_word_cut:
            # Start at a word boundary
            while next_start < n and text[next_start].isspace():
                next_start += 1

            if next_start < n and next_start > 0:
                if not text[next_start - 1].isspace():
                    while next_start < n and not text[next_start].isspace():
                        next_start += 1

                    while next_start < n and text[next_start].isspace():
                        next_start += 1

        start = next_start

    return chunks
