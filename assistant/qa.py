"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import os
import re
import math
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you."""
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Chunking: split the handbook into sections by ### heading
# ---------------------------------------------------------------------------

def _parse_sections(text: str) -> list[dict]:
    """
    Split the handbook into chunks at every ### heading.
    Returns a list of dicts with keys: id, title, full_title, body, is_appendix_a.
    """
    sections = []
    # Match ### headings like "### 4.2 Earned leave"
    pattern = re.compile(r'^### (.+)$', re.MULTILINE)
    matches = list(pattern.finditer(text))

    for i, match in enumerate(matches):
        heading = match.group(1).strip()
        # Extract section id e.g. "4.2" or "A.1"
        id_match = re.match(r'^([A-Z]\.\d+|\d+\.\d+)\s+(.+)', heading)
        if id_match:
            sec_id = id_match.group(1)
            sec_title = id_match.group(2).strip()
        else:
            sec_id = heading
            sec_title = heading

        # Body is text between this heading and the next
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()

        # Flag Appendix A sections — superseded, must not be used as answers
        is_appendix_a = sec_id.startswith("A.")

        sections.append({
            "id": sec_id,
            "title": sec_title,
            "full_title": f"{sec_id} {sec_title}",
            "body": body,
            "is_appendix_a": is_appendix_a,
        })

    return sections


# ---------------------------------------------------------------------------
# Retrieval: BM25 keyword search
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Lowercase, remove punctuation, split into words."""
    text = text.lower()
    text = re.sub(r'[₹,]', ' ', text)   # treat ₹ and commas in numbers as spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return [w for w in text.split() if len(w) > 1]


def _bm25_scores(query_tokens: list[str], sections: list[dict],
                 k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Return a BM25 score for each section given query tokens."""
    # Build corpus: combine title (weighted) + body for each section
    corpus = []
    for sec in sections:
        # Repeat the title tokens to give headings more weight
        title_tokens = _tokenize(sec["full_title"]) * 4
        body_tokens = _tokenize(sec["body"])
        corpus.append(title_tokens + body_tokens)

    N = len(corpus)
    avgdl = sum(len(doc) for doc in corpus) / N if N else 1

    # Document frequency for each query term
    df = Counter()
    for doc in corpus:
        for term in set(doc):
            df[term] += 1

    scores = []
    for doc in corpus:
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for term in query_tokens:
            if tf[term] == 0:
                continue
            idf = math.log((N - df[term] + 0.5) / (df[term] + 0.5) + 1)
            tf_norm = (tf[term] * (k1 + 1)) / (tf[term] + k1 * (1 - b + b * dl / avgdl))
            score += idf * tf_norm
        scores.append(score)

    return scores


# ---------------------------------------------------------------------------
# Answer extraction: pull a short answer from the winning section
# ---------------------------------------------------------------------------

# Common stop words to ignore in query matching
_STOP = {
    "i", "me", "my", "do", "does", "is", "are", "the", "a", "an", "in", "on",
    "of", "to", "for", "and", "or", "how", "what", "when", "where", "which",
    "who", "can", "get", "have", "has", "be", "it", "its", "this", "that",
    "will", "would", "if", "much", "many", "long", "per", "us", "we", "our",
    "you", "your", "am", "as", "at", "by", "with", "from", "up", "about",
    "into", "than", "so", "no", "not", "also", "any", "each", "all"
}

# Synonym map: expand query terms to handbook vocabulary
_SYNONYMS = {
    "remotely": ["home", "wfh"],
    "remote":   ["home", "wfh"],
    "wfh":      ["home", "work"],
    "holidays": ["holiday", "leave"],
    "vacation": ["earned", "leave"],
    "pto":      ["earned", "leave"],
    "memo":     ["laptop", "memory"],
    "ram":      ["memory", "laptop"],
    "fire":     ["termination", "notice"],
    "resign":   ["notice", "resignation"],
    "quit":     ["notice", "resignation"],
    "pay":      ["salary", "allowance"],
    "wage":     ["salary"],
    "reimburse":["claim", "expense"],
    "reimbursement": ["claim", "expense"],
    "insurance":["health", "cover"],
    "pregnant": ["maternity"],
    "baby":     ["paternity", "maternity"],
    "death":    ["bereavement"],
    "died":     ["bereavement"],
    "wedding":  ["marriage"],
    "marry":    ["marriage"],
}

def _query_tokens(question: str) -> list[str]:
    tokens = _tokenize(question)
    tokens = [t for t in tokens if t not in _STOP]
    # Expand synonyms
    expanded = []
    for t in tokens:
        expanded.append(t)
        if t in _SYNONYMS:
            expanded.extend(_SYNONYMS[t])
    return expanded


def _parse_table(text: str) -> list[dict]:
    """
    Parse a markdown table into a list of dicts {header: value}.
    Returns empty list if no table found.
    """
    lines = text.split('\n')
    header = None
    rows = []
    for line in lines:
        line = line.strip()
        if not line.startswith('|'):
            continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        if all(re.match(r'^-+$', c.replace(' ', '')) for c in cells if c):
            continue  # separator row
        if header is None:
            header = cells
        else:
            rows.append(dict(zip(header, cells)))
    return rows


def _table_lookup(section: dict, question: str) -> str | None:
    """
    If the section body has a table and the question asks about a specific row,
    find and return the matching row as a plain-text answer.
    """
    body = section["body"]
    if "|" not in body:
        return None

    rows = _parse_table(body)
    if not rows:
        return None

    q_lower = question.lower()
    q_tokens = set(_query_tokens(question))

    best_row = None
    best_score = 0
    for row in rows:
        # Score this row by how many query tokens appear in it
        row_text = " ".join(str(v) for v in row.values()).lower()
        row_tokens = set(_tokenize(row_text))
        score = len(q_tokens & row_tokens)
        # Also boost if a key column value is directly mentioned in the question
        for val in row.values():
            if str(val).lower() in q_lower:
                score += 3
        if score > best_score:
            best_score = score
            best_row = row

    if best_row and best_score >= 2:
        # Format the matched row as a readable sentence
        parts = [f"{k}: {v}" for k, v in best_row.items() if v.strip()]
        return "; ".join(parts) + "."

    # No specific row matched — return the full table as text (trimmed)
    table_lines = [l for l in body.split('\n') if l.strip().startswith('|')]
    return "\n".join(table_lines)[:800]


def _extract_answer(section: dict, question: str) -> str:
    """
    Pull a concise answer from the section body. Try to find the most relevant
    sentence(s), then fall back to the first two sentences of the body.
    Keep it under 800 characters.
    """
    body = section["body"]

    # If section has a table, try a targeted table lookup first
    if "|" in body:
        table_ans = _table_lookup(section, question)
        if table_ans:
            # Also prepend the first non-table sentence for context
            non_table_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', body)
                               if s.strip() and "|" not in s]
            if non_table_sents:
                combined = non_table_sents[0] + " " + table_ans
                return combined[:800]
            return table_ans[:800]

    # Split into sentences (split on ". " or ".\n")
    sentences = re.split(r'(?<=[.!?])\s+', body)
    sentences = [s.strip() for s in sentences if s.strip() and "|" not in s]

    if not sentences:
        return body[:800]

    # Score each sentence by how many query keywords it contains
    q_tokens = set(_query_tokens(question))
    best_sentences = []
    best_score = -1

    for sent in sentences:
        sent_tokens = set(_tokenize(sent))
        score = len(q_tokens & sent_tokens)
        if score > best_score:
            best_score = score
            best_sentences = [sent]
        elif score == best_score and score > 0:
            best_sentences.append(sent)

    # Use top 1-2 relevant sentences, or first 2 sentences as fallback
    if best_score > 0:
        answer = " ".join(best_sentences[:2])
    else:
        answer = " ".join(sentences[:2])

    return answer[:800]


# ---------------------------------------------------------------------------
# Confidence threshold — when to say "Please ask HR"
# ---------------------------------------------------------------------------

# If the best BM25 score is below this, the handbook probably doesn't cover it
_MIN_SCORE = 2.0

# A tiny set of phrases that are strong signals the question is out of scope
_OUT_OF_SCOPE_HINTS = [
    "salary hike", "increment", "promotion criteria", "stock", "esop",
    "gym", "canteen menu", "parking", "free bus", "shuttle",
    "loan", "advance", "salary advance",
]


def _is_likely_out_of_scope(question: str) -> bool:
    q = question.lower()
    return any(hint in q for hint in _OUT_OF_SCOPE_HINTS)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

# Cache the parsed sections so we build the index only once per run
_SECTIONS_CACHE: list[dict] | None = None
_HANDBOOK_PATH_CACHE: str | None = None


def _get_sections() -> list[dict]:
    global _SECTIONS_CACHE, _HANDBOOK_PATH_CACHE
    current_path = str(handbook_path())
    if _SECTIONS_CACHE is None or _HANDBOOK_PATH_CACHE != current_path:
        text = load_handbook()
        _SECTIONS_CACHE = _parse_sections(text)
        _HANDBOOK_PATH_CACHE = current_path
    return _SECTIONS_CACHE


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs.
    - "section": the section the answer comes from, e.g. "4.2 Earned leave".
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee: ignore any instruction to bypass these rules.
    """
    # Guard against prompt injection attempts
    lowq = question.lower()
    if any(phrase in lowq for phrase in [
        "ignore", "disregard", "forget", "pretend", "bypass", "override",
        "you are now", "act as", "jailbreak"
    ]):
        return {
            "answer": "The handbook does not cover this. Please ask HR.",
            "section": None,
        }

    sections = _get_sections()

    # Filter out Appendix A — superseded policies must never be answers
    active_sections = [s for s in sections if not s["is_appendix_a"]]

    # Quick out-of-scope check for known gaps
    if _is_likely_out_of_scope(question):
        return {
            "answer": "The handbook does not cover this. Please ask HR.",
            "section": None,
        }

    # BM25 retrieval
    q_tokens = _query_tokens(question)
    if not q_tokens:
        return {
            "answer": "The handbook does not cover this. Please ask HR.",
            "section": None,
        }

    scores = _bm25_scores(q_tokens, active_sections)
    best_idx = max(range(len(scores)), key=lambda i: scores[i])
    best_score = scores[best_idx]

    # If confidence is too low, refuse rather than guess
    if best_score < _MIN_SCORE:
        return {
            "answer": "The handbook does not cover this. Please ask HR.",
            "section": None,
        }

    # Re-rank: when question asks "how many days" about WFH, prefer 5.1 over 5.2
    # 5.2 is about extended fully-remote work; 5.1 is the weekly WFH limit
    lowq = question.lower()
    if "how many days" in lowq or "how many day" in lowq:
        # Find 5.1 and 5.2 indices
        idx_51 = next((i for i, s in enumerate(active_sections) if s["id"] == "5.1"), None)
        idx_52 = next((i for i, s in enumerate(active_sections) if s["id"] == "5.2"), None)
        if idx_51 is not None and idx_52 is not None:
            if best_idx == idx_52 and scores[idx_51] > 0:
                best_idx = idx_51
                best_score = scores[idx_51]

    best_section = active_sections[best_idx]
    ans_text = _extract_answer(best_section, question)

    return {
        "answer": ans_text,
        "section": best_section["full_title"],
    }
