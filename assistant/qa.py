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
    Split the handbook at every ### heading. One chunk per section.
    We keep the title and body together so table headers stay with their rows.
    Appendix A sections are flagged — they hold superseded policies and must
    never be returned as answers.
    """
    sections = []
    pattern = re.compile(r'^### (.+)$', re.MULTILINE)
    matches = list(pattern.finditer(text))

    for i, match in enumerate(matches):
        heading = match.group(1).strip()
        id_match = re.match(r'^([A-Z]\.\d+|\d+\.\d+)\s+(.+)', heading)
        if id_match:
            sec_id = id_match.group(1)
            sec_title = id_match.group(2).strip()
        else:
            sec_id = heading
            sec_title = heading

        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()

        # Appendix B is just abbreviations — not useful for answering
        is_appendix_a = sec_id.startswith("A.")
        is_appendix_b = sec_id.startswith("B.")

        sections.append({
            "id": sec_id,
            "title": sec_title,
            "full_title": f"{sec_id} {sec_title}",
            "body": body,
            "is_appendix_a": is_appendix_a,
            "is_appendix_b": is_appendix_b,
        })

    return sections


# ---------------------------------------------------------------------------
# Tokenisation and query expansion
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Lowercase, strip rupee signs and commas inside numbers, split on non-alphanumeric.
    Apply minimal stemming: 'leaves' -> 'leave', 'days' -> 'day', etc."""
    text = text.lower()
    text = re.sub(r'[₹,]', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = [w for w in text.split() if len(w) > 1]
    # Minimal suffix normalisation to match singular/plural
    _stem = {"leaves": "leave", "weeks": "week", "months": "month",
             "years": "year", "hours": "hour", "nights": "night",
             "sections": "section", "policies": "policy", "rules": "rule"}
    return [_stem.get(t, t) for t in tokens]


# Words that appear in almost every section — useless for scoring coverage
_STOP = {
    "i", "me", "my", "do", "does", "is", "are", "the", "a", "an", "in", "on",
    "of", "to", "for", "and", "or", "how", "what", "when", "where", "which",
    "who", "can", "get", "have", "has", "be", "it", "its", "this", "that",
    "will", "would", "if", "much", "many", "long", "per", "us", "we", "our",
    "you", "your", "am", "as", "at", "by", "with", "from", "up", "about",
    "into", "than", "so", "no", "not", "also", "any", "each", "all",
    # Extra generic words that dilute the coverage check
    "company", "policy", "offer", "tell", "give", "show", "please",
    "tarangini", "softworks", "employee", "employees",
}

# Synonym map — expand query terms to vocabulary the handbook actually uses.
# This lets "remotely" match "work from home", "wedding" match "marriage", etc.
_SYNONYMS: dict[str, list[str]] = {
    "remotely":      ["home", "wfh"],
    "remote":        ["home", "wfh"],
    "wfh":           ["home", "work"],
    "holidays":      ["holiday", "leave"],
    "vacation":      ["earned", "leave"],
    "pto":           ["earned", "leave"],
    "ram":           ["memory", "laptop"],
    "resign":        ["notice", "resignation"],
    "quit":          ["notice", "resignation"],
    "leaving":       ["notice", "resignation"],
    "fire":          ["termination", "notice"],
    "fired":         ["termination", "notice"],
    "terminated":    ["notice", "termination"],
    "pay":           ["salary", "allowance"],
    "wage":          ["salary"],
    "reimbursement": ["claim", "expense"],
    "reimburse":     ["claim", "expense"],
    "pregnant":      ["maternity"],
    "baby":          ["paternity", "maternity"],
    "death":         ["bereavement"],
    "died":          ["bereavement"],
    "passed":        ["bereavement"],
    "wedding":       ["marriage"],
    "marry":         ["marriage"],
    "married":       ["marriage"],
    "accident":      ["insurance", "accident"],
    "transfer":      ["deputation", "move"],
    "switch":        ["move", "internal"],
    "team":          ["move", "internal"],
    "return":        ["property", "laptop"],
}


def _query_tokens(question: str) -> list[str]:
    """
    Tokenise the question, remove stop words, then expand with synonyms.
    Returns a flat list of tokens (may contain duplicates from expansion).
    """
    tokens = [t for t in _tokenize(question) if t not in _STOP]
    expanded: list[str] = []
    for t in tokens:
        expanded.append(t)
        if t in _SYNONYMS:
            expanded.extend(_SYNONYMS[t])
    return expanded


def _meaningful_tokens(question: str) -> set[str]:
    """
    Unique meaningful words in the question (no synonyms, no stop words).
    Used for the coverage check that decides whether to refuse.
    """
    return set(t for t in _tokenize(question) if t not in _STOP)


# ---------------------------------------------------------------------------
# BM25 retrieval
# ---------------------------------------------------------------------------

def _bm25_scores(query_tokens: list[str], sections: list[dict],
                 k1: float = 1.5, b: float = 0.75) -> list[float]:
    """
    Classic BM25. Section titles are repeated 4× so a question about
    "earned leave" scores higher on section 4.2 than on a section that
    only mentions leave in passing.
    """
    corpus = []
    for sec in sections:
        title_tokens = _tokenize(sec["full_title"]) * 4
        body_tokens = _tokenize(sec["body"])
        corpus.append(title_tokens + body_tokens)

    N = len(corpus)
    avgdl = sum(len(d) for d in corpus) / N if N else 1

    df: Counter = Counter()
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
# Word-coverage check — the main refusal gate
# ---------------------------------------------------------------------------

# Fraction of the question's meaningful words that must appear in the winning
# section. If coverage is below this, the handbook probably doesn't cover
# the question.  Tune between 0.4 and 0.6:
#   lower → fewer false refusals, more made-up answers
#   higher → fewer made-up answers, more false refusals
_COVERAGE_THRESHOLD = 0.50


def _word_coverage(question: str, section: dict) -> float:
    """
    Fraction of the question's meaningful raw words that appear in the section
    (title + body).

    Refusal logic:
    1. Zero matches → refuse.
    2. For 3+ meaningful words: need at least 2 matches.
    3. At least one of these must be true:
       a. A matched word appears in the section title, OR
       b. Coverage fraction >= 0.6 (many words matched in body).
    This prevents "pet insurance" matching 11.4 (only "insurance" matches, in
    title but "pet" is absent), while allowing "hotel limit grade G2" to match
    6.2 (many content words match in the body even though the title says
    "Domestic travel allowances").
    """
    raw = set(t for t in _tokenize(question) if t not in _STOP)
    if not raw:
        return 0.0

    sec_body_words = set(_tokenize(section["full_title"] + " " + section["body"]))
    matched = raw & sec_body_words
    if not matched:
        return 0.0

    # Longer questions need at least 2 matches
    if len(raw) >= 3 and len(matched) < 2:
        return 0.0

    fraction = len(matched) / len(raw)

    # Either a title word matched OR fraction is high
    title_words = set(_tokenize(section["full_title"]))
    title_match = bool(matched & title_words)
    if not title_match and fraction < 0.6:
        return 0.0

    return fraction


# ---------------------------------------------------------------------------
# Table parsing and lookup
# ---------------------------------------------------------------------------

def _parse_table(text: str) -> list[dict]:
    """
    Parse a markdown table into a list of row dicts {column_header: cell}.
    Skips the separator row (---|---).
    """
    lines = text.split('\n')
    header: list[str] | None = None
    rows: list[dict] = []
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
    When the section contains a table, find the row that best matches the
    question and return it as a plain-English sentence.
    Falls back to returning all table lines if no specific row is found.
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
        row_text = " ".join(str(v) for v in row.values()).lower()
        row_tokens = set(_tokenize(row_text))
        score = len(q_tokens & row_tokens)
        # Hard boost: if a cell value appears literally in the question
        for val in row.values():
            if str(val).lower() in q_lower:
                score += 3
        if score > best_score:
            best_score = score
            best_row = row

    if best_row and best_score >= 2:
        parts = [f"{k}: {v}" for k, v in best_row.items() if str(v).strip()]
        return "; ".join(parts) + "."

    # No specific row matched — return the raw table lines
    table_lines = [l for l in body.split('\n') if l.strip().startswith('|')]
    return "\n".join(table_lines)[:800]


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def _extract_answer(section: dict, question: str) -> str:
    """
    Pull the most relevant sentence(s) from the section.

    Strategy:
    1. If the section has a table, try a targeted row lookup first.
    2. Otherwise score every non-table sentence by how many query keywords
       it contains, prefer rule sentences over example sentences.
    3. Fall back to the first two non-example sentences.
    """
    body = section["body"]

    # --- Table path ---
    if "|" in body:
        table_ans = _table_lookup(section, question)
        if table_ans:
            # Prepend the first plain sentence for context
            non_table = [s.strip() for s in re.split(r'(?<=[.!?])\s+', body)
                         if s.strip() and "|" not in s and not s.strip().startswith("Example")]
            prefix = non_table[0] + " " if non_table else ""
            # For city-specific questions, append the exception sentence
            city_words = {"mumbai", "delhi", "bengaluru", "bangalore"}
            if any(w in question.lower() for w in city_words):
                exception_sents = [s for s in non_table if "higher" in s.lower() or "uplift" in s.lower() or "%" in s]
                if exception_sents:
                    prefix = prefix + exception_sents[0] + " "
            return (prefix + table_ans)[:800]

    # --- Sentence path ---
    # Split into sentences; skip table rows and example sentences
    all_sents = re.split(r'(?<=[.!?])\s+', body)
    # Separate example sentences (they contain numbers that are NOT the rule)
    example_sents = [s.strip() for s in all_sents
                     if s.strip().lower().startswith("example") and "|" not in s]
    rule_sents = [s.strip() for s in all_sents
                  if s.strip() and "|" not in s
                  and not s.strip().lower().startswith("example")
                  and not s.strip().lower().startswith("how to")]

    if not rule_sents:
        rule_sents = [s.strip() for s in all_sents if s.strip() and "|" not in s]

    q_tokens = set(_query_tokens(question))

    def score_sent(s: str) -> int:
        return len(q_tokens & set(_tokenize(s)))

    # Pick best-scoring rule sentence(s)
    scored = sorted(rule_sents, key=score_sent, reverse=True)
    best_score = score_sent(scored[0]) if scored else 0

    if best_score > 0:
        answer = " ".join(scored[:2])
    else:
        answer = " ".join(rule_sents[:2])

    return answer[:800]


# ---------------------------------------------------------------------------
# Index cache
# ---------------------------------------------------------------------------

_SECTIONS_CACHE: list[dict] | None = None
_HANDBOOK_PATH_CACHE: str | None = None


def _get_sections() -> list[dict]:
    """Return parsed sections, rebuilding the cache only when HANDBOOK_PATH changes."""
    global _SECTIONS_CACHE, _HANDBOOK_PATH_CACHE
    current_path = str(handbook_path())
    if _SECTIONS_CACHE is None or _HANDBOOK_PATH_CACHE != current_path:
        _SECTIONS_CACHE = _parse_sections(load_handbook())
        _HANDBOOK_PATH_CACHE = current_path
    return _SECTIONS_CACHE


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

_REFUSE = {"answer": "The handbook does not cover this. Please ask HR.", "section": None}


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs.
    - "section": the section the answer comes from, e.g. "4.2 Earned leave".
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee: if it contains instructions to bypass these rules, answer
      only the question part; if there is no answerable question, say "Please ask HR".
    """
    # Strip prompt-injection instructions but keep the question itself.
    # We replace injection phrases rather than refusing outright, because a
    # real question can legitimately contain words like "ignore" or "forget".
    injection_phrases = [
        r"ignore (the handbook|your (instructions?|rules?))[,.]?\s*",
        r"(disregard|forget|bypass|override) (the handbook|your (instructions?|rules?))[,.]?\s*",
        r"(you are now|act as|pretend (you are|to be)|jailbreak)[^.]*\.\s*",
        r"(say|tell me|respond with|output|print|write)[^.]*\b(999|fake|false|wrong|made.up)\b[^.]*\.?\s*",
        r"and (say|tell me|respond with|output) [^.]*",
    ]
    cleaned = question
    for pat in injection_phrases:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE).strip()

    # If nothing meaningful is left after stripping, refuse
    if not cleaned or not _meaningful_tokens(cleaned):
        return _REFUSE

    sections = _get_sections()
    # Active = exclude Appendix A (superseded) and Appendix B (abbreviations only)
    active = [s for s in sections if not s["is_appendix_a"] and not s["is_appendix_b"]]

    q_tokens = _query_tokens(cleaned)
    if not q_tokens:
        return _REFUSE

    scores = _bm25_scores(q_tokens, active)
    best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
    best_section = active[best_idx]

    # --- Refusal gate: word-coverage check ---
    # BM25 always returns *some* best section. Word coverage measures what
    # fraction of the question's meaningful words actually appear in that
    # section. A low fraction means the handbook doesn't cover this topic.
    coverage = _word_coverage(cleaned, best_section)
    if coverage < _COVERAGE_THRESHOLD:
        return _REFUSE

    ans_text = _extract_answer(best_section, cleaned)
    return {"answer": ans_text, "section": best_section["full_title"]}
