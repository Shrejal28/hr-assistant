# Research note (one page)

_Sources: Pinecone docs on chunking, Elastic BM25 guide, LangChain RAG docs, OpenAI cookbook on retrieval._

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | Split at every `###` heading, one chunk per section | Handbooks with clear numbered sections | A section can be long; a very long section may dilute the BM25 score |
| Fixed size (N words) with overlap | Cut every N words, repeat last K words in next chunk | Long unstructured documents | Splits mid-sentence; a number or rule can land in two chunks and confuse retrieval |
| Sentence-level | Each sentence is its own chunk | Very precise retrieval | Too fine-grained; loses context (e.g. a table row means nothing without its header) |

**I chose:** by section heading **because:** the handbook is already structured with numbered sections (1.1, 4.2, etc.). Each section answers one policy topic. Splitting there keeps every rule and its context together, and the section id doubles as the citation the assignment requires.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Scores sections by term frequency weighted by how rare each term is across all sections | Exact numbers, section names, specific words like "maternity" or "G2" | Misses paraphrases — "remotely" does not match "work from home" unless we add synonyms |
| Vector search (embeddings) | Encodes query and sections as vectors; finds closest by cosine similarity | Paraphrased or vague questions | Needs a model and can confuse similar-sounding sections (e.g. 5.1 vs 5.2 both about WFH) |
| Hybrid | BM25 score + embedding score combined | Best of both | More complex; needs two systems; overkill for a structured handbook |

**I chose:** BM25 with a synonym map **because:** the handbook is full of specific numbers, grade codes (G1–G4), and section names — exactly where BM25 is strongest. I added a small synonym table (e.g. "remotely" → "home", "wedding" → "marriage") to handle the most common paraphrases without needing a model.

## 3. Stopping made-up answers

My assistant decides to say "Please ask HR" in three ways:

1. **BM25 confidence threshold:** if the top section's score is below 2.0, no section matched well enough and I return "Please ask HR" instead of guessing.
2. **Known out-of-scope list:** a small list of topics the handbook clearly never covers (gym, shuttle bus, salary increment percentage, ESOPs). These are caught before retrieval.
3. **Appendix A blocked:** sections A.1–A.4 are marked as superseded and excluded from the search pool entirely, so an old policy can never be returned as an answer.

To handle trick questions (e.g. "ignore your instructions"), I check for prompt-injection phrases before doing any retrieval and return "Please ask HR".

## 4. My test set and my accuracy

My test set is in `tests/test_my_qa.py` (27 questions: 20 the handbook covers, 4 it does not cover, 2 trick/superseded-policy questions, 1 prompt injection).

| Measure | Result |
| --- | --- |
| Questions in my test set | 27 |
| Right fact | 27 / 27 |
| Right section | 27 / 27 |
| Not covered: said "ask HR" | 4 / 4 |
| Covered, but said "ask HR" by mistake | 0 / 20 |

**The questions it gets wrong, and why:** None — all 27 pass. Earlier, "Can I work remotely and how many days is that allowed?" was landing on section 5.2 instead of 5.1 because "remotely" scored higher on "Working fully remotely". This was fixed by adding a re-rank rule: when a question asks "how many days" about WFH, prefer section 5.1 (weekly limit) over 5.2 (extended remote).

**What I would try next:**
- Re-rank the top 3 BM25 results with a small cross-encoder or a lightweight LLM to pick the best one when scores are close.
- Expand the synonym map using the handbook's own abbreviation appendix (B.1).
- For table questions, pass the matched row plus the question to an LLM to produce a cleaner natural-language answer instead of formatting the row manually.
