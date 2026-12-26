"""Pure-Python stylometric & forensic feature extraction plus n-gram TF-IDF views.

Designed for short-passage (40-250 word) cross-prompt LLM authorship attribution.
Emphasizes topic-invariant signals: punctuation signatures, Markdown geometry,
sentence rhythm/burstiness, lexical richness (TTR/MTLD), entropy, zlib
compressibility, closed-class function words, and rhetorical cadence markers.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from typing import Iterable, Sequence

# --- Pre-compiled tokenizers & pattern detectors ---

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n{2,}")
_CONTRACTION_RE = re.compile(
    r"\b(?:[A-Za-z]+)(?:'|’)(?:s|t|re|ve|ll|d|m)\b", re.IGNORECASE
)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s{0,4}[-*+•]\s+", re.MULTILINE)
_NUMBERED_RE = re.compile(r"^\s{0,4}\d+[.)]\s+", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^\s{0,3}>\s+", re.MULTILINE)
_HR_RE = re.compile(r"^\s*(?:---|\*\*\*|___)\s*$", re.MULTILINE)
_FENCED_CODE_RE = re.compile(r"```")
_INLINE_CODE_RE = re.compile(r"(?<!`)`(?!`)[^`\n]+(?<!`)`(?!`)")
_BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)[^*\n]+(?<!\*)\*(?!\*)")
_STRUCT_TOKEN_RE = re.compile(
    r"(?:```|\*\*|__|---|—|–|--|\.\.\.|…|[:;,.!?()\[\]{}\"'“”‘’/`*#>\n]+)"
)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}\b")
_TITLE_WORD_RE = re.compile(r"\b[A-Z][a-z]+\b")
_DIGIT_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")

_ARTICLES = frozenset({"the", "a", "an"})
_PREPOSITIONS = frozenset(
    {
        "of",
        "in",
        "to",
        "for",
        "with",
        "on",
        "at",
        "from",
        "by",
        "about",
        "as",
        "into",
        "like",
        "through",
        "after",
        "over",
        "between",
        "out",
        "against",
        "during",
        "without",
        "before",
        "under",
        "around",
        "among",
        "across",
        "within",
        "toward",
        "towards",
    }
)
_AUX_MODALS = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "can",
        "could",
        "may",
        "might",
        "must",
        "shall",
        "should",
        "will",
        "would",
    }
)
_PRONOUNS = frozenset(
    {
        "i",
        "we",
        "you",
        "they",
        "he",
        "she",
        "it",
        "our",
        "your",
        "their",
        "its",
        "this",
        "that",
        "these",
        "those",
        "which",
        "who",
    }
)
_CONJUNCTIONS = frozenset(
    {
        "and",
        "but",
        "or",
        "nor",
        "for",
        "yet",
        "so",
        "because",
        "although",
        "though",
        "while",
        "whereas",
        "if",
        "unless",
        "until",
        "whether",
        "since",
    }
)
_CONTRAST_MARKERS = (
    "however",
    "nevertheless",
    "nonetheless",
    "conversely",
    "meanwhile",
    "instead",
    "rather",
    "yet",
    "although",
    "whereas",
    "despite",
    "that said",
    "on the other hand",
    "in contrast",
)
_ADDITIVE_MARKERS = (
    "moreover",
    "furthermore",
    "additionally",
    "likewise",
    "similarly",
    "equally",
    "in addition",
    "also",
    "besides",
    "importantly",
    "crucially",
    "notably",
)
_HEDGING_MARKERS = (
    "perhaps",
    "arguably",
    "typically",
    "generally",
    "often",
    "sometimes",
    "usually",
    "roughly",
    "approximately",
    "largely",
    "relatively",
    "seemingly",
    "tends to",
    "appears to",
    "may",
    "might",
    "could",
    "somewhat",
)
_LLM_TEMPLATE_PHRASES = (
    "it is worth noting",
    "worth noting",
    "in essence",
    "put simply",
    "at its core",
    "to put it",
    "delve",
    "tapestry",
    "underscore",
    "underscores",
    "pivotal",
    "nuanced",
    "intricate",
    "multifaceted",
    "landscape",
    "crucially",
    "importantly",
    "ultimately",
    "fundamentally",
    "remarkably",
    "precisely",
    "quietly",
    "seamlessly",
    "robust",
    "compelling",
    "not just",
    "not merely",
    "rather than",
    "by contrast",
    "in short",
    "in summary",
    "as a result",
    "consequently",
    "firstly",
    "secondly",
    "finally",
)

_HIGH_FREQ_FUNCTION_WORDS = (
    "the",
    "of",
    "and",
    "to",
    "in",
    "that",
    "is",
    "for",
    "it",
    "as",
    "with",
    "by",
    "not",
    "this",
    "which",
    "but",
    "or",
    "from",
)

FEATURE_NAMES: tuple[str, ...] = (
    # Character & length geometry (11)
    "char_count",
    "log_char_count",
    "word_count",
    "log_word_count",
    "alpha_ratio",
    "digit_ratio",
    "upper_ratio",
    "lower_ratio",
    "whitespace_ratio",
    "non_ascii_ratio",
    "digit_token_ratio",
    # Word-length statistics (6)
    "word_len_mean",
    "word_len_std",
    "word_len_max",
    "short_word_ratio",
    "long_word_ratio",
    "acronym_ratio",
    # Sentence rhythm & burstiness (9)
    "sent_count",
    "sent_len_mean_words",
    "sent_len_std_words",
    "sent_len_cv_words",
    "sent_len_min_words",
    "sent_len_max_words",
    "sent_burstiness_words",
    "sent_len_delta_mean",
    "first_to_mean_sent_ratio",
    # Paragraph & Markdown structure (11)
    "para_count",
    "para_len_mean_words",
    "para_len_std_words",
    "newline_ratio",
    "heading_line_ratio",
    "bullet_line_ratio",
    "numbered_line_ratio",
    "blockquote_ratio",
    "bold_per_100w",
    "italic_per_100w",
    "code_marker_per_100w",
    # Punctuation signatures (17)
    "punct_density",
    "em_dash_per_100w",
    "en_dash_per_100w",
    "double_hyphen_per_100w",
    "hyphen_per_100w",
    "semicolon_per_100w",
    "colon_per_100w",
    "comma_per_100w",
    "period_per_100w",
    "question_per_100w",
    "exclam_per_100w",
    "paren_pair_per_100w",
    "bracket_per_100w",
    "curly_quote_ratio",
    "straight_quote_per_100w",
    "ellipsis_unicode_per_100w",
    "ellipsis_ascii_per_100w",
    # Cross-punctuation ratios (4)
    "semicolon_to_period",
    "em_dash_to_comma",
    "colon_to_sent",
    "comma_per_sent",
    # Lexical richness & entropy (10)
    "ttr",
    "root_ttr",
    "herdan_c",
    "mtld",
    "hapax_ratio",
    "dis_legomena_ratio",
    "char_entropy",
    "char_bigram_entropy",
    "word_entropy",
    "word_len_entropy",
    # Compressibility & repetition (5)
    "zlib_ratio",
    "zlib_delta_ratio",
    "bigram_repeat_ratio",
    "trigram_repeat_ratio",
    "max_word_freq_ratio",
    # Closed-class & rhetorical profiling (10)
    "article_ratio",
    "preposition_ratio",
    "aux_modal_ratio",
    "pronoun_ratio",
    "conjunction_ratio",
    "contraction_ratio",
    "contrast_marker_per_100w",
    "additive_marker_per_100w",
    "hedging_marker_per_100w",
    "template_phrase_per_100w",
    # Cadence & extra casing (3)
    "title_case_ratio",
    "last_sent_len_ratio",
    "not_but_pivot_count",
)


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    return num / den if den > 0.0 else default


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mu = sum(values) / n
    if n == 1:
        return mu, 0.0
    var = sum((v - mu) ** 2 for v in values) / n
    return mu, math.sqrt(var)


def _shannon_entropy(items: Iterable[object]) -> float:
    counts = Counter(items)
    total = sum(counts.values())
    if total <= 1:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent


def _mtld_one_pass(tokens: Sequence[str], threshold: float = 0.72) -> float:
    if len(tokens) < 10:
        return float(len(set(tokens))) if tokens else 0.0
    factors = 0.0
    types: set[str] = set()
    token_count = 0
    for tok in tokens:
        types.add(tok)
        token_count += 1
        if len(types) / token_count <= threshold:
            factors += 1.0
            types.clear()
            token_count = 0
    if token_count > 0:
        ttr = len(types) / token_count
        denom = 1.0 - threshold
        factors += _safe_div(1.0 - ttr, denom, 0.0)
    if factors <= 0.0:
        return float(len(tokens))
    return len(tokens) / factors


def compute_mtld(tokens: Sequence[str], threshold: float = 0.72) -> float:
    """Bidirectional Measure of Textual Lexical Diversity (capped cleanly)."""
    if len(tokens) < 10:
        return float(len(set(tokens))) if tokens else 0.0
    fwd = _mtld_one_pass(tokens, threshold=threshold)
    rev = _mtld_one_pass(list(reversed(tokens)), threshold=threshold)
    return min(400.0, 0.5 * (fwd + rev))


def _count_phrase_hits(text_lower: str, phrases: Sequence[str]) -> int:
    hits = 0
    for phrase in phrases:
        if " " in phrase:
            hits += text_lower.count(phrase)
        else:
            hits += len(re.findall(r"\b" + re.escape(phrase) + r"\b", text_lower))
    return hits


def _split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = [s.strip() for s in _SENT_SPLIT_RE.split(stripped) if s.strip()]
    return parts if parts else [stripped]


def _extract_struct_text(text: str) -> str:
    """Retain punctuation, whitespace breaks, and Markdown tokens only."""
    return " ".join(_STRUCT_TOKEN_RE.findall(text))


def extract_stylometric_features(text: str) -> dict[str, float]:
    """Extract all named stylometric & forensic features from a passage."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    char_count = len(text)
    if char_count == 0:
        return {name: 0.0 for name in FEATURE_NAMES}

    text_lower = text.lower()
    raw_words = _WORD_RE.findall(text)
    words_lower = [w.lower() for w in raw_words]
    word_count = len(raw_words)
    scale_100w = 100.0 / word_count if word_count > 0 else 0.0

    # Character composition
    alpha_cnt = sum(1 for ch in text if ch.isalpha())
    digit_cnt = sum(1 for ch in text if ch.isdigit())
    upper_cnt = sum(1 for ch in text if ch.isupper())
    lower_cnt = sum(1 for ch in text if ch.islower())
    ws_cnt = sum(1 for ch in text if ch.isspace())
    non_ascii_cnt = sum(1 for ch in text if ord(ch) > 127)
    digit_tokens = len(_DIGIT_TOKEN_RE.findall(text))

    # Word-length statistics
    w_lens = [len(w) for w in raw_words]
    w_len_mean, w_len_std = _mean_std(w_lens)
    w_len_max = float(max(w_lens)) if w_lens else 0.0
    short_word_ratio = _safe_div(sum(1 for l in w_lens if l <= 3), word_count)
    long_word_ratio = _safe_div(sum(1 for l in w_lens if l >= 7), word_count)
    acronym_ratio = _safe_div(len(_ACRONYM_RE.findall(text)), word_count)

    # Sentences & Goh-Barabasi burstiness
    sents = _split_sentences(text)
    sent_lens = [max(1, len(_WORD_RE.findall(s))) for s in sents] if sents else []
    sent_count = len(sent_lens)
    s_mean, s_std = _mean_std(sent_lens)
    s_cv = _safe_div(s_std, s_mean)
    s_min = float(min(sent_lens)) if sent_lens else 0.0
    s_max = float(max(sent_lens)) if sent_lens else 0.0
    s_burst = _safe_div(s_std - s_mean, s_std + s_mean)
    if len(sent_lens) >= 2:
        deltas = [abs(sent_lens[i] - sent_lens[i - 1]) for i in range(1, len(sent_lens))]
        s_delta_mean = sum(deltas) / len(deltas)
    else:
        s_delta_mean = 0.0
    first_to_mean = _safe_div(float(sent_lens[0]), s_mean, 1.0) if sent_lens else 0.0
    last_to_mean = _safe_div(float(sent_lens[-1]), s_mean, 1.0) if sent_lens else 0.0

    # Paragraphs & Markdown geometry
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    para_lens = [len(_WORD_RE.findall(p)) for p in paras]
    p_mean, p_std = _mean_std(para_lens)
    lines = text.splitlines()
    n_lines = max(1, len(lines))
    heading_ratio = len(_HEADING_RE.findall(text)) / n_lines
    bullet_ratio = len(_BULLET_RE.findall(text)) / n_lines
    numbered_ratio = len(_NUMBERED_RE.findall(text)) / n_lines
    blockquote_ratio = len(_BLOCKQUOTE_RE.findall(text)) / n_lines
    bold_hits = len(_BOLD_RE.findall(text))
    italic_hits = len(_ITALIC_RE.findall(text))
    code_hits = len(_FENCED_CODE_RE.findall(text)) + len(_INLINE_CODE_RE.findall(text)) + len(_HR_RE.findall(text))

    # Punctuation signatures
    punct_total = sum(
        1 for ch in text if not ch.isalnum() and not ch.isspace()
    )
    em_dash = text.count("—")
    en_dash = text.count("–")
    double_hyphen = text.count("--")
    single_hyphen = max(0, text.count("-") - 2 * double_hyphen)
    semicolon = text.count(";")
    colon = text.count(":")
    comma = text.count(",")
    ellipsis_uni = text.count("…")
    ellipsis_asc = text.count("...")
    period = max(0, text.count(".") - 3 * ellipsis_asc)
    question = text.count("?")
    exclam = text.count("!")
    paren_pair = min(text.count("("), text.count(")"))
    brackets = text.count("[") + text.count("]")
    curly_quotes = text.count("“") + text.count("”") + text.count("‘") + text.count("’")
    straight_quotes = text.count('"') + text.count("'")
    total_quotes = curly_quotes + straight_quotes

    # Lexical richness
    word_counts = Counter(words_lower)
    n_types = len(word_counts)
    ttr = _safe_div(n_types, word_count)
    root_ttr = _safe_div(n_types, math.sqrt(word_count))
    herdan_c = (
        math.log(n_types) / math.log(word_count)
        if n_types >= 2 and word_count >= 2
        else 0.0
    )
    mtld = compute_mtld(words_lower)
    hapax = sum(1 for c in word_counts.values() if c == 1)
    dis_leg = sum(1 for c in word_counts.values() if c == 2)
    hapax_ratio = _safe_div(hapax, n_types)
    dis_ratio = _safe_div(dis_leg, n_types)

    # Entropies
    char_ent = _shannon_entropy(text)
    char_bigrams = [text[i : i + 2] for i in range(max(0, char_count - 1))]
    char_bi_ent = _shannon_entropy(char_bigrams)
    word_ent = _shannon_entropy(words_lower)
    wlen_ent = _shannon_entropy(w_lens)

    # Compression & repetition
    raw_bytes = text.encode("utf-8", errors="ignore")
    comp_bytes = zlib.compress(raw_bytes, level=9)
    zlib_ratio = _safe_div(len(comp_bytes), len(raw_bytes))
    comp_doubled = zlib.compress(raw_bytes + b" " + raw_bytes, level=9)
    zlib_delta_ratio = _safe_div(len(comp_doubled) - len(comp_bytes), len(raw_bytes))

    word_bigrams = list(zip(words_lower, words_lower[1:])) if word_count >= 2 else []
    word_trigrams = (
        list(zip(words_lower, words_lower[1:], words_lower[2:]))
        if word_count >= 3
        else []
    )
    bi_repeat = 1.0 - _safe_div(len(set(word_bigrams)), len(word_bigrams), 1.0) if word_bigrams else 0.0
    tri_repeat = 1.0 - _safe_div(len(set(word_trigrams)), len(word_trigrams), 1.0) if word_trigrams else 0.0
    max_wf_ratio = _safe_div(max(word_counts.values()) if word_counts else 0, word_count)

    # Closed-class & rhetorical signatures
    article_cnt = sum(1 for w in words_lower if w in _ARTICLES)
    prep_cnt = sum(1 for w in words_lower if w in _PREPOSITIONS)
    aux_cnt = sum(1 for w in words_lower if w in _AUX_MODALS)
    pron_cnt = sum(1 for w in words_lower if w in _PRONOUNS)
    conj_cnt = sum(1 for w in words_lower if w in _CONJUNCTIONS)
    contr_cnt = len(_CONTRACTION_RE.findall(text))
    contrast_hits = _count_phrase_hits(text_lower, _CONTRAST_MARKERS)
    additive_hits = _count_phrase_hits(text_lower, _ADDITIVE_MARKERS)
    hedging_hits = _count_phrase_hits(text_lower, _HEDGING_MARKERS)
    template_hits = _count_phrase_hits(text_lower, _LLM_TEMPLATE_PHRASES)

    title_case_hits = len(_TITLE_WORD_RE.findall(text))
    not_but_hits = len(
        re.findall(r"\bnot\s+(?:just|merely|only)\b[^.!?]{0,60}\bbut\b", text_lower)
    )

    feats: dict[str, float] = {
        "char_count": float(char_count),
        "log_char_count": math.log1p(char_count),
        "word_count": float(word_count),
        "log_word_count": math.log1p(word_count),
        "alpha_ratio": alpha_cnt / char_count,
        "digit_ratio": digit_cnt / char_count,
        "upper_ratio": upper_cnt / char_count,
        "lower_ratio": lower_cnt / char_count,
        "whitespace_ratio": ws_cnt / char_count,
        "non_ascii_ratio": non_ascii_cnt / char_count,
        "digit_token_ratio": _safe_div(digit_tokens, word_count),
        "word_len_mean": w_len_mean,
        "word_len_std": w_len_std,
        "word_len_max": w_len_max,
        "short_word_ratio": short_word_ratio,
        "long_word_ratio": long_word_ratio,
        "acronym_ratio": acronym_ratio,
        "sent_count": float(sent_count),
        "sent_len_mean_words": s_mean,
        "sent_len_std_words": s_std,
        "sent_len_cv_words": s_cv,
        "sent_len_min_words": s_min,
        "sent_len_max_words": s_max,
        "sent_burstiness_words": s_burst,
        "sent_len_delta_mean": s_delta_mean,
        "first_to_mean_sent_ratio": first_to_mean,
        "para_count": float(len(paras)),
        "para_len_mean_words": p_mean,
        "para_len_std_words": p_std,
        "newline_ratio": text.count("\n") / char_count,
        "heading_line_ratio": heading_ratio,
        "bullet_line_ratio": bullet_ratio,
        "numbered_line_ratio": numbered_ratio,
        "blockquote_ratio": blockquote_ratio,
        "bold_per_100w": bold_hits * scale_100w,
        "italic_per_100w": italic_hits * scale_100w,
        "code_marker_per_100w": code_hits * scale_100w,
        "punct_density": punct_total / char_count,
        "em_dash_per_100w": em_dash * scale_100w,
        "en_dash_per_100w": en_dash * scale_100w,
        "double_hyphen_per_100w": double_hyphen * scale_100w,
        "hyphen_per_100w": single_hyphen * scale_100w,
        "semicolon_per_100w": semicolon * scale_100w,
        "colon_per_100w": colon * scale_100w,
        "comma_per_100w": comma * scale_100w,
        "period_per_100w": period * scale_100w,
        "question_per_100w": question * scale_100w,
        "exclam_per_100w": exclam * scale_100w,
        "paren_pair_per_100w": paren_pair * scale_100w,
        "bracket_per_100w": brackets * scale_100w,
        "curly_quote_ratio": _safe_div(curly_quotes, total_quotes),
        "straight_quote_per_100w": straight_quotes * scale_100w,
        "ellipsis_unicode_per_100w": ellipsis_uni * scale_100w,
        "ellipsis_ascii_per_100w": ellipsis_asc * scale_100w,
        "semicolon_to_period": _safe_div(semicolon, max(1, period)),
        "em_dash_to_comma": _safe_div(em_dash, max(1, comma)),
        "colon_to_sent": _safe_div(colon, max(1, sent_count)),
        "comma_per_sent": _safe_div(comma, max(1, sent_count)),
        "ttr": ttr,
        "root_ttr": root_ttr,
        "herdan_c": herdan_c,
        "mtld": mtld,
        "hapax_ratio": hapax_ratio,
        "dis_legomena_ratio": dis_ratio,
        "char_entropy": char_ent,
        "char_bigram_entropy": char_bi_ent,
        "word_entropy": word_ent,
        "word_len_entropy": wlen_ent,
        "zlib_ratio": zlib_ratio,
        "zlib_delta_ratio": zlib_delta_ratio,
        "bigram_repeat_ratio": bi_repeat,
        "trigram_repeat_ratio": tri_repeat,
        "max_word_freq_ratio": max_wf_ratio,
        "article_ratio": _safe_div(article_cnt, word_count),
        "preposition_ratio": _safe_div(prep_cnt, word_count),
        "aux_modal_ratio": _safe_div(aux_cnt, word_count),
        "pronoun_ratio": _safe_div(pron_cnt, word_count),
        "conjunction_ratio": _safe_div(conj_cnt, word_count),
        "contraction_ratio": _safe_div(contr_cnt, word_count),
        "contrast_marker_per_100w": contrast_hits * scale_100w,
        "additive_marker_per_100w": additive_hits * scale_100w,
        "hedging_marker_per_100w": hedging_hits * scale_100w,
        "template_phrase_per_100w": template_hits * scale_100w,
        "title_case_ratio": _safe_div(title_case_hits, word_count),
        "last_sent_len_ratio": last_to_mean,
        "not_but_pivot_count": float(not_but_hits),
    }

    # Ensure strictly finite float outputs
    for k, v in feats.items():
        if not math.isfinite(v):
            feats[k] = 0.0
    return feats


def extract_feature_vector(text: str) -> list[float]:
    """Return ordered dense vector aligned with FEATURE_NAMES."""
    fmap = extract_stylometric_features(text)
    return [fmap[name] for name in FEATURE_NAMES]


def extract_feature_matrix(texts: Sequence[str]) -> list[list[float]]:
    """Batch-extract ordered dense vectors for a sequence of texts."""
    return [extract_feature_vector(t) for t in texts]


def extract_function_word_signature(text: str) -> dict[str, float]:
    """Relative frequencies of closed-class anchor function words."""
    tokens = [w.lower() for w in _WORD_RE.findall(text or "")]
    n = len(tokens)
    if n == 0:
        return {fw: 0.0 for fw in _HIGH_FREQ_FUNCTION_WORDS}
    counts = Counter(tokens)
    return {fw: counts[fw] / n for fw in _HIGH_FREQ_FUNCTION_WORDS}


# --- Pure-Python Sparse TF-IDF Vectorizer (0 leakage, multi-view) ---


class NGramTfidfVectorizer:
    """Zero-dependency sparse TF-IDF vectorizer for char/word/struct n-grams.

    Supports analyzers:
      - ``"char"``: raw character n-grams over normalized text.
      - ``"char_wb"``: character n-grams padded inside word boundaries.
      - ``"word"``: word token n-grams keeping punctuation cues separated.
      - ``"struct"``: punctuation, newline & Markdown cadence tokens only.
    """

    def __init__(
        self,
        analyzer: str = "char_wb",
        ngram_range: tuple[int, int] = (2, 4),
        min_df: int = 2,
        max_features: int = 6000,
        lowercase: bool = True,
        sublinear_tf: bool = True,
    ) -> None:
        if analyzer not in {"char", "char_wb", "word", "struct"}:
            raise ValueError(f"Unsupported analyzer: {analyzer!r}")
        if ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]:
            raise ValueError(f"Invalid ngram_range: {ngram_range!r}")
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.min_df = max(1, min_df)
        self.max_features = max(1, max_features)
        self.lowercase = lowercase
        self.sublinear_tf = sublinear_tf
        self.vocabulary_: dict[str, int] = {}
        self.idf_: list[float] = []
        self._fitted = False

    def _tokenize_ngrams(self, text: str) -> Counter[str]:
        if not text:
            return Counter()
        src = text.lower() if (self.lowercase and self.analyzer != "struct") else text
        min_n, max_n = self.ngram_range
        feats: Counter[str] = Counter()

        if self.analyzer == "char":
            compact = re.sub(r"\s+", " ", src)
            L = len(compact)
            for n in range(min_n, max_n + 1):
                if L >= n:
                    for i in range(L - n + 1):
                        feats[compact[i : i + n]] += 1
        elif self.analyzer == "char_wb":
            for raw_tok in src.split():
                padded = f" {raw_tok} "
                L = len(padded)
                for n in range(min_n, max_n + 1):
                    if L >= n:
                        for i in range(L - n + 1):
                            feats[padded[i : i + n]] += 1
        elif self.analyzer == "word":
            tokens = re.findall(r"[A-Za-z0-9'’]+|[.,;:!?—–\-()\[\]\"“”`*_#>]+|\n+", src)
            L = len(tokens)
            for n in range(min_n, max_n + 1):
                if L >= n:
                    for i in range(L - n + 1):
                        feats[" ".join(tokens[i : i + n])] += 1
        else:  # "struct"
            tokens = _STRUCT_TOKEN_RE.findall(src)
            L = len(tokens)
            for n in range(min_n, max_n + 1):
                if L >= n:
                    for i in range(L - n + 1):
                        feats["|".join(tokens[i : i + n])] += 1
        return feats

    def fit(self, texts: Sequence[str]) -> "NGramTfidfVectorizer":
        n_docs = len(texts)
        if n_docs == 0:
            raise ValueError("Cannot fit NGramTfidfVectorizer on empty texts.")
        df_counts: Counter[str] = Counter()
        tf_totals: Counter[str] = Counter()
        for doc in texts:
            c = self._tokenize_ngrams(doc)
            for term, freq in c.items():
                df_counts[term] += 1
                tf_totals[term] += freq

        eligible = [
            (term, df)
            for term, df in df_counts.items()
            if df >= self.min_df
        ]
        # Fallback if min_df filters everything on tiny synthetic fixtures
        if not eligible and df_counts:
            eligible = list(df_counts.items())

        # Deterministic selection: highest df, then tf, then lexical tie-break
        eligible.sort(key=lambda kv: (-kv[1], -tf_totals[kv[0]], kv[0]))
        selected = eligible[: self.max_features]

        self.vocabulary_ = {term: idx for idx, (term, _) in enumerate(selected)}
        self.idf_ = [
            math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for _, df in selected
        ]
        self._fitted = True
        return self

    def transform(self, texts: Sequence[str]) -> list[dict[int, float]]:
        if not self._fitted:
            raise RuntimeError("NGramTfidfVectorizer must be fitted before transform.")
        vocab = self.vocabulary_
        idf = self.idf_
        rows: list[dict[int, float]] = []
        for doc in texts:
            counts = self._tokenize_ngrams(doc)
            vec: dict[int, float] = {}
            sq_sum = 0.0
            for term, freq in counts.items():
                idx = vocab.get(term)
                if idx is None:
                    continue
                tf = (1.0 + math.log(freq)) if self.sublinear_tf else float(freq)
                w = tf * idf[idx]
                vec[idx] = w
                sq_sum += w * w
            if sq_sum > 0.0:
                inv_norm = 1.0 / math.sqrt(sq_sum)
                for idx in list(vec.keys()):
                    vec[idx] *= inv_norm
            rows.append(vec)
        return rows

    def fit_transform(self, texts: Sequence[str]) -> list[dict[int, float]]:
        return self.fit(texts).transform(texts)
