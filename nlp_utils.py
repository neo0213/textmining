import re
from typing import List, Set

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer


_nltk_ready = False
_lemmatizer = WordNetLemmatizer()
_sia = None
_stopwords: Set[str] = set()


def _ensure_nltk():
    global _nltk_ready, _sia, _stopwords
    if _nltk_ready:
        return
    # Download quietly if missing
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
    try:
        nltk.data.find('corpora/omw-1.4')
    except LookupError:
        nltk.download('omw-1.4', quiet=True)
    try:
        nltk.data.find('sentiment/vader_lexicon')
    except LookupError:
        nltk.download('vader_lexicon', quiet=True)

    _stopwords = set(stopwords.words('english'))
    _sia = SentimentIntensityAnalyzer()
    _nltk_ready = True


def preprocess_text(text: str) -> List[str]:
    """Lowercase, tokenize, strip punctuation, remove stopwords, and lemmatize."""
    _ensure_nltk()
    if not text:
        return []
    text = text.lower()
    # Keep words only
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [t for t in word_tokenize(text) if t.strip()]
    filtered = [t for t in tokens if t not in _stopwords and not t.isdigit()]
    lemmas = [_lemmatizer.lemmatize(t) for t in filtered]
    return lemmas


def expand_query_with_synonyms(tokens: List[str], max_per_token: int = 3) -> Set[str]:
    """Add up to N WordNet synonyms per token to improve recall."""
    _ensure_nltk()
    expanded: Set[str] = set(tokens)
    for token in tokens:
        syns = []
        for syn in wordnet.synsets(token):
            for lemma in syn.lemmas():
                name = lemma.name().replace('_', ' ').lower()
                syns.append(name)
        # Take unique, short, and not identical duplicates
        for s in list(dict.fromkeys(syns))[:max_per_token]:
            for term in s.split():
                if term and term not in _stopwords:
                    expanded.add(_lemmatizer.lemmatize(term))
    return expanded


def analyze_sentiment(text: str) -> dict:
    """Return VADER polarity scores for a text."""
    _ensure_nltk()
    return _sia.polarity_scores(text or "") 