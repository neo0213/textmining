## Library Management System (Flask + NLTK)

### Overview
A minimal LMS featuring:
- Book entry and management
- Search with NLP (tokenization, stopword removal, lemmatization, synonym expansion)
- Sentiment analysis for user reviews (VADER)
- Borrowers management
- Circulation (borrowing and returning)

### How NLTK is used
- Tokenization & normalization: `word_tokenize`, lowercasing, punctuation removal, stopword removal
- Lemmatization: `WordNetLemmatizer`
- Synonym expansion (search recall): WordNet synsets
- Sentiment analysis: VADER polarity scoring for reviews

### Quickstart
1. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```
2. Install dependencies
```bash
pip install -r requirements.txt
```
3. Run the app (first run will download NLTK data automatically)
```bash
export FLASK_APP=app.py
flask run --debug
```
4. Open the UI at `http://127.0.0.1:5000`

### Taking Screenshots
Capture the following pages:
- Books: list/add/edit/delete
- Search results for a query
- Book reviews with sentiment badges
- Borrowers: list/add
- Circulation: checkout and return flows

### Project Structure
```
textmining/
  app.py
  nlp_utils.py
  requirements.txt
  README.md
  templates/
    base.html
    dashboard.html
    books.html
    book_form.html
    search.html
    borrowers.html
    borrower_form.html
    loans.html
    reviews.html
  static/
    style.css
```

### Notes
- SQLite database file `lms.db` will be created on first run.
- NLTK data (`punkt`, `stopwords`, `wordnet`, `omw-1.4`, `vader_lexicon`) are fetched on demand and cached locally (~first run only). 