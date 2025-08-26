from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import List, Dict, Any

from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import or_, func

from nlp_utils import preprocess_text, expand_query_with_synonyms, analyze_sentiment


app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///lms.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)


# Models
class Book(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(255), nullable=False)
    author = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text, default="")
    tags = db.Column(db.String(255), default="")
    copies_total = db.Column(db.Integer, default=1)
    copies_available = db.Column(db.Integer, default=1)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Borrower(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(255), nullable=False)
    email = db.Column(db.String(255), nullable=False, unique=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Loan(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    book_id = db.Column(db.Integer, db.ForeignKey('book.id'), nullable=False)
    borrower_id = db.Column(db.Integer, db.ForeignKey('borrower.id'), nullable=False)
    borrowed_at = db.Column(db.DateTime, default=datetime.utcnow)
    due_at = db.Column(db.DateTime, nullable=False)
    returned_at = db.Column(db.DateTime, nullable=True)

    book = db.relationship('Book', backref='loans')
    borrower = db.relationship('Borrower', backref='loans')


class Review(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    book_id = db.Column(db.Integer, db.ForeignKey('book.id'), nullable=False)
    text = db.Column(db.Text, nullable=False)
    sentiment_neg = db.Column(db.Float, default=0.0)
    sentiment_neu = db.Column(db.Float, default=0.0)
    sentiment_pos = db.Column(db.Float, default=0.0)
    sentiment_compound = db.Column(db.Float, default=0.0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    book = db.relationship('Book', backref='reviews')


# DB init
with app.app_context():
    db.create_all()


# Template globals for role display
@app.context_processor
def inject_role():
    return {
        'current_role': session.get('role', 'guest'),
        'current_borrower': Borrower.query.get(session['borrower_id']) if session.get('borrower_id') else None
    }


# Helpers

def score_book_against_query(book: Book, expanded_terms: List[str]) -> int:
    haystack = ' '.join([
        book.title or '',
        book.author or '',
        book.description or '',
        book.tags or ''
    ]).lower()
    score = 0
    for term in expanded_terms:
        if term in haystack:
            score += 1
    return score


# Simple role selection (no real auth)
@app.route('/login')
def login():
    return render_template('login.html')


@app.route('/set_role')
def set_role():
    role = request.args.get('role', 'guest')
    if role not in ('admin', 'borrower'):
        role = 'guest'
    session['role'] = role
    if role != 'borrower':
        session.pop('borrower_id', None)
        flash('Logged in as admin', 'success')
        return redirect(url_for('dashboard'))
    return redirect(url_for('select_borrower'))


@app.route('/select-borrower', methods=['GET', 'POST'])
def select_borrower():
    if request.method == 'POST':
        borrower_id = int(request.form.get('borrower_id'))
        b = Borrower.query.get(borrower_id)
        if not b:
            flash('Select a valid borrower', 'danger')
            return redirect(url_for('select_borrower'))
        session['role'] = 'borrower'
        session['borrower_id'] = b.id
        flash(f'Logged in as borrower: {b.name}', 'success')
        return redirect(url_for('dashboard'))
    borrowers = Borrower.query.order_by(Borrower.name.asc()).all()
    return render_template('select_borrower.html', borrowers=borrowers)


@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out', 'info')
    return redirect(url_for('dashboard'))


# Routes
@app.route('/')
def dashboard():
    total_books = db.session.query(func.count(Book.id)).scalar() or 0
    total_borrowers = db.session.query(func.count(Borrower.id)).scalar() or 0
    active_loans = db.session.query(func.count(Loan.id)).filter(Loan.returned_at.is_(None)).scalar() or 0
    overdue_loans = db.session.query(func.count(Loan.id)).filter(Loan.returned_at.is_(None), Loan.due_at < datetime.utcnow()).scalar() or 0
    recent_reviews = Review.query.order_by(Review.created_at.desc()).limit(5).all()
    # Sentiment aggregates per book
    sentiment_rows = (
        db.session.query(
            Book.id.label('book_id'),
            Book.title.label('title'),
            func.count(Review.id).label('num_reviews'),
            func.avg(Review.sentiment_compound).label('avg_compound')
        )
        .join(Review, Review.book_id == Book.id)
        .group_by(Book.id, Book.title)
        .order_by(func.count(Review.id).desc())
        .limit(10)
        .all()
    )
    return render_template('dashboard.html',
                           total_books=total_books,
                           total_borrowers=total_borrowers,
                           active_loans=active_loans,
                           overdue_loans=overdue_loans,
                           recent_reviews=recent_reviews,
                           sentiment_rows=sentiment_rows)


# Books
@app.route('/books')
def list_books():
    books = Book.query.order_by(Book.created_at.desc()).all()
    return render_template('books.html', books=books)


@app.route('/books/new', methods=['GET', 'POST'])
def new_book():
    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        author = request.form.get('author', '').strip()
        description = request.form.get('description', '').strip()
        tags = request.form.get('tags', '').strip()
        copies = max(1, int(request.form.get('copies', '1') or '1'))
        if not title or not author:
            flash('Title and author are required', 'danger')
            return redirect(url_for('new_book'))
        book = Book(title=title, author=author, description=description, tags=tags,
                    copies_total=copies, copies_available=copies)
        db.session.add(book)
        db.session.commit()
        flash('Book added', 'success')
        return redirect(url_for('list_books'))
    return render_template('book_form.html', book=None)


@app.route('/books/<int:book_id>/edit', methods=['GET', 'POST'])
def edit_book(book_id: int):
    book = Book.query.get_or_404(book_id)
    if request.method == 'POST':
        book.title = request.form.get('title', '').strip()
        book.author = request.form.get('author', '').strip()
        book.description = request.form.get('description', '').strip()
        book.tags = request.form.get('tags', '').strip()
        new_total = max(1, int(request.form.get('copies', str(book.copies_total)) or book.copies_total))
        # Adjust available when total changes
        delta = new_total - book.copies_total
        book.copies_total = new_total
        book.copies_available = max(0, book.copies_available + delta)
        db.session.commit()
        flash('Book updated', 'success')
        return redirect(url_for('list_books'))
    return render_template('book_form.html', book=book)


@app.route('/books/<int:book_id>/delete', methods=['POST'])
def delete_book(book_id: int):
    book = Book.query.get_or_404(book_id)
    if book.copies_total != book.copies_available:
        flash('Cannot delete a book with active loans', 'danger')
        return redirect(url_for('list_books'))
    db.session.delete(book)
    db.session.commit()
    flash('Book deleted', 'success')
    return redirect(url_for('list_books'))


# Search with NLP
@app.route('/search')
def search():
    q = request.args.get('q', '').strip()
    results: List[Dict[str, Any]] = []
    expanded_terms: List[str] = []
    if q:
        tokens = preprocess_text(q)
        expanded = expand_query_with_synonyms(tokens)
        expanded_terms = sorted(expanded)
        books = Book.query.all()
        scored = [
            (book, score_book_against_query(book, expanded_terms))
            for book in books
        ]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        for book, score in scored:
            results.append({'book': book, 'score': score})
    return render_template('search.html', q=q, terms=expanded_terms, results=results)


# Borrowers
@app.route('/borrowers')
def list_borrowers():
    borrowers = Borrower.query.order_by(Borrower.created_at.desc()).all()
    return render_template('borrowers.html', borrowers=borrowers)


@app.route('/borrowers/new', methods=['GET', 'POST'])
def new_borrower():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        if not name or not email:
            flash('Name and email are required', 'danger')
            return redirect(url_for('new_borrower'))
        if Borrower.query.filter_by(email=email).first():
            flash('Email already exists', 'danger')
            return redirect(url_for('new_borrower'))
        b = Borrower(name=name, email=email)
        db.session.add(b)
        db.session.commit()
        flash('Borrower added', 'success')
        return redirect(url_for('list_borrowers'))
    return render_template('borrower_form.html', borrower=None)


# Circulation
@app.route('/loans')
def list_loans():
    loans = Loan.query.order_by(Loan.borrowed_at.desc()).all()
    books = Book.query.order_by(Book.title.asc()).all()
    borrowers = Borrower.query.order_by(Borrower.name.asc()).all()
    return render_template('loans.html', loans=loans, books=books, borrowers=borrowers, now=datetime.utcnow())


@app.route('/loans/new', methods=['POST'])
def new_loan():
    role = session.get('role')
    if role == 'borrower':
        borrower_id = session.get('borrower_id')
    else:
        borrower_id = int(request.form.get('borrower_id'))
    book_id = int(request.form.get('book_id'))
    days = int(request.form.get('days', '14') or '14')
    book = Book.query.get_or_404(book_id)
    borrower = Borrower.query.get_or_404(borrower_id)
    if book.copies_available <= 0:
        flash('No available copies to loan', 'danger')
        return redirect(url_for('list_loans'))
    loan = Loan(book=book, borrower=borrower, due_at=datetime.utcnow() + timedelta(days=days))
    book.copies_available -= 1
    db.session.add(loan)
    db.session.commit()
    flash('Book loaned', 'success')
    return redirect(url_for('list_loans'))


@app.route('/loans/<int:loan_id>/return', methods=['POST'])
def return_loan(loan_id: int):
    loan = Loan.query.get_or_404(loan_id)
    if loan.returned_at is not None:
        flash('Loan already returned', 'info')
        return redirect(url_for('list_loans'))
    loan.returned_at = datetime.utcnow()
    loan.book.copies_available = min(loan.book.copies_total, loan.book.copies_available + 1)
    db.session.commit()
    flash('Book returned', 'success')
    return redirect(url_for('list_loans'))


# Reviews with sentiment
@app.route('/books/<int:book_id>/reviews', methods=['GET', 'POST'])
def reviews(book_id: int):
    book = Book.query.get_or_404(book_id)
    if request.method == 'POST':
        if session.get('role') != 'borrower' or not session.get('borrower_id'):
            flash('Only borrowers can submit reviews. Use Login → I\'m Borrower.', 'danger')
            return redirect(url_for('reviews', book_id=book.id))
        text = request.form.get('text', '').strip()
        if not text:
            flash('Review text required', 'danger')
            return redirect(url_for('reviews', book_id=book.id))
        scores = analyze_sentiment(text)
        r = Review(book=book,
                   text=text,
                   sentiment_neg=scores.get('neg', 0.0),
                   sentiment_neu=scores.get('neu', 0.0),
                   sentiment_pos=scores.get('pos', 0.0),
                   sentiment_compound=scores.get('compound', 0.0))
        db.session.add(r)
        db.session.commit()
        flash('Review added with sentiment analysis', 'success')
        return redirect(url_for('reviews', book_id=book.id))
    return render_template('reviews.html', book=book, reviews=book.reviews)


if __name__ == '__main__':
    app.run(debug=True) 