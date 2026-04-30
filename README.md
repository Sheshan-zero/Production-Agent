# SmartPlast Customer Support Chatbot

An advanced customer support chatbot for SmartPlast Manufacturing, featuring a custom NLP engine built from scratch.

## Features

*   **TF-IDF Intent Matching**: Uses a custom-built Term Frequency-Inverse Document Frequency (TF-IDF) engine with cosine similarity to match user queries to intents, without relying on external heavy ML libraries like scikit-learn.
*   **Sentiment Analysis**: Rule-based lexicon sentiment analyser to detect user frustration or happiness and adjust responses accordingly.
*   **Spell Checking**: Incorporates `difflib` to auto-correct misspelled words based on the vocabulary in the knowledge base.
*   **Continuous Learning**: Allows the bot to learn new intents and responses interactively when it encounters unknown queries.
*   **Database Logging & Analytics**: Uses SQLite to log all conversations, intent hit rates, confidence scores, and user sentiment. Also supports a feedback mechanism.
*   **Web Interface**: Served via a modern Flask web application (`app.py`), providing an intuitive chat UI.
*   **Context & Session Memory**: Maintains short-term conversational context.

## File Structure

*   `chatbot.py`: Core chatbot logic including the `Chatbot` class, `NLPProcessor`, `TFIDFEngine`, `SentimentAnalyser`, `SpellChecker`, and `DatabaseManager`.
*   `app.py`: Flask web application for serving the chatbot UI.
*   `kb.json`: Knowledge base storing intents, patterns, and responses.
*   `chatbot.db`: SQLite database for logging conversations and analytics (auto-generated).
*   `templates/`: HTML templates for the Flask application.
*   `static/`: Static assets (CSS, JS) for the web UI.
*   `diagrams/`: Contains Mermaid.js diagrams for system architecture, state, sequence, class, and NLP data flow.

## Requirements

*   Python 3.8+
*   Flask

## Setup & Usage

1.  **Install dependencies:**
    ```bash
    pip install Flask
    ```

2.  **Run the CLI Chatbot (for testing/learning):**
    ```bash
    python chatbot.py
    ```

3.  **Run the Web Application:**
    ```bash
    python app.py
    ```
    Then visit `http://127.0.0.1:5000` in your browser.

## Database & Analytics

The chatbot logs all interactions to `chatbot.db`. You can view statistics inside the CLI mode by typing `stats`. To rate a response, type `feedback`.
