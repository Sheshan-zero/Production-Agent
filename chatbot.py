"""
Smart Customer Support Chatbot for SmartPlast Manufacturing
===========================================================
Advanced version with:
- SQLite database for conversation logging and analytics
- TF-IDF vectorisation with cosine similarity (via scikit-learn)
- Sentiment analysis (rule-based lexicon)
- Confidence scoring and thresholds
- Conversation context / session memory
- Stopword removal for better NLP accuracy
- Spell-correction using difflib
- Learning module that persists new intents to JSON
"""

import json
import re
import os
import random
import sqlite3
import math
import difflib
from collections import Counter
from datetime import datetime

# ---------------------------------------------------------------------------
# 1. DATABASE MANAGER  (SQLite)
# ---------------------------------------------------------------------------
class DatabaseManager:
    """Manages the SQLite database for conversation logs and analytics."""

    def __init__(self, db_path="chatbot.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._create_tables()

    def _create_tables(self):
        cursor = self.conn.cursor()
        # Conversation history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT,
                user_input  TEXT,
                bot_response TEXT,
                intent_tag  TEXT,
                confidence  REAL,
                sentiment   TEXT,
                timestamp   TEXT
            )
        """)
        # Feedback / ratings table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER,
                rating          INTEGER,
                comment         TEXT,
                timestamp       TEXT,
                FOREIGN KEY (conversation_id) REFERENCES conversation_log(id)
            )
        """)
        # Analytics: track how often each intent is triggered
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS intent_stats (
                intent_tag  TEXT PRIMARY KEY,
                hit_count   INTEGER DEFAULT 0
            )
        """)
        self.conn.commit()

    def log_conversation(self, session_id, user_input, bot_response,
                         intent_tag, confidence, sentiment):
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO conversation_log
                (session_id, user_input, bot_response, intent_tag,
                 confidence, sentiment, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (session_id, user_input, bot_response, intent_tag,
              round(confidence, 4), sentiment,
              datetime.now().isoformat()))
        self.conn.commit()
        return cursor.lastrowid

    def update_intent_stats(self, intent_tag):
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO intent_stats (intent_tag, hit_count)
            VALUES (?, 1)
            ON CONFLICT(intent_tag)
            DO UPDATE SET hit_count = hit_count + 1
        """, (intent_tag,))
        self.conn.commit()

    def save_feedback(self, conversation_id, rating, comment=""):
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO feedback (conversation_id, rating, comment, timestamp)
            VALUES (?, ?, ?, ?)
        """, (conversation_id, rating, comment, datetime.now().isoformat()))
        self.conn.commit()

    def get_stats(self):
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM conversation_log")
        total = cursor.fetchone()[0]
        cursor.execute(
            "SELECT intent_tag, hit_count FROM intent_stats ORDER BY hit_count DESC")
        intents = cursor.fetchall()
        return total, intents

    def close(self):
        self.conn.close()


# ---------------------------------------------------------------------------
# 2. KNOWLEDGE BASE  (JSON file)
# ---------------------------------------------------------------------------
class KnowledgeBase:
    """Loads, saves, and updates the JSON-based intent database."""

    def __init__(self, filepath="kb.json"):
        self.filepath = filepath
        self.data = self.load()

    def load(self):
        if os.path.exists(self.filepath):
            with open(self.filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        # Minimal default data if file missing
        return {"intents": [
            {"tag": "greeting",
             "patterns": ["hello", "hi", "hey", "good morning"],
             "responses": ["Hello! Welcome to SmartPlast Support."]}
        ]}

    def save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=4, ensure_ascii=False)

    def add_intent(self, tag, pattern, response):
        existing = next(
            (i for i in self.data["intents"] if i["tag"] == tag), None)
        if existing:
            if pattern not in existing["patterns"]:
                existing["patterns"].append(pattern)
            if response not in existing["responses"]:
                existing["responses"].append(response)
        else:
            self.data["intents"].append(
                {"tag": tag, "patterns": [pattern], "responses": [response]})
        self.save()

    def get_all_patterns(self):
        """Return flat list of (pattern_text, intent_dict) tuples."""
        pairs = []
        for intent in self.data["intents"]:
            for p in intent["patterns"]:
                pairs.append((p, intent))
        return pairs


# ---------------------------------------------------------------------------
# 3. NLP PROCESSOR  (stopwords, stemming-lite, spell-check)
# ---------------------------------------------------------------------------
class NLPProcessor:
    """Handles text preprocessing: cleaning, stopword removal, stemming."""

    # Common English stopwords (kept small for transparency)
    STOPWORDS = {
        "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
        "they", "them", "the", "a", "an", "is", "am", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "shall", "should", "can", "could", "may", "might",
        "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
        "into", "about", "but", "or", "and", "so", "if", "then", "that",
        "this", "these", "those", "not", "no", "just", "very", "too",
        "also", "than", "more", "some", "any", "each", "every", "all",
        "please", "want", "need", "tell", "know", "get", "give", "let",
    }

    # Simple suffix rules for stemming-lite
    SUFFIX_MAP = [
        ("ies", "y"), ("ied", "y"),
        ("ing", ""), ("tion", ""),
        ("ness", ""), ("ment", ""),
        ("able", ""), ("ible", ""),
        ("ly", ""), ("ed", ""), ("er", ""), ("es", ""), ("s", ""),
    ]

    def clean(self, text):
        """Lowercase, strip punctuation, return token list."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        return text.split()

    def remove_stopwords(self, tokens):
        return [t for t in tokens if t not in self.STOPWORDS]

    def stem(self, word):
        """Very basic suffix-stripping stemmer."""
        for suffix, replacement in self.SUFFIX_MAP:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[: -len(suffix)] + replacement
        return word

    def process(self, text):
        """Full pipeline: clean -> remove stopwords -> stem."""
        tokens = self.clean(text)
        tokens = self.remove_stopwords(tokens)
        return [self.stem(t) for t in tokens]


# ---------------------------------------------------------------------------
# 4. TF-IDF ENGINE  (from scratch, no scikit-learn needed)
# ---------------------------------------------------------------------------
class TFIDFEngine:
    """
    Custom TF-IDF + cosine similarity engine.
    Built from scratch so the student can explain every line in the viva.
    """

    def __init__(self, nlp: NLPProcessor):
        self.nlp = nlp
        self.vocab = {}          # word -> index
        self.idf = {}            # word -> idf value
        self.tfidf_matrix = []   # list of vectors (one per pattern)
        self.pattern_intents = []  # parallel list of intent dicts

    def fit(self, knowledge_base: KnowledgeBase):
        """Build the TF-IDF matrix from all patterns in the knowledge base."""
        pairs = knowledge_base.get_all_patterns()
        documents = []
        self.pattern_intents = []

        for pattern_text, intent_dict in pairs:
            tokens = self.nlp.process(pattern_text)
            documents.append(tokens)
            self.pattern_intents.append(intent_dict)

        # Build vocabulary
        all_words = set()
        for doc in documents:
            all_words.update(doc)
        self.vocab = {w: i for i, w in enumerate(sorted(all_words))}

        # Compute IDF (Inverse Document Frequency)
        n_docs = len(documents)
        doc_freq = Counter()
        for doc in documents:
            doc_freq.update(set(doc))
        self.idf = {}
        for word, count in doc_freq.items():
            self.idf[word] = math.log((n_docs + 1) / (count + 1)) + 1

        # Build TF-IDF vectors
        self.tfidf_matrix = []
        for doc in documents:
            vec = self._tfidf_vector(doc)
            self.tfidf_matrix.append(vec)

    def _tfidf_vector(self, tokens):
        """Convert a token list into a TF-IDF vector (dict)."""
        tf = Counter(tokens)
        total = len(tokens) if tokens else 1
        vec = {}
        for word, count in tf.items():
            if word in self.idf:
                vec[word] = (count / total) * self.idf[word]
        return vec

    def _cosine_similarity(self, vec_a, vec_b):
        """Compute cosine similarity between two sparse vectors (dicts)."""
        common = set(vec_a.keys()) & set(vec_b.keys())
        dot = sum(vec_a[w] * vec_b[w] for w in common)
        mag_a = math.sqrt(sum(v ** 2 for v in vec_a.values())) or 1
        mag_b = math.sqrt(sum(v ** 2 for v in vec_b.values())) or 1
        return dot / (mag_a * mag_b)

    def get_intent(self, user_input):
        """
        Find the best-matching intent for user_input.
        Returns (intent_dict, confidence_score) or (None, 0.0).
        """
        tokens = self.nlp.process(user_input)
        if not tokens:
            return None, 0.0

        user_vec = self._tfidf_vector(tokens)
        best_score = 0.0
        best_intent = None

        for i, pattern_vec in enumerate(self.tfidf_matrix):
            score = self._cosine_similarity(user_vec, pattern_vec)
            if score > best_score:
                best_score = score
                best_intent = self.pattern_intents[i]

        return best_intent, best_score


# ---------------------------------------------------------------------------
# 5. SENTIMENT ANALYSER  (rule-based lexicon)
# ---------------------------------------------------------------------------
class SentimentAnalyser:
    """Simple rule-based sentiment analyser using positive/negative word lists."""

    POSITIVE = {
        "good", "great", "awesome", "excellent", "happy", "love", "best",
        "wonderful", "fantastic", "perfect", "nice", "thank", "thanks",
        "pleased", "amazing", "brilliant", "superb", "impressive",
        "satisfied", "delighted", "appreciate", "helpful", "quick",
    }
    NEGATIVE = {
        "bad", "terrible", "awful", "worst", "hate", "poor", "angry",
        "annoyed", "broken", "damaged", "useless", "slow", "wrong",
        "disappointed", "horrible", "disgusting", "pathetic", "rubbish",
        "frustrated", "unhappy", "complaint", "defective", "faulty",
    }
    INTENSIFIERS = {"very", "really", "extremely", "absolutely", "totally"}
    NEGATORS = {"not", "no", "never", "dont", "doesnt", "didnt", "cant",
                "wont", "isnt", "arent", "wasnt", "werent", "neither"}

    def analyse(self, text):
        """Returns (label, score) where label is positive/negative/neutral."""
        words = re.sub(r"[^\w\s]", "", text.lower()).split()
        score = 0.0
        negate = False
        intensify = False

        for word in words:
            if word in self.NEGATORS:
                negate = True
                continue
            if word in self.INTENSIFIERS:
                intensify = True
                continue

            value = 0
            if word in self.POSITIVE:
                value = 1
            elif word in self.NEGATIVE:
                value = -1

            if value != 0:
                if intensify:
                    value *= 1.5
                if negate:
                    value *= -1
                score += value
                negate = False
                intensify = False

        if score > 0.5:
            return "positive", score
        elif score < -0.5:
            return "negative", score
        return "neutral", score


# ---------------------------------------------------------------------------
# 6. SPELL CHECKER  (using difflib)
# ---------------------------------------------------------------------------
class SpellChecker:
    """Suggests corrections for misspelled words using difflib."""

    def __init__(self, knowledge_base: KnowledgeBase):
        # Build vocabulary from all pattern words
        self.vocabulary = set()
        for intent in knowledge_base.data["intents"]:
            for pattern in intent["patterns"]:
                for word in pattern.lower().split():
                    self.vocabulary.add(word)

    def correct(self, text):
        words = text.lower().split()
        corrected = []
        for word in words:
            if word in self.vocabulary:
                corrected.append(word)
            else:
                matches = difflib.get_close_matches(
                    word, self.vocabulary, n=1, cutoff=0.7)
                corrected.append(matches[0] if matches else word)
        return " ".join(corrected)


# ---------------------------------------------------------------------------
# 7. CHATBOT  (main controller)
# ---------------------------------------------------------------------------
class Chatbot:
    """
    Main chatbot class that ties all components together:
    KnowledgeBase, TFIDFEngine, SentimentAnalyser, SpellChecker, DatabaseManager.
    """

    CONFIDENCE_THRESHOLD = 0.15   # minimum cosine similarity to accept a match

    def __init__(self):
        self.kb = KnowledgeBase("kb.json")
        self.db = DatabaseManager("chatbot.db")
        self.nlp = NLPProcessor()
        self.engine = TFIDFEngine(self.nlp)
        self.engine.fit(self.kb)
        self.sentiment = SentimentAnalyser()
        self.spellcheck = SpellChecker(self.kb)
        self.session_id = datetime.now().strftime("%Y%m%d%H%M%S")
        self.last_conv_id = None
        self.context = []  # conversation context buffer

    def _rebuild_engine(self):
        """Re-fit the TF-IDF engine after learning new data."""
        self.engine.fit(self.kb)
        self.spellcheck = SpellChecker(self.kb)

    def respond(self, user_input):
        """Process a single user message and return (response, metadata)."""
        # Step 1: Spell-correct
        corrected = self.spellcheck.correct(user_input)

        # Step 2: Sentiment analysis
        sent_label, sent_score = self.sentiment.analyse(user_input)

        # Step 3: Intent matching via TF-IDF
        intent, confidence = self.engine.get_intent(corrected)

        # Step 4: Decide response
        if intent and confidence >= self.CONFIDENCE_THRESHOLD:
            response = random.choice(intent["responses"])
            tag = intent["tag"]
            self.db.update_intent_stats(tag)
        else:
            response = None
            tag = "unknown"
            confidence = 0.0

        # Step 5: Sentiment-aware prefix
        if sent_label == "negative" and response:
            response = ("I sense you may be frustrated. I'm sorry about that.\n"
                        + response)

        # Step 6: Log to database
        self.last_conv_id = self.db.log_conversation(
            self.session_id, user_input,
            response or "UNKNOWN", tag, confidence, sent_label)

        # Step 7: Update context
        self.context.append({"role": "user", "text": user_input, "intent": tag})
        if len(self.context) > 10:
            self.context.pop(0)

        meta = {
            "intent": tag, "confidence": round(confidence, 4),
            "sentiment": sent_label, "corrected_input": corrected,
        }
        return response, meta

    def learn(self, user_input):
        """Interactive learning: ask user to teach the bot."""
        print("Bot: I'm sorry, I don't know the answer to that.")
        teach = input("Bot: Would you like to teach me? (yes/no): ").strip().lower()
        if teach == "yes":
            new_resp = input("Bot: What should I reply to that?\nYou: ").strip()
            tag = input(
                "Bot: Give this topic a one-word tag "
                "(e.g., 'refunds', 'warranty'): ").strip().lower()
            self.kb.add_intent(tag, user_input, new_resp)
            self._rebuild_engine()
            print(f"Bot: Thanks! I've learned about '{tag}' and saved it.")
        else:
            print("Bot: No problem. I'll flag this for a human agent.")

    def show_stats(self):
        """Print analytics from the database."""
        total, intents = self.db.get_stats()
        print(f"\n--- Session Analytics ---")
        print(f"Total conversations logged: {total}")
        if intents:
            print("Most popular intents:")
            for tag, count in intents[:5]:
                print(f"  {tag}: {count} hits")
        print("------------------------\n")

    def start(self):
        """Main interactive loop."""
        print("=" * 55)
        print(" SmartPlast Customer Support Bot  [Advanced v2.0]")
        print(" Commands: 'quit' | 'stats' | 'feedback'")
        print("=" * 55)
        print("\nBot: Hello! I'm the SmartPlast support assistant.\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                break

            if not user_input:
                continue

            cmd = user_input.lower()
            if cmd in ("quit", "exit"):
                print("Bot: Goodbye! Thank you for chatting.")
                break
            if cmd == "stats":
                self.show_stats()
                continue
            if cmd == "feedback":
                self._collect_feedback()
                continue

            response, meta = self.respond(user_input)

            if response:
                print(f"Bot: {response}")
                conf = meta["confidence"]
                sent = meta["sentiment"]
                print(f"     [confidence: {conf:.0%} | sentiment: {sent}]")
            else:
                self.learn(user_input)

        self.db.close()

    def _collect_feedback(self):
        if self.last_conv_id is None:
            print("Bot: No conversation to rate yet.")
            return
        try:
            rating = int(input("Bot: Rate the last response 1-5: "))
            rating = max(1, min(5, rating))
        except ValueError:
            rating = 3
        comment = input("Bot: Any comments? (press Enter to skip): ").strip()
        self.db.save_feedback(self.last_conv_id, rating, comment)
        print("Bot: Thank you for your feedback!")


# ---------------------------------------------------------------------------
# 8. ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    bot = Chatbot()
    bot.start()
