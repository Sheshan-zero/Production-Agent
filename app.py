from flask import Flask, render_template, request, jsonify
from chatbot import Chatbot

app = Flask(__name__)
# Initialize our advanced chatbot engine
bot = Chatbot()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data.get("message", "").strip()
    
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Let the chatbot process the message
    response, meta = bot.respond(user_message)
    
    # If confidence is too low, the bot returns None
    if response is None:
        return jsonify({
            "response": "I'm sorry, I don't have the answer to that. Please contact our human support team at support@smartplast.com, or call +1-800-555-0199.",
            "meta": meta,
            "status": "unknown"
        })
        
    return jsonify({
        "response": response,
        "meta": meta,
        "status": "success"
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
