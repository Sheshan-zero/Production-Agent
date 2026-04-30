const chatMessages = document.getElementById('chat-messages');
const userInput = document.getElementById('user-input');
const sendBtn = document.getElementById('send-btn');
const statsPanel = document.getElementById('stats-panel');

// Toggle Stats Panel
function toggleMenu() {
    statsPanel.classList.toggle('visible');
    if(statsPanel.classList.contains('hidden')) {
        statsPanel.classList.remove('hidden');
    }
}

// Auto-scroll to bottom
function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Format Time
function getTime() {
    const now = new Date();
    return now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

// Add message to DOM
function appendMessage(sender, text, metaData = null) {
    const msgDiv = document.createElement('div');
    msgDiv.classList.add('message');
    msgDiv.classList.add(sender === 'user' ? 'user-message' : 'bot-message');

    let metaHtml = `<div class="message-meta">${getTime()}</div>`;
    
    // Add TF-IDF & Sentiment metadata tags for the bot
    if (sender === 'bot' && metaData) {
        const conf = (metaData.confidence * 100).toFixed(0);
        metaHtml = `
            <div class="message-meta">
                ${getTime()} • 
                <span class="meta-tags">Intent: ${metaData.intent} (${conf}%)</span>
                <span class="meta-tags">Sentiment: ${metaData.sentiment}</span>
            </div>
        `;
    }

    msgDiv.innerHTML = `
        <div class="message-content">${text}</div>
        ${metaHtml}
    `;

    chatMessages.appendChild(msgDiv);
    scrollToBottom();
}

// Show typing indicator
function showTyping() {
    const typingDiv = document.createElement('div');
    typingDiv.classList.add('message', 'bot-message');
    typingDiv.id = 'typing-indicator';
    typingDiv.innerHTML = `
        <div class="typing-indicator">
            <span></span><span></span><span></span>
        </div>
    `;
    chatMessages.appendChild(typingDiv);
    scrollToBottom();
}

// Remove typing indicator
function removeTyping() {
    const indicator = document.getElementById('typing-indicator');
    if (indicator) {
        indicator.remove();
    }
}

// Send Message Logic
async function sendMessage() {
    const message = userInput.value.trim();
    if (!message) return;

    // 1. Show user message
    appendMessage('user', message);
    userInput.value = '';
    
    // 2. Show bot typing animation
    showTyping();

    try {
        // 3. Call Flask Backend API
        const response = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: message })
        });

        const data = await response.json();
        
        // 4. Fake network delay for realistic "typing" effect
        setTimeout(() => {
            removeTyping();
            appendMessage('bot', data.response, data.meta);
        }, 600 + Math.random() * 500); // 0.6s to 1.1s delay

    } catch (error) {
        console.error('Error:', error);
        removeTyping();
        appendMessage('bot', 'Network error. Please make sure the Flask server is running.');
    }
}

// Event Listeners
sendBtn.addEventListener('click', sendMessage);
userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        sendMessage();
    }
});
