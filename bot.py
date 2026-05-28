"""Lightweight Telegram bot using NVIDIA API (compatible with OpenAI SDK)"""
import os
import logging
import asyncio
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread

import httpx

# Configuration
TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
NVIDIA_API_KEY = os.environ["LLM_API_KEY"]
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek/deepseek-r1")
NVIDIA_BASE = "https://integrate.api.nvidia.com/v1"
PORT = int(os.environ.get("PORT", "10000"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bot")

# Store conversation history per chat (last 20 messages)
conversations: dict[int, list] = {}
MAX_HISTORY = 20

SYSTEM_PROMPT = """You are Tony Agent, a helpful and friendly AI assistant. You speak Arabic and English fluently. Keep your answers clear, helpful, and concise. Use emojis occasionally to be friendly."""


async def call_nvidia(messages: list) -> str:
    """Call NVIDIA API (OpenAI-compatible) for chat completion."""
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.7,
    }
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{NVIDIA_BASE}/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


async def send_telegram(chat_id: int, text: str, parse_mode: str = "Markdown"):
    """Send a message via Telegram API."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    # Split long messages
    chunks = [text[i:i+4000] for i in range(0, len(text), 4000)]
    async with httpx.AsyncClient(timeout=30) as client:
        for chunk in chunks:
            try:
                await client.post(url, json={
                    "chat_id": chat_id,
                    "text": chunk,
                    "parse_mode": parse_mode,
                })
            except Exception:
                # Retry without parse_mode if markdown fails
                await client.post(url, json={
                    "chat_id": chat_id,
                    "text": chunk,
                })


async def send_typing(chat_id: int):
    """Send typing indicator."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendChatAction"
    async with httpx.AsyncClient(timeout=10) as client:
        await client.post(url, json={"chat_id": chat_id, "action": "typing"})


async def handle_message(update: dict):
    """Process incoming Telegram message."""
    msg = update.get("message", {})
    chat_id = msg.get("chat", {}).get("id")
    text = msg.get("text", "")
    user_name = msg.get("from", {}).get("first_name", "User")

    if not chat_id or not text:
        return

    log.info(f"Message from {user_name} ({chat_id}): {text[:50]}...")

    # Handle commands
    if text == "/start":
        await send_telegram(chat_id,
            f"مرحبا {user_name}! 👋\n\nأنا *Tony Agent*، مساعدك الذكي.\n"
            "أرسل لي أي سؤال وسأساعدك! 🚀\n\n"
            "Hi! I'm *Tony Agent*, your AI assistant. Ask me anything!",
        )
        conversations.pop(chat_id, None)
        return

    if text == "/clear":
        conversations.pop(chat_id, None)
        await send_telegram(chat_id, "✅ تم مسح المحادثة | Conversation cleared!")
        return

    # Build message history
    if chat_id not in conversations:
        conversations[chat_id] = []
    
    conversations[chat_id].append({"role": "user", "content": text})
    
    # Keep only last N messages
    if len(conversations[chat_id]) > MAX_HISTORY:
        conversations[chat_id] = conversations[chat_id][-MAX_HISTORY:]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + conversations[chat_id]

    try:
        await send_typing(chat_id)
        response = await call_nvidia(messages)
        conversations[chat_id].append({"role": "assistant", "content": response})
        await send_telegram(chat_id, response)
    except Exception as e:
        log.error(f"Error: {e}")
        await send_telegram(chat_id, f"⚠️ خطأ: {str(e)[:200]}")


async def poll_updates():
    """Long-polling for Telegram updates."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates"
    offset = 0
    
    # Delete webhook first
    async with httpx.AsyncClient(timeout=10) as client:
        await client.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/deleteWebhook")
    
    log.info("🤖 Tony Agent bot started (long-polling mode)")
    
    async with httpx.AsyncClient(timeout=60) as client:
        while True:
            try:
                resp = await client.get(url, params={
                    "offset": offset,
                    "timeout": 30,
                    "allowed_updates": ["message"],
                })
                data = resp.json()
                
                if data.get("ok"):
                    for update in data.get("result", []):
                        offset = update["update_id"] + 1
                        asyncio.create_task(handle_message(update))
            except httpx.ReadTimeout:
                continue
            except Exception as e:
                log.error(f"Polling error: {e}")
                await asyncio.sleep(5)


class HealthHandler(BaseHTTPRequestHandler):
    """Simple health check server for Render."""
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status":"ok","bot":"Tony Agent"}')
    
    def log_message(self, format, *args):
        pass  # Suppress access logs


def start_health_server():
    """Start health check HTTP server."""
    server = HTTPServer(("0.0.0.0", PORT), HealthHandler)
    log.info(f"Health server on port {PORT}")
    server.serve_forever()


async def main():
    # Start health server in background thread
    health_thread = Thread(target=start_health_server, daemon=True)
    health_thread.start()
    
    # Start polling
    await poll_updates()


if __name__ == "__main__":
    asyncio.run(main())
