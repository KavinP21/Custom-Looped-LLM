"""Web-based Chat Interface for Recurrent-Depth 850M Aligned Model.

Zero external web dependencies (uses Python standard library http.server).
Features:
- Minimalist, dark-mode design (easy on the eyes)
- Live context window usage bar (0 to 2,048 tokens)
- Real-time Server-Sent Events (SSE) token streaming
- Full telemetry: TTFT, tok/s, prefill latency, decode time, KV cache RAM, recurrent depth
- Interactive controls: Depth (Auto, R=4, R=8, R=16), Temperature, Min-p, Max tokens, Reset
"""

import os
import sys
import json
import time
import argparse
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import webbrowser
from typing import Optional

from chat_engine import ModelEngine, ChatSession, default_checkpoint_path

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Recurrent-850M Aligned — Test Harness</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg: #0b0d14;
      --card-bg: #111420;
      --card-border: #1e2337;
      --accent-blue: #3b82f6;
      --accent-indigo: #6366f1;
      --accent-purple: #a855f7;
      --accent-green: #10b981;
      --accent-amber: #f59e0b;
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --text-dim: #64748b;
      --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      --font-mono: 'JetBrains Mono', monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background-color: var(--bg);
      color: var(--text-main);
      font-family: var(--font-sans);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }

    /* Header & Context Bar */
    header {
      background: rgba(17, 20, 32, 0.85);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--card-border);
      padding: 12px 24px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      z-index: 10;
    }

    .header-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .logo-badge {
      width: 32px;
      height: 32px;
      background: linear-gradient(135deg, #3b82f6, #8b5cf6);
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 14px;
      color: white;
      box-shadow: 0 0 16px rgba(99, 102, 241, 0.35);
    }

    .model-info h1 {
      font-size: 15px;
      font-weight: 700;
      letter-spacing: -0.01em;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .status-dot {
      width: 8px;
      height: 8px;
      background-color: var(--accent-green);
      border-radius: 50%;
      box-shadow: 0 0 8px var(--accent-green);
    }

    .model-sub {
      font-size: 12px;
      color: var(--text-muted);
      font-family: var(--font-mono);
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    /* Context Gauge */
    .context-meter-container {
      background: #0e111a;
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 8px 14px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .context-labels {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      font-family: var(--font-mono);
    }

    .context-title {
      color: var(--text-muted);
      display: flex;
      align-items: center;
      gap: 6px;
    }

    .context-nums {
      color: var(--text-main);
      font-weight: 600;
    }

    .context-track {
      height: 6px;
      background: #1a2033;
      border-radius: 4px;
      position: relative;
      overflow: hidden;
    }

    .context-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
      border-radius: 4px;
      transition: width 0.3s ease;
      box-shadow: 0 0 8px rgba(139, 92, 246, 0.5);
    }

    .context-marker {
      position: absolute;
      top: 0;
      bottom: 0;
      left: 100%;
      width: 2px;
      background: #f59e0b;
      z-index: 2;
    }

    .context-subtext {
      display: flex;
      justify-content: space-between;
      font-size: 10px;
      color: var(--text-dim);
      font-family: var(--font-mono);
    }

    /* Controls Bar */
    .controls-bar {
      display: flex;
      align-items: center;
      gap: 16px;
      font-size: 12px;
      color: var(--text-muted);
      background: rgba(14, 17, 26, 0.6);
      padding: 6px 14px;
      border-radius: 8px;
      border: 1px solid rgba(30, 35, 55, 0.6);
    }

    .control-item {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    select, input[type="range"] {
      background: #171b2b;
      border: 1px solid #28304a;
      color: var(--text-main);
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 12px;
      font-family: var(--font-sans);
      outline: none;
      cursor: pointer;
    }

    select:focus {
      border-color: var(--accent-blue);
    }

    .btn {
      background: #1e2438;
      border: 1px solid #313a5c;
      color: var(--text-main);
      padding: 5px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: all 0.2s;
    }

    .btn:hover {
      background: #2a3350;
      border-color: #43507d;
    }

    .btn-primary {
      background: var(--accent-indigo);
      border-color: #4f46e5;
    }
    .btn-primary:hover {
      background: #4338ca;
    }

    /* Main Chat Stream */
    #chat-container {
      flex: 1;
      overflow-y: auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      max-width: 900px;
      width: 100%;
      margin: 0 auto;
    }

    .message-row {
      display: flex;
      flex-direction: column;
      gap: 6px;
      animation: fadeIn 0.25s ease-out;
    }

    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(4px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .message-user {
      align-self: flex-end;
      max-width: 80%;
    }

    .message-assistant {
      align-self: flex-start;
      max-width: 88%;
      width: 100%;
    }

    .bubble {
      padding: 12px 18px;
      border-radius: 12px;
      font-size: 14.5px;
      line-height: 1.6;
    }

    .bubble-user {
      background: #1f2742;
      border: 1px solid #333d63;
      color: #f8fafc;
      border-bottom-right-radius: 4px;
    }

    .bubble-assistant {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      color: #e2e8f0;
      border-bottom-left-radius: 4px;
    }

    .bubble-assistant p { margin-bottom: 10px; }
    .bubble-assistant p:last-child { margin-bottom: 0; }
    .bubble-assistant code {
      font-family: var(--font-mono);
      background: #1a2033;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 13px;
    }
    .bubble-assistant pre {
      background: #0c0e17;
      border: 1px solid #1e2438;
      border-radius: 8px;
      padding: 12px;
      margin: 10px 0;
      overflow-x: auto;
    }
    .bubble-assistant pre code {
      background: transparent;
      padding: 0;
    }

    /* Stats Card Under Messages */
    .stats-chip {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-size: 11px;
      font-family: var(--font-mono);
      color: var(--text-dim);
      padding: 4px 6px;
    }

    .stat-badge {
      background: #131724;
      border: 1px solid #21283e;
      padding: 2px 8px;
      border-radius: 6px;
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }

    .stat-speed { color: var(--accent-green); font-weight: 600; }
    .stat-prefill { color: #60a5fa; }
    .stat-depth { color: #c084fc; font-weight: 600; }
    .stat-kv { color: #f59e0b; }

    /* Cursor */
    .cursor {
      display: inline-block;
      width: 7px;
      height: 15px;
      background: var(--accent-indigo);
      margin-left: 2px;
      vertical-align: middle;
      animation: blink 0.8s infinite;
    }

    @keyframes blink {
      0%, 100% { opacity: 1; }
      50% { opacity: 0; }
    }

    /* Footer & Input Area */
    footer {
      background: rgba(17, 20, 32, 0.85);
      backdrop-filter: blur(12px);
      border-top: 1px solid var(--card-border);
      padding: 16px 24px;
    }

    .input-wrapper {
      max-width: 900px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .input-box {
      display: flex;
      align-items: flex-end;
      background: #131726;
      border: 1px solid #232a42;
      border-radius: 12px;
      padding: 8px 12px;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
      transition: border-color 0.2s;
    }

    .input-box:focus-within {
      border-color: var(--accent-indigo);
      box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25);
    }

    textarea {
      flex: 1;
      background: transparent;
      border: none;
      color: var(--text-main);
      font-family: var(--font-sans);
      font-size: 14.5px;
      resize: none;
      outline: none;
      max-height: 150px;
      min-height: 24px;
      line-height: 1.5;
    }

    .send-btn {
      background: var(--accent-indigo);
      color: white;
      border: none;
      border-radius: 8px;
      width: 34px;
      height: 34px;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: background 0.2s;
      flex-shrink: 0;
    }

    .send-btn:hover { background: #4f46e5; }
    .send-btn:disabled { background: #28304a; cursor: not-allowed; opacity: 0.5; }

    .input-hints {
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: var(--text-dim);
      padding: 0 4px;
    }
  </style>
</head>
<body>

  <header>
    <div class="header-top">
      <div class="brand">
        <div class="logo-badge">R8</div>
        <div class="model-info">
          <h1>Recurrent-850M <span class="status-dot"></span></h1>
          <div class="model-sub">Hardware: <span id="hw-device">Loading</span> • <span id="ckpt-label">foundation.pt</span> • <span id="ctx-limit-label">2,048</span>-tok ctx • KV: <span id="kv-mode-label">BF16</span></div>
        </div>
      </div>
      <div class="header-actions">
        <button class="btn" onclick="resetChat()">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>
          New Chat
        </button>
      </div>
    </div>

    <!-- Context Window Bar -->
    <div class="context-meter-container">
      <div class="context-labels">
        <div class="context-title">
          <span>Context Window Length & Usage</span>
          <span id="ntk-badge" style="display:none; color: #c084fc; font-weight:600;">[NTK Active]</span>
        </div>
        <div class="context-nums">
          <span id="ctx-used">0</span> / <span id="ctx-max">2,048</span> tokens (<span id="ctx-pct">0.0%</span>)
        </div>
      </div>
      <div class="context-track">
        <div id="ctx-bar" class="context-fill"></div>
        <div class="context-marker" title="Context limit (2,048 tokens)"></div>
      </div>
      <div class="context-subtext">
        <span>0</span>
        <span>Standard RoPE</span>
        <span>2,048-token limit</span>
      </div>
    </div>

    <!-- Quick Controls -->
    <div class="controls-bar">
      <div class="control-item">
        <label for="depth-select">Recurrent Depth:</label>
        <select id="depth-select">
          <option value="6" selected>R = 6 (Phase-0 Peak • 28 layers)</option>
          <option value="8">R = 8 (Phase-0 Max • 36 layers)</option>
          <option value="4">R = 4 (Fast Dialogue • 20 layers)</option>
          <option value="5">R = 5 (SFT depth • 24 layers)</option>
          <option value="16">R = 16 (68 layers)</option>
          <option value="auto">Auto (Experimental heuristic)</option>
        </select>
      </div>
      <div class="control-item">
        <label for="prompt-mode-select">Mode:</label>
        <select id="prompt-mode-select">
          <option value="auto" selected>Auto (Base Q&A / ChatML)</option>
          <option value="base_qa">Base Q&A (User/Assistant)</option>
          <option value="raw">Raw Completion (Code/Text)</option>
          <option value="chatml">ChatML (Post-SFT)</option>
        </select>
      </div>
      <div class="control-item">
        <label for="kv-select">KV Cache:</label>
        <select id="kv-select">
          <option value="bf16" selected>Static BF16 (Exact)</option>
          <option value="int8">Static INT8 (~2× smaller)</option>
        </select>
      </div>
      <div class="control-item">
        <label for="temp-range">Temp: <span id="temp-val">0.4</span></label>
        <input type="range" id="temp-range" min="0" max="1.5" step="0.05" value="0.4" oninput="document.getElementById('temp-val').textContent = this.value">
      </div>
      <div class="control-item">
        <label for="tokens-range">Max New: <span id="tokens-val">256</span></label>
        <input type="range" id="tokens-range" min="64" max="1024" step="32" value="256" oninput="document.getElementById('tokens-val').textContent = this.value">
      </div>
    </div>
  </header>

  <!-- Chat History Feed -->
  <main id="chat-container">
    <div class="message-row message-assistant">
      <div class="bubble bubble-assistant">
        Recurrent-Depth 850M test interface. Conversation history is cached within a 2,048-token window.
        This checkpoint is experimental. Enter a prompt to test its responses.
      </div>
    </div>
  </main>

  <!-- Input Area -->
  <footer>
    <div class="input-wrapper">
      <div class="input-box">
        <textarea id="prompt-input" placeholder="Type a message or test query... (Enter to send, Shift+Enter for newline)" rows="1" onkeydown="handleKey(event)" oninput="this.style.height = ''; this.style.height = Math.min(this.scrollHeight, 150) + 'px'"></textarea>
        <button id="send-button" class="send-btn" onclick="sendMessage()">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m22 2-7 20-4-9-9-4Z"/><path d="M22 2 11 13"/></svg>
        </button>
      </div>
      <div class="input-hints">
        <span>Enter ↵ to send • Shift + Enter for newline</span>
        <span id="session-summary">Turns: 0 • Total Tokens: 0</span>
      </div>
    </div>
  </footer>

  <script>
    let isGenerating = false;
    const chatContainer = document.getElementById('chat-container');
    const promptInput = document.getElementById('prompt-input');
    const sendButton = document.getElementById('send-button');

    function updateContextMeter(used, maxTok = 2048, baseTok = 2048) {
      document.getElementById('ctx-used').textContent = used.toLocaleString();
      document.getElementById('ctx-max').textContent = maxTok.toLocaleString();
      const pct = ((used / maxTok) * 100).toFixed(1);
      document.getElementById('ctx-pct').textContent = pct + '%';
      document.getElementById('ctx-bar').style.width = Math.min(100, Math.max(0.5, pct)) + '%';
      
      const ntkBadge = document.getElementById('ntk-badge');
      if (used > baseTok) {
        ntkBadge.style.display = 'inline';
        ntkBadge.textContent = `[Dynamic NTK Active - ${(used/baseTok).toFixed(1)}x]`;
      } else {
        ntkBadge.style.display = 'none';
      }
    }

    function handleKey(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    }

    function appendUserMessage(text) {
      const row = document.createElement('div');
      row.className = 'message-row message-user';
      row.innerHTML = `<div class="bubble bubble-user">${escapeHtml(text)}</div>`;
      chatContainer.appendChild(row);
      chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function createAssistantMessage() {
      const row = document.createElement('div');
      row.className = 'message-row message-assistant';
      const bubble = document.createElement('div');
      bubble.className = 'bubble bubble-assistant';
      bubble.innerHTML = '<span class="cursor"></span>';
      
      const statsChip = document.createElement('div');
      statsChip.className = 'stats-chip';
      
      row.appendChild(bubble);
      row.appendChild(statsChip);
      chatContainer.appendChild(row);
      chatContainer.scrollTop = chatContainer.scrollHeight;
      return { row, bubble, statsChip };
    }

    function renderMarkdown(md) {
      if (window.marked && typeof marked.parse === 'function') {
        try { return marked.parse(md); } catch (e) {}
      }
      return md
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
        .replace(/```([a-z]*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>')
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\n\n/g, '<br><br>')
        .replace(/\n/g, '<br>');
    }

    async function sendMessage() {
      const text = promptInput.value.trim();
      if (!text || isGenerating) return;

      isGenerating = true;
      sendButton.disabled = true;
      promptInput.value = '';
      promptInput.style.height = 'auto';

      appendUserMessage(text);
      const asstMsg = createAssistantMessage();

      const depth = document.getElementById('depth-select').value;
      const promptMode = document.getElementById('prompt-mode-select').value;
      const kvMode = document.getElementById('kv-select').value;
      const temp = parseFloat(document.getElementById('temp-range').value);
      const maxTokens = parseInt(document.getElementById('tokens-range').value);

      try {
        const response = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: text,
            depth_mode: depth,
            prompt_mode: promptMode,
            kv_cache_type: kvMode,
            temperature: temp,
            max_new_tokens: maxTokens
          })
        });

        if (!response.ok) {
          throw new Error(`Server returned HTTP ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let fullResponse = '';
        let finished = false;

        while (!finished) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split('\n\n');
          buffer = parts.pop(); // keep last incomplete chunk

          for (const part of parts) {
            const lines = part.split('\n');
            for (const rawLine of lines) {
              const line = rawLine.trim();
              if (line.startsWith('data:')) {
                const dataStr = line.slice(5).trim();
                if (!dataStr) continue;
                try {
                  const event = JSON.parse(dataStr);

                  if (event.type === 'token') {
                    fullResponse += event.delta;
                    asstMsg.bubble.innerHTML = renderMarkdown(fullResponse) + '<span class="cursor"></span>';
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                  } else if (event.type === 'error') {
                    asstMsg.bubble.textContent = event.message;
                    finished = true;
                    break;
                  } else if (event.type === 'stats') {
                    const s = event.stats;
                    asstMsg.bubble.innerHTML = renderMarkdown(fullResponse); // remove cursor
                    
                    // Render stats badges
                    asstMsg.statsChip.innerHTML = `
                      <span class="stat-badge stat-speed">⚡ ${s.decode_speed_tok_s} tok/s</span>
                      <span class="stat-badge stat-prefill">Prefill: ${s.prefill_time_ms}ms (${s.prompt_tokens} tok)</span>
                      <span class="stat-badge">Decode: ${s.decode_time_s}s (${s.generated_tokens} tok)</span>
                      <span class="stat-badge">TTFT: ${s.ttft_ms}ms</span>
                      <span class="stat-badge stat-depth">Depth: R=${s.recurrent_depth} (${s.effective_layers} layers)</span>
                      <span class="stat-badge stat-kv">KV: ${s.kv_cache_mb} MB (${(s.kv_cache_type || 'bf16').toUpperCase()})</span>
                    `;
                    
                    updateContextMeter(s.context_tokens, s.max_context, s.base_context);
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                    finished = true;
                    break;
                  }
                } catch (jsonErr) {
                  console.warn('SSE event parse error:', jsonErr, dataStr);
                }
              }
            }
            if (finished) break;
          }
        }
        try { await reader.cancel(); } catch (e) {}
      } catch (err) {
        asstMsg.bubble.innerHTML = `<span style="color:#ef4444;">Error generating response: ${err.message}</span>`;
      } finally {
        isGenerating = false;
        sendButton.disabled = false;
        promptInput.focus();
        updateSummary();
      }
    }

    async function resetChat() {
      if (confirm('Clear conversation memory and reset KV cache?')) {
        await fetch('/api/reset', { method: 'POST' });
        chatContainer.innerHTML = `
          <div class="message-row message-assistant">
            <div class="bubble bubble-assistant">
              Conversation memory and KV cache wiped clean. Context window reset to 0 tokens.
            </div>
          </div>
        `;
        updateContextMeter(0);
        updateSummary();
      }
    }

    async function updateSummary() {
      try {
        const res = await fetch('/api/stats');
        const data = await res.json();
        document.getElementById('hw-device').textContent = (data.device || 'MPS').toUpperCase();
        if (data.max_context) {
          document.getElementById('ctx-limit-label').textContent = data.max_context.toLocaleString();
          document.getElementById('ctx-max').textContent = data.max_context.toLocaleString();
        }
        if (data.kv_cache_type) {
          document.getElementById('kv-mode-label').textContent = data.kv_cache_type.toUpperCase();
          document.getElementById('kv-select').value = data.kv_cache_type;
        }
        if (data.checkpoint) {
          const tokBadge = data.tokens_seen ? ` • ${(data.tokens_seen / 1e9).toFixed(2)}B` : '';
          document.getElementById('ckpt-label').textContent = data.checkpoint + (data.is_base_model ? ` (Base${tokBadge})` : ` (SFT${tokBadge})`);
        }
        document.getElementById('session-summary').textContent = 
          `Turns: ${data.total_turns} • Prompt: ${data.total_prompt_tokens} tok • Generated: ${data.total_generated_tokens} tok`;
      } catch (e) {}
    }
    updateSummary();

    function escapeHtml(text) {
      const div = document.createElement('div');
      div.textContent = text;
      return div.innerHTML;
    }
  </script>
</body>
</html>
"""

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

def make_handler(engine: ModelEngine, session: ChatSession):
    class ChatHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Suppress noisy HTTP request logging in terminal
            pass

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(HTML_TEMPLATE.encode("utf-8"))
            elif parsed.path == "/api/stats":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                data = {
                    "total_turns": len(session.turns_history),
                    "total_prompt_tokens": session.total_prompt_tokens,
                    "total_generated_tokens": session.total_generated_tokens,
                    "current_context_tokens": session.seq_len,
                    "max_context": session.MAX_CONTEXT,
                    "base_context": session.BASE_CONTEXT,
                    "device": engine.device,
                    "checkpoint": os.path.basename(engine.checkpoint_path),
                    "is_base_model": getattr(engine, "is_base_model", False),
                    "tokens_seen": getattr(engine, "tokens_seen", None),
                    "kv_cache_type": session.kv_cache_type,
                }
                self.wfile.write(json.dumps(data).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/reset":
                session.reset()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')

            elif parsed.path == "/api/chat":
                content_len = int(self.headers.get("Content-Length", 0))
                body_bytes = self.rfile.read(content_len)
                body = json.loads(body_bytes.decode("utf-8"))

                user_message = body.get("message", "")
                depth_mode = body.get("depth_mode", "6")
                prompt_mode = body.get("prompt_mode", "auto")
                kv_mode = body.get("kv_cache_type")
                if kv_mode in ("bf16", "int8") and kv_mode != session.kv_cache_type:
                    session.set_kv_cache_type(kv_mode)
                temp = float(body.get("temperature", 0.4))
                min_p = float(body.get("min_p", 0.05))
                max_tokens = int(body.get("max_new_tokens", 256))

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                stream = session.stream_chat(
                    user_message,
                    depth_mode=depth_mode,
                    max_new_tokens=max_tokens,
                    temperature=temp,
                    min_p=min_p,
                    prompt_mode=prompt_mode
                )

                for event in stream:
                    event_data = f"data: {json.dumps(event)}\n\n"
                    self.wfile.write(event_data.encode("utf-8"))
                    self.wfile.flush()

                self.close_connection = True
            else:
                self.send_response(404)
                self.end_headers()

    return ChatHandler

def run_web(host: str = "127.0.0.1", port: int = 7860, checkpoint_path: Optional[str] = None,
            device: Optional[str] = None, kv_cache_type: str = "bf16", open_browser: bool = True):
    checkpoint_path = checkpoint_path or default_checkpoint_path()
    engine = ModelEngine(checkpoint_path=checkpoint_path, device=device, kv_cache_type=kv_cache_type)
    session = engine.create_session()
    
    handler = make_handler(engine, session)
    server = ThreadedHTTPServer((host, port), handler)
    
    url = f"http://{host}:{port}"
    print(f"\n=======================================================")
    print(f"🚀 Web Interface running at: {url}")
    print(f"Hardware: {engine.device.upper()} • Context Window: {session.MAX_CONTEXT:,} Tokens")
    print(f"Press Ctrl+C to stop the server.")
    print(f"=======================================================\n")
    
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server...")
        server.server_close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Web-based Chat Interface")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--checkpoint", type=str, default=default_checkpoint_path())
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--kv-cache", type=str, default="bf16", choices=["bf16", "int8"])
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open browser")
    args = parser.parse_args()

    run_web(
        host=args.host,
        port=args.port,
        checkpoint_path=args.checkpoint,
        device=args.device,
        kv_cache_type=args.kv_cache,
        open_browser=not args.no_browser
    )
