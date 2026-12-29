"""Automated verification suite for the multi-turn chatting harness."""

import sys
import os
import io
import time
import json

from chat_engine import ModelEngine
import chat_web

def test_engine_multiturn():
    print("\n--- 1. Testing Core Chat Engine & Multi-Turn Persistence ---")
    engine = ModelEngine()
    session = engine.create_session()

    # Turn 1
    prompt_1 = "Hello! My name is Alice and I study quantum computing."
    print(f"Turn 1 Prompt: {prompt_1}")
    text_1 = ""
    stats_1 = None
    for event in session.stream_chat(prompt_1, depth_mode="4", max_new_tokens=40):
        if event["type"] == "token":
            text_1 += event["delta"]
        elif event["type"] == "stats":
            stats_1 = event["stats"]

    print(f"Turn 1 Response: {text_1.strip()}")
    print(f"Turn 1 Stats: Context={stats_1['context_tokens']}/{stats_1['max_context']} tok ({stats_1['context_pct']}%), Speed={stats_1['decode_speed_tok_s']} tok/s, KV={stats_1['kv_cache_mb']} MB")
    assert stats_1["context_tokens"] > 0
    assert stats_1["recurrent_depth"] == 4

    # Turn 2: Recall test
    prompt_2 = "What is my name and field?"
    print(f"\nTurn 2 Prompt: {prompt_2}")
    text_2 = ""
    stats_2 = None
    for event in session.stream_chat(prompt_2, depth_mode="4", max_new_tokens=30):
        if event["type"] == "token":
            text_2 += event["delta"]
        elif event["type"] == "stats":
            stats_2 = event["stats"]

    print(f"Turn 2 Response: {text_2.strip()}")
    print(f"Turn 2 Stats: Context={stats_2['context_tokens']} tok, Prefill={stats_2['prefill_time_ms']}ms, Speed={stats_2['decode_speed_tok_s']} tok/s")
    assert stats_2["context_tokens"] > stats_1["context_tokens"]

    # Reset test
    session.reset()
    assert session.seq_len == 0
    assert session.cache is None
    print("✓ Session reset verified (context returned to 0 tokens).")

def test_web_handler_in_memory():
    print("\n--- 2. Testing Web Handler In-Memory ---")
    engine = ModelEngine()
    session = engine.create_session()
    HandlerClass = chat_web.make_handler(engine, session)

    class DummyHandler(HandlerClass):
        def __init__(self, method, path, body=b"", headers=None):
            self.rfile = io.BytesIO(body)
            self.wfile = io.BytesIO()
            self.command = method
            self.path = path
            self.request_version = "HTTP/1.1"
            self.headers = headers or {}
            self.close_connection = True
            
            if method == "GET":
                self.do_GET()
            elif method == "POST":
                self.do_POST()

        def send_response(self, code, message=None):
            self.response_code = code
            self.response_headers = []

        def send_header(self, keyword, value):
            self.response_headers.append((keyword, value))

        def end_headers(self):
            pass

    # Test GET /
    h1 = DummyHandler("GET", "/")
    assert h1.response_code == 200
    assert b"Recurrent-850M Aligned" in h1.wfile.getvalue()
    print("✓ In-memory GET / returns 200 OK with HTML UI.")

    # Test GET /api/stats
    h2 = DummyHandler("GET", "/api/stats")
    assert h2.response_code == 200
    stats = json.loads(h2.wfile.getvalue().decode("utf-8"))
    assert stats["max_context"] == session.MAX_CONTEXT
    print(f"✓ In-memory GET /api/stats returns: {stats}")

    # Test POST /api/chat
    payload = json.dumps({"message": "Hi!", "max_new_tokens": 10, "depth_mode": "4"}).encode("utf-8")
    h3 = DummyHandler("POST", "/api/chat", body=payload, headers={"Content-Length": str(len(payload))})
    assert h3.response_code == 200
    out_lines = h3.wfile.getvalue().decode("utf-8").split("\n")
    data_lines = [l for l in out_lines if l.startswith("data: ")]
    assert len(data_lines) > 0
    print(f"✓ In-memory POST /api/chat SSE stream returned {len(data_lines)} event packets.")

    # Test POST /api/reset
    h4 = DummyHandler("POST", "/api/reset", body=b"{}", headers={"Content-Length": "2"})
    assert h4.response_code == 200
    assert session.seq_len == 0
    print("✓ In-memory POST /api/reset resets session context.")

if __name__ == "__main__":
    test_engine_multiturn()
    test_web_handler_in_memory()
    print("\n=======================================================")
    print("🎉 ALL HARNESS TESTS PASSED SUCCESSFULLY!")
    print("=======================================================\n")
