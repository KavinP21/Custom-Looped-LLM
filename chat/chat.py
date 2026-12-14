#!/usr/bin/env python3
"""Unified Chatting Harness for Recurrent-Depth 850M Models (foundation.pt, anneal.pt, SFT, etc.).

Usage:
    python chat/chat.py                        # Launch Terminal Rich TUI with foundation.pt
    python chat/chat.py --web                  # Launch Web Browser UI on http://127.0.0.1:7860
    python chat/chat.py --kv-cache int8        # Use ~2x smaller INT8 static KV cache
    python chat/chat.py --checkpoint path.pt   # Load any specific checkpoint
"""

import argparse
from chat_engine import default_checkpoint_path


def main():
    default_ckpt = default_checkpoint_path()
    parser = argparse.ArgumentParser(
        description="Multi-Turn Chatting Harness for Recurrent-Depth 850M Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python chat/chat.py                       # Interactive terminal chat (defaults to checkpoints/foundation.pt)
  python chat/chat.py --web                 # Web interface on localhost:7860
  python chat/chat.py --web --kv-cache int8 # Web interface with ~2x smaller INT8 static KV cache
  python chat/chat.py --device cpu          # Force CPU execution (float32)
"""
    )
    parser.add_argument("--web", action="store_true", help="Launch the web browser interface instead of terminal TUI")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address for web interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Port for web interface (default: 7860)")
    parser.add_argument("--checkpoint", type=str, default=default_ckpt, help=f"Path to checkpoint (default: {default_ckpt})")
    parser.add_argument("--device", type=str, default=None, choices=["mps", "cpu", "cuda"], help="Inference device (default: auto-detect)")
    parser.add_argument("--kv-cache", type=str, default="bf16", choices=["bf16", "int8"], help="Static KV cache dtype: bf16 (exact) or int8 (~2x smaller)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open browser when starting web UI")

    args = parser.parse_args()

    if args.web:
        from chat_web import run_web
        run_web(
            host=args.host,
            port=args.port,
            checkpoint_path=args.checkpoint,
            device=args.device,
            kv_cache_type=args.kv_cache,
            open_browser=not args.no_browser,
        )
    else:
        from chat_cli import run_cli
        run_cli(
            checkpoint_path=args.checkpoint,
            device=args.device,
            kv_cache_type=args.kv_cache,
        )


if __name__ == "__main__":
    main()
