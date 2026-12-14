"""Interactive Terminal Chatting Harness (Rich TUI).

Features:
- Live streaming token generation
- Real-time context window usage meter (2,048 tokens)
- Comprehensive per-turn and cumulative usage stats (tok/s, prefill, TTFT, KV memory, depth)
- Interactive slash commands: /reset, /depth, /temp, /stats, /help, /exit
"""

import sys
import os
import argparse
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.progress import BarColumn, Progress, TextColumn
from rich.live import Live
from rich.markdown import Markdown

from chat_engine import ModelEngine, ChatSession, default_checkpoint_path

console = Console()

def render_context_bar(current_tokens: int, max_tokens: int = 2048, base_tokens: int = 2048, width: int = 30) -> Text:
    """Render a visual context window gauge with base vs NTK extension indicator."""
    ratio = min(1.0, current_tokens / max_tokens)
    filled_len = int(round(width * ratio))
    base_mark_idx = int(round(width * (base_tokens / max_tokens)))

    bar_str = ""
    for i in range(width):
        if i < filled_len:
            bar_str += "█"
        elif i == base_mark_idx:
            bar_str += "┆"
        else:
            bar_str += "░"

    pct = (current_tokens / max_tokens) * 100
    
    # Color logic
    if current_tokens > base_tokens:
        bar_style = "bold magenta"
        mode_text = "[Dynamic NTK Extended]"
    else:
        bar_style = "bold cyan"
        mode_text = "[Standard RoPE]"

    text = Text()
    text.append("Context Window: ", style="bold white")
    text.append(f"[{bar_str}] ", style=bar_style)
    text.append(f"{current_tokens:,}", style="bold green" if current_tokens <= base_tokens else "bold yellow")
    text.append(f" / {max_tokens:,} tok ", style="dim white")
    text.append(f"({pct:.1f}%) ", style="bold cyan")
    text.append(f"{mode_text} (Base: {base_tokens:,} | Max: {max_tokens:,})", style="dim italic")
    return text

def render_header(device: str, r_mode: str, prompt_mode: str = "auto", ckpt_name: str = "",
                  max_context: int = 2048, kv_cache_type: str = "bf16", tokens_seen: Optional[int] = None) -> Panel:
    tok_suffix = f" ({tokens_seen/1e9:.2f}B tok)" if tokens_seen else ""
    title = Text(f" 🧠 Recurrent-Depth 850M — {ckpt_name or 'Test Harness'}{tok_suffix} ", style="bold white on blue")
    content = Text()
    content.append("Hardware: ", style="bold cyan")
    content.append(f"{device.upper()}  ", style="white")
    content.append("•  Context: ", style="bold cyan")
    content.append(f"{max_context:,} Tokens  ", style="white")
    content.append("•  KV: ", style="bold cyan")
    content.append(f"Static {kv_cache_type.upper()}  ", style="white")
    content.append("•  Depth: ", style="bold cyan")
    content.append(f"R={r_mode.upper()}  ", style="white")
    content.append("•  Mode: ", style="bold cyan")
    content.append(f"{prompt_mode}\n", style="white")
    content.append("Commands: ", style="bold yellow")
    content.append("/reset ", style="green")
    content.append("• ", style="dim")
    content.append("/depth 4|5|6|8|16|auto • ", style="green")
    content.append("/mode auto|base_qa|raw|chatml • ", style="green")
    content.append("/kv bf16|int8 • ", style="green")
    content.append("/temp <val> • ", style="green")
    content.append("/stats • ", style="green")
    content.append("/help • ", style="green")
    content.append("/exit", style="green")
    return Panel(content, title=title, border_style="blue", padding=(0, 1))

def render_stats_footer(stats: dict) -> Panel:
    t = Table.grid(expand=True)
    t.add_column(justify="left")
    t.add_column(justify="right")

    left = Text()
    left.append("⚡ ", style="bold yellow")
    left.append(f"{stats['decode_speed_tok_s']} tok/s", style="bold green")
    left.append("  │  Prefill: ", style="dim")
    left.append(f"{stats['prefill_time_ms']}ms", style="cyan")
    left.append(f" ({stats['prompt_tokens']} tok, {stats['prefill_speed_tok_s']} tok/s)", style="dim")
    left.append("  │  Decode: ", style="dim")
    left.append(f"{stats['decode_time_s']}s", style="cyan")
    left.append(f" ({stats['generated_tokens']} tok)", style="dim")
    left.append("  │  TTFT: ", style="dim")
    left.append(f"{stats['ttft_ms']}ms", style="cyan")

    right = Text()
    right.append("Context: ", style="dim")
    right.append(f"{stats['context_tokens']:,}/{stats['max_context']:,}", style="bold magenta" if stats['is_ntk_active'] else "bold cyan")
    right.append(f" ({stats['context_pct']}%)", style="dim")
    right.append("  │  KV Cache: ", style="dim")
    right.append(f"{stats['kv_cache_mb']} MB", style="yellow")
    right.append("  │  Depth: ", style="dim")
    right.append(f"R={stats['recurrent_depth']}", style="bold green")
    right.append(f" ({stats['effective_layers']} layers)", style="dim")

    t.add_row(left, right)
    return Panel(t, border_style="dim", padding=(0, 1))

def display_session_stats(session: ChatSession):
    if not session.turns_history:
        console.print("[dim yellow]No turns recorded in this session yet.[/dim yellow]")
        return

    table = Table(title="📊 Conversation Session History & Usage Statistics", border_style="blue")
    table.add_column("Turn", justify="center", style="dim")
    table.add_column("Prompt", style="white", max_width=32, overflow="ellipsis")
    table.add_column("Prompt Tok", justify="right", style="cyan")
    table.add_column("Gen Tok", justify="right", style="green")
    table.add_column("Speed (tok/s)", justify="right", style="bold yellow")
    table.add_column("TTFT", justify="right", style="dim")
    table.add_column("Context Total", justify="right", style="magenta")
    table.add_column("Depth (R)", justify="center", style="bold blue")
    table.add_column("KV Cache", justify="right", style="yellow")

    for idx, turn in enumerate(session.turns_history, 1):
        s = turn["stats"]
        table.add_row(
            str(idx),
            turn["user"].replace("\n", " "),
            str(s["prompt_tokens"]),
            str(s["generated_tokens"]),
            f"{s['decode_speed_tok_s']:.1f}",
            f"{s['ttft_ms']:.0f}ms",
            f"{s['context_tokens']:,}",
            f"R={s['recurrent_depth']}",
            f"{s['kv_cache_mb']:.1f} MB"
        )

    console.print(table)
    console.print(
        f"[bold]Total Turns:[/bold] {len(session.turns_history)}  •  "
        f"[bold]Total Prompt Tokens:[/bold] {session.total_prompt_tokens:,}  •  "
        f"[bold]Total Generated Tokens:[/bold] {session.total_generated_tokens:,}  •  "
        f"[bold]Current Context:[/bold] {session.seq_len:,} / {session.MAX_CONTEXT:,} ({session.seq_len/session.MAX_CONTEXT*100:.2f}%)\n"
    )

def run_cli(checkpoint_path: Optional[str] = None, device: Optional[str] = None, kv_cache_type: str = "bf16"):
    checkpoint_path = checkpoint_path or default_checkpoint_path()
    engine = ModelEngine(checkpoint_path=checkpoint_path, device=device, kv_cache_type=kv_cache_type)
    session = engine.create_session()

    depth_mode = "6" if engine.is_base_model else "8"
    prompt_mode = "auto"
    temperature = 0.4 if engine.is_base_model else 0.7
    min_p = 0.05
    max_new_tokens = 256
    repetition_penalty = 1.15

    console.clear()
    console.print(render_header(engine.device, depth_mode, prompt_mode, os.path.basename(checkpoint_path),
                                max_context=session.MAX_CONTEXT, kv_cache_type=session.kv_cache_type,
                                tokens_seen=engine.tokens_seen))
    console.print(render_context_bar(session.seq_len, session.MAX_CONTEXT, session.BASE_CONTEXT))
    console.print()

    while True:
        try:
            user_input = console.input("[bold cyan]You › [/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Exiting chat session. Goodbye![/dim]")
            break

        if not user_input:
            continue

        # Command handling
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd = parts[0].lower()

            if cmd in ("/exit", "/quit", "/q"):
                console.print("[dim]Goodbye![/dim]")
                break

            elif cmd in ("/reset", "/clear"):
                session.reset()
                console.print("[bold green]✓ Session context and KV cache wiped clean.[/bold green]")
                console.print(render_context_bar(session.seq_len, session.MAX_CONTEXT, session.BASE_CONTEXT))
                console.print()
                continue

            elif cmd == "/stats":
                display_session_stats(session)
                continue

            elif cmd == "/depth":
                if len(parts) > 1 and parts[1].lower() in ("4", "5", "6", "8", "16", "auto"):
                    depth_mode = parts[1].lower()
                    console.print(f"[green]✓ Recurrent depth mode set to: [bold]{depth_mode}[/bold][/green]")
                else:
                    console.print(f"[yellow]Current depth mode: {depth_mode}. Usage: /depth 4|5|6|8|16|auto[/yellow]")
                continue

            elif cmd == "/mode":
                if len(parts) > 1 and parts[1].lower() in ("auto", "base_qa", "raw", "chatml"):
                    prompt_mode = parts[1].lower()
                    console.print(f"[green]✓ Prompt mode set to: [bold]{prompt_mode}[/bold][/green]")
                else:
                    console.print(f"[yellow]Current prompt mode: {prompt_mode}. Usage: /mode auto|base_qa|raw|chatml[/yellow]")
                continue

            elif cmd == "/kv":
                if len(parts) > 1 and parts[1].lower() in ("bf16", "int8"):
                    session.set_kv_cache_type(parts[1].lower())
                    console.print(f"[green]✓ Static KV cache set to: [bold]{session.kv_cache_type.upper()}[/bold][/green]")
                else:
                    console.print(f"[yellow]Current KV cache: {session.kv_cache_type}. Usage: /kv bf16|int8[/yellow]")
                continue

            elif cmd == "/temp":
                if len(parts) > 1:
                    try:
                        temperature = float(parts[1])
                        console.print(f"[green]✓ Temperature set to: [bold]{temperature}[/bold][/green]")
                    except ValueError:
                        console.print("[red]Invalid temperature number.[/red]")
                else:
                    console.print(f"[yellow]Current temperature: {temperature}. Usage: /temp 0.7[/yellow]")
                continue

            elif cmd == "/min_p":
                if len(parts) > 1:
                    try:
                        min_p = float(parts[1])
                        console.print(f"[green]✓ Min-P set to: [bold]{min_p}[/bold][/green]")
                    except ValueError:
                        console.print("[red]Invalid min_p number.[/red]")
                else:
                    console.print(f"[yellow]Current min_p: {min_p}. Usage: /min_p 0.05[/yellow]")
                continue

            elif cmd == "/max_tokens":
                if len(parts) > 1:
                    try:
                        max_new_tokens = int(parts[1])
                        console.print(f"[green]✓ Max new tokens set to: [bold]{max_new_tokens}[/bold][/green]")
                    except ValueError:
                        console.print("[red]Invalid integer for max_tokens.[/red]")
                else:
                    console.print(f"[yellow]Current max_tokens: {max_new_tokens}. Usage: /max_tokens 256[/yellow]")
                continue

            elif cmd == "/help":
                console.print(
                    "\n[bold]Available Commands:[/bold]\n"
                    "  [green]/reset[/green]                - Clear conversation memory and reset KV cache\n"
                    "  [green]/depth 4|5|6|8|16|auto[/green] - Set recurrent depth (default R=6 for Phase-0)\n"
                    "  [green]/mode auto|base_qa|raw|chatml[/green] - Set prompt formatting mode\n"
                    "  [green]/kv bf16|int8[/green]         - Switch static KV cache (int8 is ~2x smaller)\n"
                    "  [green]/temp <float>[/green]         - Set sampling temperature (e.g. 0.4 or 0.7)\n"
                    "  [green]/min_p <float>[/green]        - Set Min-p threshold (e.g. 0.05)\n"
                    "  [green]/max_tokens <int>[/green]     - Set max output tokens per turn (e.g. 256)\n"
                    "  [green]/stats[/green]                - View full multi-turn conversation and token statistics table\n"
                    "  [green]/exit[/green]                 - Exit harness\n"
                )
                continue
            else:
                console.print(f"[red]Unknown command '{cmd}'. Type /help for available commands.[/red]")
                continue

        # Normal Generation Turn
        console.print("[bold green]Assistant › [/bold green]", end="")
        
        last_stats = None
        stream = session.stream_chat(
            user_input,
            depth_mode=depth_mode,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            prompt_mode=prompt_mode
        )

        for event in stream:
            if event["type"] == "start":
                # Depth routing indicator
                pass
            elif event["type"] == "token":
                sys.stdout.write(event["delta"])
                sys.stdout.flush()
            elif event["type"] == "stats":
                last_stats = event["stats"]
            elif event["type"] == "error":
                console.print(event["message"], style="red")

        sys.stdout.write("\n")
        sys.stdout.flush()

        # Render stats footer and updated context bar
        if last_stats:
            console.print(render_stats_footer(last_stats))
            console.print(render_context_bar(session.seq_len, session.MAX_CONTEXT, session.BASE_CONTEXT))
            console.print()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Recurrent Model Chat CLI")
    parser.add_argument("--checkpoint", type=str, default=default_checkpoint_path())
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--kv-cache", type=str, default="bf16", choices=["bf16", "int8"])
    args = parser.parse_args()
    run_cli(checkpoint_path=args.checkpoint, device=args.device, kv_cache_type=args.kv_cache)
