"""Small deterministic behavior probes; not a competitive benchmark suite."""
import argparse
import json
import sys
from pathlib import Path

import torch

# The shared inference engine lives in chat/; run these scripts from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'chat'))
from chat_engine import ModelEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/deep_alignment/model_aligned_full.pt')
    parser.add_argument('--depths', type=int, nargs='+', default=[4, 8, 16])
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--output', default='diagnostics/chat_quality.json')
    args = parser.parse_args()
    engine = ModelEngine(args.checkpoint)
    results = {'checkpoint': args.checkpoint, 'device': engine.device,
               'torch': torch.__version__, 'temperature': 0.0, 'probes': []}
    probes = [
        ('arithmetic', [('What is 2 plus 2? Reply with only the number.', '4')]),
        ('literal_instruction', [('Reply with exactly the word banana.', 'banana')]),
        ('correction', [('What is 2 pus 2?', None),
                        ('I mean the math problem 2 plus 2. Reply with only the number.', '4')]),
        ('new_instruction', [('Reply with exactly the word red.', 'red'),
                             ('Now reply with exactly the word blue.', 'blue')]),
    ]
    for depth in args.depths:
        for name, turns in probes:
            session = engine.create_session()
            for turn, (prompt, expected) in enumerate(turns, start=1):
                for event in session.stream_chat(prompt, depth_mode=str(depth),
                                                 max_new_tokens=args.max_tokens,
                                                 temperature=0.0, min_p=0.0,
                                                 repetition_penalty=1.0):
                    if event['type'] == 'error':
                        raise RuntimeError(event['message'])
                    if event['type'] == 'stats':
                        stats = event['stats']
                row = {'name': name, 'turn': turn, 'depth': stats['recurrent_depth'],
                       'prompt': prompt, 'response': stats['full_response'],
                       'expected': expected, 'exact_match': None if expected is None else
                       stats['full_response'].strip() == expected}
                results['probes'].append(row)
                print(json.dumps(row), flush=True)
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
