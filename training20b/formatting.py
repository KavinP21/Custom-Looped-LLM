"""One ChatML contract shared by SFT preparation, evaluation, and inference."""
from __future__ import annotations
import json
from .utils import identity


def tokenizer_identity(tokenizer):
    return identity({'backend': json.loads(tokenizer.backend_tokenizer.to_str()),
                     'special_ids': {s: tokenizer.encode(s, add_special_tokens=False)
                                     for s in ('<|endoftext|>', '<|im_start|>', '<|im_end|>')}})


def validate_tokenizer(tokenizer):
    expected = {'<|endoftext|>': [0], '<|im_start|>': [1], '<|im_end|>': [2]}
    actual = {s: tokenizer.encode(s, add_special_tokens=False) for s in expected}
    if len(tokenizer) != 49152 or actual != expected:
        raise ValueError('Tokenizer does not match the supplied checkpoint vocabulary/ChatML IDs')


def encode_chat(messages, tokenizer, *, generation=False):
    if not messages:
        raise ValueError('Empty conversation')
    ids, labels = [], []
    last = None
    for i, message in enumerate(messages):
        role, content = message['role'], message['content']
        if role not in ('system', 'user', 'assistant') or not isinstance(content, str):
            raise ValueError('Unsupported role or content')
        if role == 'system' and i != 0:
            raise ValueError('System message must be first')
        if role == 'assistant' and last != 'user':
            raise ValueError('Assistant must follow user')
        if role == 'user' and last not in (None, 'system', 'assistant'):
            raise ValueError('Consecutive user turns require explicit normalization')
        header = tokenizer.encode(f'<|im_start|>{role}\n', add_special_tokens=False)
        body = tokenizer.encode(content.strip(), add_special_tokens=False)
        ending = tokenizer.encode('<|im_end|>\n', add_special_tokens=False)
        ids.extend(header + body + ending)
        labels.extend([-100] * len(header) + (body + ending if role == 'assistant' else
                                             [-100] * (len(body) + len(ending))))
        last = role
    if generation:
        if last != 'user':
            raise ValueError('Generation must follow a user turn')
        header = tokenizer.encode('<|im_start|>assistant\n', add_special_tokens=False)
        ids.extend(header); labels.extend([-100] * len(header))
    elif last != 'assistant':
        raise ValueError('SFT example must end in a complete assistant response')
    return ids, labels
