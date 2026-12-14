"""Gradient accumulation across one node, with one shared batch schedule."""

from collections import defaultdict
import torch
import torch.distributed as dist


class TrainingGroup:
    def __init__(self, device, rank=0, size=1):
        self.device = device
        self.rank = rank
        self.size = size

    @property
    def primary(self):
        return self.rank == 0

    def sum(self, tensor):
        if self.size > 1:
            dist.all_reduce(tensor)
        return tensor

    def barrier(self):
        if self.size > 1:
            dist.barrier()

    def combine_gradients(self, model):
        """All-reduce FP32 gradients once per optimizer step in bounded buckets."""
        if self.size == 1:
            return
        buckets = defaultdict(list)
        for parameter in model.parameters():
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            buckets[parameter.grad.dtype].append(parameter.grad)
        for tensors in buckets.values():
            bucket, elements = [], 0
            for gradient in tensors:
                if bucket and (elements + gradient.numel()) * gradient.element_size() > 96 << 20:
                    self._sum_bucket(bucket)
                    bucket, elements = [], 0
                bucket.append(gradient)
                elements += gradient.numel()
            if bucket:
                self._sum_bucket(bucket)

    def _sum_bucket(self, bucket):
        if len(bucket) == 1:
            self.sum(bucket[0])
            return
        flat = torch.cat([gradient.reshape(-1) for gradient in bucket])
        self.sum(flat)
        for gradient, piece in zip(bucket, flat.split([g.numel() for g in bucket])):
            gradient.copy_(piece.view_as(gradient))

    def collect_rng(self, state):
        if self.size > 1:
            local = state['cuda'][0].to(self.device)
            states = [torch.empty_like(local) for _ in range(self.size)]
            dist.all_gather(states, local)
            state['cuda'] = [value.cpu() for value in states] if self.primary else None
        return state

    def restore_rng(self, state, step, seed):
        from .checkpoint import restore_rng
        cuda = state['cuda']
        restore_rng({**state, 'cuda': None})
        if self.device.type != 'cuda':
            return
        if cuda and self.rank < len(cuda):
            torch.cuda.set_rng_state(cuda[self.rank], self.device)
        else:
            torch.cuda.manual_seed(seed + 100003 * self.rank + step)


def accumulate(model, batches, targets, depth, chunk_tokens, group, amp, attention):
    """Accumulate on disjoint microbatches, normalized by global target count."""
    device = group.device
    local_loss = torch.zeros((), dtype=torch.float32, device=device)
    for index in range(group.rank, len(batches), group.size):
        row = batches[index]
        x = row['input_ids']
        y = row['labels']
        if device.type == 'cuda':
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        with attention(device), amp(device):
            loss = model.loss_sum(x, y, depth=depth, chunk_tokens=chunk_tokens)
        (loss / targets).backward()
        local_loss += loss.detach()
    group.combine_gradients(model)
    return group.sum(local_loss)
