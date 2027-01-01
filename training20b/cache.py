"""Bounded inference cache with separate storage for every recurrent iteration."""
import torch
from .reference.model import KVCache


class StaticKVCache(KVCache):
    def __init__(self, capacity):
        super().__init__()
        if capacity < 1:
            raise ValueError('Cache capacity must be positive')
        self.capacity = capacity
        self.buffers = {}

    def append(self, key, k, v):
        if torch.is_grad_enabled():
            raise RuntimeError('Static KV storage requires no_grad or inference_mode')
        if k.shape != v.shape:
            raise ValueError('Key and value shapes must match')
        previous = self.entries.get(key)
        length = 0 if previous is None else previous[0].shape[-2]
        if length != self.position:
            raise ValueError('Cache position does not match layer history')
        end = length + k.shape[-2]
        if end > self.capacity:
            raise ValueError('KV cache capacity exceeded')
        if key not in self.buffers:
            shape = (*k.shape[:-2], self.capacity, k.shape[-1])
            self.buffers[key] = (k.new_empty(shape), v.new_empty(shape))
        keys, values = self.buffers[key]
        if (keys.shape[:-2] != k.shape[:-2] or keys.shape[-1] != k.shape[-1]
                or keys.dtype != k.dtype or keys.device != k.device
                or values.dtype != v.dtype or values.device != v.device):
            raise ValueError('Cache batch, head shape, dtype or device changed')
        keys[..., length:end, :].copy_(k)
        values[..., length:end, :].copy_(v)
        self.entries[key] = (keys[..., :end, :], values[..., :end, :])
        return self.entries[key]

    def memory_bytes(self):
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size()
                   for k, v in self.buffers.values())

    def get_kv(self, key, dtype=None):
        entry = self.entries.get(key)
        if entry is None:
            return None
        if dtype is None or entry[0].dtype == dtype:
            return entry
        return entry[0].to(dtype), entry[1].to(dtype)

    def clear(self):
        super().clear()
        self.buffers.clear()


class QuantizedStaticKVCache(KVCache):
    """Symmetric per-head-per-token INT8 static KV cache (~2x smaller than BF16)."""

    def __init__(self, capacity):
        super().__init__()
        if capacity < 1:
            raise ValueError('Cache capacity must be positive')
        self.capacity = capacity
        self.buffers = {}  # key -> (k_q, v_q, k_scale, v_scale)
        self._lengths = {}

    @staticmethod
    def _quantize(x):
        scale = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.round(x.float() / scale).clamp(-127.0, 127.0).to(torch.int8)
        return q, scale.to(torch.float16)

    def append(self, key, k, v):
        if torch.is_grad_enabled():
            raise RuntimeError('Static KV storage requires no_grad or inference_mode')
        if k.shape != v.shape:
            raise ValueError('Key and value shapes must match')
        length = self._lengths.get(key, 0)
        if length != self.position:
            raise ValueError('Cache position does not match layer history')
        end = length + k.shape[-2]
        if end > self.capacity:
            raise ValueError('KV cache capacity exceeded')
        k_q, k_s = self._quantize(k)
        v_q, v_s = self._quantize(v)
        if key not in self.buffers:
            q_shape = (*k.shape[:-2], self.capacity, k.shape[-1])
            s_shape = (*k.shape[:-2], self.capacity, 1)
            self.buffers[key] = (
                torch.empty(q_shape, dtype=torch.int8, device=k.device),
                torch.empty(q_shape, dtype=torch.int8, device=v.device),
                torch.empty(s_shape, dtype=torch.float16, device=k.device),
                torch.empty(s_shape, dtype=torch.float16, device=v.device),
            )
        bk, bv, bks, bvs = self.buffers[key]
        if (bk.shape[:-2] != k.shape[:-2] or bk.shape[-1] != k.shape[-1]
                or bk.device != k.device):
            raise ValueError('Cache batch, head shape, or device changed')
        bk[..., length:end, :].copy_(k_q)
        bv[..., length:end, :].copy_(v_q)
        bks[..., length:end, :].copy_(k_s)
        bvs[..., length:end, :].copy_(v_s)
        self._lengths[key] = end
        k_out = bk[..., :end, :].to(k.dtype) * bks[..., :end, :].to(k.dtype)
        v_out = bv[..., :end, :].to(v.dtype) * bvs[..., :end, :].to(v.dtype)
        return k_out, v_out

    def memory_bytes(self):
        return sum(t.numel() * t.element_size() for group in self.buffers.values() for t in group)

    def get_kv(self, key, dtype=None):
        if key not in self.buffers:
            return None
        end = self._lengths.get(key, 0)
        if end <= 0:
            return None
        bk, bv, bks, bvs = self.buffers[key]
        out_dtype = dtype or torch.bfloat16
        k_out = bk[..., :end, :].to(out_dtype) * bks[..., :end, :].to(out_dtype)
        v_out = bv[..., :end, :].to(out_dtype) * bvs[..., :end, :].to(out_dtype)
        return k_out, v_out

    def clear(self):
        super().clear()
        self.buffers.clear()
        self._lengths.clear()


class BatchedStaticKVCache:
    """Pre-allocated static KV cache supporting heterogeneous left-padded batches + active compaction."""

    def __init__(self, batch_size: int, n_kv_heads: int, capacity: int, head_dim: int, device, dtype):
        self.batch_size = int(batch_size)
        self.n_kv_heads = int(n_kv_heads)
        self.capacity = int(capacity)
        self.head_dim = int(head_dim)
        self.device = device
        self.dtype = dtype
        self.position = 0
        self.buffers: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def append(self, key: tuple, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, h, s, d = k.shape
        end = self.position + s
        if end > self.capacity:
            raise ValueError(f'BatchedStaticKVCache overflow: {end} > {self.capacity}')
        if key not in self.buffers:
            self.buffers[key] = (
                torch.empty((b, h, self.capacity, d), dtype=self.dtype, device=self.device),
                torch.empty((b, h, self.capacity, d), dtype=self.dtype, device=self.device),
            )
        bk, bv = self.buffers[key]
        bk[:, :, self.position:end, :].copy_(k)
        bv[:, :, self.position:end, :].copy_(v)
        return bk[:, :, :end, :], bv[:, :, :end, :]

    def compact(self, keep_indices: torch.Tensor) -> None:
        end = self.position
        for key, (bk, bv) in list(self.buffers.items()):
            new_bk = torch.empty((keep_indices.numel(), self.n_kv_heads, self.capacity, self.head_dim),
                                 dtype=self.dtype, device=self.device)
            new_bv = torch.empty_like(new_bk)
            if end > 0:
                new_bk[:, :, :end, :].copy_(bk.index_select(0, keep_indices)[:, :, :end, :])
                new_bv[:, :, :end, :].copy_(bv.index_select(0, keep_indices)[:, :, :end, :])
            self.buffers[key] = (new_bk, new_bv)
        self.batch_size = int(keep_indices.numel())
