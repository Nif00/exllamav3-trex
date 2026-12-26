"""
Gets T-REX expert slabs onto the GPU.

The slabs live in the .trex file. All layers share one VRAM buffer: a ring that keeps recently used
experts, followed by a scratch region for uploads that shouldn't displace them. The ring is written
front to back and wraps around, so the experts that have been in it longest are overwritten first.
"""
from __future__ import annotations
import os
import queue
from concurrent.futures import ThreadPoolExecutor
import torch

SLAB_ALIGN = 256
READ_THREADS = 8

# Calls with at most this many tokens (decoding) keep what they upload in the ring. Longer ones
# (prefill) touch nearly every expert and would flush it
ADMIT_TOKENS = 64

# The ring takes what VRAM is free on the first decode step, less this much for later allocations.
# EXL3_TREX_EXPERT_CACHE=<GiB> sets its size instead, 0 turns it off
HEADROOM = 3 * 1024**3 // 2
MIN_RING = 1024**3


def _align(n: int) -> int:
    return (n + SLAB_ALIGN - 1) // SLAB_ALIGN * SLAB_ALIGN


class ExpertStore:

    def __init__(self, path: str, device: torch.device, max_wave: int, max_slab_bytes: int, total_bytes: int):
        self.device = device
        self.scratch_bytes = max_wave * _align(max_slab_bytes)
        self.total_bytes = total_bytes
        self.ring_bytes = 0
        self.ring_sized = False
        self.buffer = torch.empty((self.scratch_bytes,), dtype = torch.uint8, device = device)
        self.staging = torch.empty((self.scratch_bytes,), dtype = torch.uint8, pin_memory = True)
        self.uploaded = None    # event: the staging buffer is free again

        self.index = {}         # expert key -> position in the ring, counted from its very start
        self.head = 0           # next position to write, counted the same way
        self.hits = 0
        self.misses = 0

        self.files = queue.SimpleQueue()
        for _ in range(READ_THREADS):
            self.files.put(open(path, "rb", buffering = 0))
        self.pool = ThreadPoolExecutor(max_workers = READ_THREADS, thread_name_prefix = "trex_read")

    def close(self):
        self.pool.shutdown()
        while not self.files.empty():
            self.files.get().close()
        self.buffer = self.staging = None
        self.index = {}

    def release_ring(self):
        """
        Gives the ring's VRAM back, e.g. to load another model. It is sized again, from what's then
        free, on the next decode step
        """
        torch.cuda.synchronize(self.device)     # queued kernels may still be reading the buffer
        self.buffer = None
        self.buffer = torch.empty((self.scratch_bytes,), dtype = torch.uint8, device = self.device)
        self.ring_bytes = 0
        self.ring_sized = False
        self.index = {}
        self.head = 0

    def _size_ring(self):
        self.ring_sized = True
        setting = os.environ.get("EXL3_TREX_EXPERT_CACHE")
        if setting is not None:
            ring = int(float(setting) * 1024**3)
        else:
            free = torch.cuda.mem_get_info(self.device)[0]
            free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            ring = free - HEADROOM
            if ring < MIN_RING:
                ring = 0
        ring = min(ring, self.total_bytes + self.scratch_bytes) // SLAB_ALIGN * SLAB_ALIGN
        # A ring that can't hold several uploads at once would overwrite what a call still needs
        if ring < 4 * self.scratch_bytes:
            return
        self.buffer = torch.empty((ring + self.scratch_bytes,), dtype = torch.uint8, device = self.device)
        self.ring_bytes = ring

    def fetch(self, keys: list, file_offsets: list, sizes: list, admit: bool) -> list:
        """
        Makes the slabs resident and returns their offsets in self.buffer. They stay valid until the
        next call. keys must be unique and at most max_wave of them
        """
        if admit and not self.ring_sized:
            self._size_ring()
        ring = self.ring_bytes
        where = [None] * len(keys)
        missing = []
        for i, key in enumerate(keys):
            position = self.index.get(key)
            if position is not None and self.head <= position + ring:
                where[i] = position % ring
            else:
                missing.append(i)
        self.hits += len(keys) - len(missing)
        self.misses += len(missing)
        if not missing:
            return where

        if admit and ring:
            upload = []
            pending = missing
            while pending:
                for i in pending:
                    size = _align(sizes[i])
                    position = self.head
                    if position % ring + size > ring:
                        position += ring - position % ring
                    self.head = position + size
                    self.index[keys[i]] = position
                    where[i] = position % ring
                    upload.append(i)
                # Residents that this has just written over have to be placed again
                pending = [
                    i for i, key in enumerate(keys)
                    if where[i] is not None and self.head > self.index[key] + ring
                ]
        else:
            at = ring
            for i in missing:
                where[i] = at
                at += _align(sizes[i])
            upload = missing

        self._upload(upload, where, file_offsets, sizes)
        return where

    def _upload(self, items: list, where: list, file_offsets: list, sizes: list):
        if self.uploaded is not None:
            self.uploaded.synchronize()

        reads = []
        at = 0
        for i in items:
            reads.append((i, at))
            at += _align(sizes[i])

        view = memoryview(self.staging.numpy())

        def read(job):
            i, start = job
            f = self.files.get()
            try:
                f.seek(file_offsets[i])
                if f.readinto(view[start : start + sizes[i]]) != sizes[i]:
                    raise IOError(f"Short read of an expert slab at {file_offsets[i]}")
            finally:
                self.files.put(f)

        # Each slab's copy starts as soon as it has been read, while the others are still loading
        for (i, start), _ in zip(reads, self.pool.map(read, reads)):
            size = sizes[i]
            self.buffer[where[i] : where[i] + size].copy_(self.staging[start : start + size], non_blocking = True)
        self.uploaded = torch.cuda.Event()
        self.uploaded.record(torch.cuda.current_stream(self.device))
