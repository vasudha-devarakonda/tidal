# Copied unchanged from ~/pytorch-2.3.0/experiments/saved_tensor_offload.py (commit 03871d9757),
# for tidal's static_hook models (models/*_hooked.py).
"""Offload saved activations to CPU memory with torch.autograd.graph.saved_tensors_hooks.

Used by the hooked model copies in cnn/models/*_hooked.py and
transformer/models/modeling_*_hooked.py: a model wraps chosen parts of its
forward pass (e.g. its first N blocks) in `offloader.group(name)`, and every
tensor autograd saves inside it goes to pinned CPU memory instead of staying on
the GPU until backward.

How it works (PyTorch's saved-tensor hooks; see `torch.autograd.graph`):

  * pack (forward, once per saved tensor): a CUDA tensor of at least
    `min_bytes` that is not a parameter is copied to a pinned CPU buffer on a
    side stream (`non_blocking`), after the side stream waits for the compute
    stream. `record_stream` tells the caching allocator that the side stream
    still reads the GPU tensor, so its memory is reused only after the copy;
    the hook then drops its reference, and the GPU memory is freed as soon as
    the forward pass no longer needs the tensor. While more than
    `max_inflight_bytes` of copies are pending, the forward pass waits for the
    oldest: the GPU otherwise produces activations faster than PCIe drains
    them, and the memory of the pending ones cannot be reused yet.
  * unpack (backward, when a node needs the tensor): the CPU copy goes back to
    the GPU on the side stream and the compute stream waits for it. The GPU
    buffer is allocated on the compute stream, so the caching allocator can
    reuse it there after backward frees it. When
    backward first unpacks a tensor of group g, the copies of group g-1 (the
    group backward reaches next) start too, so they overlap with g's backward
    compute: at most two groups are back on the GPU at a time.

Lossless: the values backward sees are bit-identical copies, and no op runs
differently. Small tensors, parameters (and views of them) and CPU tensors are
returned as they are. Each tensor is copied once per time autograd saves it.

Use:
    off = SavedTensorOffloader()
    with off.group("layer3"):
        y = block(x)
"""
import collections
import contextlib

import torch
from torch.autograd.graph import saved_tensors_hooks

__all__ = ["SavedTensorOffloader"]


class _Packed:
    __slots__ = ("cpu", "group", "gpu", "event")

    def __init__(self, cpu, group):
        self.cpu = cpu          # pinned CPU copy (same size/strides as the original)
        self.group = group      # index of the group that saved it
        self.gpu = None         # GPU copy once prefetched / fetched
        self.event = None       # side-stream event: the GPU copy is ready


class SavedTensorOffloader:
    def __init__(self, min_bytes=1 << 20, max_inflight_bytes=1 << 30, enabled=True):
        self.min_bytes = min_bytes
        self.max_inflight_bytes = max_inflight_bytes
        self.enabled = enabled
        self._inflight = collections.deque()  # (event, bytes) of forward copies not known to be done
        self._inflight_bytes = 0
        self._stream = None
        self._param_ptrs = set()
        self._groups = []           # per forward pass: list of lists of _Packed
        self._group_ids = {}        # group name -> index in this forward pass
        self._fetched = set()       # group indexes already fetched/prefetched
        self.stats = dict(offloaded_bytes=0, offloaded_tensors=0, kept_tensors=0)

    # ---- setup -------------------------------------------------------------
    def track_params(self, module):
        """Remember `module`'s parameter storages: tensors sharing them stay on the GPU."""
        self._param_ptrs = {p.untyped_storage().data_ptr() for p in module.parameters()}
        return self

    def attach(self, root, units, n_active):
        """Offload what `units[i]` saves, for i < n_active(), via forward hooks.

        root: module whose parameters stay on the GPU (re-read when they move).
        units: modules in forward order; unit i becomes group i.
        n_active: callable returning how many leading units to offload, read
        at every forward (e.g. lambda: model.offload_layers).
        """
        open_ctx = {}

        def pre(i):
            def hook(module, args):
                if i == 0:
                    dev = next(root.parameters()).device
                    if getattr(self, "_tracked_device", None) != dev:
                        self.track_params(root)
                        self._tracked_device = dev
                if i < n_active():
                    cm = self.group(i)
                    cm.__enter__()
                    open_ctx.setdefault(i, []).append(cm)
            return hook

        def post(i):
            def hook(module, args, output):
                stack = open_ctx.get(i)
                if stack:
                    stack.pop().__exit__(None, None, None)
            return hook

        for i, m in enumerate(units):
            m.register_forward_pre_hook(pre(i))
            m.register_forward_hook(post(i), always_call=True)
        return self

    def _side_stream(self):
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        return self._stream

    # ---- forward -----------------------------------------------------------
    @contextlib.contextmanager
    def group(self, name):
        """Offload what autograd saves inside this block (no-op when disabled or no grad)."""
        if not (self.enabled and torch.is_grad_enabled()):
            yield
            return
        if self._fetched:  # a new forward pass: the previous one's backward has run
            self._new_pass()
        gid = self._group_ids.setdefault(name, len(self._groups))
        if gid == len(self._groups):
            self._groups.append([])
        with saved_tensors_hooks(lambda t: self._pack(t, gid), self._unpack):
            yield

    def _new_pass(self):
        self._groups, self._group_ids, self._fetched = [], {}, set()

    def _pack(self, t, gid):
        if (not t.is_cuda or t.numel() * t.element_size() < self.min_bytes
                or t.untyped_storage().data_ptr() in self._param_ptrs):
            self.stats["kept_tensors"] += 1
            return t
        if not _covers_storage_densely(t):
            t = t.clone()  # a view with an offset or gaps: copy just its elements
        s = self._side_stream()
        s.wait_stream(torch.cuda.current_stream())
        cpu = torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device="cpu", pin_memory=True)
        with torch.cuda.stream(s):
            cpu.copy_(t, non_blocking=True)
        t.record_stream(s)  # its memory is reused only after this copy
        nbytes = t.numel() * t.element_size()
        ev = torch.cuda.Event()
        ev.record(s)
        self._inflight.append((ev, nbytes))
        self._inflight_bytes += nbytes
        self._throttle()
        p = _Packed(cpu, gid)
        self._groups[gid].append(p)
        self.stats["offloaded_bytes"] += t.numel() * t.element_size()
        self.stats["offloaded_tensors"] += 1
        return p

    def _throttle(self):
        """Bound the GPU memory held by copies still in flight.

        The forward pass makes activations faster than PCIe drains them, and a
        tensor's memory is reusable only once its copy is done: unbounded, the
        allocator keeps reserving new memory for the next activations. Wait on
        the host for the oldest copies while more than max_inflight_bytes are
        pending (finished ones are dropped without waiting)."""
        q = self._inflight
        while q and q[0][0].query():
            self._inflight_bytes -= q.popleft()[1]
        while q and self._inflight_bytes > self.max_inflight_bytes:
            ev, n = q.popleft()
            ev.synchronize()
            self._inflight_bytes -= n

    # ---- backward ----------------------------------------------------------
    def _fetch_group(self, gid):
        if gid < 0 or gid in self._fetched:
            return
        self._fetched.add(gid)
        for p in self._groups[gid]:
            self._fetch(p)

    def _fetch(self, p):
        # Allocate on the compute stream, copy on the side stream. Allocating
        # under the side stream would put the block in that stream's pool of
        # the caching allocator, where the compute stream cannot reuse it once
        # freed: reserved memory then grows instead of shrinking.
        cur = torch.cuda.current_stream()
        p.gpu = torch.empty_strided(p.cpu.size(), p.cpu.stride(), dtype=p.cpu.dtype, device="cuda")
        s = self._side_stream()
        s.wait_stream(cur)  # the allocation (and anything before it) is ordered first
        with torch.cuda.stream(s):
            p.gpu.copy_(p.cpu, non_blocking=True)
            p.event = torch.cuda.Event()
            p.event.record(s)

    def _unpack(self, p):
        if not isinstance(p, _Packed):
            return p
        if p.gpu is None:
            if p.group in self._fetched:  # unpacked again (retain_graph): fetch it alone
                self._fetch(p)
            else:
                self._fetch_group(p.group)
        self._fetch_group(p.group - 1)  # what backward reaches next
        cur = torch.cuda.current_stream()
        cur.wait_event(p.event)
        g, p.gpu = p.gpu, None  # backward owns it now; freed when its node is done
        return g


def _covers_storage_densely(t):
    """Whether `t` starts at its storage's beginning and has no gaps or overlaps."""
    if t.storage_offset() != 0 or t.numel() * t.element_size() != t.untyped_storage().nbytes():
        return False
    order = sorted(range(t.dim()), key=lambda d: t.stride(d), reverse=True)
    return t.permute(order).is_contiguous()
