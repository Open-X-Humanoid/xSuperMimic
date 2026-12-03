"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env).

Lossless fp32 deduplicated storage:
* ``xi`` stays constant for an episode, so each run of equal values is stored once
  in a global shared pool and every row keeps an int32 slot index.
* ``s1`` equals the next row's ``s`` unless the episode ended or a push cut the
  transition. Only those rows, plus the newest row of each environment, keep ``s1``
  in a global shared pool.
* ``a_prev`` is the previous row's ``a``, except on the first step of an episode
  (stored with that episode's ``xi``) and on the oldest row still in the buffer.
"""

from __future__ import annotations

import torch

from .mdp import STATE_DIM, XI_DIM

NUM_J = 29


class ReplayBuffer:
    """``contact``: also store the feet's simulated ground contact (0/1) at the end of each transition."""

    def __init__(self, T: int, N: int, device: str, xi_dim: int = XI_DIM, contact: bool = False,
                 segment_slots: int = 32, s1_slots: int = 32):
        if T <= 0 or N <= 0:
            raise ValueError("replay length and env count must be positive")
        self.T, self.N = int(T), int(N)
        self.device = torch.device(device)
        self.xi_dim = int(xi_dim)
        self.has_contact = bool(contact)
        dev = self.device

        self.s = torch.zeros(self.T, self.N, STATE_DIM, device=dev)
        self.a = torch.zeros(self.T, self.N, NUM_J, device=dev)
        self.r = torch.zeros(self.T, self.N, device=dev)
        self.f = torch.zeros(self.T, self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.T, self.N, dtype=torch.int32, device=dev)
        self.done = torch.zeros(self.T, self.N, dtype=torch.bool, device=dev)
        self.cut = torch.zeros(self.T, self.N, dtype=torch.bool, device=dev)
        self.contact = torch.zeros(self.T, self.N, 2, device=dev) if self.has_contact else None
        self.data = {"cut": self.cut, "done": self.done}
        if self.has_contact:
            self.data["contact"] = self.contact

        self.ptr, self.size = 0, 0
        self._all = torch.ones(self.N, dtype=torch.bool, device=dev)
        self.edge_a_prev = torch.zeros(self.N, NUM_J, device=dev)

        seg_per_env = max(1, min(int(segment_slots), self.T))
        self.seg_cap = seg_per_env * self.N
        self.xi_pool = torch.zeros(self.seg_cap, self.xi_dim, device=dev)
        self.a0_pool = torch.zeros(self.seg_cap, NUM_J, device=dev)
        self.xi_ref = torch.zeros(self.seg_cap, dtype=torch.int32, device=dev)
        self.xi_free = torch.zeros(self.seg_cap, dtype=torch.int32, device=dev)
        self.xi_free_n = 0
        self.xi_top = 0
        self.xi_slot = torch.full((self.T, self.N), -1, dtype=torch.int32, device=dev)

        s1_per_env = max(1, min(int(s1_slots), self.T))
        self.s1_cap = s1_per_env * self.N
        self.s1_pool = torch.zeros(self.s1_cap, STATE_DIM, device=dev)
        self.s1_free = torch.zeros(self.s1_cap, dtype=torch.int32, device=dev)
        self.s1_free_n = 0
        self.s1_top = 0
        self.s1_slot = torch.full((self.T, self.N), -1, dtype=torch.int32, device=dev)

    def add(self, tr: dict):
        dev = self.device
        if self.size == self.T and self.T > 1:
            new_oldest = (self.ptr + 1) % self.T
            cont = self.ep_step[new_oldest] > 0
            self.edge_a_prev = torch.where(cont.unsqueeze(-1), self.a[self.ptr], self.edge_a_prev)
        row = self.ptr
        ep = tr["ep_step"].to(device=dev, dtype=torch.int32)
        if self.size == 0:
            changed = self._all
            prev_slot = torch.zeros(self.N, dtype=torch.int32, device=dev)
        else:
            prev = (row - 1) % self.T
            prev_slot = self.xi_slot[prev]
            prev_idx = prev_slot.long()
            changed = (self.xi_pool[prev_idx] != tr["xi"]).any(-1) | (ep == 0)
        if self.size == self.T:
            self._release_s1(row, self._all)
            self._release_xi(row, changed if self.T == 1 else self._all)
        if self.size > 0 and not (self.size == self.T and ((self.ptr - 1) % self.T) == row):
            self._demote_newest((row - 1) % self.T)

        slot = self._open_segments(changed, tr["xi"], tr["a_prev"], prev_slot)
        self.xi_slot[row] = slot
        held = changed if (self.size == self.T and self.T == 1) else self._all
        self._incref(slot, held)

        self.s1_slot[row] = self._open_s1(tr["s1"])
        self.s[row] = tr["s"]
        self.a[row] = tr["a"]
        self.r[row] = tr["r"]
        self.f[row] = tr["f"]
        self.ep_step[row] = ep
        self.done[row] = tr["done"]
        self.cut[row] = tr["cut"]
        if self.has_contact:
            self.contact[row] = tr["contact"]
        if self.size == 0 or self.T == 1:
            self.edge_a_prev = tr["a_prev"]
        self.ptr = (row + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _release_s1(self, row: int, mask: torch.Tensor):
        slot = self.s1_slot[row]
        drop = mask & (slot >= 0)
        freed = slot[drop]
        m = int(freed.numel())
        if m == 0:
            return
        self.s1_free[self.s1_free_n : self.s1_free_n + m] = freed
        self.s1_free_n += m
        self.s1_slot[row] = torch.where(drop, -1, slot)

    def _release_xi(self, row: int, mask: torch.Tensor):
        slot = self.xi_slot[row]
        drop = mask & (slot >= 0)
        sl = slot[drop].long()
        if sl.numel() == 0:
            return
        refs = self.xi_ref[sl] - 1
        self.xi_ref[sl] = refs
        gone = sl[refs == 0]
        m = int(gone.numel())
        if m > 0:
            self.xi_free[self.xi_free_n : self.xi_free_n + m] = gone.to(torch.int32)
            self.xi_free_n += m
        self.xi_slot[row] = torch.where(drop, -1, slot)

    def _demote_newest(self, row: int):
        """The row is no longer newest: keep ``s1`` only when the chain breaks."""
        self._release_s1(row, ~(self.done[row] | self.cut[row]))

    def _take_global(self, count: int, kind: str) -> torch.Tensor:
        dev = self.device
        if kind == "xi":
            free_n, top = self.xi_free_n, self.xi_top
        else:
            free_n, top = self.s1_free_n, self.s1_top
        n_pop = min(count, free_n)
        n_fresh = count - n_pop
        if n_fresh > 0:
            self._ensure(kind, top + n_fresh)
        stack = self.xi_free if kind == "xi" else self.s1_free
        if n_pop > 0 and n_fresh > 0:
            popped = stack[free_n - n_pop : free_n].clone()
            fresh = torch.arange(top, top + n_fresh, dtype=torch.int32, device=dev)
            taken = torch.cat((popped, fresh))
        elif n_pop > 0:
            taken = stack[free_n - n_pop : free_n].clone()
        else:
            taken = torch.arange(top, top + n_fresh, dtype=torch.int32, device=dev)
        if kind == "xi":
            self.xi_free_n = free_n - n_pop
            self.xi_top = top + n_fresh
        else:
            self.s1_free_n = free_n - n_pop
            self.s1_top = top + n_fresh
        return taken

    def _open_segments(self, changed: torch.Tensor, xi: torch.Tensor, a_prev: torch.Tensor,
                       prev_slot: torch.Tensor) -> torch.Tensor:
        idx = changed.nonzero(as_tuple=False).flatten()
        k = int(idx.numel())
        if k == 0:
            return prev_slot
        taken = self._take_global(k, "xi")
        sl = taken.long()
        self.xi_pool[sl] = xi[idx]
        self.a0_pool[sl] = a_prev[idx]
        if k == self.N:
            return taken
        slot = prev_slot.clone()
        slot[idx] = taken
        return slot

    def _open_s1(self, s1: torch.Tensor) -> torch.Tensor:
        taken = self._take_global(self.N, "s1")
        self.s1_pool[taken.long()] = s1
        return taken

    def _incref(self, slot: torch.Tensor, mask: torch.Tensor):
        sl = slot[mask].long()
        if sl.numel() == 0:
            return
        self.xi_ref[sl] = self.xi_ref[sl] + 1

    def _ensure(self, kind: str, need: int):
        limit = self.T * self.N
        if need > limit:
            raise RuntimeError(f"{kind} slots ({need}) exceeded one entry per stored step ({limit})")
        cap = self.seg_cap if kind == "xi" else self.s1_cap
        if cap < need:
            self._grow(kind, need)

    def _grow(self, kind: str, need: int):
        limit = self.T * self.N
        cap = self.seg_cap if kind == "xi" else self.s1_cap
        new = min(limit, max(cap + max(cap // 2, self.N), need))
        if new <= cap:
            raise RuntimeError(f"{kind} table cannot grow past one slot per stored step")
        if kind == "xi":
            self.xi_pool = self._extend(self.xi_pool, new)
            self.a0_pool = self._extend(self.a0_pool, new)
            self.xi_ref = self._extend(self.xi_ref, new)
            self.xi_free = self._extend(self.xi_free, new)
            self.seg_cap = new
        else:
            self.s1_pool = self._extend(self.s1_pool, new)
            self.s1_free = self._extend(self.s1_free, new)
            self.s1_cap = new
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _extend(tensor: torch.Tensor, new: int) -> torch.Tensor:
        out = tensor.new_zeros((new,) + tensor.shape[1:])
        out[:tensor.shape[0]] = tensor
        return out

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        return (self.ptr - self.size + age) % self.T

    def _at(self, age: torch.Tensor, env: torch.Tensor, keys: tuple[str, ...]) -> dict:
        age, env = torch.broadcast_tensors(age.long(), env.long())
        want = set(keys)
        row = self._row(age)
        out = {}
        if want & {"a_prev", "xi"}:
            safe = self.xi_slot[row, env].clamp(min=0).long()
        if want & {"ep_step", "a_prev"}:
            ep = self.ep_step[row, env]
        if "s" in want:
            out["s"] = self.s[row, env]
        if "s1" in want:
            sslot = self.s1_slot[row, env]
            out["s1"] = torch.where(
                (sslot >= 0).unsqueeze(-1),
                self.s1_pool[sslot.clamp(min=0).long()],
                self.s[self._row(age + 1), env],
            )
        if "a" in want:
            out["a"] = self.a[row, env]
        if "a_prev" in want:
            a0 = self.a0_pool[safe]
            prev_a = self.a[self._row((age - 1).clamp(min=0)), env]
            use_a0 = ep == 0
            use_edge = (age == 0) & ~use_a0
            out["a_prev"] = torch.where(
                use_a0.unsqueeze(-1), a0,
                torch.where(use_edge.unsqueeze(-1), self.edge_a_prev[env], prev_a))
        if "xi" in want:
            out["xi"] = self.xi_pool[safe]
        if "r" in want:
            out["r"] = self.r[row, env]
        if "f" in want:
            out["f"] = self.f[row, env]
        if "ep_step" in want:
            out["ep_step"] = ep
        if "done" in want:
            out["done"] = self.done[row, env]
        if "cut" in want:
            out["cut"] = self.cut[row, env]
        if "contact" in want and self.has_contact:
            out["contact"] = self.contact[row, env]
        return out

    def sample_windows(self, B: int, k: int):
        """k-step windows; returns dict of (B, k, ...) tensors and a validity mask (B, k)."""
        t0 = torch.randint(0, self.size - k + 1, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        e = env.unsqueeze(-1).expand_as(ages)
        keys = ("s", "s1", "a", "a_prev", "xi", "done", "cut") + (("contact",) if self.has_contact else ())
        out = self._at(ages, e, keys=keys)
        d = (out["done"] | out["cut"]).float()
        out["mask"] = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        return out

    def sample_starts(self, B: int, hist: int):
        """Start points for imagination plus the indices of their observation history (oldest first)."""
        age = torch.randint(0, self.size, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        return self.starts_at(age, env, hist)

    def sample_start_frames(self, B: int):
        """``B`` random (age, env) entries and their reference frames, for :meth:`starts_at`."""
        age = torch.randint(0, self.size, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        return age, env, self.f[self._row(age), env]

    def starts_at(self, age: torch.Tensor, env: torch.Tensor, hist: int):
        """:meth:`sample_starts` at the given (age, env) entries."""
        row = self._row(age)
        ep_step = self.ep_step[row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        h_age = age.unsqueeze(-1) - back
        h_env = env.unsqueeze(-1).expand_as(h_age)
        keys = ("s", "a_prev", "xi", "f")
        start = self._at(age, env, keys=keys)
        hist_d = self._at(h_age, h_env, keys=keys)
        return start, hist_d
