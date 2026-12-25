"""Persistent graph-space refinement independent of an oracle's semantics."""

from __future__ import annotations

from collections import Counter, deque

import numpy as np

from .spaces import graph_inventory


class PersistentLocalSearch:
    """Expand diverse good parents without wasting work restarting neighborhoods."""

    def __init__(self, space, pool, config, rng):
        self.space, self.pool, self.config, self.rng = space, pool, config, rng
        self.streams = {}
        self.inventories = {}
        self.scale = None

    def _select(self, archive, excluded):
        if self.scale is None:
            self.scale = max(float(np.std([r.cost for r in archive])), 1e-6)
        selected = []
        seen = set(excluded)
        counts = Counter()
        for _ in range(self.config.parents):
            best, best_priority = None, None
            for scored in archive:
                c = scored.candidate
                if c.key in seen:
                    continue
                stream = self.streams.get(c.key)
                if stream is not None and stream.exhausted:
                    continue
                expanded = stream.attempts if stream is not None else 0
                inventory = self.inventories.get(c.key)
                if inventory is None:
                    inventory = graph_inventory(c.graph)
                    self.inventories[c.key] = inventory
                priority = (
                    scored.cost
                    + self.scale * self.config.exploration_weight * np.log1p(expanded / 12)
                    + self.scale * self.config.inventory_diversity * counts[inventory]
                )
                if best is None or priority < best_priority:
                    best, best_priority = c, priority
            if best is None:
                break
            selected.append(best)
            seen.add(best.key)
            counts[self.inventories[best.key]] += 1
        return selected

    def sample(self, archive, count, cap):
        if count <= 0 or cap <= 0:
            return [], 0
        active = deque()
        visited = set()
        pending, accepted = [], []
        attempts = 0
        while len(accepted) < count and attempts < cap:
            if not active:
                parents = self._select(archive, visited)
                if not parents:
                    break
                for c in parents:
                    visited.add(c.key)
                    if c.key not in self.streams:
                        self.streams[c.key] = self.space.neighborhood(c.graph, self.rng)
                    active.append(self.streams[c.key])
            stream = active.popleft()
            state = stream.next_state()
            if state is None:
                continue
            active.append(stream)
            attempts += 1
            candidate = self.pool.register(self.space.accept_local(stream, state), "local")
            if candidate is not None:
                pending.append(candidate)
            if len(pending) >= min(16, count - len(accepted)):
                accepted.extend(self.pool.feasible(pending))
                pending.clear()
        accepted.extend(self.pool.feasible(pending))
        return accepted, attempts
