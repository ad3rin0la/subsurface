from collections import OrderedDict


class Cache:
    """Per-operator LRU. Keys include all variable inputs."""
    def __init__(self, capacity=2048):
        self.entries = OrderedDict()
        self.capacity = capacity
        self.hits = 0

    def evaluate(self, row, fn):
        key = row.tobytes()
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        value = fn(row)
        if len(self.entries) >= self.capacity:
            self.entries.popitem(last=False)
        self.entries[key] = value
        return value
