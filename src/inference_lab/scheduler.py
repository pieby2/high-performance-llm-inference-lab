"""Thread-safe, deadline-based microbatching; remote servers batch internally."""
from concurrent.futures import Future
from queue import Queue, Empty
import threading
import time

from .types import Backend, Request, Completion


class BatchScheduler:
    def __init__(self, backend: Backend, max_batch_size: int = 1, wait_ms: float = 0):
        if max_batch_size < 1 or wait_ms < 0:
            raise ValueError("invalid batch size or wait")
        self.backend = backend
        self.max_batch_size = max_batch_size
        self.wait = wait_ms / 1000
        self.queue = Queue()
        self.batch_sizes: list[int] = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, prompt: str, max_tokens: int) -> Future[Completion]:
        future = Future()
        self.queue.put((Request(prompt, max_tokens, time.perf_counter()), future))
        return future

    def _run(self):
        while True:
            first = self.queue.get()
            if first is None:
                return
            batch = [first]
            deadline = time.perf_counter() + self.wait
            stopping = False
            while len(batch) < self.max_batch_size:
                try:
                    item = self.queue.get(timeout=max(0, deadline - time.perf_counter()))
                except Empty:
                    break
                if item is None:
                    stopping = True
                    break
                batch.append(item)
            self.batch_sizes.append(len(batch))
            requests, futures = zip(*batch)
            try:
                results = self.backend.generate(list(requests))
                if len(results) != len(futures):
                    raise RuntimeError("backend returned wrong batch size")
                for future, result in zip(futures, results):
                    future.set_result(result)
            except Exception as exc:
                for future in futures:
                    future.set_exception(exc)
            if stopping:
                return

    def close(self):
        self.queue.put(None)
        self.thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
