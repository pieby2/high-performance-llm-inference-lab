from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    prompt: str
    max_tokens: int
    submitted: float


@dataclass(frozen=True)
class Completion:
    text: str
    generated_tokens: int
    first_token: float | None
    finished: float
    started: float
    prompt_tokens: int | None = None
    token_count_source: str = "engine"


class Backend:
    name = "base"
    parallel = False

    def generate(self, requests: list[Request]) -> list[Completion]:
        raise NotImplementedError

    def reset_memory(self):
        pass

    def peak_memory_mib(self) -> float | None:
        return None

    def close(self):
        pass
