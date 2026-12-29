import random
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.llm import MockLLM
from app.main import create_app
from app.store import Store
from app.tutor import Tutor


class Clock:
    def __init__(self, t=datetime(2026, 3, 2, 10, 0)):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    return Store(str(tmp_path / "t.db"), clock=clock)


@pytest.fixture
def tutor(store):
    return Tutor(store, MockLLM(), rng=random.Random(1))


@pytest.fixture
def client(tmp_path):
    class FakeSTT:
        size = "fake"

        def transcribe(self, path):
            return "ich möchte mir bewerben"

    return TestClient(create_app(str(tmp_path / "api.db"), MockLLM(), transcriber=FakeSTT()))
