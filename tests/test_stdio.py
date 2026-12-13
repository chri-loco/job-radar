from app import stdio
from app.config import Settings


def test_main_serves_the_server_over_stdio(monkeypatch):
    calls = []

    class FakeServer:
        async def run_stdio_async(self):
            calls.append("stdio")

    monkeypatch.setattr(stdio, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(stdio, "create_server", lambda settings: FakeServer())

    stdio.main()

    assert calls == ["stdio"]
