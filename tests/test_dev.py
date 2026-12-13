from app import dev
from app.config import Settings


def test_main_runs_uvicorn_on_the_factory_with_configured_host_port_reload(monkeypatch):
    calls = []
    monkeypatch.setattr(
        dev, "get_settings", lambda: Settings(_env_file=None, port=8123, reload=False)
    )
    monkeypatch.setattr(dev.uvicorn, "run", lambda *a, **kw: calls.append((a, kw)))

    dev.main()

    assert calls == [
        (
            ("app.main:create_app",),
            {"factory": True, "host": "127.0.0.1", "port": 8123, "reload": False},
        )
    ]
