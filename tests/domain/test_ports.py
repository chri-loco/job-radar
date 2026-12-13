import httpx

from app.domain.ports import JobBoard
from app.infra.boards.ashby import AshbyBoard
from app.infra.boards.greenhouse import GreenhouseBoard
from app.infra.boards.lever import LeverBoard
from tests.fakes import FakeBoard


def test_board_clients_and_fakes_expose_the_port_interface():
    client = httpx.AsyncClient()
    boards: list[JobBoard] = [
        GreenhouseBoard(client),
        AshbyBoard(client),
        LeverBoard(client),
        FakeBoard(),
    ]

    for board in boards:
        assert callable(board.list_jobs) and callable(board.get_job)
    assert [b.board for b in boards[:3]] == ["greenhouse", "ashby", "lever"]
