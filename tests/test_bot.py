import pytest

from zipnet.bot import check_url, main


@pytest.mark.parametrize("url", ["https://www.linkedin.com/games/zip/", "http://example.com/", "http://192.168.1.5:8765/",
                                 "http://localhost.evil.com/", "file:///etc/passwd", "http://127.0.0.2/"])
def test_refuses_external_addresses(url):
    with pytest.raises(ValueError):
        check_url(url)
    assert main(["--url", url, "--fast"]) == 2


@pytest.mark.parametrize("url", ["http://127.0.0.1:8765/", "http://localhost:9000/index.html"])
def test_accepts_local(url):
    assert check_url(url) == url


def test_bot_wins_on_local_game():
    """End to end, headless: own server, pixels only, real mouse, pixel confirmation."""
    pytest.importorskip("playwright")
    assert main(["--fast", "--rounds", "3", "--size", "6", "--check-vision"]) == 0
