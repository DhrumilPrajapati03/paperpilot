import re
from pathlib import Path

import pytest

WEB = Path("src/web")


async def test_home_page_is_the_web_ui(client):
    response = await client.get("/")

    assert response.status_code == 200
    assert "<title>PaperPilot</title>" in response.text


async def test_files_used_by_the_page_exist(client):
    html = (await client.get("/")).text
    css = (await client.get("/styles.css")).text
    paths = set(re.findall(r'(?:href|src)="(/[^"]+)"', html) + re.findall(r'url\("([^"]+)"\)', css)) - {"/docs"}

    assert len(paths) >= 5
    for path in paths:
        assert (await client.get(path)).status_code == 200, path


@pytest.mark.parametrize("path", ["/docs", "/api/v1/health"])
async def test_ui_does_not_hide_other_routes(client, path):
    response = await client.get(path)

    assert response.status_code == 200
    assert "<title>PaperPilot</title>" not in response.text


def test_every_element_the_script_looks_up_is_in_the_page():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'\$\("([\w-]+)"\)', (WEB / "app.js").read_text(encoding="utf-8")))

    assert [element for element in ids if f'id="{element}"' not in html] == []
