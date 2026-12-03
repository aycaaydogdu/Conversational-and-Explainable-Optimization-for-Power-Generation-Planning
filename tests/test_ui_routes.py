"""The dispatch console is served with the API so the browser can post the CSVs."""
from fastapi.testclient import TestClient

from backend.api import app

client = TestClient(app)


def test_console_is_served_at_the_root():
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "/dispatch/solve" in page.text
    assert "112,2" not in page.text


def test_example_csvs_match_the_upload_contract():
    demand = client.get("/examples/demand.csv")
    plants = client.get("/examples/plant_state.csv")
    assert demand.status_code == 200
    assert plants.status_code == 200
    assert demand.text.startswith("hour,region_code,demand_mw")
    assert plants.text.startswith("plant_id,initial_output_mw,available")
    assert client.get("/examples/plants.csv").status_code == 404
