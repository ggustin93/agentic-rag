"""Weather tool: error handling and the structured payload the frontend WeatherCard renders."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

from packages.core.tools import weather_tool


async def test_weather_error_does_not_leak_exception_text():
    with patch.object(
        weather_tool, "_geocode_location", AsyncMock(side_effect=ValueError("secret-host"))
    ):
        result = await weather_tool.get_weather(MagicMock(), "Nowhere")

    assert "secret-host" not in result
    assert "Nowhere" in result


API_RESPONSE = {
    "current": {
        "time": "2026-12-07T15:00",
        "temperature_2m": 1.4,
        "relative_humidity_2m": 94,
        "weather_code": 45,
        "wind_speed_10m": 3.6,
        "is_day": 1,
    }
}


async def test_get_weather_returns_card_payload():
    weather_tool._weather_cache.clear()
    response = MagicMock(json=lambda: API_RESPONSE, raise_for_status=lambda: None)
    client = AsyncMock()
    client.__aenter__.return_value.get = AsyncMock(return_value=response)

    with (
        patch.object(
            weather_tool, "_geocode_location", AsyncMock(return_value=(48.85, 2.35, "Paris"))
        ),
        patch.object(weather_tool.httpx, "AsyncClient", return_value=client),
    ):
        result = json.loads(await weather_tool.get_weather(MagicMock(), "Paris"))
        params = client.__aenter__.return_value.get.call_args.kwargs["params"]

    assert result["location"] == "Paris"
    assert result["condition"] == "foggy"
    assert result["unit"] == "°C"
    assert result["raw_api_response"] == API_RESPONSE
    assert result["formatted"].startswith("Paris: 1.4°C, foggy")
    assert params["timezone"] == "auto"
