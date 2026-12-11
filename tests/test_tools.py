import math
from unittest.mock import Mock

import pytest
import trip_planner as tp


def response(data):
    result = Mock()
    result.json.return_value = data
    return result


def test_live_weather_resolves_location_and_preserves_dates(monkeypatch):
    get = Mock(side_effect=[response({'results': [{'name': 'Lahore', 'country': 'Pakistan', 'country_code': 'PK', 'latitude': 31.5, 'longitude': 74.3}]}), response({'current': {'time': '2026-11-15T10:00', 'temperature_2m': 23, 'weather_code': 0}, 'daily': {'time': ['2026-11-15']}, 'timezone': 'Asia/Karachi'})])
    monkeypatch.setattr(tp.requests, 'get', get)
    result = tp.get_weather('Lahore, Pakistan')
    assert result['location'] == 'Lahore, Pakistan'
    assert result['current']['temperature_2m'] == 23
    assert result['source'] == 'https://open-meteo.com/'
    assert get.call_count == 2


def test_unknown_city_is_not_invented(monkeypatch):
    monkeypatch.setattr(tp.requests, 'get', Mock(return_value=response({})))
    with pytest.raises(tp.ToolError, match='find'):
        tp.get_weather('NowhereUnknown')


def test_conversion_uses_pkr_base_and_live_timestamp(monkeypatch):
    tp.clear_rate_cache()
    get = Mock(return_value=response({'result': 'success', 'base_code': 'PKR', 'rates': {'USD': 0.0035, 'EUR': 0.0032}, 'time_last_update_utc': 'Sun, 15 Nov 2026 00:00:00 +0000'}))
    monkeypatch.setattr(tp.requests, 'get', get)
    result = tp.convert_currency(60000, 'USD')
    assert result['converted_amount'] == 210
    assert result['base'] == 'PKR'
    assert '2026' in result['updated_at']
    tp.convert_currency(100, 'EUR')
    assert get.call_count == 1
    with pytest.raises(tp.ToolError, match='Unsupported'):
        tp.convert_currency(100, 'ZZZ')
    tp.clear_rate_cache()


@pytest.mark.parametrize('amount', [-1, math.nan, math.inf, True, 'bad', 10 ** 400])
def test_invalid_amounts_never_reach_api(amount):
    with pytest.raises(tp.ToolError):
        tp.convert_currency(amount, 'USD')


def test_network_error_is_actionable(monkeypatch):
    monkeypatch.setattr(tp.requests, 'get', Mock(side_effect=tp.requests.Timeout()))
    with pytest.raises(tp.ToolError, match='unavailable'):
        tp.get_weather('Lahore')
