from pathlib import Path

from streamlit.testing.v1 import AppTest
import trip_planner as tp

APP = str(Path(__file__).resolve().parents[1] / 'app.py')


def draft(summary, total=10000):
    return {
        'goal': '3 days in Lahore for 2 people',
        'status': 'APPROVED',
        'plan': {'trip': {'city': 'Lahore, Pakistan', 'days': 3, 'people': 2, 'budget_pkr': 60000}},
        'itinerary': {
            'title': 'A Few Days in Lahore',
            'summary': summary,
            'days': [
                {
                    'day': 1,
                    'title': 'Old City & Heritage',
                    'activities': [{'time': 'Morning', 'title': 'Lahore Fort', 'description': 'Explore Mughal architecture.'}],
                }
            ],
            'notes': ['Carry bottled water'],
        },
        'budget': {
            'total_pkr': total,
            'items': [{'category': 'Stay', 'amount_pkr': total, 'basis': 'Hotel stay'}],
            'assumptions': ['Excludes intercity travel'],
            'notes': [],
        },
        'issues': [],
        'tool_calls': [
            {
                'tool': 'get_weather',
                'ok': True,
                'result': {
                    'location': 'Lahore, Pakistan',
                    'current': {'temperature_2m': 24, 'wind_speed_10m': 10, 'time': '2026-11-15T10:00'},
                },
            },
            {
                'tool': 'convert_currency',
                'ok': True,
                'result': {'target': 'USD', 'converted_amount': 215.0, 'updated_at': '2026-11-15'},
            },
        ],
        'events': [],
        'revisions': 0,
        'llm_calls': 4,
    }


def test_initial_screen_loads_without_key_or_network(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    monkeypatch.setattr(tp, 'get_setting', lambda name, default='': '')
    app = AppTest.from_file(APP).run(timeout=20)
    assert not app.exception
    # Chat input is present
    assert len(app.chat_input) > 0
    # No Groq API key input in the UI
    assert not any('groq api key' in t.label.lower() for t in app.text_input)


def test_missing_key_shows_friendly_warning(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    monkeypatch.setattr(tp, 'get_setting', lambda name, default='': '')
    app = AppTest.from_file(APP).run(timeout=20)
    assert any('GROQ_API_KEY' in w.value for w in app.warning)
    assert not app.exception


def test_chat_creates_itinerary_and_updates_sidebar(monkeypatch):
    monkeypatch.setattr(tp, 'get_setting', lambda name, default='': 'test-key' if name == 'GROQ_API_KEY' else default)
    monkeypatch.setattr(tp, 'orchestrate_trip', lambda *a, **kw: draft('Enchanting cultural journey in Lahore'))
    app = AppTest.from_file(APP).run(timeout=20)
    assert len(app.chat_input) > 0
    app.chat_input[0].set_value('Plan a 3-day trip to Lahore for 2').run(timeout=20)
    assert not app.exception
    assert 'trip' in app.session_state
    assert app.session_state['trip']['itinerary']['title'] == 'A Few Days in Lahore'
    assert any('Enchanting cultural journey in Lahore' in m.value for m in app.markdown)


def test_invalid_draft_amount_cannot_crash_rendering():
    app = AppTest.from_file(APP).run(timeout=20)
    app.session_state['trip'] = draft('Invalid amount', 10 ** 400)
    app.run(timeout=20)
    assert not app.exception


def test_no_technical_details_in_ui():
    app = AppTest.from_file(APP).run(timeout=20)
    app.session_state['trip'] = draft('Clean trip presentation')
    app.run(timeout=20)
    all_text = ' '.join(m.value for m in app.markdown) + ' '.join(c.value for c in app.caption)
    assert 'llm calls' not in all_text.lower()
    assert 'behind the plan' not in all_text.lower()
    assert 'review revisions' not in all_text.lower()


def test_sidebar_live_tools_present():
    app = AppTest.from_file(APP).run(timeout=20)
    assert any('city and country' in t.label.lower() for t in app.text_input)
    assert any('amount in pkr' in n.label.lower() for n in app.number_input)
