"""Run with: python -m streamlit run app.py"""

import base64
from html import escape
import json
import math
from pathlib import Path
import re

import streamlit as st

import trip_planner as tp
from trip_planner import (
    AgentError,
    ToolError,
    convert_currency,
    get_weather,
    get_setting,
    make_context,
    orchestrate_trip,
)

ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title='Roam · A trip worth taking',
    page_icon='✦',
    layout='wide',
    initial_sidebar_state='expanded',
)


@st.cache_data
def design_assets():
    css = (ROOT / 'styles.css').read_text(encoding='utf-8')
    for path in sorted((ROOT / 'assets').glob('*.css')):
        fonts = path.read_text(encoding='utf-8')
        for filename in re.findall(r'url\(([^)]+)\)', fonts):
            font_path = ROOT / 'assets' / filename
            if font_path.is_file():
                encoded = base64.b64encode(font_path.read_bytes()).decode()
                fonts = fonts.replace(filename, 'data:font/woff2;base64,' + encoded)
        css += '\n' + fonts
    photo = ROOT / 'assets' / 'mountains.jpg'
    image = 'data:image/jpeg;base64,' + base64.b64encode(photo.read_bytes()).decode() if photo.exists() else ''
    return css, image


def html(value):
    st.html(value)


def money(value):
    try:
        amount = float(value)
        return f'PKR {amount:,.0f}' if math.isfinite(amount) else 'Needs correction'
    except (ValueError, TypeError, OverflowError):
        return 'Needs correction'


def text_list(value):
    return [x for x in value if isinstance(x, str)] if isinstance(value, list) else []


def export_markdown(result):
    itinerary, budget = result.get('itinerary', {}), result.get('budget', {})
    lines = [
        f"# {itinerary.get('title', 'Roam travel notes')}",
        '',
        f"Goal: {result.get('goal', '')}",
        '',
        itinerary.get('summary', result.get('answer', '')),
        '',
    ]
    for day in itinerary.get('days', []):
        lines += [f"## Day {day.get('day', '')}: {day.get('title', '')}", '']
        for activity in day.get('activities', []):
            lines += [f"- **{activity.get('time', '')} · {activity.get('title', '')}** — {activity.get('description', '')}"]
        lines += ['']
    if budget:
        lines += ['## Estimated Budget', '']
        for item in budget.get('items', []):
            lines += [f"- {item.get('category', '')}: {money(item.get('amount_pkr', 0))} — {item.get('basis', '')}"]
        lines += ['', f"Total: {money(budget.get('total_pkr', 0))}", '']
    for key, obj in [('assumptions', budget), ('notes', budget), ('notes', itinerary)]:
        lines += [f'- {note}' for note in text_list(obj.get(key))]
    lines += ['', '## Live Sources', '']
    for call in result.get('tool_calls', []):
        data = call.get('result', {})
        if call.get('ok'):
            stamp = data.get('updated_at') or data.get('current', {}).get('time', '')
            lines += [f"- {call.get('tool')}: {data.get('source', '')} · {stamp}"]
        else:
            lines += [f"- {call.get('tool')}: unavailable — {call.get('error', '')}"]
    lines += ['', 'Costs are estimates, not booking quotes. Check availability and entry requirements before travel.']
    return '\n'.join(lines)


def run_team(goal, api_key, model, history=None):
    if not api_key:
        st.error('Please ensure your GROQ_API_KEY is configured in your .env file to plan trips.')
        return None
    runtime = tp.make_context(api_key, model)
    with st.status('Consulting Roam travel concierge…', expanded=True) as status:
        def on_event(msg):
            if 'interpret request' in msg:
                status.write('✦ Understanding your travel vision…')
            elif 'tool:get_weather' in msg:
                status.write('⛅ Checking live weather forecast…')
            elif 'tool:convert_currency' in msg:
                status.write('💱 Looking up real-time currency rates…')
            elif 'budget' in msg and 'draft ready' in msg:
                status.write('💰 Budget estimates structured…')
            elif 'budget' in msg:
                status.write('💰 Calculating practical cost breakdown…')
            elif 'writer' in msg and 'draft ready' in msg:
                status.write('📝 Itinerary draft prepared…')
            elif 'writer' in msg:
                status.write('📝 Crafting day-by-day travel plan…')
            elif 'reviewer' in msg and 'APPROVED' in msg:
                status.write('✓ Plan verified and approved…')
            elif 'reviewer' in msg:
                status.write('🔍 Reviewing pace, coherence and budget…')
            elif 'rate limit' in msg:
                match = re.search(r'([\d.]+)s', msg)
                sec = f" (resuming in ~{float(match.group(1)):.0f}s)" if match else ""
                status.write(f'⏳ Pacing requests with service provider{sec}…')

        runtime.on_event = on_event
        try:
            result = tp.orchestrate_trip(goal, context=runtime, history=history)
        except tp.AgentError as exc:
            status.update(label='Could not complete your request', state='error')
            err_msg = str(exc)
            if 'rate limit' in err_msg.lower():
                st.error("⏳ Groq's on-demand token rate limit was momentarily reached. The service requires a brief cooldown between requests. Please wait ~30 seconds and send your message again.")
            else:
                st.error(err_msg)
            return None
            st.error(str(exc))
            return None
        good = result.get('status') in ('APPROVED', 'ANSWERED', 'CLARIFICATION')
        status.update(
            label='Ready to explore!' if good else 'Draft ready',
            state='complete',
            expanded=False,
        )
    return result


def render_sidebar_trip_notes(result):
    st.sidebar.markdown('## ✦ Trip Notes')
    st.sidebar.caption('Personalized itinerary, live weather & budget breakdown.')

    if not result or 'itinerary' not in result:
        st.sidebar.markdown(
            '<div class="sidebar-empty"><div class="sidebar-empty-icon">✦</div>'
            '<h4>No Trip Notes Yet</h4>'
            '<p>Chat with Roam to build your personalized itinerary. Your live weather, budget breakdown, and schedule will appear here.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    itinerary = result.get('itinerary', {})
    budget = result.get('budget', {})
    plan = result.get('plan', {})
    trip = plan.get('trip', {})
    title = itinerary.get('title', 'Your Travel Itinerary')

    # Card 1: Overview
    days_count = trip.get('days', len(itinerary.get('days', [])))
    people_count = trip.get('people', 2)
    st.sidebar.markdown(f"### {escape(str(title))}")
    st.sidebar.markdown(
        f'<span class="sidebar-badge">{days_count} Days · {people_count} Travelers</span>',
        unsafe_allow_html=True,
    )
    if itinerary.get('summary'):
        st.sidebar.caption(itinerary['summary'])

    # Card 2: Live Weather for Destination
    weather_call = next((c for c in result.get('tool_calls', []) if c.get('tool') == 'get_weather' and c.get('ok')), None)
    if weather_call:
        wdata = weather_call.get('result', {})
        curr = wdata.get('current', {})
        st.sidebar.markdown('---')
        loc_name = wdata.get('location', trip.get('city', 'Destination'))
        st.sidebar.markdown(f"#### ⛅ Live Weather · {escape(str(loc_name))}")
        wcol1, wcol2 = st.sidebar.columns(2)
        wcol1.metric('Temperature', f"{curr.get('temperature_2m', '—')} °C")
        wcol2.metric('Wind', f"{curr.get('wind_speed_10m', '—')} km/h")
        st.sidebar.caption(f"Observed {curr.get('time', '')} · Powered by Open-Meteo")

    # Card 3: Estimated Budget
    if budget:
        st.sidebar.markdown('---')
        total_pkr = budget.get('total_pkr', 0)
        curr_call = next((c for c in result.get('tool_calls', []) if c.get('tool') == 'convert_currency' and c.get('ok')), None)
        usd_note = ''
        if curr_call:
            cdata = curr_call.get('result', {})
            usd_note = f" (≈ ${cdata.get('converted_amount', 0):,.0f} {cdata.get('target', 'USD')})"
        st.sidebar.markdown(f"#### 💰 Estimated Budget{usd_note}")
        st.sidebar.metric('Total in PKR', money(total_pkr))

        items = budget.get('items', [])
        if items:
            with st.sidebar.expander('Cost Breakdown', expanded=False):
                for item in items:
                    if isinstance(item, dict):
                        st.markdown(f"**{escape(str(item.get('category', '')))}**: {money(item.get('amount_pkr', 0))}")
                        if item.get('basis'):
                            st.caption(item['basis'])

    # Card 4: Daily Schedule
    days = itinerary.get('days', [])
    if days:
        st.sidebar.markdown('---')
        st.sidebar.markdown('#### 🗺️ Daily Itinerary')
        for day in days:
            if isinstance(day, dict):
                d_num = day.get('day', '?')
                d_title = day.get('title', f'Day {d_num}')
                with st.sidebar.expander(f"Day {d_num}: {d_title}", expanded=(d_num == 1)):
                    for act in day.get('activities', []):
                        if isinstance(act, dict):
                            t = act.get('time', '')
                            act_t = act.get('title', '')
                            desc = act.get('description', '')
                            st.markdown(f"**{escape(str(t))} · {escape(str(act_t))}**")
                            st.caption(desc)

    # Card 5: Practical Tips & Assumptions
    notes = text_list(itinerary.get('notes')) + text_list(budget.get('notes')) + text_list(budget.get('assumptions'))
    if notes:
        st.sidebar.markdown('---')
        with st.sidebar.expander('Practical Notes & Tips', expanded=False):
            for n in notes:
                st.markdown(f'• {escape(str(n))}')

    # Card 6: Actions / Export
    st.sidebar.markdown('---')
    a_col, b_col = st.sidebar.columns(2)
    a_col.download_button(
        '📄 Markdown',
        export_markdown(result),
        'roam-itinerary.md',
        'text/markdown',
        use_container_width=True,
    )
    b_col.download_button(
        '📦 JSON',
        json.dumps(result, indent=2, ensure_ascii=False),
        'roam-trip.json',
        'application/json',
        use_container_width=True,
    )
    if st.sidebar.button('🗑️ Clear Trip Notes', use_container_width=True):
        st.session_state.pop('trip', None)
        st.rerun()


def render_sidebar_live_tools():
    with st.sidebar.expander('⚡ Live Travel Tools', expanded=False):
        st.markdown('##### ⛅ Instant Weather')
        qcity = st.text_input('City and Country', placeholder='e.g. Kyoto, Japan', key='sb_weather_city')
        if st.button('Check Weather', key='sb_weather_btn', use_container_width=True):
            if qcity.strip():
                try:
                    with st.spinner('Checking skies…'):
                        st.session_state.sb_weather = get_weather(qcity.strip())
                except ToolError as exc:
                    st.error(str(exc))
        if 'sb_weather' in st.session_state:
            wdata = st.session_state.sb_weather
            curr = wdata.get('current', {})
            st.markdown(f"**{escape(str(wdata.get('location', '')))}**")
            st.metric('Current Temp', f"{curr.get('temperature_2m', '—')} °C")
            st.caption(f"Wind: {curr.get('wind_speed_10m', '—')} km/h · Open-Meteo")

        st.markdown('##### 💱 Currency Converter')
        pkr_amt = st.number_input('Amount in PKR', min_value=1, value=50000, step=5000, key='sb_conv_amt')
        target_cur = st.selectbox(
            'Convert To',
            ['USD', 'EUR', 'GBP', 'AED', 'SAR', 'TRY', 'JPY', 'THB', 'CAD', 'AUD'],
            key='sb_conv_tgt',
        )
        if st.button('Convert Rate', key='sb_conv_btn', use_container_width=True):
            try:
                with st.spinner('Fetching rate…'):
                    st.session_state.sb_conv = convert_currency(pkr_amt, target_cur)
            except ToolError as exc:
                st.error(str(exc))
        if 'sb_conv' in st.session_state:
            cdata = st.session_state.sb_conv
            st.metric(
                f"{cdata.get('target')}",
                f"{cdata.get('converted_amount', 0):,.2f}",
            )
            st.caption(f"Rate updated: {cdata.get('updated_at', '')}")


def format_assistant_response(result):
    if 'itinerary' in result:
        itinerary = result['itinerary']
        budget = result.get('budget', {})
        trip = result.get('plan', {}).get('trip', {})
        city = trip.get('city', 'your destination')
        days = trip.get('days', len(itinerary.get('days', [])))
        total = money(budget.get('total_pkr', 0))

        summary = itinerary.get('summary', '')
        title = itinerary.get('title', f'{days} Days in {city}')

        text = f"### ✦ {title}\n\n"
        if summary:
            text += f"{summary}\n\n"

        text += f"**Trip Highlights & Overview:**\n"
        text += f"- **Destination:** {city}\n"
        text += f"- **Duration:** {days} days\n"
        text += f"- **Estimated Budget:** {total}\n\n"

        # Days preview
        for day in itinerary.get('days', []):
            d_num = day.get('day', '?')
            d_title = day.get('title', '')
            text += f"**Day {d_num}: {d_title}**\n"
            for act in day.get('activities', [])[:3]:
                text += f"- *{act.get('time', '')}*: {act.get('title', '')} — {act.get('description', '')}\n"
            text += "\n"

        text += "👉 *I've saved your complete day-by-day plan, live weather forecast, and itemized budget in your **Trip Notes sidebar** on the left!*"
        return text

    if 'answer' in result:
        return result['answer']

    return "I've reviewed your request. Could you provide a destination, travel duration, or budget to plan your itinerary?"


def main():
    css, image = design_assets()
    st.html('<style>' + css + '</style>')

    # Automatically load Groq API key from environment/.env - no UI input needed
    api_key = tp.get_setting('GROQ_API_KEY')
    model = tp.get_setting('GROQ_MODEL', 'qwen/qwen3.8-27b')

    # Main Masthead
    html(
        '<header class="masthead">'
        '<a class="wordmark" href="#" aria-label="Roam home">roam<span>.</span></a>'
        '<span class="brand-note">Good trips begin with a little curiosity.</span>'
        '<span class="brand-tag">A trip worth taking</span>'
        '</header>'
    )

    if not api_key:
        st.warning('✦ Please ensure `GROQ_API_KEY` is configured in your `.env` file to start chatting with Roam.')

    # Session messages initialization
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Chat Welcome / Hero
    if not st.session_state.messages:
        html(
            '<div class="chat-welcome">'
            '<h2>Where will your curiosity take you?</h2>'
            '<p>I am your AI travel companion. I can design complete itineraries with live weather and real-time exchange rates, or answer any travel, budgeting, and packing questions.</p>'
            '</div>'
        )

        st.markdown('<p class="prompt-chips-label">Try asking or planning:</p>', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        if col1.button('🌲 3 days in Murree (PKR 40k)', use_container_width=True):
            st.session_state.pending_prompt = 'Plan a 3-day trip to Murree, Pakistan for 2 people with a budget of 40,000 PKR. Pace: balanced.'
            st.rerun()
        if col2.button('🕌 4 days in Istanbul (PKR 250k)', use_container_width=True):
            st.session_state.pending_prompt = 'Plan a 4-day trip to Istanbul, Türkiye for 2 people with a budget of 250,000 PKR. Focus on culture and food.'
            st.rerun()
        if col3.button('⛅ Weather in Tokyo', use_container_width=True):
            st.session_state.pending_prompt = 'What is the current weather and 7-day forecast for Tokyo, Japan?'
            st.rerun()
        if col4.button('💱 60k PKR to USD', use_container_width=True):
            st.session_state.pending_prompt = 'How much is 60,000 PKR in USD right now at current exchange rates?'
            st.rerun()

    # Conversation clear button
    if st.session_state.messages:
        top_l, top_r = st.columns([6, 1])
        with top_r:
            if st.button('Clear chat', use_container_width=True):
                st.session_state.messages = []
                st.session_state.pop('trip', None)
                st.rerun()

    # Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])

    # Handle Pending Prompt (from prompt buttons) or Chat Input
    prompt = None
    if 'pending_prompt' in st.session_state:
        prompt = st.session_state.pop('pending_prompt')
    else:
        prompt = st.chat_input('Ask a travel question, explore a destination, or plan a new trip…', max_chars=4000)

    if prompt:
        st.session_state.messages.append({'role': 'user', 'content': prompt})
        with st.chat_message('user'):
            st.markdown(prompt)

        with st.chat_message('assistant'):
            history = [m for m in st.session_state.messages[:-1] if m.get('role') in ('user', 'assistant')][-6:]
            if 'trip' in st.session_state:
                trip = st.session_state.trip
                history.insert(
                    0,
                    {
                        'role': 'assistant',
                        'content': 'Current active trip: ' + json.dumps({k: trip[k] for k in ('goal', 'budget', 'itinerary') if k in trip})[:10000],
                    },
                )

            result = run_team(prompt, api_key, model, history)
            if result:
                if 'itinerary' in result:
                    st.session_state.trip = result

                answer = format_assistant_response(result)
                st.markdown(answer)
                st.session_state.messages.append({'role': 'assistant', 'content': answer})

    # Sidebar: Trip Notes & Instant Live Tools (rendered after processing so state updates immediately)
    render_sidebar_trip_notes(st.session_state.get('trip'))
    render_sidebar_live_tools()

    html(
        '<footer class="footer">'
        '<span class="footer-brand">roam.</span>'
        '<span>Travel thoughtfully. Leave room for the unexpected.</span>'
        '<span>Powered by live weather & rates.</span>'
        '</footer>'
    )


if __name__ == '__main__':
    main()
