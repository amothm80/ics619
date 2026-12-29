#!/usr/bin/env python3
"""Time the Streamlit app: page load until the chart is shown, and switching stocks."""
import sys, time, statistics
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else 'https://ics619-stockpred.streamlit.app/'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def app_frame(page, timeout=180):
    """Streamlit Cloud shows the app inside an iframe; wait until a frame has the chart."""
    end = time.time() + timeout
    while time.time() < end:
        for f in page.frames:
            if f.query_selector('.js-plotly-plot'):
                return f
        page.wait_for_timeout(50)
    raise TimeoutError('chart not shown')


loads, switches = [], []
with sync_playwright() as p:
    browser = p.chromium.launch()
    for i in range(N):
        ctx = browser.new_context()          # fresh context: no cache, new session
        page = ctx.new_page()
        t0 = time.perf_counter()
        page.goto(URL, wait_until='commit', timeout=180_000)
        f = app_frame(page)
        loads.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        f.get_by_role('button', name='EMAAR EC (4220)').click()
        f.wait_for_selector('text=EMAAR EC: next 5 trading days')
        switches.append(time.perf_counter() - t0)
        print(f'run {i + 1}: load {loads[-1]:.2f} s, switch {switches[-1]:.2f} s')
        ctx.close()
    browser.close()

for name, v in [('page load', loads), ('switch stock', switches)]:
    print(f'{name:12s} mean {statistics.mean(v):.2f} s, median {statistics.median(v):.2f} s, '
          f'min {min(v):.2f} s, max {max(v):.2f} s')