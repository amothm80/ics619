#!/usr/bin/env python3
"""Time the online app: opening the page and switching stocks. Usage: time_app.py [url] [runs]"""
import statistics
import sys
import time
from playwright.sync_api import sync_playwright

URL = 'https://ics619-stockpred.streamlit.app/'
RUNS = 10


def wait_for_chart(page):
    """Return the page frame that shows the chart, once it appears."""
    deadline = time.time() + 180
    while time.time() < deadline:
        for frame in page.frames:
            if frame.query_selector('.js-plotly-plot'):
                return frame
        page.wait_for_timeout(50)
    raise TimeoutError('chart not shown')


def time_visit(browser, url):
    """Return the seconds taken to open the app and to switch to another stock."""
    visit = browser.new_context()
    page = visit.new_page()

    start = time.perf_counter()
    page.goto(url, wait_until='commit', timeout=180000)
    frame = wait_for_chart(page)
    load_time = time.perf_counter() - start

    start = time.perf_counter()
    search_box = frame.get_by_role('combobox')
    search_box.fill('EMAAR EC (4220)')
    search_box.press('Enter')
    frame.wait_for_selector('text=EMAAR EC: next 5 trading days')
    switch_time = time.perf_counter() - start

    visit.close()
    return load_time, switch_time


def print_summary(label, times):
    """Print the average and the range of the measured times."""
    print(f'{label}: mean {statistics.mean(times):.2f} s, median {statistics.median(times):.2f} s, '
          f'min {min(times):.2f} s, max {max(times):.2f} s')


url = URL
runs = RUNS
if len(sys.argv) > 1:
    url = sys.argv[1]
if len(sys.argv) > 2:
    runs = int(sys.argv[2])

load_times = []
switch_times = []
with sync_playwright() as playwright:
    browser = playwright.chromium.launch()
    for run in range(runs):
        load_time, switch_time = time_visit(browser, url)
        load_times.append(load_time)
        switch_times.append(switch_time)
        print(f'run {run + 1}: load {load_time:.2f} s, switch {switch_time:.2f} s')
    browser.close()

print_summary('page load', load_times)
print_summary('switch stock', switch_times)
