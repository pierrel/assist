"""Offline capability checks: real native input timing and host retry memory."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from assist.browser import manager, runner
from assist.browser.retry import NavigationRetries


def test_retry_episode_success_cooldown_and_new_generation(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(time, 'time', lambda: clock[0])
    path = str(tmp_path / 'retries.json')
    def record(failed, delay=0, hosts=None):
        state = NavigationRetries(path)
        state.record([{'hosts': hosts or ['site.test'], 'failed': failed, 'retry_after': delay}])
        return state
    assert not record(True).blocked()
    assert not record(False).blocked()
    assert not record(True).blocked()
    state = record(True, hosts=['site.test', 'destination.test'])
    assert state.sites['destination.test']['failures'] == 1
    assert state.feedback('site.test')['retry_after_seconds'] == 300
    assert NavigationRetries(path).blocked() == state.blocked()
    assert record(False).blocked() == state.blocked()
    clock[0] += 301
    assert not NavigationRetries(path).blocked()
    assert record(True, 900).feedback('site.test')['retry_after_seconds'] == 900


@pytest.fixture
def native_session(tmp_path, monkeypatch):
    chrome = os.getenv('ASSIST_BROWSER_PACING_CHROMIUM')
    if not chrome:
        pytest.skip('set ASSIST_BROWSER_PACING_CHROMIUM for native offline capability')
    executor = ThreadPoolExecutor(max_workers=1)
    requests = []
    def start():
        worker = runner.BrowserWorker()
        try:
            worker.playwright = runner.sync_playwright().start()
            worker.browser = worker.playwright.chromium.launch(
                executable_path=chrome, headless=True, args=['--no-sandbox'])
            worker.context = worker.browser.new_context(service_workers='block')
            def fixture(route):
                requests.append(route.request.url)
                status = 503 if '/blocked' in route.request.url else 200
                body = '''
                    <h1>Offline fixture</h1><button onclick="events.push(Date.now())">Record</button>
                    <input aria-label="Note" oninput="events.push(Date.now())">
                    <script>window.started=Date.now();window.events=[]</script>'''
                if '/slow-input' in route.request.url:
                    body += '<script>document.querySelector("button").disabled=true;setTimeout(()=>document.querySelector("button").disabled=false,1800)</script>'
                if '/human-delayed' in route.request.url:
                    body += '<script>document.querySelector("button").onclick=()=>setTimeout(()=>location.href="/blocked-late",250)</script>'
                route.fulfill(status=status, content_type='text/html', body=body)
            worker.context.route('**/*', fixture)
            worker.context.route_web_socket('**/*', lambda socket: socket.close())
            worker.context.on('page', worker._register_page)
            return worker
        except BaseException:
            worker.revoke()
            raise
    worker = executor.submit(start).result(15)
    root = tmp_path / 'threads'
    (root / 'synthetic').mkdir(parents=True)
    session = manager.BrowserSession('synthetic', 'run', str(root/'synthetic'/'domain'),
                                     str(root), None)
    session.identity = SimpleNamespace(generation='owned-synthetic')
    monkeypatch.setattr(session, '_fence_command', lambda: None)
    def transport(_generation, payload, **kwargs):
        def call():
            try:
                answer = {'result': worker.handle(json.loads(payload))}
            except runner.BrowserActionPending as pending:
                answer = {'action_wait_seconds': pending.seconds}
            except runner.BrowserInputError as error:
                answer = {'error': str(error)}
            if worker.navigation_results:
                answer['navigation_results'] = worker.navigation_results
                worker.navigation_results = []
            return json.dumps(answer).encode()
        return executor.submit(call).result(15)
    monkeypatch.setenv('BROWSER_SESSION_TOKEN', session.token)
    monkeypatch.setattr(manager, '_docker_exec', transport)
    try:
        yield session, worker, executor, requests
    finally:
        executor.submit(worker.revoke).result(15)
        executor.shutdown()


def test_native_shared_event_timing_and_retry_feedback(native_session):
    session, worker, executor, requests = native_session
    first = session.command('open', url='https://pacing.test/one')['result']
    second = session.command('open', url='https://pacing.test/two')['result']
    starts = executor.submit(lambda: sorted(page.evaluate('started') for page in worker.pages.values())).result(5)
    assert starts[1] - starts[0] >= 749
    def click(observation):
        button = next(target for target in observation['targets'] if target['role'] == 'button')
        return session.command('act', page_id=observation['page_id'],
                               snapshot_id=observation['snapshot_id'], action='click',
                               target={'ref': button['ref']})
    with ThreadPoolExecutor(max_workers=2) as callers:
        results = list(callers.map(click, (first, second)))
    assert all('result' in result for result in results)

    stamps = executor.submit(lambda: sorted(
        stamp for page in worker.pages.values() for stamp in page.evaluate('events'))).result(5)
    assert len(stamps) == 2 and stamps[1] - stamps[0] >= 749
    start = time.monotonic()
    session.command('observe', page_id=first['page_id'])
    assert time.monotonic() - start < 0.7
    first_failure = session.command('open', url='https://failure.test/blocked')
    assert not first_failure.get('navigation_cooldowns')
    second_failure = session.command('open', url='https://failure.test/blocked-again')
    assert second_failure['navigation_cooldowns'][0]['retry_after_seconds'] >= 299
    sent = len(requests)
    refused = session.command('open', url='http://FAILURE.test.:8080/new-tab')
    assert refused['error'] == 'site_navigation_cooldown'
    assert len(requests) == sent
    assert session.command('open', url='https://alternative.test/useful')['result']['snapshot']
    # Ordinary next pages remain unrestricted after success.
    assert session.command('open', url='https://alternative.test/next', reuse_page_id=first['page_id'])['result']['snapshot']


@pytest.mark.parametrize('selector', ['ref', 'href', 'role'])
def test_known_observed_link_refuses_before_navigation(native_session, selector):
    session, worker, executor, requests = native_session
    opened = session.command('open', url='https://available.test/page')['result']
    href = 'https://unavailable.test/retry'
    executor.submit(lambda: worker.pages[opened['page_id']].evaluate(
        "document.body.insertAdjacentHTML('beforeend', '<a href=\"https://unavailable.test/retry\">Unavailable page</a>')"
    )).result(5)
    path = os.path.join(session.threads_root, session.thread_id, 'browser-navigation-retries.json')
    policy = NavigationRetries(path)
    for _ in range(2):
        policy.record([{'hosts': ['unavailable.test'], 'failed': True}])
    observed = session.command('observe', page_id=opened['page_id'])['result']
    link = next(item for item in observed['targets'] if item.get('href') == href)
    target = ({'ref': link['ref']} if selector == 'ref' else {'href': href}
              if selector == 'href' else {'role': 'link', 'name': 'Unavailable page'})
    before = list(requests)
    refused = session.command('act', page_id=opened['page_id'],
                              snapshot_id=observed['snapshot_id'], action='click', target=target)
    assert 'cooldown' in refused['error']
    assert requests == before


def test_native_cooldown_keeps_human_control_usable_and_requires_fresh_return(native_session, monkeypatch):
    session, worker, executor, requests = native_session
    session.user_request = manager.BrowserUserRequest('event', 'work', 'Use the fixture')
    session.work_id = 'work'
    monkeypatch.setenv('ASSIST_BASE_URL', 'https://assist.synthetic.test')
    page = session.command('open', url='https://human.test/blocked')['result']
    session.command('open', url='https://human.test/blocked', reuse_page_id=page['page_id'])
    offer = session.offer_control()
    assert offer['handoff_url'].endswith('/thread/synthetic/browser')
    session.paused = True  # Host checkpoint boundary; no Docker in this capability test.
    monkeypatch.setattr(manager.BrowserManager, 'resume_session', lambda *a: session)
    session.request_human(session.viewer_token, 'owned-viewer')
    with pytest.raises(manager.BrowserUnavailable, match='reserved'):
        session.command('open', url='https://human.test/')
    def human():
        page_id = page['page_id']
        assert worker.viewer('tabs')['pages']
        button = worker.pages[page_id].get_by_role('button', name='Record')
        box = button.bounding_box()
        worker.viewer('click', page_id=page_id, x=box['x']+2, y=box['y']+2)
        return worker.pages[page_id].evaluate('events')
    assert executor.submit(human).result(5)
    monkeypatch.setattr(session, 'pause', lambda: setattr(session, 'paused', True))
    stale = session.viewer_token
    session.return_control(stale, 'owned-viewer')
    session.paused = False
    assert 'Observe' in session.command('open', url='https://alternative.test/')['error']
    assert session.command('observe', page_id=page['page_id'])['result']['snapshot']
    session.model_boundary()
    assert session.command('open', url='https://human.test/retry')['error'] == 'site_navigation_cooldown'
    with pytest.raises(manager.BrowserUnavailable, match='viewer ended'):
        session.viewer_command(stale, 'owned-viewer', 'tabs')



def test_native_actionability_wait_cannot_compress_the_next_input(native_session):
    session, worker, executor, _requests = native_session
    page = session.command('open', url='https://slow.test/slow-input')['result']
    for _ in range(2):
        button = next(target for target in page['targets'] if target['role'] == 'button')
        page = session.command('act', page_id=page['page_id'], snapshot_id=page['snapshot_id'],
                               action='click', target={'ref': button['ref']})['result']
    field = next(target for target in page['targets'] if target['role'] == 'textbox')
    session.command('act', page_id=page['page_id'], snapshot_id=page['snapshot_id'],
                    action='fill', target={'ref': field['ref'], 'text':'Invented note'})
    stamps = executor.submit(lambda: worker.pages[page['page_id']].evaluate('events')).result(5)
    assert len(stamps) == 3
    assert all(right-left >= 749 for left,right in zip(stamps, stamps[1:]))


def test_human_delayed_navigation_during_readback_does_not_spend_agent_budget(native_session):
    session, worker, executor, _requests = native_session
    page = session.command('open', url='https://human.test/human-delayed')['result']
    def human_click():
        button = worker.pages[page['page_id']].get_by_role('button', name='Record')
        box = button.bounding_box()
        worker.viewer('click', page_id=page['page_id'], x=box['x']+2, y=box['y']+2)
    executor.submit(human_click).result(5)
    time.sleep(0.3)
    session.command('observe', page_id=page['page_id'])
    state = NavigationRetries(str(os.path.join(session.threads_root, session.thread_id,
                                              'browser-navigation-retries.json')))
    assert state.sites == {}


def test_redirect_episode_counts_both_hosts_and_long_retry_after(tmp_path):
    path = str(tmp_path/'state.json')
    state = NavigationRetries(path)
    for index in range(31):
        state.record([{'hosts':[f'host{index}.test'], 'failed':True}])
    state.record([{'hosts':['initiator.test','destination.test'], 'failed':True}])
    retained = NavigationRetries(path)
    assert len(retained.sites) == 32
    assert retained.sites['initiator.test']['failures'] == 1
    assert 'destination.test' not in retained.sites
    retained.record([{'hosts':['initiator.test','destination.test'], 'failed':True,
                      'retry_after':30*86400}])
    assert NavigationRetries(path).feedback('initiator.test')['retry_after_seconds'] >= 30*86400-1


def test_new_session_generation_cannot_reset_host_cooldown(native_session, monkeypatch):
    session, _worker, _executor, requests = native_session
    session.command('open', url='https://generation.test/blocked')
    session.command('open', url='https://generation.test/blocked')
    successor = manager.BrowserSession(session.thread_id, 'new-run', session.work_dir,
                                       session.threads_root, None)
    successor.identity = SimpleNamespace(generation='new-owned-generation')
    monkeypatch.setattr(successor, '_fence_command', lambda: None)
    count = len(requests)
    assert successor.command('open', url='https://generation.test/new-path')['error'] == 'site_navigation_cooldown'
    assert len(requests) == count


def test_handoff_interrupts_pacing_wait_without_holding_authority_gate(native_session, monkeypatch):
    from threading import Event
    session, _worker, _executor, _requests = native_session
    session.user_request = manager.BrowserUserRequest('event', 'work', 'Use the fixture')
    session.work_id = 'work'
    monkeypatch.setenv('ASSIST_BASE_URL', 'https://assist.synthetic.test')
    session.command('open', url='https://handoff.test/')
    waiting = Event()
    original = manager._docker_exec
    def transport(*args, **kwargs):
        reply = original(*args, **kwargs)
        if 'action_wait_seconds' in json.loads(reply):
            waiting.set()
        return reply
    monkeypatch.setattr(manager, '_docker_exec', transport)
    with ThreadPoolExecutor(max_workers=1) as caller:
        pending = caller.submit(session.command, 'open', url='https://handoff.test/next')
        assert waiting.wait(2)
        start = time.monotonic()
        assert session.offer_control()['status'] == 'waiting_for_user'
        assert time.monotonic() - start < 0.3
        with pytest.raises(manager.BrowserUnavailable, match='reserved'):
            pending.result(2)


def test_capacity_overflow_preserves_both_failure_authorities_across_restart(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(time, 'time', lambda: clock[0])
    path = str(tmp_path / 'retries.json')
    state = NavigationRetries(path)
    for index in range(31):
        state.record([{'hosts':[f'old{index}.test'], 'failed':True}])
    state.record([{'hosts':['initiator.test', 'destination.test'], 'failed':True}])
    restarted = NavigationRetries(path)
    assert len(restarted.sites) == 32
    assert restarted.feedback('initiator.test') is not None or restarted.feedback('destination.test') is not None
    assert restarted.feedback('fresh.test')['retry_after_seconds'] == 300
    # Even freeing a retained row cannot forget the untracked failed destination.
    retained = next(iter(restarted.sites))
    restarted.record([{'hosts':[retained], 'failed':False}])
    assert NavigationRetries(path).feedback('fresh.test')['retry_after_seconds'] == 300
    clock[0] += 301
    assert NavigationRetries(path).feedback('fresh.test') is None


def test_unobserved_redirect_is_accounted_not_a_network_denylist(native_session):
    """Retain the network counterexample while enforcing the agent retry contract."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from urllib.parse import urlsplit
    session, worker, executor, _ = native_session
    received = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(self.path)
            self.send_response(302 if self.path == '/redirect' else 503)
            if self.path == '/redirect':
                self.send_header('Location', f'http://localhost:{self.server.server_port}/target')
            self.send_header('Content-Length','0')
            self.end_headers()
        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def routing():
        worker.context.unroute('**/*')
        worker.context.route('**/*', lambda route: route.continue_()
            if urlsplit(route.request.url).hostname in {'127.0.0.1','localhost'} else route.abort())
    executor.submit(routing).result(5)
    path = os.path.join(session.threads_root, session.thread_id,'browser-navigation-retries.json')
    state = NavigationRetries(path)
    for _ in range(2):
        state.record([{'hosts':['localhost'], 'failed':True}])
    try:
        session.command('open', url=f'http://127.0.0.1:{server.server_port}/redirect')
        assert received == ['/redirect','/target']
        restarted = NavigationRetries(path)
        assert restarted.sites['127.0.0.1']['failures'] == 1
        assert restarted.sites['localhost']['failures'] == 2
        before = len(received)
        assert session.command('open', url=f'http://localhost:{server.server_port}/target')['error'] == 'site_navigation_cooldown'
        assert len(received) == before
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def test_unknown_effect_acknowledgment_never_replays_the_native_click(native_session, monkeypatch):
    session, worker, executor, _ = native_session
    page = session.command('open', url='https://uncertain.test/')['result']
    original = manager._docker_exec
    def lost_ack(_generation, payload, **kwargs):
        answer = original(_generation, payload, **kwargs)
        if json.loads(payload)['operation'] == 'act' and 'result' in json.loads(answer):
            raise OSError('Synthetic reply lost after native input')
        return answer
    monkeypatch.setattr(manager, '_docker_exec', lost_ack)
    monkeypatch.setattr(session, '_stop', lambda: setattr(session, 'closed', True))
    button = next(target for target in page['targets'] if target['role'] == 'button')
    with pytest.raises(OSError, match='reply lost'):
        session.command('act', page_id=page['page_id'], snapshot_id=page['snapshot_id'],
                        action='click', target={'ref':button['ref']})
    events = executor.submit(lambda: worker.pages[page['page_id']].evaluate('events')).result(5)
    assert len(events) == 1
    assert session.closed


def test_dotted_http_success_then_dom_timeout_spends_the_same_episode(native_session):
    session, worker, executor, requests = native_session
    def setup():
        def hanging(route):
            if route.request.url.endswith('/blocked.js'):
                return  # Keep only the owned synthetic script request pending.
            route.fulfill(content_type='text/html', body='<body>Loading<script src="/blocked.js"></script>')
        worker.context.route('https://dotted.test./**', hanging)
        original_new = worker.context.new_page
        def new_page():
            page = original_new()
            goto, wait = page.goto, page.wait_for_load_state
            page.goto = lambda url, **kwargs: goto(url, **{**kwargs, 'timeout':200})
            page.wait_for_load_state = lambda state, **kwargs: wait(state, **{**kwargs, 'timeout':200})
            return page
        worker.context.new_page = new_page
    executor.submit(setup).result(5)
    first = session.command('open', url='https://dotted.test./')['result']
    session.command('open', url='https://dotted.test./', reuse_page_id=first['page_id'])
    state = NavigationRetries(os.path.join(session.threads_root, session.thread_id,'browser-navigation-retries.json'))
    assert state.sites['dotted.test']['failures'] == 2
    assert 'dotted.test.' not in state.sites
    assert session.command('open', url='https://dotted.test/another')['error'] == 'site_navigation_cooldown'
