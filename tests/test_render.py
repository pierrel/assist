"""Tests for the render skill's web layer: parsing ```render blocks out of
assistant content, the file embed, and the /thread/{tid}/show viewer route.

CPU/no-model: the agent-driven behavior (model emits a render block) is an eval
(edd/eval/test_render_agent.py). Here we test the parser + renderer + route.
"""
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from manage import web
from manage.web.threads import (
    _workspace_file_location,
    _file_embed_html,
    _render_file_block,
    _render_assistant_content,
    _parse_range,
    _show_src,
    _extract_pdf_pages,
    _RENDER_DISPATCH,
)


def test_render_skill_uses_the_single_user_file_path():
    skill = (Path(__file__).parents[1] / "assist/web_skills/render/SKILL.md").read_text()

    assert "/user/PATH-TO-THE-FILE" in skill
    assert "/workspace" not in skill


def _make_pdf(path, n_pages):
    from pypdf import PdfWriter
    w = PdfWriter()
    for _ in range(n_pages):
        w.add_blank_page(width=200, height=200)
    with open(path, "wb") as f:
        w.write(f)


def _pdf_page_count(data: bytes) -> int:
    import io
    from pypdf import PdfReader
    return len(PdfReader(io.BytesIO(data)).pages)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(web.MANAGER, "root_dir", str(tmp_path))
    # == thread_default_working_dir("t1"); use the constant so the test tracks
    # the default working-dir name if it ever changes.
    wd = tmp_path / "t1" / web.MANAGER.DEFAULT_THREAD_WORKING_DIRECTORY
    wd.mkdir(parents=True)
    return wd


class TestWorkspaceFileLocation:
    def test_resolves_inside_workspace(self, workspace):
        (workspace / "a.md").write_text("hi")
        got = _workspace_file_location("t1", "a.md")
        assert got == (os.path.realpath(workspace), os.path.realpath(workspace / "a.md"))

    @pytest.mark.parametrize("path", ["../../etc/passwd", "../secret", "../../secret.md"])
    def test_rejects_traversal(self, workspace, path):
        assert _workspace_file_location("t1", path) is None

    @pytest.mark.parametrize("path", ["a.md", "/a.md", "/workspace/a.md", "/user/a.md"])
    def test_maps_agent_workspace_paths(self, workspace, path):
        # The agent addresses files in /workspace space; all three forms name the
        # same host file under the working dir.
        (workspace / "a.md").write_text("hi")
        assert _workspace_file_location("t1", path) == (os.path.realpath(workspace), os.path.realpath(workspace / "a.md"))

    def test_embedded_nul_is_none_not_error(self, workspace):
        assert _workspace_file_location("t1", "a\x00.md") is None


class TestFileEmbed:
    def test_pdf_uses_embed(self):
        h = _file_embed_html("t1", "doc.pdf")
        assert "<embed" in h and 'type="application/pdf"' in h
        assert "/thread/t1/show?path=doc.pdf" in h

    def test_md_uses_sandboxed_iframe(self):
        h = _file_embed_html("t1", "notes.md")
        assert "<iframe" in h and "/thread/t1/show?path=notes.md" in h
        # sandbox WITHOUT allow-scripts so embedded content can't run JS.
        assert "sandbox=" in h and "allow-scripts" not in h

    def test_png_uses_inline_image(self):
        h = _file_embed_html("t1", "/tmp/weight_chart.png")
        assert '<img class="show-file show-file-image"' in h
        assert "/thread/t1/show?path=%2Ftmp%2Fweight_chart.png" in h
        assert 'alt="Graph or image: /tmp/weight_chart.png"' in h
        assert "<iframe" not in h and "<embed" not in h

    def test_path_is_url_quoted(self):
        assert "my%20report.org" in _file_embed_html("t1", "my report.org")

    def test_render_file_block_renders_unshowable_as_text_embed(self):
        # A non-.org/.md/.pdf file now embeds too (renders as text via /show),
        # instead of degrading to a raw code block.
        assert "<iframe" in _render_file_block("t1", {"path": "data.txt"})
        assert "<iframe" in _render_file_block("t1", {"path": "/tmp/x.j2"})

    def test_render_file_block_rejects_empty_path(self):
        assert _render_file_block("t1", {}) is None

    def test_render_file_block_renders_showable(self):
        assert "<iframe" in _render_file_block("t1", {"path": "/workspace/r.org"})

    @pytest.mark.parametrize("name", ["a.org", "a.md", "a.pdf", "a.png"])
    def test_every_embed_has_a_fullpage_link(self, name):
        # The full-page "view on its own page" affordance: every embed branch
        # (md/org iframe + PDF embed + PNG image) must carry a caption href to /show.
        h = _file_embed_html("t1", name)
        assert 'class="show-cap"' in h and "<a href=" in h


class TestRenderAssistantContent:
    def test_render_block_becomes_embed(self):
        raw = "Here's your file:\n\n```render\ntype: file\npath: /workspace/fitness.org\n```\n"
        out = _render_assistant_content("t1", raw)
        assert "show-embed" in out and "/thread/t1/show?path=" in out
        assert "Here&#39;s your file" in out or "Here's your file" in out
        assert "```render" not in out  # the block was lifted, not shown as code

    def test_crlf_block_becomes_embed(self):
        # Assistant content with CRLF line endings must still lift the block.
        raw = "Here:\r\n\r\n```render\r\ntype: file\r\npath: /workspace/r.org\r\n```\r\n"
        out = _render_assistant_content("t1", raw)
        assert "show-embed" in out and "/thread/t1/show?path=" in out
        assert "```render" not in out

    def test_unknown_type_left_as_code(self):
        raw = "```render\ntype: bogus\npath: x\n```"
        out = _render_assistant_content("t1", raw)
        assert "show-embed" not in out
        assert "<code" in out  # markdown rendered the fence as a code block

    def test_unshowable_file_becomes_text_embed(self):
        # A .txt render block now lifts to an embed (text fallback), not a code block.
        raw = "```render\ntype: file\npath: notes.txt\n```"
        out = _render_assistant_content("t1", raw)
        assert "show-embed" in out and "/thread/t1/show?path=" in out
        assert "```render" not in out

    def test_png_render_block_becomes_inline_image(self):
        raw = "```render\ntype: file\npath: /tmp/weight_chart.png\n```"
        out = _render_assistant_content("t1", raw)
        assert '<img class="show-file show-file-image"' in out
        assert "/thread/t1/show?path=%2Ftmp%2Fweight_chart.png" in out
        assert "<iframe" not in out and "```render" not in out

    def test_plain_markdown_untouched(self):
        out = _render_assistant_content("t1", "# Hi\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
        assert "<h1>Hi</h1>" in out and "<table>" in out and "show-embed" not in out

    def test_dispatch_is_single_source_of_truth(self):
        assert set(_RENDER_DISPATCH) == {"file", "map"}


class TestParseRange:
    @pytest.mark.parametrize("spec,hi,expected", [
        ("10-40", 100, (10, 40)),
        ("5-100", 50, (5, 50)),      # end clamped to hi
        ("40-10", 100, None),        # reversed
        ("0-5", 100, None),          # start < 1
        ("100-200", 50, None),       # start > hi (out of range)
        ("abc", 100, None),          # malformed
        ("", 100, None),             # empty
    ])
    def test_parse(self, spec, hi, expected):
        assert _parse_range(spec, hi) == expected


class TestShowSrc:
    def test_carries_lines_for_text(self):
        assert "lines=10-40" in _show_src("t1", "/workspace/n.md", lines="10-40")

    def test_carries_pages_for_pdf(self):
        assert "pages=2-5" in _show_src("t1", "/workspace/r.pdf", pages="2-5")

    def test_ignores_wrong_mode_key(self):
        # lines on a pdf / pages on org are unread by construction.
        assert "lines" not in _show_src("t1", "/workspace/r.pdf", lines="10-40")
        assert "pages" not in _show_src("t1", "/workspace/n.org", pages="2-5")

    def test_embed_and_caption_share_the_range(self):
        h = _file_embed_html("t1", "n.md", lines="10-40")
        # the range appears in both the iframe src and the caption href
        assert h.count("lines=10-40") == 2


class TestSectionRender:
    def test_md_line_slice(self, workspace):
        (workspace / "n.md").write_text("# A\n# B\n# C\n# D\n# E\n")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "n.md", "lines": "2-3"})
        assert r.status_code == 200
        assert "<h1>B</h1>" in r.text and "<h1>C</h1>" in r.text
        assert "<h1>A</h1>" not in r.text and "<h1>E</h1>" not in r.text

    def test_md_malformed_range_shows_whole(self, workspace):
        (workspace / "n.md").write_text("# A\n# B\n# C\n")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "n.md", "lines": "9-3"})
        assert "<h1>A</h1>" in r.text and "<h1>C</h1>" in r.text  # whole file

    def test_pdf_page_extraction(self, workspace):
        _make_pdf(workspace / "r.pdf", 5)
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "r.pdf", "pages": "2-3"})
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.headers["x-content-type-options"] == "nosniff"   # nosniff on bytes path
        assert _pdf_page_count(r.content) == 2

    def test_pdf_no_pages_serves_whole(self, workspace):
        _make_pdf(workspace / "r.pdf", 4)
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "r.pdf"})
        assert r.status_code == 200 and _pdf_page_count(r.content) == 4

    def test_pdf_oversize_span_falls_back_to_whole(self, workspace):
        # span > _MAX_PAGE_SPAN -> extraction skipped -> whole file served.
        _make_pdf(workspace / "big.pdf", 30)
        with (workspace / "big.pdf").open('rb') as file:
            out = _extract_pdf_pages(file, "1-30")
        assert out is None

    def test_pdf_corrupt_falls_back(self, workspace):
        (workspace / "bad.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
        with (workspace / "bad.pdf").open('rb') as file:
            assert _extract_pdf_pages(file, "1-2") is None


class TestShowRoute:
    def test_markdown_renders_to_html(self, workspace):
        (workspace / "n.md").write_text("# Title\n\n- a\n- b\n")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "n.md"})
        assert r.status_code == 200
        assert "<h1>Title</h1>" in r.text and "<li>a</li>" in r.text

    def test_workspace_prefixed_path_renders(self, workspace):
        (workspace / "n.md").write_text("# Title\n")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "/workspace/n.md"})
        assert r.status_code == 200 and "<h1>Title</h1>" in r.text

    def test_md_response_has_script_blocking_csp(self, workspace):
        (workspace / "x.md").write_text("# hi\n<script>alert(1)</script>\n")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "x.md"})
        csp = r.headers.get("content-security-policy", "")
        assert "default-src 'none'" in csp and "script-src" not in csp
        assert r.headers.get("x-content-type-options") == "nosniff"

    def test_pdf_served_as_bytes(self, workspace):
        (workspace / "d.pdf").write_bytes(b"%PDF-1.4 fake bytes")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "d.pdf"})
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.content == b"%PDF-1.4 fake bytes"

    def test_tmp_png_block_renders_inline_and_serves_original_bytes(self, workspace):
        # Complete, decodable 1x1 transparent PNG: the browser-visible contract
        # is an image, not merely arbitrary bytes carrying a .png suffix.
        png = bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000d49444154789c6360606060000000050001a5f645400000000049454e44"
            "ae426082"
        )
        tmp = workspace.parent / "tmp"
        tmp.mkdir()
        (tmp / "weight_chart.png").write_bytes(png)

        rendered = _render_assistant_content(
            "t1", "```render\ntype: file\npath: /tmp/weight_chart.png\n```")
        assert '<img class="show-file show-file-image"' in rendered
        assert "<iframe" not in rendered and "```render" not in rendered

        response = TestClient(web.app).get(
            "/thread/t1/show", params={"path": "/tmp/weight_chart.png"})
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.content == png

    def test_missing_file_404(self, workspace):
        r = TestClient(web.app, raise_server_exceptions=False).get(
            "/thread/t1/show", params={"path": "nope.md"})
        assert r.status_code == 404

    def test_traversal_404(self, workspace):
        (workspace.parent.parent / "secret.md").write_text("secret")
        r = TestClient(web.app, raise_server_exceptions=False).get(
            "/thread/t1/show", params={"path": "../../secret.md"})
        assert r.status_code == 404

    def test_non_rich_ext_renders_as_escaped_text(self, workspace):
        # Text fallback: a .txt/.j2/etc renders (200) as escaped <pre>, and any
        # markup in it is neutralised (can't inject HTML/JS).
        (workspace / "x.j2").write_text("plain {{v}} <script>alert(1)</script>")
        r = TestClient(web.app, raise_server_exceptions=False).get(
            "/thread/t1/show", params={"path": "x.j2"})
        assert r.status_code == 200
        assert 'class="show-text"' in r.text
        assert "&lt;script&gt;" in r.text and "<script>alert" not in r.text

    def test_tmp_file_resolves_and_renders(self, workspace):
        # /tmp maps to <thread>/tmp (sibling of domain) and renders like the workspace.
        tmp = workspace.parent / "tmp"
        tmp.mkdir()
        (tmp / "summary.md").write_text("# Summary\n\nhello")
        r = TestClient(web.app, raise_server_exceptions=False).get(
            "/thread/t1/show", params={"path": "/tmp/summary.md"})
        assert r.status_code == 200 and "<h1>Summary</h1>" in r.text

class TestOrgRender:
    """Pure-Python org renderer (no emacs — see the security note in threads.py)."""

    def test_org_headings_emphasis_lists(self, workspace):
        (workspace / "r.org").write_text(
            "* Heading\n\nSome *bold* and /italic/ text.\n\n- a\n- b\n")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "r.org"})
        assert r.status_code == 200
        assert "<h1>Heading</h1>" in r.text
        assert "<b>bold</b>" in r.text and "<i>italic</i>" in r.text
        assert "<li>a</li>" in r.text

    def test_org_star_bullets(self, workspace):
        (workspace / "s.org").write_text("* Top\n\n  * one\n  * two\n")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "s.org"})
        assert "<h1>Top</h1>" in r.text
        assert "<li>one</li>" in r.text and "<li>two</li>" in r.text

    def test_org_macro_eval_does_not_execute(self, workspace):
        (workspace / "evil.org").write_text(
            '#+MACRO: pwn (eval (shell-command-to-string "id"))\n{{{pwn}}}\n')
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "evil.org"})
        assert r.status_code == 200
        assert "uid=" not in r.text and "shell-command-to-string" not in r.text

    def test_org_content_is_escaped(self, workspace):
        (workspace / "x.org").write_text("Plain <script>alert(1)</script> text\n")
        r = TestClient(web.app).get("/thread/t1/show", params={"path": "x.org"})
        assert "<script>alert(1)</script>" not in r.text and "&lt;script&gt;" in r.text


class TestMessagesToDicts:
    """_messages_to_dicts no longer special-cases show_file; a render block rides
    in the assistant content (the web layer lifts it at render time)."""

    def _ai(self, content="", tool_calls=None):
        from langchain_core.messages import AIMessage
        return AIMessage(content=content, tool_calls=tool_calls or [])

    def test_render_block_stays_in_assistant_content(self):
        from assist.thread import _messages_to_dicts
        content = "Here:\n```render\ntype: file\npath: /workspace/r.org\n```\n"
        out = _messages_to_dicts([self._ai(content=content)])
        assert out == [{"role": "assistant", "content": content}]

    def test_tool_call_becomes_tools_line(self):
        from assist.thread import _messages_to_dicts
        m = self._ai(tool_calls=[{"name": "read_file", "args": {"path": "x"}, "id": "1"}])
        out = _messages_to_dicts([m])
        assert out[0]["role"] == "tools" and "read_file" in out[0]["content"]

    def test_web_projection_splits_tool_call_content(self):
        from assist.thread import _messages_to_dicts
        content = "The full appointment summary."
        m = self._ai(content=content, tool_calls=[
            {"name": "write_todos", "args": {"todos": []}, "id": "1"},
        ])

        ordinary = _messages_to_dicts([m])
        web = _messages_to_dicts([m], split_tool_call_content=True)

        assert ordinary == [{"role": "tools",
                             "content": "Calling write_todos with {'todos': []} \n> " + content,
                             "names": ["write_todos"]}]
        assert web == [{"role": "tools",
                       "content": "Calling write_todos with {'todos': []}",
                       "names": ["write_todos"]},
                       {"role": "assistant", "content": content}]

    def test_tools_dict_carries_structured_names(self):
        # the collapsed-turn summary is built from these names, not re-parsed text
        from assist.thread import _messages_to_dicts, tool_call_label
        m = self._ai(tool_calls=[
            {"name": "read_url", "args": {"url": "x"}, "id": "1"},
            {"name": "task", "args": {"subagent_type": "research"}, "id": "2"},
        ])
        assert _messages_to_dicts([m])[0]["names"] == ["read_url", "research"]
        # task → subagent; plain tool → its name
        assert tool_call_label({"name": "task", "args": {"subagent_type": "dev"}}) == "dev"
        assert tool_call_label({"name": "grep", "args": {}}) == "grep"

    def test_plain_user_and_assistant(self):
        from assist.thread import _messages_to_dicts
        from langchain_core.messages import HumanMessage
        out = _messages_to_dicts([HumanMessage(content="hi"), self._ai(content="hello")])
        assert out == [{"role": "user", "content": "hi"},
                       {"role": "assistant", "content": "hello"}]

    def test_web_projection_falls_back_to_checkpoint_position_for_identity(self):
        from assist.thread import _messages_to_dicts
        from langchain_core.messages import HumanMessage

        out = _messages_to_dicts(
            [HumanMessage(content="hi"), self._ai(content="hello")],
            split_tool_call_content=True, include_message_ids=True)

        assert [message["message_id"] for message in out] == ["message:0", "message:1"]

    def test_render_tool_calls_empty_when_no_calls(self):
        from assist.thread import render_tool_calls
        assert render_tool_calls(self._ai(content="hello, no tools")) == ""


@pytest.mark.parametrize('alias_kind', ['relative-file','absolute-file','relative-directory'])
def test_show_preserves_ordinary_internal_links(workspace, alias_kind):
    reports = workspace/'reports'
    reports.mkdir()
    (reports/'ordinary.md').write_text('# Ordinary linked report')
    if alias_kind == 'relative-file':
        (workspace/'alias.md').symlink_to('reports/ordinary.md')
        path = 'alias.md'
    elif alias_kind == 'absolute-file':
        (workspace/'alias.md').symlink_to(reports/'ordinary.md')
        path = 'alias.md'
    else:
        (workspace/'linked-reports').symlink_to('reports',target_is_directory=True)
        path = 'linked-reports/ordinary.md'
    result = TestClient(web.app).get('/thread/t1/show', params={'path':path})
    assert result.status_code == 200
    assert '<h1>Ordinary linked report</h1>' in result.text


@pytest.mark.parametrize('kind', ['text','png','pdf','pdf-section'])
def test_show_keeps_opened_version_during_ordinary_file_replacement(workspace, monkeypatch, kind):
    from manage.web import threads
    name = 'ordinary.pdf' if kind.startswith('pdf') else 'ordinary.'+('png' if kind=='png' else 'txt')
    path = workspace/name
    if kind.startswith('pdf'):
        _make_pdf(path,3)
    else:
        path.write_bytes(b'Synthetic original report')
    original_bytes = path.read_bytes()
    original_open = threads.open_workspace_file
    def open_then_archive(root_fd, relative):
        fd = original_open(root_fd,relative)
        path.rename(workspace/('archived-'+name))
        if kind.startswith('pdf'):
            _make_pdf(path,2)
        else:
            path.write_bytes(b'Synthetic replacement report')
        return fd
    monkeypatch.setattr(threads,'open_workspace_file',open_then_archive)
    params = {'path':name}
    if kind == 'pdf-section': params['pages']='3-3'
    result = TestClient(web.app).get('/thread/t1/show',params=params)
    assert result.status_code == 200
    if kind == 'pdf-section': assert _pdf_page_count(result.content)==1
    elif kind == 'text':
        assert 'Synthetic original report' in result.text
        assert 'Synthetic replacement report' not in result.text
    else: assert result.content == original_bytes
