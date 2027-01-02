"""manage.web package: FastAPI web UI for the assist agent.

Composed from route modules:

- ``app``    — the ``FastAPI`` instance (separated so route modules can
               import it without a circular dep on this ``__init__``).
- ``state``  — module-level config (``MANAGER``, ``DOMAINS``, caches),
               status helpers, lifespan.
- ``diff``   — per-file diff rendering with the inline cap, used by
               both the thread page and the review page.
- ``review`` — ``/thread/{tid}/review`` page + GET/POST routes.
- ``threads``— index, thread page, and the message/capture/merge/delete
               routes.  Owns ``_process_message``.
- ``evals``  — ``/evals`` and ``/evals/run/{id}`` routes.
- ``phone_api`` — authenticated ``/api/v1/phone`` machine routes for the phone.
- ``manage.voice.wire`` — the bounded ``/call`` WebSocket transport.

Importing ``manage.web`` triggers route registration on ``app`` via the
imports below.  Start the network service with ``python -m manage.web`` so its
WebSocket size and compression bounds are applied.
"""
from manage.web.app import app  # noqa: F401

# Importing the route modules registers their endpoints on ``app``.
# Order matters only insofar as ``review`` imports from ``threads``.
from manage.web import (  # noqa: E402,F401
    threads, review, evals, schedules, geo, egress, browser_viewer,
)
from manage.web.phone_api import router as _phone_api_router  # noqa: E402
app.include_router(_phone_api_router)
from manage.web.protected_gpg import install as _install_protected_gpg  # noqa: E402
_install_protected_gpg(app)
from manage.voice import wire as _voice_wire  # noqa: E402,F401

# Subagent tools use a private, prefixless Agent Protocol ASGI app. It is never
# mounted on the network-facing web app.
from fastapi import FastAPI as _FastAPI
from assist.async_subagents import configure_async_subagent_app
from manage.web.agent_protocol import create_agent_protocol_router
from manage.web.protocol_service import SERVICE as _PROTOCOL_SERVICE

_agent_app = _FastAPI()
_agent_app.include_router(create_agent_protocol_router(_PROTOCOL_SERVICE))
configure_async_subagent_app(_agent_app)

# Re-export the names that external scripts (and any direct
# ``from manage.web import X`` consumers) historically relied on, so
# the package boundary is invisible from outside.  Tests that need to
# *patch* these names should target the module that defines them
# (e.g., ``manage.web.threads._process_message``); patching the
# re-export here only affects this namespace.
from manage.web.state import (  # noqa: E402,F401
    BUSY_STAGES,
    DESCRIPTION_CACHE,
    DOMAIN_MANAGERS,
    DOMAINS,
    INIT_STAGES,
    MANAGER,
    ROOT,
    STAGE_LABELS,
    _domain_label,
    _domain_selector_html,
    _evict_caches,
    _get_domain_manager,
    _get_sandbox_backend,
    _get_status,
    _has_unmerged_changes,
    _set_status,
    _thread_domain_html,
    _thread_title,
    get_cached_description,
    lifespan,
)
from manage.web.diff import (  # noqa: E402,F401
    INLINE_FILE_BYTE_CAP,
    INLINE_FILE_LINE_CAP,
    INLINE_TOTAL_BYTE_CAP,
    _classify_diff_line,
    _diff_stats,
    _is_binary_diff,
    _rename_pair,
    render_file_diff,
)
from manage.web.review import (  # noqa: E402,F401
    _format_review_message,
    _REVIEW_HEADER,
    _REVIEW_OPENER,
    render_review_page,
)
from manage.web.threads import (  # noqa: E402,F401
    _initialize_thread,
    _process_message,
    render_index,
    render_thread,
)

# ``python -m manage.web`` resolves to ``manage/web/__main__.py``;
# nothing here is meant to run on import.
