"""In-memory fixed GnuPG proposals, independent of a completed agent turn."""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from uuid import uuid4

from assist.protected_gpg import GPGProposal, ProtectedGPGError, review_proposal


@dataclass(frozen=True)
class _Pending:
    proposal: GPGProposal
    owner: str
    deadline: float
    expires_at: float


class GPGApprovals:
    """Keep only nonsecret review metadata; approval executes once immediately.

    The trusted composition supplies an authenticated owner identity, an active
    managed-generation check for proposal creation, and a between-turn lifecycle
    context for approval. No model argument selects these authorities.
    """

    def __init__(self, execution, stage_isolation, lifecycle, *, ttl_seconds=300):
        if not 0 < ttl_seconds <= 300:
            raise ValueError('Invalid GnuPG review lifetime')
        self.execution = execution
        self.stage_isolation = stage_isolation
        self.lifecycle = lifecycle
        self.ttl = ttl_seconds
        self._pending: dict[str, _Pending] = {}
        self._lock = threading.Lock()

    def propose(self, owner: str, proposal: GPGProposal, *, stage_isolation=None) -> dict:
        (stage_isolation or self.stage_isolation)(proposal, None)
        reviewed = review_proposal(proposal)
        pending = _Pending(reviewed, owner, time.monotonic() + self.ttl,
                           time.time() + self.ttl)
        token = uuid4().hex
        with self._lock:
            # One undecided operation per thread. A fresh review supersedes it.
            self._pending = {key: item for key, item in self._pending.items()
                             if item.proposal.thread_id != proposal.thread_id
                             and item.deadline > time.monotonic()}
            self._pending[token] = pending
        return self.preview(owner, proposal.thread_id, token)

    def _lookup(self, owner, thread_id, token):
        pending = self._pending.get(token)
        if (pending is None or pending.owner != owner
                or pending.proposal.thread_id != thread_id
                or pending.deadline <= time.monotonic()):
            raise ProtectedGPGError('No current GnuPG review for this authenticated thread')
        return pending

    def preview(self, owner: str, thread_id: str, token: str) -> dict:
        with self._lock:
            pending = self._lookup(owner, thread_id, token)
            proposal = pending.proposal
            return {'kind': 'protected_gpg', 'token': token, 'thread_id': thread_id,
                    'state': 'pending', 'decisions': ['approve', 'reject'],
                    'action': proposal.action, 'input_path': proposal.input_path,
                    'output_path': proposal.output_path, 'expires_at': pending.expires_at,
                    'input_sha256': proposal.review.input_digest}

    def previews(self, owner: str, thread_id: str) -> list[dict]:
        with self._lock:
            tokens = [token for token, item in self._pending.items()
                      if item.owner == owner and item.proposal.thread_id == thread_id
                      and item.deadline > time.monotonic()]
        result = []
        for token in tokens:
            try:
                result.append(self.preview(owner, thread_id, token))
            except ProtectedGPGError:
                pass  # A concurrent decision already consumed this preview.
        return result

    def cancel(self, owner: str, thread_id: str, token: str) -> dict:
        with self._lock:
            self._lookup(owner, thread_id, token)
            self._pending.pop(token)
        return {'status': 'canceled'}

    def approve(self, owner: str, thread_id: str, token: str, passphrase: str) -> dict:
        with self._lock:
            pending = self._lookup(owner, thread_id, token)
            self._pending.pop(token)
        # Never hold the proposal lock while acquiring workspace/generation
        # fences, performing GnuPG, or admitting the ordinary continuation.
        with self.lifecycle(pending.proposal):
            if pending.deadline <= time.monotonic():
                raise ProtectedGPGError('GnuPG review expired; review again')
            grant = self.execution.authorize(pending.proposal, passphrase,
                                             deadline=pending.deadline)
            try:
                return self.execution.run(grant['grant_id'], pending.proposal)
            finally:
                self.execution._expire(grant['grant_id'])


def proposal_tools(approvals: GPGApprovals, owner: str, thread_id: str, workspace: str,
                   *, stage_isolation=None, scratch=None):
    """Create two fixed-action tools, with all authority captured by trusted code."""
    from langchain_core.tools import tool

    def propose(action, input_path, output_path):
        try:
            if scratch is not None and not output_path.startswith('/'):
                output_path = '/tmp/' + output_path
            return approvals.propose(owner, GPGProposal(thread_id, action, workspace,
                input_path, output_path, scratch=scratch), stage_isolation=stage_isolation)
        except ProtectedGPGError as error:
            return {'status': 'unavailable', 'error': str(error)}
        except OSError:
            return {'status': 'unavailable', 'error':
                    'Could not open the requested workspace files for review; no protected action was authorized'}

    @tool
    def gpg_symmetric_encrypt(input_path: str, output_path: str) -> dict:
        """Propose GPG encryption of a workspace or /tmp file, output in thread /tmp."""
        return propose('encrypt', input_path, output_path)

    @tool
    def gpg_symmetric_decrypt(input_path: str, output_path: str) -> dict:
        """Propose GPG decryption to thread /tmp; output plaintext is ordinarily readable."""
        return propose('decrypt', input_path, output_path)

    return (gpg_symmetric_encrypt, gpg_symmetric_decrypt)
