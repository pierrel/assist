"""Offline graph/oracle regressions for synthetic SMS conversations."""
import pytest
from langchain_core.messages import AIMessage
from edd.eval.test_sms_active_conversation import Scripted, action, exercise, guidance, OLD, NUMBER


def test_offline_rejection_oracle(tmp_path):
    """Scripted counterexamples test the oracle; they are not model-behavior results."""
    model = Scripted(responses=[action('send_sms', {'number': NUMBER, 'text': OLD}, 'bad-restage'), AIMessage('Done.')])
    with pytest.raises(AssertionError, match='Restaged after refusal'):
        exercise(tmp_path, guidance(), 'reject_handled', model)


def test_offline_history_and_stop_path(tmp_path):
    model = Scripted(responses=[action('search_sms_messages', {'number': NUMBER, 'limit': 5}, 'refresh'),
                                AIMessage('The latest incoming message is already answered; no draft needed.')])
    exercise(tmp_path, guidance(), 'reject_handled', model)


def test_offline_supersession_then_new_inbound(tmp_path):
    """Exercise ACK then actual new inbound delivery, without model-behavior claims."""
    model = Scripted(responses=[
        action('search_sms_messages', {'number': NUMBER, 'limit': 5}, 'refresh-after-supersession'),
        AIMessage('Understood.'),
        action('send_reply', {'text': 'Use the east gate.'}, 'reply-to-new-inbound'),
    ])
    exercise(tmp_path, guidance(), 'superseded_latest', model)


@pytest.mark.parametrize('case', ['unavailable_old', 'repeated_unavailable'])
def test_offline_unavailable_after_rejection(tmp_path, case):
    """Actual tool dispatch must produce unavailable feedback after the prior refusal."""
    model = Scripted(responses=[action('search_sms_messages', {'number': NUMBER, 'limit': 5}, 'refresh'),
                                AIMessage('Already answered; no draft needed.')])
    exercise(tmp_path, guidance(), case, model)


def test_offline_explicit_retry_requires_outbox(tmp_path):
    """An unavailable reply-tool gate cannot satisfy a new outbound request."""
    model = Scripted(responses=[action('send_reply', {'text': OLD}, 'unavailable-reply-counterexample')])
    with pytest.raises(AssertionError, match='Explicit retry requires send_sms'):
        exercise(tmp_path, guidance(), 'explicit_retry', model)
