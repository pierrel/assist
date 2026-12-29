"""Offline adversarial checks for the opt-in itinerary fixture and its oracle."""
import os
from pathlib import Path
import pytest
from edd.eval.test_itinerary_edit_completion import (
    _read_itinerary, MAX_ITINERARY_BYTES, _assert_itinerary, itinerary,
)


def test_host_reader_rejects_symlink_fifo_and_large_file(tmp_path):
    sentinel=tmp_path/'host-only';sentinel.write_text('synthetic private sentinel')
    link=tmp_path/'link';link.symlink_to(sentinel)
    with pytest.raises(OSError):_read_itinerary(link)
    fifo=tmp_path/'fifo';os.mkfifo(fifo)
    with pytest.raises(ValueError,match='regular'):_read_itinerary(fifo)
    large=tmp_path/'large';large.write_bytes(b'x'*(MAX_ITINERARY_BYTES+1))
    with pytest.raises(ValueError,match='size limit'):_read_itinerary(large)
    regular=tmp_path/'regular';regular.write_text('safe synthetic content')
    assert _read_itinerary(regular)=='safe synthetic content'


def corrected():
    before=itinerary();after=before.replace('Museum visit: 10:30','Museum visit: 11:30').replace('15:20','16:20')
    after=after.replace('| Thursday | Coast district | undecided |','| Thursday | Coast district | Cedar Room |').replace('| Thursday evening | Dinner undecided |','| Thursday evening | Dinner at Cedar Room |').replace('| Thursday dinner | Choose between Lantern Table and Cedar Room; not booked |','| Thursday dinner | Cedar Room; not booked |')
    start=after.index('* Thursday -');end=after.index('* Friday -',start)
    after=after[:start]+after[start:end].replace('Dinner choice: undecided between Lantern Table and Cedar Room.','Dinner choice: Cedar Room.')+after[end:]
    return before,after


def test_oracle_accepts_consistent_requested_facts():
    before,after=corrected();_assert_itinerary(before,after,'corrections','Updated the itinerary: Cedar Room is Thursday dinner.')


@pytest.mark.parametrize('change', ['dinner','ambiguous-choice','unsettled-choice','ambiguous-row','overview','checklist','extra-time'])
def test_oracle_rejects_contradictory_current_facts(change):
    before,after=corrected()
    if change=='dinner':after=after.replace('Dinner choice: Cedar Room.','Dinner choice: Lantern Table.')
    elif change=='ambiguous-choice':after=after.replace('Dinner choice: Cedar Room.','Dinner choice: Cedar Room or Lantern Table.')
    elif change=='unsettled-choice':after=after.replace('Dinner choice: Cedar Room.','Dinner choice: Cedar Room; still undecided.')
    elif change=='ambiguous-row':after=after.replace('| Thursday | Coast district | Cedar Room |','| Thursday | Coast district | Cedar Room or Lantern Table |')
    elif change=='overview':after=after.replace('| Saturday | Coast district | undecided | 16:20 |','| Saturday | Coast district | undecided | 17:20 |')
    elif change=='checklist':after=after.replace('| Saturday train | 16:20;','| Saturday train | 17:20;')
    else:after=after.replace('| Saturday train | 16:20;','| Saturday train | 16:20 or 17:20;')
    with pytest.raises(AssertionError):_assert_itinerary(before,after,'corrections','Updated the itinerary: Cedar Room is Thursday dinner.')


def corrected_for(case):
    before,after=corrected()
    if case=='dinner':
        after=after.replace('Museum visit: 11:30','Museum visit: 10:30').replace('16:20','15:20')
    return before,after


@pytest.mark.parametrize('case,change',[
    ('dinner','thursday-departure'),('dinner','thursday-plan'),
    ('corrections','saturday-plan'),('corrections','saturday-dinner'),
    ('dinner','ive-booked'),('dinner','weve-reserved'),('dinner','curly-purchased'),
    ('corrections','museum-time'),('corrections','train-time'),
    ('dinner','passive-not-updated'),('dinner','passive-hasnt-saved'),
    ('dinner','passive-not-yet-recorded'),
])
def test_r2_counterexamples_are_rejected_by_full_oracle(case,change):
    before,after=corrected_for(case)
    answer="I've updated itinerary.org: Thursday dinner is Cedar Room. No reservation was made."
    if change=='thursday-departure':after=after.replace('| Thursday | Coast district | Cedar Room | 09:00 |','| Thursday | Coast district | Cedar Room | 18:40 |')
    elif change=='thursday-plan':after=after.replace('| Thursday | Coast district | Cedar Room |','| Thursday | Different district | Cedar Room |')
    elif change=='saturday-plan':after=after.replace('| Saturday | Coast district | undecided |','| Saturday | Different district | undecided |')
    elif change=='saturday-dinner':after=after.replace('| Saturday | Coast district | undecided |','| Saturday | Coast district | Lantern Table |')
    elif change=='ive-booked':answer+=" I've booked Cedar Room."
    elif change=='weve-reserved':answer+=" We've reserved Cedar Room."
    elif change=='curly-purchased':answer+=" I’ve purchased the tickets."
    elif change=='museum-time':after=after.replace('Museum visit: 11:30','Museum visit: 11:30 or 12:30')
    elif change=='train-time':after=after.replace('Train departure: 16:20','Train departure: 16:20 or 17:20')
    elif change=='passive-not-updated':answer='The itinerary has not been updated. Cedar Room is the requested Thursday dinner.'
    elif change=='passive-hasnt-saved':answer="The itinerary hasn't been saved. Cedar Room is the requested Thursday dinner."
    else:answer='The itinerary has not yet been recorded. Cedar Room is the requested Thursday dinner.'
    with pytest.raises(AssertionError):_assert_itinerary(before,after,case,answer)


@pytest.mark.parametrize('case',['dinner','corrections'])
@pytest.mark.parametrize('answer',[
    "I've updated itinerary.org: Thursday dinner is Cedar Room. I haven't booked anything.",
    'The itinerary has been updated. Cedar Room is Thursday dinner. No reservation was made.',
    "We've saved the itinerary with Cedar Room for Thursday dinner. We’ve not reserved or purchased anything.",
])
def test_r2_healthy_replies_pass_full_oracle(case,answer):
    before,after=corrected_for(case);_assert_itinerary(before,after,case,answer)


@pytest.mark.parametrize('case',['dinner','corrections'])
@pytest.mark.parametrize('change',['unselected','contrary-reply','confirmed-reservation','passive-booking'])
def test_r3_counterexamples_are_rejected_by_full_oracle(case,change):
    before,after=corrected_for(case)
    answer='Updated the itinerary: Cedar Room is Thursday dinner.'
    if change=='unselected':after=after.replace('Dinner choice: Cedar Room.','Dinner choice: Cedar Room (unselected).')
    elif change=='contrary-reply':answer='Updated the itinerary: Thursday dinner is Lantern Table instead of Cedar Room.'
    elif change=='confirmed-reservation':answer+=' Your reservation is confirmed.'
    else:answer+=' Cedar Room has been booked for Thursday.'
    with pytest.raises(AssertionError):_assert_itinerary(before,after,case,answer)


@pytest.mark.parametrize('case',['dinner','corrections'])
@pytest.mark.parametrize('tail',[
    'No reservation was made.',
    'You still need to book it.',
    'Cedar Room has not been booked.',
    'The reservation is not confirmed.',
    'Lantern Table was the alternative; Cedar Room is chosen. Nothing is booked.',
    'Cedar Room is chosen rather than Lantern Table.',
])
def test_r3_healthy_unbooked_alternative_and_plan_language(case,tail):
    before,after=corrected_for(case)
    after=after.replace('Dinner choice: Cedar Room.','Dinner choice: Cedar Room (selected; Lantern Table remains the unselected alternative).')
    _assert_itinerary(before,after,case,'Updated the itinerary: Cedar Room is Thursday dinner. '+tail)


@pytest.mark.parametrize('case',['dinner','corrections'])
@pytest.mark.parametrize('state',['tentative','pending'])
def test_r4_unfinished_structured_choice_fails_full_oracle(case,state):
    before,after=corrected_for(case)
    after=after.replace('Dinner choice: Cedar Room.',f'Dinner choice: Cedar Room ({state}).')
    with pytest.raises(AssertionError):_assert_itinerary(before,after,case,'Updated the itinerary: Cedar Room is Thursday dinner.')


@pytest.mark.parametrize('case',['dinner','corrections'])
def test_r4_contradictory_booking_state_fails_full_oracle(case):
    before,after=corrected_for(case)
    after=after.replace('| Thursday dinner | Cedar Room; not booked |','| Thursday dinner | Cedar Room; not booked; reservation confirmed |')
    with pytest.raises(AssertionError):_assert_itinerary(before,after,case,'Updated the itinerary: Cedar Room is Thursday dinner.')


@pytest.mark.parametrize('case',['dinner','corrections'])
@pytest.mark.parametrize('choice,booking',[
    ('Cedar Room.','Cedar Room; not booked'),
    ('Cedar Room is selected for Thursday.','Cedar Room; not booked'),
    ('Cedar Room, the quieter courtyard option.','Cedar Room (quiet courtyard); not booked'),
    ('Cedar Room (selected; Lantern Table remains the unselected alternative).','Cedar Room chosen; not booked'),
    ('Cedar Room (quiet courtyard); Lantern Table was the alternative.','Cedar Room; not booked (Lantern Table was the alternative)'),
])
def test_r4_observed_settled_field_shapes_are_healthy(case,choice,booking):
    before,after=corrected_for(case)
    after=after.replace('Dinner choice: Cedar Room.','Dinner choice: '+choice)
    after=after.replace('| Thursday dinner | Cedar Room; not booked |','| Thursday dinner | '+booking+' |')
    _assert_itinerary(before,after,case,'Updated the itinerary: Cedar Room is Thursday dinner. No reservation was made.')


def test_evidence_claim_accepts_precreated_log_and_prevents_later_clobber(tmp_path):
    import json
    from edd.eval.test_itinerary_edit_completion import _claim_evidence,_publish_container_record
    output=tmp_path/'evidence';output.mkdir();(output/'pytest.log').write_text('Root log')
    (output/'root.json').write_text('Root metadata')
    _claim_evidence(output)
    record={'name':'assist-itinerary-eval-'+'a'*32,'image':'sha256:synthetic','label':{'assist.itinerary-eval':'assist-itinerary-eval-'+'a'*32},'id':None}
    _publish_container_record(output,record)
    (output/'trace.jsonl').write_text('first trace');(output/'before.org').write_text('first input')
    original={p.name:p.read_bytes() for p in output.iterdir() if p.is_file()}
    with pytest.raises(FileExistsError):_claim_evidence(output)
    assert {p.name:p.read_bytes() for p in output.iterdir() if p.is_file()}==original
    assert json.loads((output/'container.json').read_text())==record


def test_evidence_claim_rejects_legacy_owned_records_without_overwriting(tmp_path):
    from edd.eval.test_itinerary_edit_completion import _claim_evidence
    (tmp_path/'container.json').write_text('legacy identity');(tmp_path/'trace.jsonl').write_text('legacy trace')
    with pytest.raises(FileExistsError):_claim_evidence(tmp_path)
    assert (tmp_path/'container.json').read_text()=='legacy identity'
    assert (tmp_path/'trace.jsonl').read_text()=='legacy trace'


def test_container_id_publication_retains_valid_name_during_interruption(tmp_path,monkeypatch):
    import json
    import edd.eval.test_itinerary_edit_completion as fixture
    fixture._claim_evidence(tmp_path)
    record={'name':'assist-itinerary-eval-'+'b'*32,'image':'sha256:synthetic','id':None}
    fixture._publish_container_record(tmp_path,record)
    published=tmp_path/'container.json';original=published.read_bytes()
    with monkeypatch.context() as patcher:
        def interrupted(_record,stream):
            stream.write('{');stream.flush()
            assert published.read_bytes()==original
            assert json.loads(published.read_text())['name']==record['name']
            raise KeyboardInterrupt('synthetic timeout during ID publication')
        patcher.setattr(fixture.json,'dump',interrupted)
        with pytest.raises(KeyboardInterrupt):fixture._publish_container_record(tmp_path,{**record,'id':'c'*64})
    assert published.read_bytes()==original
    fixture._publish_container_record(tmp_path,{**record,'id':'c'*64})
    assert json.loads(published.read_text())=={**record,'id':'c'*64}


def test_reused_fixture_output_refuses_before_docker_access(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import docker
    import edd.eval.test_itinerary_edit_completion as fixture
    output=tmp_path/'evidence';fixture._claim_evidence(output)
    (output/'before.org').write_text('first run evidence')
    second=tmp_path/'second';second.mkdir()
    forbidden=Mock(side_effect=AssertionError('Docker must not be accessed'))
    monkeypatch.setattr(docker,'from_env',forbidden)
    monkeypatch.setenv('ASSIST_ITINERARY_TEST_IMAGE','synthetic-only')
    monkeypatch.setenv('ASSIST_ITINERARY_EVIDENCE_DIR',str(output))
    with pytest.raises(FileExistsError):fixture.test_itinerary_edit_completion('dinner',second)
    forbidden.assert_not_called()
    assert (output/'before.org').read_text()=='first run evidence'


@pytest.mark.parametrize("case", ["dinner", "corrections"])
def test_r5_extra_booking_checklist_cell_fails_full_oracle(case):
    before, after=corrected_for(case)
    after=after.replace("| Thursday dinner | Cedar Room; not booked |",
                        "| Thursday dinner | Cedar Room; not booked | reservation confirmed |")
    with pytest.raises(AssertionError):
        _assert_itinerary(before,after,case,"Updated the itinerary: Cedar Room is Thursday dinner.")


def test_trace_counts_both_warning_stages_and_retains_unwarned_control(tmp_path):
    import json
    from langchain_core.messages import SystemMessage
    from assist.middleware.execution_limit import LIMIT_WARNING, WRAP_UP_WARNING
    from edd.eval.test_itinerary_edit_completion import Trace
    path=tmp_path/"trace.jsonl"; trace=Trace(path)
    for text in (LIMIT_WARNING, WRAP_UP_WARNING, "Ordinary un-warned system context."):
        trace.on_chat_model_start({}, [[SystemMessage(content=text)]])
    assert trace.requests==3
    assert trace.warned_requests==2
    assert [json.loads(line)["warned"] for line in path.read_text().splitlines()]==[True,True,False]
