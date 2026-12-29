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
