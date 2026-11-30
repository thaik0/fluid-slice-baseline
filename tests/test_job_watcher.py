import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest

spec=importlib.util.spec_from_file_location('watch_job',Path(__file__).resolve().parents[1]/'scripts/watch_job.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


def test_watcher_does_not_treat_queue_disappearance_as_success():
    with patch.object(w.subprocess,'run',return_value=SimpleNamespace(stdout='62000202|RUNNING\n62000202|RUNNING|0:0|50\n')):
        assert not w.poll('host','socket','62000202')['terminal']
    for state in ['COMPLETED','FAILED','TIMEOUT','CANCELLED by 1','OUT_OF_MEMORY']:
        with patch.object(w.subprocess,'run',return_value=SimpleNamespace(stdout=f'62000202|{state}|1:0|60\n')):
            r=w.poll('host','socket','62000202');assert r['terminal'] and r['state']==state.split()[0]
    with patch.object(w.subprocess,'run',return_value=SimpleNamespace(stdout='')):
        r=w.poll('host','socket','62000202');assert r['state']=='AWAITING_ACCOUNTING' and not r['terminal']
    with patch.object(w.subprocess,'run') as run:
        with pytest.raises(ValueError):w.poll('host','socket','1; touch /tmp/bad')
        run.assert_not_called()
