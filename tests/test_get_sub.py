import mne
import numpy as np
import pytest

from ieeg.viz.mri import get_sub


@pytest.mark.parametrize(
    'subject, expected', [
        ('D0107A', 'D107A'),
        ('D107A', 'D107A'),
        ('D0107', 'D107'),
        ('D0001', 'D1'),
        ('D0000', 'D0'),
        ('D0000A', 'D0A'),
        ('D0042AB', 'D42AB'),
        ('1', '1'),
        ('D', 'D'),
        ('01', '01'),
    ]
)
def test_get_sub_str(subject, expected):
    assert get_sub(subject) == expected


@pytest.mark.parametrize(
    'his_id, expected', [
        ('sub-D0107A', 'D107A'),
        ('sub-D0107', 'D107'),
        ('sub-1', '1'),
        ('sub-D0000', 'D0'),
        ('sub-D0000A', 'D0A'),
        ('sub-D107A', 'D107A'),
    ]
)
def test_get_sub_info_dict(his_id, expected):
    info = {'subject_info': {'his_id': his_id}}
    assert get_sub(info) == expected


@pytest.mark.parametrize(
    'his_id, expected', [
        ('sub-D0107A', 'D107A'),
        ('sub-D0107', 'D107'),
        ('sub-1', '1'),
        ('sub-D0000A', 'D0A'),
    ]
)
def test_get_sub_signal(his_id, expected):
    info = mne.create_info(ch_names=['ch1'], sfreq=100.0, ch_types='seeg')
    info['subject_info'] = {'his_id': his_id}
    raw = mne.io.RawArray(np.zeros((1, 10)), info)
    assert get_sub(raw) == expected
