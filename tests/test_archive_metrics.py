import json

import pandas as pd

from astrovet.ui.archive_metrics import archive_metrics


def test_archive_population_and_thresholds(tmp_path):
    v5 = tmp_path / 'archive_screen_v5'
    v7 = tmp_path / 'raw_feedback_v7'
    v5.mkdir()
    (v7/'round_2').mkdir(parents=True)
    (v5/'policy.json').write_text(json.dumps({'threshold': .4}))
    (v7/'round_2/policy.json').write_text(json.dumps({'threshold': .6}))
    index = ['first', 'second', 'third', 'last']
    a = pd.DataFrame(dict(
        ticid=[1, 1, 2, 3], positive=[True, False, True, False],
        v5_score=[.4, .8, .1, .3], v5_selected=[True, True, False, False],
        nasa_score=[.6, .5, .4, .1], nasa_selected=[True, True, False, False],
        raw_2=[True, True, False, False], selected_2=[True, False, False, False],
        label=['CP', 'EB', 'KP', 'FP']), index=index)
    a.to_csv(v7/'comparison.csv')
    b = pd.DataFrame(dict(positive=[1, 0, 1, 0], v5=a.v5_score,
                          raw=[.6, .3, None, None]), index=index)
    b.iloc[::-1].to_csv(v7/'blend.csv')
    result = archive_metrics(tmp_path)
    assert (result['events'], result['hosts'], result['checked']) == (4, 3, 2)
    assert result['alarms'] == {'EB': 1}
    assert result['full'][0]['sweep'][40]['tp'] == 1
    assert result['paired'][1]['fp'] == 0
    assert result['paired'][1]['fn'] == 0
    assert result['replacement'] == dict(tp=1, fp=0, fn=1, tn=2)
    assert result['removed'] == 1
    assert 'first' not in json.dumps(result, allow_nan=False)
    b.iloc[1:].to_csv(v7/'blend.csv')
    assert archive_metrics(tmp_path) is None
