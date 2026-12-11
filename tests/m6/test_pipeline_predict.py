import numpy as np

from src.multiagent.pipeline import _predict_action


class PlainPolicy:
    def predict(self, observation, mask):
        return 3


class TuplePolicy:
    def predict(self, observation, mask):
        return 3, None


def test_predict_action_accepts_plain_integer():
    result = _predict_action(
        PlainPolicy(),
        np.zeros(4),
        np.ones(3, dtype=bool),
    )
    assert result == 3


def test_predict_action_accepts_sb3_tuple():
    result = _predict_action(
        TuplePolicy(),
        np.zeros(4),
        np.ones(3, dtype=bool),
    )
    assert result == 3
