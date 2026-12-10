import pytest
from noob_core import Epoch, Scheduler
from noob_core.exceptions import NotAddedError


@pytest.fixture()
def diamond() -> Scheduler:
    """
    this is sort of pointless because this isn't actually what noob will pass,
     but hey i guess i'm getting scolded into doing it
    """
    nodes = [(node, True, True) for node in ("a", "b", "c", "d")]
    edges = [
        ("a", "a1", "b", "x", True),
        ("a", "a2", "c", "x", True),
        ("b", "b1", "d", "x", True),
        ("c", "c1", "d", "y", True),
    ]
    return Scheduler(nodes, edges)


def test_add_epoch(diamond):
    ep = diamond.add_epoch()
    assert ep == Epoch(0)


@pytest.mark.parametrize("method", ["done", "expire"])
@pytest.mark.parametrize(("node_id", "signal"), [("nope", None), ("a", "nope")])
def test_mark_not_added(diamond, method, node_id, signal):
    """Marking a node or signal the scheduler doesn't have raises, rather than panicking"""
    ep = diamond.add_epoch()
    with pytest.raises(NotAddedError):
        getattr(diamond, method)(ep, node_id, signal)
