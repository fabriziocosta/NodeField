import numpy as np

from nodefield import FeasibilityGuidance
from nodefield.training.feasibility_exploration import _PrioritizedStates


class Neighborhood:
    labels=np.zeros(4,dtype=int)
    adjacency=np.zeros((4,4),dtype=int)

    def __init__(self):
        first=self.adjacency.copy()
        first[2,3]=first[3,2]=1
        second=self.adjacency.copy()
        second[0,1]=second[1,0]=1
        self.states=iter([(self.labels,first),(self.labels,second)])

    def next_state(self):
        return next(self.states,None)


def test_local_priority_reorders_same_move_pool_without_discarding_moves():
    errors=np.array([5.,0.,0.,0.])
    kwargs=dict(lookahead=2,random_fraction=0.)
    count=_PrioritizedStates(Neighborhood(),errors,FeasibilityGuidance(mode='count',**kwargs),np.random.default_rng(1))
    local=_PrioritizedStates(Neighborhood(),errors,FeasibilityGuidance(mode='local',**kwargs),np.random.default_rng(1))
    assert count.next_state()[1][2,3]==1
    assert local.next_state()[1][0,1]==1
    assert count.next_state()[1][0,1]==1
    assert local.next_state()[1][2,3]==1
    assert count.next_state() is None and local.next_state() is None
