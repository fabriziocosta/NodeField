import numpy as np
import pytest

from nodefield import sample_nearby_interpolations


def test_hypotheses_are_reproducible_unique_interior_and_grouped():
    q = np.array([[3, 1, 0], [3, 0, 1], [3, 2, 1],
                  [5, 1, 0], [5, 0, 1], [5, 1, 2]], dtype=np.float32)
    # Exact equality of group metadata is preserved without knowing its meaning.
    a = sample_nearby_interpolations(q, 5, seed=4, groups=q[:,0].tolist(), max_cosine=.999)
    b = sample_nearby_interpolations(q, 5, seed=4, groups=q[:,0].tolist(), max_cosine=.999)
    assert len(a) == len(b) == 5
    assert len({tuple(sorted((h.left,h.right))) for h in a}) == 5
    for h, other in zip(a,b):
        assert (h.left,h.right,h.alpha) == (other.left,other.right,other.alpha)
        assert 0 < h.alpha < 1 and q[h.left,0] == q[h.right,0]
        np.testing.assert_allclose(h.condition, (1-h.alpha)*q[h.left] + h.alpha*q[h.right])
        assert h.condition[0] == q[h.left,0]


def test_hypothesis_exhaustion_does_not_reuse_pairs():
    q=np.array([[1.,0.],[0.,1.]])
    result=sample_nearby_interpolations(q,4,seed=5)
    assert len(result)==1
    with pytest.raises(ValueError):
        sample_nearby_interpolations(q,1,groups=[0,1])
    with pytest.raises(ValueError):
        sample_nearby_interpolations(q,1,alphas=[0,1])


def test_neighbor_displacement_preserves_groups_and_tracks_projection():
    from nodefield import sample_neighbor_displacements
    q=np.array([[3,1,0],[3,0,1],[3,2,1],[3,1,2],[5,1,1],[5,1,2],[5,2,1]],np.float32)
    kwargs=dict(neighbors=3,seed=7,groups=q[:,0].tolist(),max_cosine=.999,
                projector=lambda x:np.maximum(x,0),scales=(1.,))
    result=sample_neighbor_displacements(q,6,**kwargs)
    assert len(result)==6
    for h in result:
        assert len({h.anchor,h.source,h.destination})==3
        assert q[h.anchor,0]==q[h.source,0]==q[h.destination,0]==h.condition[0]
        raw=q[h.anchor]+h.scale*(q[h.destination]-q[h.source])
        np.testing.assert_array_equal(h.condition,np.maximum(raw,0))
        assert h.projection_error>=0
