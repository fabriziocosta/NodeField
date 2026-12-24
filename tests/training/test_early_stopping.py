import torch
from nodefield.training.early_stopping import EarlyStopping


def test_patience_and_absolute_best_checkpoint():
    model = torch.nn.Linear(1, 1, bias=False)
    stopper = EarlyStopping(patience=2, min_delta=.1)
    for step, loss in enumerate((1., .8, .77, .79), 1):
        with torch.no_grad():
            model.weight.fill_(step)
        stop = stopper.observe(model, loss, step)
        assert stop == (step == 4)
    # Small improvements needn't reset patience, but still define the true best.
    assert stopper.best_step == 3
    assert stopper.best_loss == .77
    stopper.restore(model)
    assert model.weight.item() == 3


def test_none_patience_tracks_best_without_stopping():
    model = torch.nn.Linear(1, 1, bias=False)
    stopper = EarlyStopping(patience=None)
    assert not stopper.observe(model, 1., 1)
    for step in range(2, 8):
        assert not stopper.observe(model, 2., step)
    assert stopper.best_step == 1
