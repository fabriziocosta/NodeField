import numpy as np
import pytest
import torch

from nodefield import DecoderPreferenceSettings, NodeField, TrainingSettings
from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches
from nodefield.domains.artificial.study import artificial_condition_error
from nodefield.training.decoder_preferences import _verifier


@pytest.mark.parametrize("domain",["artificial","molecular"])
def test_decoder_refinement_end_to_end(domain,tmp_path):
    pytest.importorskip("nsppk")
    torch.set_num_threads(1)
    from tests._study_fixtures import artificial_study, molecular_study
    if domain=="artificial":
        from nodefield_notebooks.artificial_data import artificial_corpus
        corpus=artificial_corpus("custom",train_per_class=4,evaluation_target=2,
            split="instance-disjoint",cycle_sizes=[3,4],path_lengths=[1],
            branching_factors=[2],branch_lengths=[1],num_cycles=[1])
        adapter=artificial_study()
        error=artificial_condition_error
        mode="nonlinear"
    else:
        pytest.importorskip("rdkit")
        from rdkit import Chem
        from nodefield.domains.molecular.adapter import case_from_mol
        rows=[case_from_mol(Chem.MolFromSmiles(s),min_size=3) for s in
              ("CCCC", "CCCO", "CCCN", "CCCCO", "C1CCCCC1", "CCCCCC", "CCOC", "CCNC")]
        corpus=Corpus(lambda:iter(rows[:6]),lambda:iter(rows[6:]),{"train_count":6},
                      lambda:iter(rows[6:]))
        adapter=molecular_study()
        error=None
        mode="sum"
    cfg=ExperimentConfig("preference-smoke",capacity=12,embedding_dim=3,width=16,heads=2,
        layers=1,batch_size=2,representation_examples=4,reverse_steps=2,context_mode=mode,
        training=TrainingSettings(head_steps=2,node_steps=2,validation_interval=1),
        cache_encoded=True)
    model,batches=prepare_experiment(adapter,corpus,cfg)
    validation=prepare_validation_batches(adapter,corpus,cfg)
    model.fit(batches,validation_batches=validation,feasibility_examples=corpus.train())
    original={k:v.clone() for k,v in model.backbone.state_dict().items()}
    if domain=="artificial":
        assert _verifier(model,None) is None
    settings=DecoderPreferenceSettings(steps=2,max_examples=6,validation_examples=2)
    history=model.fit_decoder(batches,steps=2,max_examples=4,sample_refresh_interval=1,
        preference_settings=settings,condition_error=error,validation_batches=validation,
        seed=41)
    assert sum(r["stage"]=="mixed_head" for r in history)==2
    assert history[-1]["stage"]=="decoder_preference"
    assert all(torch.equal(v,model.backbone.state_dict()[k]) for k,v in original.items())
    assert history[-1]["verified_pairs"]>0
    assert history[-1]["step"]>=1
    path=model.save(tmp_path/"model.pkl")
    loaded=NodeField.load(path)
    q=adapter.conditions(list(corpus.heldout())[:1])
    assert loaded.generate(q,seed=3,use_feasibility=False)[0] is not None


def test_preference_settings_validate():
    with pytest.raises(ValueError):
        DecoderPreferenceSettings(steps=0)
    with pytest.raises(ValueError):
        DecoderPreferenceSettings(radii=(0.,))


def test_preference_stage_can_run_without_decoder_adaptation():
    from types import SimpleNamespace
    from nodefield.training.decoder_preferences import fit_decoder
    def forbidden(*args, **kwargs):
        raise AssertionError("adaptation disabled")
    model = SimpleNamespace(fit_head_on_samples=forbidden,
        fit_decoder_preferences=lambda *args,**kwargs: [{"stage":"decoder_preference","step":1}])
    assert fit_decoder(model, lambda: iter(()), steps=0,
        condition_error=lambda q,graphs: np.zeros(len(graphs))) == [{"stage":"decoder_preference","step":1}]
    assert fit_decoder(model, lambda: iter(()), steps=0,preference_settings=None) == []
