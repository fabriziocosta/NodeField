"""Training, validation and early stopping for the fitted NodeField façade."""
from __future__ import annotations
from collections.abc import Callable, Iterable
from contextlib import ExitStack
import torch
from nodefield.contracts import EncodedBatch
from nodefield.training.early_stopping import EarlyStopping
from nodefield.training.loss import joint_training_loss
from nodefield.reconstruction.typed_graph_head import typed_loss

def fit(
    self, batches: Callable[[], Iterable[EncodedBatch]], *,
    validation_batches: Callable[[], Iterable[EncodedBatch]] | None = None,
    feasibility_examples: Iterable | None = None,
    verbose: int = 0,
) -> list[dict]:
    """Learn by imitation, optionally interleaving actual feasibility experiments."""
    if self.settings.training.patience is not None and validation_batches is None:
        raise ValueError("Early stopping requires separate validation_batches")
    if feasibility_examples is not None:
        self.fit_feasibility(feasibility_examples, verbose=verbose)
    elif (getattr(self.settings.generation, "use_feasibility", False)
          and self.feasibility_estimator is None):
        raise ValueError("Enabled feasibility requires raw training feasibility_examples")
    feasibility_learning = getattr(self.settings.training, "feasibility_learning", None)
    if feasibility_learning is not None:
        if validation_batches is None:
            raise ValueError("Feasibility learning requires independent validation_batches")
        if not callable(getattr(self.ensure_feasibility(verbose=verbose), "node_violations", None)):
            raise ValueError("Feasibility learning requires an estimator with node_violations")
    flags = [p.requires_grad for p in self.head.parameters()]
    try:
        return self._fit_batches(batches, validation_batches=validation_batches, verbose=verbose)
    finally:
        for parameter, flag in zip(self.head.parameters(), flags):
            parameter.requires_grad_(flag)



def _stage_loss(self, stage, batch):
    if stage == "head":
        nodes = batch.nodes if self.head_transform is None else self.head_transform(batch.nodes)
        return typed_loss(self.head, nodes, batch.q, batch.mask, batch.labels, batch.adjacency)
    return joint_training_loss(
        self.backbone, self.head, batch, settings=self.settings.training,
        context=self.context, head_transform=self.head_transform,
    ).total



@torch.no_grad()
def _validation_loss(self, stage, validation_batches):
    """Evaluate the identical stage objective, with dropout disabled."""
    flags = self.backbone.training, self.head.training
    self.backbone.eval()
    self.head.eval()
    total, count = 0., 0
    try:
        for batch in validation_batches():
            n = len(batch.q)
            total += float(self._stage_loss(stage, batch).detach().cpu()) * n
            count += n
    finally:
        self.backbone.train(flags[0])
        self.head.train(flags[1])
    if not count:
        raise ValueError("Validation batch factory is empty")
    return total / count



def _fit_batches(self, batches, *, validation_batches=None, verbose=0):
    from tqdm.auto import tqdm
    settings = self.settings.training
    feasibility_config = getattr(settings, "feasibility_learning", None)
    torch.manual_seed(settings.seed)
    history = []
    for stage, model, steps in (
        ("head", self.head, settings.head_steps),
        ("node", self.backbone, settings.node_steps),
    ):
        if not steps:
            continue
        stage_name = ("typed graph decoder" if stage == "head" else
                      "conditional node flow" if getattr(model,"stochastic_in_eval",False) else "NodeField")
        stopper = EarlyStopping(settings.patience, settings.min_delta) if validation_batches is not None else None
        model.train()
        if stage == "head":
            self.head.requires_grad_(True)
        if stage == "node":
            self.head.eval()
            self.head.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
        stream = iter(batches())
        stopped = False
        with ExitStack() as resources, tqdm(range(steps), desc=f"Train {stage_name}", unit="step", disable=not verbose) as progress:
            learner = None
            if stage == "node" and feasibility_config is not None:
                from nodefield.training.feasibility_learning import InterleavedFeasibilityLearner
                learner = resources.enter_context(InterleavedFeasibilityLearner(
                    self, feasibility_config, validation_batches))
            for step in progress:
                try:
                    batch = next(stream)
                except StopIteration:
                    stream = iter(batches())
                    try:
                        batch = next(stream)
                    except StopIteration as exc:
                        raise ValueError("Training batch factory is empty") from exc
                refresh = {}
                if learner is not None and learner.due(step):
                    if verbose:
                        progress.set_description("Measure / learn feasibility")
                    refresh = learner.refresh(batch, verbose=verbose)
                    if verbose:
                        progress.set_description(f"Train {stage_name} + feasibility")
                    if step == feasibility_config.warmup_steps and stopper is not None:
                        stopper.stale_checks = 0
                optimizer.zero_grad(set_to_none=True)
                if learner is not None and learner.ready:
                    output = joint_training_loss(
                        self.backbone, self.head, batch, settings=settings,
                        context=self.context, head_transform=self.head_transform)
                    risk = learner.penalty(output.nodes, output.mask)
                    total = output.total + feasibility_config.weight * risk
                else:
                    total = self._stage_loss(stage, batch)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
                optimizer.step()
                row = {"stage": stage, "step": step + 1, "loss": float(total.detach().cpu())}
                if learner is not None:
                    row.update(refresh, feasibility_active=learner.ready,
                               feasibility_penalty=float(risk.detach().cpu()) if learner.ready else 0.,
                               imitation_loss=float(output.total.detach().cpu()) if learner.ready else row["loss"])
                history.append(row)
                check = stopper is not None and (
                    (step + 1) % settings.validation_interval == 0 or step + 1 == steps
                )
                if check:
                    if verbose:
                        from operator import length_hint
                        progress.set_description(f"Validate {stage_name}")

                        def visible_validation():
                            stream = iter(validation_batches())
                            with tqdm(stream, total=length_hint(stream) or None,
                                      desc="Validate: imitation loss", unit="batch",
                                      position=1, leave=False) as validation_progress:
                                yield from validation_progress
                        val = self._validation_loss(stage, visible_validation)
                    else:
                        val = self._validation_loss(stage, validation_batches)
                    if learner is not None:
                        row["validation_imitation_loss"] = val
                        row.update(learner.validate(verbose=verbose))
                        # Compare checkpoints with actual decoded graphs, not the evolving surrogate.
                        val += feasibility_config.weight * (
                            row["validation_feasibility_penalty"] + row["validation_condition_penalty"])
                    stopped = stopper.observe(model, val, step + 1) and step + 1 < steps
                    if learner is not None and step + 1 <= feasibility_config.warmup_steps:
                        stopped = False
                    row.update(validation_loss=val, best_validation_loss=stopper.best_loss,
                               best_step=stopper.best_step, stale_checks=stopper.stale_checks)
                    if verbose:
                        progress.set_description(f"Train {stage_name}" +
                            (" + feasibility" if learner is not None and learner.ready else ""))
                if verbose and (check or verbose > 1 or step % max(1, steps // 100) == 0 or step + 1 == steps):
                    status = {"loss": f"{row['loss']:.5f}"}
                    if learner is not None:
                        status["risk"] = f"{row['feasibility_penalty']:.4f}"
                        if check:
                            status["feasible"] = f"{row['validation_feasible']}/{row['validation_requests']}"
                    if stopper is not None and stopper.best_step is not None:
                        status.update(best_val=f"{stopper.best_loss:.5f}", wait=stopper.stale_checks)
                        if check:
                            status["val"] = f"{row['validation_loss']:.5f}"
                    progress.set_postfix(**status)
                if stopped:
                    break
        if stopper is not None:
            if settings.restore_best:
                stopper.restore(model)
            history[-1].update(best_step=stopper.best_step, best_validation_loss=stopper.best_loss,
                               stopped_early=stopped, restored_best=settings.restore_best)
            if verbose:
                action = "restored" if settings.restore_best else "selected"
                tqdm.write(f"{stage_name}: {action} best step {stopper.best_step}, "
                           f"validation loss {stopper.best_loss:.5f}"
                           + (" (early stop)" if stopped else ""))
    self.backbone.eval()
    self.head.eval()
    return history

