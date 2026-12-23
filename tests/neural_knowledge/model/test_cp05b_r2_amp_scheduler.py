"""CP05B-R2: AMP GradScaler skip must not advance the LR scheduler.

Regression for the Kaggle warning ``Detected call of lr_scheduler.step()
before optimizer.step()`` (MobileNetV3-Small smoke fine-tuning): when the
scaler skips an optimizer step (inf/nan scaled grads), the scheduler must
not step either. Real ``torch.amp.GradScaler`` objects on CPU reproduce the
exact skip/backoff semantics; the disabled scaler covers the CPU path.
"""

from __future__ import annotations

import io
import warnings

import pytest

torch = pytest.importorskip("torch")

from src.neural_knowledge.model.training import _scaler_step, _warmup_cosine


def _setup(scaler):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    scheduler = _warmup_cosine(optimizer, total_steps=100, warmup_fraction=0.1)
    return model, optimizer, scheduler


def _backward(scaler, model, optimizer, *, inf_grads: bool = False):
    x = torch.randn(5, 4)
    y = torch.randint(0, 3, (5,))
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    if inf_grads:
        # Overflow shows up in the scaled grads themselves, i.e. before
        # unscale_() caches its inf/nan check for scaler.step().
        for param in model.parameters():
            param.grad = torch.full_like(param.grad, float("inf"))
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    return [p.detach().clone() for p in model.parameters()]


def _params_changed(before, model) -> bool:
    return any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_successful_update_advances_scheduler():
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    model, optimizer, scheduler = _setup(scaler)
    before = _backward(scaler, model, optimizer)
    epoch_before = scheduler.last_epoch
    stepped = _scaler_step(scaler, optimizer, scheduler)
    assert stepped is True
    assert scheduler.last_epoch == epoch_before + 1
    assert _params_changed(before, model)


def test_skipped_update_does_not_advance_scheduler_or_warn():
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    model, optimizer, scheduler = _setup(scaler)
    before = _backward(scaler, model, optimizer, inf_grads=True)
    scale_before = scaler.get_scale()
    epoch_before = scheduler.last_epoch
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stepped = _scaler_step(scaler, optimizer, scheduler)
    assert stepped is False
    assert scheduler.last_epoch == epoch_before  # scheduler untouched
    assert not _params_changed(before, model)  # optimizer step was skipped
    assert scaler.get_scale() < scale_before  # scaler backoff signals the skip
    assert not [w for w in caught if "lr_scheduler" in str(w.message)], [str(w.message) for w in caught]


def test_mixed_sequence_scheduler_count_matches_real_updates():
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    model, optimizer, scheduler = _setup(scaler)
    results = []
    for inf_grads in (False, True, False, True, False):
        _backward(scaler, model, optimizer, inf_grads=inf_grads)
        results.append(_scaler_step(scaler, optimizer, scheduler))
    assert results == [True, False, True, False, True]
    # LambdaLR starts at last_epoch=0; exactly three real updates happened.
    assert scheduler.last_epoch == 3


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_disabled_scaler_always_advances_scheduler_cpu_behaviour(device):
    # The CPU training path (and any disabled-scaler path) must be unchanged:
    # scale is constant, so every step is a real update and the scheduler
    # advances every batch.
    scaler = torch.amp.GradScaler(device, enabled=False)
    model, optimizer, scheduler = _setup(scaler)
    for _ in range(3):
        before = _backward(scaler, model, optimizer)
        assert _scaler_step(scaler, optimizer, scheduler) is True
        assert _params_changed(before, model)
    assert scheduler.last_epoch == 3


def test_scaler_state_round_trips_through_checkpoint():
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    model, optimizer, scheduler = _setup(scaler)
    _backward(scaler, model, optimizer, inf_grads=True)
    assert _scaler_step(scaler, optimizer, scheduler) is False  # scale halved once

    # Same save/restore format as training.py checkpoints (torch.save ->
    # weights_only load): scaler and scheduler state must both survive.
    buffer = io.BytesIO()
    torch.save(
        {
            "state": {
                "scaler": scaler.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
        },
        buffer,
    )
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)

    restored_scaler = torch.amp.GradScaler("cpu", enabled=True)
    restored_scaler.load_state_dict(saved["state"]["scaler"])
    assert restored_scaler.get_scale() == scaler.get_scale()
    assert restored_scaler.state_dict() == scaler.state_dict()

    _model2, optimizer2, scheduler2 = _setup(restored_scaler)
    scheduler2.load_state_dict(saved["state"]["scheduler"])
    assert scheduler2.last_epoch == scheduler.last_epoch
