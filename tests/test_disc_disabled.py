import lightning.pytorch as pl
import pytest
import torch


@pytest.mark.parametrize(
    "loss_params,enabled", [({"disc_weight": 0.0}, False), ({"disc_factor": 0.0}, False), ({}, True)]
)
def test_discriminator_is_skipped_when_disabled(build_model, tmp_path, loss_params, enabled):
    model = build_model(loss_params=loss_params)
    calls = []
    model.loss.discriminator.register_forward_hook(lambda *args: calls.append(1))
    disc_before = [p.detach().clone() for p in model.get_discriminator_params()]
    ae_before = [p.detach().clone() for p in model.get_autoencoder_params()]

    data = [{"jpg": torch.rand(3, 5, 16, 16) * 2 - 1} for _ in range(2)]
    loader = torch.utils.data.DataLoader(data, batch_size=1)
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=1, num_sanity_val_steps=0, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, default_root_dir=tmp_path,
    )
    trainer.fit(model, loader, loader)

    # disc_start, annealing and checkpointing rely on both optimizers being counted
    assert trainer.global_step == 4
    assert bool(calls) == enabled
    changed = lambda before, after: any(not torch.equal(a, b) for a, b in zip(before, after))
    assert changed(disc_before, model.get_discriminator_params()) == enabled
    assert changed(ae_before, model.get_autoencoder_params())
