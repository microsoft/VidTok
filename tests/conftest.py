import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vidtok.modules import losses
from vidtok.modules.util import instantiate_from_config


class DummyLPIPS(torch.nn.Module):
    """Avoids downloading the pretrained LPIPS weights."""

    def forward(self, x, y):
        return x.new_zeros(x.shape[0], 1, 1, 1)


@pytest.fixture
def build_model(monkeypatch):
    """Build a tiny, randomly initialized VidTok model."""
    monkeypatch.setattr(losses, "LPIPS", DummyLPIPS)

    def build(version="", causal=True, loss_params=None, **model_params):
        params = dict(
            double_z=False, z_channels=5, in_channels=3, out_ch=3, ch=8, ch_mult=[1, 1, 1, 1],
            time_downsample_factor=4, num_res_blocks=1, norm_type="layernorm",
        )
        params.update(model_params)
        module = f"vidtok.modules.model_3dcausal{version}" if causal else "vidtok.modules.model_3dnoncausal"
        encoder, decoder = (
            ("EncoderCausal3DPadding", "DecoderCausal3DPadding") if causal else ("Encoder3D", "Decoder3D")
        )
        loss = dict(dims=3, disc_start=0, disc_type="2d", disc_num_layers=1, lecam_loss_weight=0.005)
        loss.update(loss_params or {})
        model = instantiate_from_config(
            dict(
                target=f"vidtok.models.autoencoder{version}.AutoencodingEngine",
                params=dict(
                    encoder_config=dict(target=f"{module}.{encoder}", params=params),
                    decoder_config=dict(target=f"{module}.{decoder}", params=params),
                    regularizer_config=dict(
                        target="vidtok.modules.regularizers.FSQRegularizer", params=dict(levels=[4] * 5)
                    ),
                    loss_config=dict(target="vidtok.modules.losses.GeneralLPIPSWithDiscriminator", params=loss),
                ),
            )
        )
        model.learning_rate = 1e-3
        return model

    return build
