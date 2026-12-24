from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

VERSIONS = ["", "_v1_1"]
# (spatial_ds, spatial_us, tempo_ds, tempo_us)
LAYOUTS = {
    "4x8x8": ([0, 1, 2], [1, 2, 3], [1, 2], [1, 2]),
    "4x4x4-nested": ([1, 2], [1, 2], [1, 2], [1, 2]),
    "4x1x1": ([], [], [1, 2], [1, 2]),
    "1x4x4": ([1, 2], [1, 2], [], []),
    "4x2x2-disjoint": ([0], [1], [1, 2], [2, 3]),
    "8x4x4": ([1, 2], [2, 3], [0, 1, 2], [1, 2, 3]),
    "2x8x8-last-level": ([0, 1, 2], [1, 2, 3], [3], [0]),
    "16x2x2": ([2], [1], [0, 1, 2, 3], [0, 1, 2, 3]),
}


def layout_params(layout):
    spatial_ds, spatial_us, tempo_ds, tempo_us = LAYOUTS[layout]
    return dict(
        spatial_ds=spatial_ds, spatial_us=spatial_us, tempo_ds=tempo_ds, tempo_us=tempo_us,
        time_downsample_factor=2 ** len(tempo_ds),
    )


@torch.no_grad()
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("version", VERSIONS)
def test_compression_ratio(build_model, version, layout):
    params = layout_params(layout)
    model = build_model(version, **params).eval()
    x = torch.rand(1, 3, 17, 16, 16)
    z, x_recon, _ = model(x)
    size = 16 // 2 ** len(params["spatial_ds"])
    assert z.shape[2:] == (16 // params["time_downsample_factor"] + 1, size, size)
    assert x_recon.shape == x.shape


@torch.no_grad()
@pytest.mark.parametrize("interpolation_mode", ["nearest", "trilinear"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_chunked_decoding_matches_full_decoding(build_model, layout, interpolation_mode):
    model = build_model("_v1_1", interpolation_mode=interpolation_mode, **layout_params(layout)).eval()
    # the temporal residual blocks are zero-initialized, so randomize them to test their caches
    for p in model.decoder.parameters():
        torch.nn.init.normal_(p, std=0.1)
    z = torch.randn(1, 5, 96 // model.encoder.time_downsample_factor + 1, 4, 4)
    full = model.decode(z)
    model.enable_tiling()
    chunked = model.decode(z)
    assert full.shape == chunked.shape
    assert full.std() > 0
    if interpolation_mode == "trilinear":
        # Trilinear upsampling is only approximate in the frames after the first chunk, so skip these.
        full, chunked = full[:, :, -16:], chunked[:, :, -16:]
    assert torch.allclose(full, chunked, atol=1e-4 * full.abs().max().item())


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "params,match",
    [
        (dict(tempo_ds=[2], tempo_us=[2]), "time_downsample_factor"),
        (dict(tempo_ds=[1, 2], tempo_us=[2]), "time_downsample_factor"),
        (dict(spatial_ds=[1, 2]), "same number of levels"),
        (dict(spatial_ds=[1, 4]), "unique levels"),
        (dict(tempo_ds=[1, 1]), "unique levels"),
    ],
)
def test_invalid_levels_raise(build_model, version, params, match):
    with pytest.raises(ValueError, match=match):
        build_model(version, **params)


CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("**/vidtok_*_causal_*.yaml"))


@torch.no_grad()
@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_config_matches_its_name(build_model, path):
    config = OmegaConf.to_container(OmegaConf.load(path).model.params.encoder_config.params)
    keys = ("spatial_ds", "spatial_us", "tempo_ds", "tempo_us", "time_downsample_factor", "interpolation_mode")
    params = {k: config[k] for k in keys if k in config}
    model = build_model("_v1_1" if "v1_1" in path.stem else "", ch_mult=[1] * len(config["ch_mult"]), **params)
    ratio = path.stem.split("causal_")[1].split("_")[0]
    t, s = int(ratio[0]), int(ratio[1:][: len(ratio) // 2])
    z = model.eval().encode(torch.rand(1, 3, 17, 32, 32))
    assert z.shape[2:] == (16 // t + 1, 32 // s, 32 // s)
