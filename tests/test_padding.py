import pytest
import torch

VERSIONS = ["", "_v1_1"]


@torch.no_grad()
@pytest.mark.parametrize("tiling", [False, True])
@pytest.mark.parametrize("version", VERSIONS)
def test_output_has_input_length(build_model, version, tiling):
    model = build_model(version).eval()
    if tiling:
        model.enable_tiling(tile_sample_min_height=16, tile_sample_min_width=16)
    for num_frames in (1, 3, 16, 17, 18):
        x = torch.rand(1, 3, num_frames, 16, 32 if tiling else 16)
        z, reg_log = model.encode(x, return_reg_log=True)
        assert model(x)[1].shape == x.shape
        assert model.decode(z, num_frames=num_frames).shape == x.shape
        x_recon = model.decode(reg_log["indices"], decode_from_indices=True, num_frames=num_frames)
        assert x_recon.shape == x.shape


@torch.no_grad()
@pytest.mark.parametrize("version,expected", [("", 17), ("_v1_1", 20)])
def test_default_decode_is_unchanged(build_model, version, expected):
    model = build_model(version).eval()
    x = torch.rand(1, 3, 17, 16, 16)
    full = model.decode(model.encode(x))
    assert full.shape[2] == expected
    assert torch.equal(full[:, :, -17:], model(x)[1])


@torch.no_grad()
def test_noncausal_is_unchanged(build_model):
    model = build_model(causal=False).eval()
    x = torch.rand(1, 3, 16, 16, 16)
    z = model.encode(x)
    assert torch.equal(model.decode(z, num_frames=16), model.decode(z))
    assert model(x)[1].shape == x.shape
