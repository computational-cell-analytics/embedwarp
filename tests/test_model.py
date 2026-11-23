import torch

from embedwarp.model import EmbedWarp2d, EmbedWarp3d, export_embedwarp, load_embedwarp
from embedwarp.geometry import apply_affine, get_affine_2d, get_affine_3d
from embedwarp.inference import warp_embedding_2d, warp_embedding_3d


def randomize_output_layer(model):
    torch.nn.init.normal_(model.proj_out.weight, std=0.1)


def test_untrained_model_resamples_the_embedding():
    model = EmbedWarp2d(in_channels=16, hidden_dim=16, num_blocks=1, num_frequencies=2).eval()
    embedding = torch.rand(2, 16, 8, 8)
    angles = torch.tensor([30.0, 200.0])
    with torch.no_grad():
        prediction = model(embedding, angles)
    assert torch.allclose(prediction, apply_affine(embedding, get_affine_2d(angles)), atol=1e-6)


def test_embedwarp_2d_with_scales_and_background():
    model = EmbedWarp2d(
        in_channels=16, hidden_dim=16, num_blocks=2, num_frequencies=2, mask_residual=True, condition_scale=True
    ).eval()
    randomize_output_layer(model)
    embedding, background = torch.rand(2, 16, 8, 8), torch.rand(2, 16, 8, 8)
    angles, scales = torch.tensor([30.0, 200.0]), torch.tensor([0.5, 1.5])
    prediction, mask = warp_embedding_2d(model, embedding, angles, scales, background=background)
    assert prediction.shape == embedding.shape
    assert mask.shape == (2, 1, 8, 8)
    assert torch.isfinite(prediction).all()
    # The residual is confined to the original view: outside, the embedding is resampled onto the background.
    resampled = apply_affine(embedding, get_affine_2d(angles, scales), background=background)
    inside, outside = (mask == 1).expand_as(prediction), (mask == 0).expand_as(prediction)
    assert outside.any()
    assert torch.allclose(prediction[outside], resampled[outside], atol=1e-5)
    assert not torch.allclose(prediction[inside], resampled[inside], atol=1e-5)


def test_embedwarp_3d():
    model = EmbedWarp3d(in_channels=16, hidden_dim=16, num_blocks=2, num_frequencies=2, mask_residual=True).eval()
    randomize_output_layer(model)
    embedding = torch.rand(1, 16, 4, 8, 8)
    angles = torch.tensor([[30.0, 10.0, 0.0]])
    prediction, mask = warp_embedding_3d(model, embedding, angles, view_shape=(4, 64, 64))
    assert prediction.shape == embedding.shape
    assert mask.shape == (1, 1, 4, 8, 8)
    assert torch.isfinite(prediction).all()


def test_embedwarp_3d_needs_the_affine():
    model = EmbedWarp3d(in_channels=16, hidden_dim=16, num_blocks=1, num_frequencies=2)
    embedding = torch.rand(1, 16, 4, 8, 8)
    angles = torch.zeros(1, 3)
    try:
        model(embedding, angles)
    except ValueError:
        pass
    else:
        raise AssertionError("EmbedWarp3d accepted a call without the affine.")
    assert model(embedding, angles, affine=get_affine_3d(angles, (4, 64, 64))).shape == embedding.shape


def test_checkpoint_round_trip(tmp_path):
    model = EmbedWarp2d(in_channels=16, hidden_dim=16, num_blocks=1, num_frequencies=2, condition_scale=True)
    randomize_output_layer(model)
    # The layout of a training checkpoint of a compiled model.
    checkpoint = {
        "init": {"model_class": "embedwarp.model.embedwarp.EmbedWarp2d", "model_kwargs": model.init_kwargs},
        "model_state": {f"_orig_mod.{key}": value for key, value in model.state_dict().items()},
        "optimizer_state": {},
    }
    torch.save(checkpoint, tmp_path / "best.pt")
    export_embedwarp(tmp_path / "best.pt", tmp_path / "export.pt")

    embedding, angles, scales = torch.rand(1, 16, 8, 8), torch.tensor([45.0]), torch.tensor([1.2])
    with torch.no_grad():
        expected = model.eval()(embedding, angles, scales=scales)
        for name in ("best.pt", "export.pt"):
            loaded = load_embedwarp(tmp_path / name)
            assert torch.equal(loaded(embedding, angles, scales=scales), expected)
    assert "optimizer_state" not in torch.load(tmp_path / "export.pt", weights_only=False)
