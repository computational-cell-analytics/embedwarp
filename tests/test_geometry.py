import torch

from embedwarp.geometry import (
    apply_affine, center_view, get_affine_2d, get_affine_3d, get_rotation_angle_3d, invert_affine, sample_view_2d,
    sample_view_3d, to_padded_frame_affine, valid_mask_3d, view_mask_2d,
)


def test_identity_transform_2d():
    image = torch.rand(2, 3, 16, 16)
    angles = torch.zeros(2)
    assert torch.allclose(apply_affine(image, get_affine_2d(angles)), image, atol=1e-5)
    assert view_mask_2d(angles, None, 16).eq(1).all()


def test_quarter_turn_2d():
    image = torch.rand(1, 1, 16, 16)
    rotated = apply_affine(image, get_affine_2d(torch.tensor([90.0])))
    assert any(torch.allclose(rotated, torch.rot90(image, k, dims=(2, 3)), atol=1e-4) for k in (1, 3))


def test_original_view_is_canvas_centre_2d():
    canvas = torch.rand(1, 1, 32, 32)
    view = sample_view_2d(canvas, torch.zeros(1), None, context_factor=2.0, view_size=16)
    assert torch.allclose(view, canvas[:, :, 8:24, 8:24], atol=1e-5)


def test_magnification_shrinks_the_valid_region_2d():
    angles = torch.zeros(1)
    zoomed_out = view_mask_2d(angles, torch.tensor([0.5]), 16)
    assert 0 < zoomed_out.sum() < 16 * 16
    assert view_mask_2d(angles, torch.tensor([2.0]), 16).eq(1).all()


def test_identity_transform_3d():
    view_shape = (8, 16, 16)
    canvas = torch.rand(1, 1, 12, 24, 24)
    affine = get_affine_3d(torch.zeros(1, 3), view_shape)
    view = center_view(canvas, view_shape)
    assert view.shape[2:] == view_shape
    assert torch.allclose(sample_view_3d(canvas, affine, view_shape), view, atol=1e-5)
    assert valid_mask_3d(affine, view_shape, canvas.shape[2:], (8, 4, 4)).eq(1).all()


def test_in_plane_rotation_is_rigid_for_anisotropic_views():
    # A quarter turn in plane permutes the voxels of a view with square slices, whatever its depth.
    volume = torch.rand(1, 1, 4, 16, 16)
    rotated = apply_affine(volume, get_affine_3d(torch.tensor([[90.0, 0.0, 0.0]]), (4, 16, 16)))
    assert any(torch.allclose(rotated, torch.rot90(volume, k, dims=(3, 4)), atol=1e-4) for k in (1, 3))


def test_rotation_is_rigid_for_images_that_are_not_square():
    image = torch.rand(1, 1, 8, 16)
    affine = get_affine_2d(torch.tensor([180.0]), view_shape=(8, 16))
    assert torch.allclose(apply_affine(image, affine), torch.rot90(image, 2, dims=(2, 3)), atol=1e-4)


def test_invert_affine_restores_the_view():
    labels = torch.zeros(1, 1, 32, 32)
    labels[:, :, 12:20, 10:22] = 1
    affine = get_affine_2d(torch.tensor([90.0]), torch.tensor([1.0]), view_shape=(32, 32))
    view = apply_affine(labels, affine, mode="nearest")
    assert not torch.equal(view, labels)
    assert torch.equal(apply_affine(view, invert_affine(affine), mode="nearest"), labels)


def test_rotation_angle_3d():
    angles = torch.tensor([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, -45.0, 0.0], [90.0, 90.0, 0.0]])
    assert torch.allclose(get_rotation_angle_3d(angles), torch.tensor([0.0, 30.0, 45.0, 120.0]), atol=1e-3)


def test_padded_frame_affine_rotates_about_the_data():
    image = torch.rand(1, 1, 8, 16)
    frame = torch.zeros(1, 1, 16, 16)
    frame[:, :, :8] = image
    affine = get_affine_2d(torch.tensor([180.0]), view_shape=(8, 16))
    rotated = apply_affine(frame, to_padded_frame_affine(affine, torch.tensor([1.0, 0.5])))
    assert torch.allclose(rotated[:, :, :8], torch.rot90(image, 2, dims=(2, 3)), atol=1e-4)


def test_padded_frame_affine_rotates_about_the_data_3d():
    volume = torch.rand(1, 1, 4, 16, 8)
    frame = torch.zeros(1, 1, 4, 16, 16)
    frame[..., :8] = volume
    affine = get_affine_3d(torch.tensor([[180.0, 0.0, 0.0]]), (4, 16, 8))
    rotated = apply_affine(frame, to_padded_frame_affine(affine, torch.tensor([0.5, 1.0, 1.0])))
    assert torch.allclose(rotated[..., :8], torch.rot90(volume, 2, dims=(3, 4)), atol=1e-4)


def test_padded_frame_affine_of_a_square_is_the_affine():
    affine = get_affine_2d(torch.tensor([30.0]), torch.tensor([1.5]))
    assert torch.allclose(to_padded_frame_affine(affine, torch.ones(2)), affine)
