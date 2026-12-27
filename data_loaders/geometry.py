"""6D rotation conversions using the first two matrix rows.

Adapted from PyTorch3D's transforms/rotation_conversions.py:
https://github.com/facebookresearch/pytorch3d
Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
See ../utils/PYTORCH3D_LICENSE for the BSD license and disclaimer.
"""

import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert Zhou et al.'s 6D representation to a rotation matrix, using rows."""

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Return the first two matrix rows as Zhou et al.'s 6D rotation representation."""
    return matrix[..., :2, :].clone().reshape(*matrix.size()[:-2], 6)


def _sqrt_positive_part(x):
    """Returns torch.sqrt(torch.max(0, x))"""
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret

def matrix_to_quaternion(matrix):
    """Convert rotation matrices using the best-conditioned quaternion component."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}")
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = matrix.reshape(*matrix.shape[:-2], 9).unbind(-1)
    magnitudes = _sqrt_positive_part(torch.stack([
        1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
        1 - m00 + m11 - m22, 1 - m00 - m11 + m22,
    ], dim=-1))
    candidates = torch.stack([
        torch.stack([magnitudes[..., 0].square(), m21 - m12, m02 - m20, m10 - m01], dim=-1),
        torch.stack([m21 - m12, magnitudes[..., 1].square(), m10 + m01, m02 + m20], dim=-1),
        torch.stack([m02 - m20, m10 + m01, magnitudes[..., 2].square(), m12 + m21], dim=-1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, magnitudes[..., 3].square()], dim=-1),
    ], dim=-2) / (2 * magnitudes[..., :, None].clamp(min=0.1))
    index = magnitudes.argmax(dim=-1)[..., None, None].expand(*magnitudes.shape[:-1], 1, 4)
    quaternion = candidates.gather(-2, index).squeeze(-2)
    return torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)


def matrix_to_axis_angle(matrix):
    """Convert rotations given as rotation matrices to axis/angle."""
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))

def quaternion_to_axis_angle(quaternions):
    """Convert rotations given as quaternions to axis/angle."""
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
        torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    sin_half_angles_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    return quaternions[..., 1:] / sin_half_angles_over_angles
