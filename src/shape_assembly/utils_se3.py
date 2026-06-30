# """
# Transformation functions. Adopted from:
# - https://github.com/hyperplane-lab/Generative-3D-Part-Assembly
# - https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms
# """
#
# # Copyright (c) 2018-present, Facebook, Inc.
# # All rights reserved.
# #
# # This source code is licensed under the license found in the
# # LICENSE file in the root directory of this source tree.
# #
#
# import numpy as np
# from scipy.spatial.transform import Rotation as R
#
# import torch
# import torch.nn.functional as F
#
# from pytorch3d.transforms import quaternion_invert, quaternion_apply, \
#     quaternion_raw_multiply
# from pytorch3d.transforms import random_quaternions as _random_quaternions
# from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix, \
#     axis_angle_to_quaternion, axis_angle_to_matrix
# from pytorch3d.transforms import quaternion_multiply
# from pytorch3d.transforms import rotation_6d_to_matrix as rot6d_to_matrix
# # from .rotation import Rotation3D
#
# # PyTorch-backed implementations
# # quaternion-based transformations
#
#
# def random_quaternions(shape):
#     """
#     Generate random quaternions representing rotations,
#         i.e. versors with nonnegative real part.
#
#     This extends PyTorch3D's implementation with arbitrary shape.
#
#     Args:
#         shape: [N1, N2, ...]
#
#     Returns:
#         Quaternions as tensor of shape (N1, N2, ..., 4).
#     """
#     assert isinstance(shape, (int, list, tuple))
#     if isinstance(shape, int):
#         shape = [shape]
#     else:
#         shape = list(shape)
#     num_quat = np.prod(shape)
#     quat = _random_quaternions(num_quat)
#     return quat.view(shape + [4])
#
#
# def qmul(q, r):
#     """
#     Multiply quaternion(s) q with quaternion(s) r.
#     Expects two equally-sized tensors of shape (*, 4), where * denotes any
#         number of dimensions.
#     Returns q*r as a tensor of shape (*, 4).
#     """
#     return quaternion_raw_multiply(q, r)
#
#
# def qrmat(q):
#     """
#     Convert quaternion(s) q to rotation matrix(s).
#     Expects a tensor of shape (*, 4), where * denotes any number of dimensions.
#     Returns a tensor of shape (*, 3, 3).
#     """
#     assert q.shape[-1] == 4
#     return quaternion_to_matrix(q)
#
#
# def qrot(q, v):
#     """
#     Rotate vector(s) v about the rotation described by quaternion(s) q.
#     Expects a tensor of shape (*, 4) for q and a tensor of shape (*, 3) for v,
#         where * denotes any number of dimensions.
#     Returns a tensor of shape (*, 3).
#     """
#     # repeat to e.g. apply the same quat for all points in a point cloud
#     # [4] --> [N, 4], [B, 4] --> [B, N, 4], [B, P, 4] --> [B, P, N, 4]
#     if len(q.shape) == len(v.shape) - 1:
#         q = q.unsqueeze(-2).repeat_interleave(v.shape[-2], dim=-2)
#     assert q.shape[:-1] == v.shape[:-1]
#     return quaternion_apply(q, v)
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R


import torch
import torch.nn.functional as F

# Compatible with pytorch3d==0.3.0
from pytorch3d.transforms import (
    quaternion_invert,
    quaternion_apply,
    quaternion_multiply,
    random_quaternions as _random_quaternions,
    matrix_to_quaternion,
    quaternion_to_matrix,
    axis_angle_to_matrix,
)
from pytorch3d.transforms.rotation_conversions import rotation_6d_to_matrix as rot6d_to_matrix
import pdb
# Fallback for axis_angle_to_quaternion (not in 0.3.0)
def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Convert axis-angle rotation to quaternion.
    axis_angle: (..., 3)
    returns: (..., 4) quaternion (w, x, y, z)
    """
    angle = torch.norm(axis_angle, dim=-1, keepdim=True).clamp(min=1e-8)
    axis = axis_angle / angle
    half = angle * 0.5
    sin_h = torch.sin(half)
    cos_h = torch.cos(half)
    return torch.cat([cos_h, sin_h * axis], dim=-1)

# PyTorch-backed implementations

def random_quaternions(shape):
    assert isinstance(shape, (int, list, tuple))
    if isinstance(shape, int): shape = [shape]
    else: shape = list(shape)
    num = int(np.prod(shape))
    quat = _random_quaternions(num)
    return quat.view(shape + [4])

# quaternion-based transformations

def qmul(q, r):
    """Multiply quaternion(s) q * r"""
    return quaternion_multiply(q, r)

def qrmat(q):
    assert q.shape[-1] == 4
    return quaternion_to_matrix(q)

def qrot(q, v):
    if len(q.shape) == len(v.shape) - 1:
        q = q.unsqueeze(-2).repeat_interleave(v.shape[-2], dim=-2)
    assert q.shape[:-1] == v.shape[:-1]
    return quaternion_apply(q, v)

def qtransform(t, q, v):
    """
    Rotate vector(s) v about the rotation described by quaternion(s) q,
        and then translate it by the translation described by t.
    Expects a tensor of shape (*, 3) for t, a tensor of shape (*, 4) for q and
        a tensor of shape (*, 3) for v, where * denotes any dimensions.
    Returns a tensor of shape (*, 3).
    """
    assert t.shape[-1] == 3

    # repeat to e.g. apply the same trans for all points in a point cloud
    # [3] --> [N, 3], [B, 3] --> [B, N, 3], [B, P, 3] --> [B, P, N, 3]
    if len(t.shape) == len(v.shape) - 1:
        t = t.unsqueeze(-2).repeat_interleave(v.shape[-2], dim=-2)

    assert t.shape == v.shape

    qv = qrot(q, v)
    tqv = qv + t
    return tqv


def qtransform_invert(t, q, tqv):
    """Reverse transformation of (t, q)"""
    assert t.shape[-1] == 3
    if len(t.shape) == len(tqv.shape) - 1:
        t = t.unsqueeze(-2).repeat_interleave(tqv.shape[-2], dim=-2)

    assert t.shape == tqv.shape

    qv = tqv - t
    q_inv = quaternion_invert(q)
    v = qrot(q_inv, qv)
    return v


# rmat-based transformations


def random_rotation_matrixs(shape):
    """
    Generate random rotation matrixs representing rotations.

    We apply quat2rmat on random quaternions.

    Args:
        shape: [N1, N2, ...]

    Returns:
        Rotation matrixs as tensor of shape (N1, N2, ..., 3, 3).
    """
    quat = random_quaternions(shape)
    return quaternion_to_matrix(quat)


def rmatq(r):
    """
    Convert quaternion(s) q to rotation matrix(s).
    Expects a tensor of shape (*, 4), where * denotes any number of dimensions.
    Returns a tensor of shape (*, 3, 3).
    """
    assert r.shape[-1] == r.shape[-2] == 3
    return matrix_to_quaternion(r)


def rmat_rot(r, v):
    """
    Rotate vector(s) v about the rotation described by rmat(s) r.
    Expects a tensor of shape (*, 3, 3) for r and a tensor of
        shape (*, 3) for v, where * denotes any number of dimensions.
    Returns a tensor of shape (*, 3).
    """
    assert r.shape[-1] == r.shape[-2] == 3
    assert v.shape[-1] == 3

    # repeat to e.g. apply the same quat for all points in a point cloud
    if len(r.shape) == len(v.shape):
        r = r.unsqueeze(-3).repeat_interleave(v.shape[-2], dim=-3)
    assert r.shape[:-2] == v.shape[:-1]

    rv = (r @ v.unsqueeze(-1)).squeeze(-1)
    return rv


def rmat_transform(t, r, v):
    """
    Rotate vector(s) v about the rotation described by rmat(s) r,
        and then translate it by the translation described by t.
    Expects a tensor of shape (*, 3) for t, a tensor of shape (*, 3, 3) for q
        and a tensor of shape (*, 3) for v, where * denotes any dimensions.
    Returns a tensor of shape (*, 3).
    """

    assert t.shape[-1] == 3

    # repeat to e.g. apply the same trans for all points in a point cloud
    if len(t.shape) == len(v.shape) - 1:
        t = t.unsqueeze(-2).repeat_interleave(v.shape[-2], dim=-2)

    assert t.shape == v.shape

    rv = rmat_rot(r, v)
    trv = rv + t
    return trv


# wrapper on arbitrary 3D rotation format


def rot_pc(rot, pc, rot_type=None):
    """Rotate the 3D point cloud.

    If `rot_type` is specified, `rot` is torch.Tensor. Otherwise, it is a
        Rotation object and the type will be inferred from it.

    Args:
        rot (Rotation3D or torch.Tensor): quat and rmat are supported now.
    """
    if rot_type is None:
        assert isinstance(rot, Rotation3D)
        r = rot.rot
        rot_type = rot.rot_type
    else:
        assert isinstance(rot, torch.Tensor)
        r = rot
    if rot_type == 'quat':
        return qrot(r, pc)
    elif rot_type == 'rmat':
        return rmat_rot(r, pc)
    else:
        raise NotImplementedError(f'{rot.rot_type} is not supported')


def transform_pc(trans, rot, pc, rot_type=None):
    """Rotate and translate the 3D point cloud.

    If `rot_type` is specified, `rot` is torch.Tensor. Otherwise, it is a
        Rotation object and the type will be inferred from it.

    Args:
        rot (Rotation3D or torch.Tensor): quat and rmat are supported now.
    """

    if rot_type is None:
        assert isinstance(rot, Rotation3D)
        r = rot.rot
        rot_type = rot.rot_type
    else:
        assert isinstance(rot, torch.Tensor)
        r = rot
    if rot_type == 'quat':
        return qtransform(trans, r, pc)
    elif rot_type == 'rmat':
        return rmat_transform(trans, r, pc)
    else:
        raise NotImplementedError(f'{rot_type} is not supported')


# Numpy-backed implementations


def qrot_np(q, v):
    q = torch.from_numpy(q).contiguous()
    v = torch.from_numpy(v).contiguous()
    return qrot(q, v).numpy()


def qtransform_np(t, q, v):
    t = torch.from_numpy(t).contiguous()
    q = torch.from_numpy(q).contiguous()
    v = torch.from_numpy(v).contiguous()
    return qtransform(t, q, v).numpy()


def rmat_rot_np(r, v):
    r = torch.from_numpy(r).contiguous()
    v = torch.from_numpy(v).contiguous()
    return rmat_rot(r, v).numpy()


def rmat_transform_np(t, r, v):
    t = torch.from_numpy(t).contiguous()
    r = torch.from_numpy(r).contiguous()
    v = torch.from_numpy(v).contiguous()
    return rmat_transform(t, r, v).numpy()


def quaternion_to_rmat(quat):
    """quat: [4], (w, i, j, k)"""
    rmat = R.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    return rmat


def trans_rmat_to_pmat(trans, rmat):
    """Convert translation and rotation matrix to homogeneout matrix."""
    pose_mat = np.eye(4)
    pose_mat[:3, :3] = rmat
    pose_mat[:3, -1] = trans
    return pose_mat


def trans_quat_to_pmat(trans, quat):
    """Convert translation and quaternion to homogeneous matrix."""
    # trans: [3]; quat: [4], (w, i, j, k)
    rmat = quaternion_to_rmat(quat)
    pose_mat = trans_rmat_to_pmat(trans, rmat)
    return pose_mat

def _valid_mean(loss_per_part, valids=None):
    """Average loss values according to the valid parts.

    Args:
        loss_per_part: [B, P]
        valids: [B, P], 1 for input parts, 0 for padded parts

    Returns:
        [B], loss per data in the batch, averaged over valid parts
    """

    if valids == None:
        loss_per_data = (loss_per_part).mean(1)
        return loss_per_data

    else:
        valids = valids.float().detach()
        loss_per_data = (loss_per_part * valids).sum(1) / valids.sum(1)
        return loss_per_data

def bgs(d6s):
    bsz = d6s.shape[0]
    b1 = F.normalize(d6s[:, :, 0], p=2, dim=1)
    a2 = d6s[:, :, 1]
    b2 = F.normalize(a2 - torch.bmm(b1.view(bsz, 1, -1), a2.view(bsz, -1, 1)).view(bsz, 1) * b1, p=2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=1).permute(0, 2, 1)

def get_6d_rot_loss_symmetry(gt_6d, pred_6d, symmetry, device, tbt=False):
    if tbt:
        batch_size = gt_6d.shape[0]

        # pred_Rs = bgs(pred_6d.reshape(-1, 2, 3).permute(0, 2, 1)).reshape(-1, 2, 3, 3)
        gt_Rs = bgs(gt_6d.reshape(-1, 2, 3).permute(0, 2, 1))# .reshape(-1, 2, 3, 3)


        # pdb.set_trace()
        R1 = (pred_6d / torch.pow(torch.det(pred_6d), 1 / 3).view(-1, 1, 1)).view(-1, 3, 3)
        R2 = (gt_Rs / torch.pow(torch.det(gt_Rs), 1 / 3).view(-1, 1, 1)).view(-1, 3, 3)

        # cos_theta = torch.zeros(batch_size)
        z = torch.tensor([0.0, 0.0, 1.0], device=device).unsqueeze(0).repeat(batch_size, 1)
        cos_theta = torch.zeros(batch_size)
        for i in range(batch_size):
            # for every data in batch_size
            symmetry_i = symmetry[i]

            # if the data is z-axis symmetric
            if symmetry_i[4].item() == 1:
                # cosidering symmetry when rotating around z-axis
                z1 = torch.matmul(R1[i], z[i])
                z2 = torch.matmul(R2[i], z[i])
                cos_theta[i] = torch.dot(z1, z2) / (torch.norm(z1) * torch.norm(z2))
            else:
                R = torch.matmul(R1[i], R2[i].transpose(1, 0))
                cos_theta[i] = (torch.trace(R) - 1) / 2

        theta = torch.acos(torch.clamp(cos_theta, -1.0 + 1e-6, 1.0 - 1e-6)) * 180 / np.pi
        return theta

    else:
        batch_size = gt_6d.shape[0]

        # pred_Rs = bgs(pred_6d.reshape(-1, 2, 3).permute(0, 2, 1)).reshape(-1, 2, 3, 3)
        gt_Rs = bgs(gt_6d.reshape(-1, 2, 3).permute(0, 2, 1)).reshape(-1, 2, 3, 3)



        R1 = (pred_6d / torch.pow(torch.det(pred_6d), 1 / 3).view(-1, 2, 1, 1)).view(-1, 3, 3)
        R2 = (gt_Rs / torch.pow(torch.det(gt_Rs), 1 / 3).view(-1, 2, 1, 1)).view(-1, 3, 3)

        # cos_theta = torch.zeros(batch_size)
        z = torch.tensor([0.0, 0.0, 1.0], device=device).unsqueeze(0).repeat(batch_size, 1)
        cos_theta = torch.zeros(batch_size)
        for i in range(batch_size):
            # for every data in batch_size
            symmetry_i = symmetry[i]

            # if the data is z-axis symmetric
            if symmetry_i[4].item() == 1:
                # cosidering symmetry when rotating around z-axis
                z1 = torch.matmul(R1[i], z[i])
                z2 = torch.matmul(R2[i], z[i])
                cos_theta[i] = torch.dot(z1, z2) / (torch.norm(z1) * torch.norm(z2))
            else:
                R = torch.matmul(R1[i], R2[i].transpose(1, 0))
                cos_theta[i] = (torch.trace(R) - 1) / 2

        theta = torch.acos(torch.clamp(cos_theta, -1.0 + 1e-6, 1.0 - 1e-6)) * 180 / np.pi
        return theta


EPS = 1e-6


@torch.no_grad()
def _is_normalized(mat, dim=-1):
    """
    Check if one dim of a matrix is normalized.
    """
    norm = torch.norm(mat, p=2, dim=dim)
    return (norm - 1.).abs().max() < EPS


@torch.no_grad()
def _is_orthogonal(mat):
    """
    Check if a matrix (..., 3, 3) is orthogonal.
    """
    mat = mat.view(-1, 3, 3)
    iden = torch.eye(3).unsqueeze(0).repeat(mat.shape[0], 1, 1).type_as(mat)
    mat = torch.bmm(mat, mat.transpose(1, 2))
    return (mat - iden).abs().max() < EPS


def qeuler(q, order, epsilon=0, to_degree=False):
    """
    Convert quaternion(s) q to Euler angles.
    Expects a tensor of shape (*, 4), where * denotes any number of dimensions.
    Returns a tensor of shape (*, 3).
    """
    assert q.shape[-1] == 4

    original_shape = list(q.shape)
    original_shape[-1] = 3
    q = q.view(-1, 4)

    q0 = q[:, 0]
    q1 = q[:, 1]
    q2 = q[:, 2]
    q3 = q[:, 3]

    if order == 'xyz':
        x = torch.atan2(2 * (q0 * q1 - q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
        y = torch.asin(
            torch.clamp(2 * (q1 * q3 + q0 * q2), -1 + epsilon, 1 - epsilon))
        z = torch.atan2(2 * (q0 * q3 - q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3))
    elif order == 'yzx':
        x = torch.atan2(2 * (q0 * q1 - q2 * q3), 1 - 2 * (q1 * q1 + q3 * q3))
        y = torch.atan2(2 * (q0 * q2 - q1 * q3), 1 - 2 * (q2 * q2 + q3 * q3))
        z = torch.asin(
            torch.clamp(2 * (q1 * q2 + q0 * q3), -1 + epsilon, 1 - epsilon))
    elif order == 'zxy':
        x = torch.asin(
            torch.clamp(2 * (q0 * q1 + q2 * q3), -1 + epsilon, 1 - epsilon))
        y = torch.atan2(2 * (q0 * q2 - q1 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
        z = torch.atan2(2 * (q0 * q3 - q1 * q2), 1 - 2 * (q1 * q1 + q3 * q3))
    elif order == 'xzy':
        x = torch.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q3 * q3))
        y = torch.atan2(2 * (q0 * q2 + q1 * q3), 1 - 2 * (q2 * q2 + q3 * q3))
        z = torch.asin(
            torch.clamp(2 * (q0 * q3 - q1 * q2), -1 + epsilon, 1 - epsilon))
    elif order == 'yxz':
        x = torch.asin(
            torch.clamp(2 * (q0 * q1 - q2 * q3), -1 + epsilon, 1 - epsilon))
        y = torch.atan2(2 * (q1 * q3 + q0 * q2), 1 - 2 * (q1 * q1 + q2 * q2))
        z = torch.atan2(2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3))
    elif order == 'zyx':
        x = torch.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
        y = torch.asin(
            torch.clamp(2 * (q0 * q2 - q1 * q3), -1 + epsilon, 1 - epsilon))
        z = torch.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3))
    else:
        raise

    euler = torch.stack((x, y, z), dim=1).view(original_shape)
    if to_degree:
        euler = euler * 180. / np.pi
    return euler


class Rotation3D:
    """Class for different 3D rotation representations, all util functions,
    model input-output will adopt this as the general interface.

    Supports common properties of torch.Tensor, e.g. shape, device, dtype.
    Also support indexing and slicing which are done to torch.Tensor.

    Currently, we support three rotation representations:
    - quaternion: (..., 4), real part first, unit quaternion
    - rotation matrix: (..., 3, 3), the input `rot` can be either rmat or 6D
        For 6D, it could be either (..., 6) or (..., 2, 3)
        Note that, we will convert it to 3x3 matrix in the constructor
    - axis-angle: (..., 3)
    - euler angles: this is NOT supported as a representation, but we can
        convert from supported representations to euler angles
    """

    ROT_TYPE = ['quat', 'rmat', 'axis']
    ROT_NAME = {
        'quat': 'quaternion',
        'rmat': 'matrix',
        'axis': 'axis_angle',
    }

    def __init__(self, rot, rot_type='quat'):
        self._rot = rot
        self._rot_type = rot_type

        self._check_valid()

    def _process_zero_quat(self):
        """Convert zero-norm quat to (1, 0, 0, 0)."""
        with torch.no_grad():
            norms = torch.norm(self._rot, p=2, dim=-1, keepdim=True)
            new_rot = torch.zeros_like(self._rot)
            new_rot[..., 0] = 1.  # zero quat
            valid_mask = (norms.abs() > 0.5).repeat_interleave(4, dim=-1)
        self._rot = torch.where(valid_mask, self._rot, new_rot)

    def _normalize_quat(self):
        """Normalize quaternion."""
        self._rot = F.normalize(self._rot, p=2, dim=-1)

    def _check_valid(self):
        """Check the shape of rotation."""
        assert self._rot_type in self.ROT_TYPE, \
            f'rotation {self._rot_type} is not supported'
        # if isinstance(self._rot, map):
        #     return
        assert isinstance(self._rot, torch.Tensor), 'rotation must be a tensor'
        # let's always make rotation in float32
        # otherwise quat won't be unit, and rmat won't be orthogonal
        self._rot = self._rot.float()
        if self._rot_type == 'quat':
            assert self._rot.shape[-1] == 4, 'wrong quaternion shape'
            # quat with norm == 0 are padded, make them (1, 0, 0, 0)
            # because (0, 0, 0, 0) convert to rmat will cause PyTorch bugs
            self._process_zero_quat()
            # too expensive to check
            # self._normalize_quat()
            # assert _is_normalized(self._rot, dim=-1), 'quaternion is not unit'
        elif self._rot_type == 'rmat':
            if self._rot.shape[-1] == 3:
                if self._rot.shape[-2] == 3:  # 3x3 matrix
                    # assert _is_orthogonal(self._rot)
                    pass  # too expensive to check
                elif self._rot.shape[-2] == 2:  # 6D representation
                    # (2, 3): (b1, b2), rot6d_to_matrix will calculate b3
                    # and stack them vertically
                    self._rot = rot6d_to_matrix(self._rot.flatten(-2, -1))
                else:
                    raise ValueError('wrong rotation matrix shape')
            elif self._rot.shape[-1] == 6:  # 6D representation
                # this indeed doing `rmat = torch.stack((b1, b2, b3), dim=-2)`
                self._rot = rot6d_to_matrix(self._rot)
            else:
                raise NotImplementedError('wrong rotation matrix shape')
        else:  # axis-angle
            assert self._rot.shape[-1] == 3

    def apply_rotation(self, rot):
        """Apply `rot` to the current rotation, left multiply."""
        assert rot.rot_type in ['quat', 'rmat']
        rot = rot.convert(self._rot_type)
        if self._rot_type == 'quat':
            new_rot = quaternion_multiply(rot.rot, self._rot)
        else:
            new_rot = rot.rot @ self._rot
        return self.__class__(new_rot, self._rot_type)

    def convert(self, rot_type):
        """Convert to a different rotation type."""
        assert rot_type in self.ROT_TYPE, f'unknown target rotation {rot_type}'
        src_type = self.ROT_NAME[self._rot_type]
        dst_type = self.ROT_NAME[rot_type]
        if src_type == dst_type:
            return self.clone()
        new_rot = eval(f'{src_type}_to_{dst_type}')(self._rot)
        return self.__class__(new_rot, rot_type)

    def to_quat(self):
        """Convert to quaternion and return the tensor."""
        return self.convert('quat').rot

    def to_rmat(self):
        """Convert to rotation matrix and return the tensor."""
        return self.convert('rmat').rot

    def to_axis_angle(self):
        """Convert to axis angle and return the tensor."""
        return self.convert('axis').rot

    def to_euler(self, order='zyx', to_degree=True):
        """Compute to euler angles and return the tensor."""
        quat = self.convert('quat')
        return qeuler(quat._rot, order=order, to_degree=to_degree)

    @property
    def rot(self):
        return self._rot

    @rot.setter
    def rot(self, rot):
        self._rot = rot
        self._check_valid()

    @property
    def rot_type(self):
        return self._rot_type

    @rot_type.setter
    def rot_type(self, rot_type):
        raise NotImplementedError(
            'please use convert() for rotation type conversion')

    @property
    def shape(self):
        return self._rot.shape

    def reshape(self, *shape):
        return self.__class__(self._rot.reshape(*shape), self._rot_type)

    def view(self, *shape):
        return self.__class__(self._rot.view(*shape), self._rot_type)

    def squeeze(self, dim=None):
        return self.__class__(self._rot.squeeze(dim), self._rot_type)

    def unsqueeze(self, dim=None):
        return self.__class__(self._rot.unsqueeze(dim), self._rot_type)

    def flatten(self, *args, **kwargs):
        return self.__class__(
            self._rot.flatten(*args, **kwargs), self._rot_type)

    def unflatten(self, *args, **kwargs):
        return self.__class__(
            self._rot.unflatten(*args, **kwargs), self._rot_type)

    def transpose(self, *args, **kwargs):
        return self.__class__(
            self._rot.transpose(*args, **kwargs), self._rot_type)

    def permute(self, *args, **kwargs):
        return self.__class__(
            self._rot.permute(*args, **kwargs), self._rot_type)

    def contiguous(self):
        return self.__class__(self._rot.contiguous(), self._rot_type)

    @staticmethod
    def cat(rot_lst, dim=0):
        """Concat a list a Rotation3D object."""
        assert isinstance(rot_lst, (list, tuple))
        assert all([isinstance(rot, Rotation3D) for rot in rot_lst])
        rot_type = rot_lst[0].rot_type
        assert all([rot.rot_type == rot_type for rot in rot_lst])
        rot_lst = [rot.rot for rot in rot_lst]
        return Rotation3D(torch.cat(rot_lst, dim=dim), rot_type)

    @staticmethod
    def stack(rot_lst, dim=0):
        """Stack a list of Rotation3D object."""
        assert isinstance(rot_lst, (list, tuple))
        assert all([isinstance(rot, Rotation3D) for rot in rot_lst])
        rot_type = rot_lst[0].rot_type
        assert all([rot.rot_type == rot_type for rot in rot_lst])
        rot_lst = [rot.rot for rot in rot_lst]
        return Rotation3D(torch.stack(rot_lst, dim=dim), rot_type)

    def __getitem__(self, key):
        return self.__class__(self._rot[key], self._rot_type)

    def __len__(self):
        return self._rot.shape[0]

    @property
    def device(self):
        return self._rot.device

    def to(self, device):
        return self.__class__(self._rot.to(device), self._rot_type)

    def cuda(self, device=None):
        return self.__class__(self._rot.cuda(device), self._rot_type)

    @property
    def dtype(self):
        return self._rot.dtype

    def type(self, dtype):
        return self.__class__(self._rot.type(dtype), self._rot_type)

    def type_as(self, other):
        return self.__class__(self._rot.type_as(other), self._rot_type)

    def detach(self):
        return self.__class__(self._rot.detach(), self._rot_type)

    def clone(self):
        return self.__class__(self._rot.clone(), self._rot_type)