import os
import sys
import torch
import torch.utils.data as data
import torch.nn.functional as F
import numpy as np
import trimesh
import random
from scipy.spatial.transform import Rotation as R
from pdb import set_trace

os.environ['PYOPENGL_PLATFORM'] = 'egl'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '../shape_assembly'))


class BreakingBad(data.Dataset):
    """Breaking Bad dataset loader compatible with dataloader_vnn_se3_ug output format."""

    def __init__(
            self,
            data_root_dir,
            data_fn,
            data_features=[],
            category='',
            num_points=1024,
            min_num_part=2,
            max_num_part=20,
            shuffle_parts=False,
            overfit=-1,
    ):
        # Store parameters
        self.category = category if category.lower() != 'all' else ''
        self.data_dir = data_root_dir
        self.num_points = num_points
        self.min_num_part = min_num_part
        self.max_num_part = max_num_part
        self.shuffle_parts = shuffle_parts
        self.data_features = data_features

        # Read data list
        self.data_list = self._read_data(data_fn)
        if overfit > 0:
            self.data_list = self.data_list[:overfit]

        print(f"Loaded {len(self.data_list)} Breaking Bad samples")

    def _read_data(self, data_fn):
        """Filter out invalid number of parts.

        Args:
            data_fn: str or list of str. File path(s) to read mesh lists from.
        """
        # Support both single file and multiple files
        if isinstance(data_fn, str):
            data_fn_list = [data_fn]
        else:
            data_fn_list = data_fn

        # Read from all data files
        mesh_list = []
        for fn in data_fn_list:
            with open(os.path.join(self.data_dir, fn), 'r') as f:
                lines = [line.strip() for line in f.readlines()]
                if self.category:
                    lines = [
                        line for line in lines
                        if self.category in line.split('/')
                    ]
                mesh_list.extend(lines)
        print(f"Number of self.max_num_part: {self.max_num_part}")
        data_list = []
        for mesh in mesh_list:
            mesh_dir = os.path.join(self.data_dir, mesh)
            if not os.path.isdir(mesh_dir):
                print(f'{mesh} does not exist')
                continue
            for frac in os.listdir(mesh_dir):
                # Take both fractures and modes for training
                if 'fractured' not in frac and 'mode' not in frac:
                    continue
                frac_path = os.path.join(mesh, frac)
                num_parts = len(os.listdir(os.path.join(self.data_dir, frac_path)))

                if self.min_num_part <= num_parts <= self.max_num_part:
                    data_list.append(frac_path)
        return data_list

    @staticmethod
    def _shuffle_pc(pc):
        """Shuffle point order. pc: [N, 3]"""
        order = np.arange(pc.shape[0])
        random.shuffle(order)
        pc = pc[order]
        return pc

    def _get_pcs(self, data_folder):
        """Read mesh and sample point cloud from a folder."""
        data_folder = os.path.join(self.data_dir, data_folder)
        mesh_files = os.listdir(data_folder)
        mesh_files.sort()

        if not self.min_num_part <= len(mesh_files) <= self.max_num_part:
            raise ValueError(f"Invalid number of parts: {len(mesh_files)}")

        # Shuffle part orders if needed
        if self.shuffle_parts:
            random.shuffle(mesh_files)

        # Read mesh and sample points
        meshes = [
            trimesh.load(os.path.join(data_folder, mesh_file))
            for mesh_file in mesh_files
        ]
        pcs = [
            trimesh.sample.sample_surface(mesh, self.num_points)[0]
            for mesh in meshes
        ]
        return np.stack(pcs, axis=0)  # [P, N, 3]

    def transform_pc_to_rot(self, pcs):
        """
        Apply random rotation and translation to point cloud.
        Compatible with dataloader_vnn_se3_ug format.

        Args:
            pcs: [N, 3] point cloud

        Returns:
            new_pcs: [N, 3] transformed point cloud
            pc_center: [1, 3] translation
            gt_rot: [6] 6D rotation representation
        """
        # Zero-centered with random offset
        pc_center = (pcs.max(axis=0, keepdims=True) + pcs.min(axis=0, keepdims=True)) / 2
        pc_center = pc_center[0] * np.random.uniform(-1, 1) * 2

        # Generate random rotation
        def bgs(d6s):
            bsz = d6s.shape[0]
            b1 = F.normalize(d6s[:, :, 0], p=2, dim=1)
            a2 = d6s[:, :, 1]
            b2 = F.normalize(a2 - torch.bmm(b1.view(bsz, 1, -1), a2.view(bsz, -1, 1)).view(bsz, 1) * b1, p=2, dim=1)
            b3 = torch.cross(b1, b2, dim=1)
            return torch.stack([b1, b2, b3], dim=1).permute(0, 2, 1)

        # Randomly sample rotation matrix
        gt_rot = torch.rand(1, 6).reshape(-1, 2, 3)
        rotmat = bgs(gt_rot.permute(0, 2, 1))
        gt_rot = gt_rot.reshape(6).numpy()

        # Apply rotation and translation: X' = R @ X + T
        new_pcs = (rotmat.reshape(3, 3) @ pcs.T).T
        new_pcs = new_pcs - pc_center

        return new_pcs, pc_center, gt_rot

    def load_data(self):
        """Compatibility method - not needed for Breaking Bad."""
        pass

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        """
        Get a data sample in the format compatible with dataloader_vnn_se3_ug.

        Returns:
            data_feats: dict with keys matching network_vnn_se3.py expectations
        """
        # Load point clouds from meshes
        pcs = self._get_pcs(self.data_list[index])  # [P, N, 3]
        num_parts = pcs.shape[0]

        # Process each part
        original_pcs = []  # For tgt_pc (ground truth)
        transformed_pcs = []  # For src_pc (input)
        translations = []
        rotations = []

        for i in range(num_parts):
            pc = pcs[i]  # [N, 3]

            # Store original GT first (keep assembled state!)
            original_pcs.append(pc.copy())  # Store original GT

            # Apply transformation directly on original pc (before recenter)
            # This way pc_center will have meaningful values
            new_pc, pc_center, gt_rot = self.transform_pc_to_rot(pc)

            # Shuffle points
            new_pc = self._shuffle_pc(new_pc)

            transformed_pcs.append(new_pc)
            translations.append(pc_center)
            rotations.append(gt_rot)

        # Stack all parts
        transformed_pcs = np.stack(transformed_pcs, axis=0).astype(np.float32)  # [P, N, 3]
        original_pcs = np.stack(original_pcs, axis=0).astype(np.float32)  # [P, N, 3]
        translations = np.stack(translations, axis=0).astype(np.float32)  # [P, 3]
        rotations = np.stack(rotations, axis=0).astype(np.float32)  # [P, 6]

        # Pad to max_num_part
        def pad_data(data, pad_shape):
            """Pad data to max_num_part."""
            padded = np.zeros(pad_shape, dtype=np.float32)
            padded[:data.shape[0]] = data
            return padded

        padded_transformed = pad_data(transformed_pcs, (self.max_num_part, self.num_points, 3))
        padded_original = pad_data(original_pcs, (self.max_num_part, self.num_points, 3))
        padded_trans = pad_data(translations, (self.max_num_part, 3))
        padded_rot = pad_data(rotations, (self.max_num_part, 6))

        # Create valid mask
        valids = np.zeros((self.max_num_part), dtype=np.float32)
        valids[:num_parts] = 1.

        # Build data_feats dict matching dataloader_vnn_se3_ug format
        data_feats = {}

        for feat in self.data_features:
            if feat == 'src_pc':
                # Input: transformed point clouds [P, N, 3]
                data_feats['src_pc'] = padded_transformed

            elif feat == 'tgt_pc':
                # Ground truth: original point clouds transposed to [P, 3, N]
                data_feats['tgt_pc'] = torch.tensor(padded_original).permute(0, 2, 1).float()

            elif feat == 'tgt_rot':
                # Ground truth rotation (6D representation)
                data_feats['tgt_rot'] = padded_rot

            elif feat == 'tgt_trans':
                # Ground truth translation [P, 1, 3]
                data_feats['tgt_trans'] = padded_trans.reshape(self.max_num_part, 1, 3)

            elif feat == 'part_valids':
                # Valid part mask
                data_feats['part_valids'] = valids

            elif feat == 'partA_symmetry_type':
                # Symmetry info (dummy for now)
                symmetry = np.array([0, 0, 0, 0, 1, 0])
                data_feats['partA_symmetry_type'] = symmetry

            elif feat == 'partB_symmetry_type':
                # Symmetry info (dummy for now)
                symmetry = np.array([0, 0, 0, 0, 1, 0])
                data_feats['partB_symmetry_type'] = symmetry

            elif feat == 'predicted_partB_position':
                data_feats['predicted_partB_position'] = np.array([0, 0, 0, 0]).astype(np.float32)

            elif feat == 'predicted_partB_rotation':
                data_feats['predicted_partB_rotation'] = np.array([0, 0, 0, 0, 0, 0]).astype(np.float32)

            elif feat == 'predicted_partA_position':
                data_feats['predicted_partA_position'] = np.array([0, 0, 0, 0]).astype(np.float32)

            elif feat == 'predicted_partA_rotation':
                data_feats['predicted_partA_rotation'] = np.array([0, 0, 0, 0, 0, 0]).astype(np.float32)

        return data_feats
