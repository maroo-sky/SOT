import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np


import os
import sys
import copy
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '../../../'))

from src.shape_assembly.models.encoder.reti_vn_dgcnn import SOT_Encoder
from src.shape_assembly.models.regressor import Ori_Regressor_ours, VN_Regressor_ours, Discriminator

import utils
import utils_se3

# ToDo: 따로 설치 필요함.
from pointnet2_ops.pointnet2_utils import furthest_point_sample
from pdb import set_trace

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
from src.shape_assembly.models.ChamferDistancePytorch.chamfer3D import dist_chamfer_3D

def bgs(d6s):
    bsz = d6s.shape[0]
    b1 = F.normalize(d6s[:, :, 0], p=2, dim=1)
    a2 = d6s[:, :, 1]
    b2 = F.normalize(a2 - torch.bmm(b1.view(bsz, 1, -1), a2.view(bsz, -1, 1)).view(bsz, 1) * b1, p=2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=1).permute(0, 2, 1)

def debug_vis_input(batch_data, cfg, pred_data, iter_counts=None):
    length = len(batch_data['tgt_pc'])
    for i in range(length):
   # for i in range(cfg.exp.batch_size):
       save_dir = cfg.exp.vis_dir
       vis_dir = os.path.join(save_dir, cfg.data.dataset, 'se_sot_input')
       if not os.path.exists((vis_dir)):
           os.mkdir(vis_dir)

       src_pc = batch_data['src_pc'][i].transpose(-1, -2)
       src_a, src_b = src_pc[0], src_pc[1]
       total_pc = np.array(torch.cat([src_a, src_b], dim=1).detach().cpu())

       num_points = src_a.shape[1]
       color_mask_src = ['r'] * num_points
       color_mask_tgt = ['g'] * num_points
       total_color = color_mask_src + color_mask_tgt

       fig = plt.figure()
       ax = fig.add_subplot(projection='3d')
       ax.scatter3D(list(total_pc[0]), list(total_pc[1]), list(total_pc[2]), c=total_color, s=10, alpha=1)
       ax.axis('scaled')
       ax.set_zlabel('Z', fontdict={'size': 20, 'color': 'red'})
       ax.set_ylabel('Y', fontdict={'size': 20, 'color': 'red'})
       ax.set_xlabel('X', fontdict={'size': 20, 'color': 'red'})

       fig.savefig(os.path.join(vis_dir, f"batch_{str(iter_counts+i).zfill(4)}_input"))
       # fig.savefig(os.path.join(vis_dir, 'batch_{}_{}_output'.format(iter_counts,i)))
       plt.close(fig)

def debug_vis_output(batch_data, cfg, pred_data, iter_counts=None):
    length = len(batch_data['tgt_pc'])
    for i in range(length):
   # for i in range(cfg.exp.batch_size):
       save_dir = cfg.exp.vis_dir
       vis_dir = os.path.join(save_dir, cfg.data.dataset, 'se_sot_output')
       if not os.path.exists((vis_dir)):
           os.mkdir(vis_dir)

       # srd_pc: [B, 2, 1024, 3], src_trans: [B, 2, 3], src_rot: [B, 2, 2, 3]
       src_pc = batch_data['src_pc'][i]
       src_trans = pred_data['trans'][i].unsqueeze(1)
       # src_rot = pred_data['rot_6d'][i]
       src_rot = pred_data['rot_6d'][i]

       device = src_pc.device
       num_points = src_pc.shape[1]

       src_rot_mat = bgs(src_rot.reshape(-1, 2, 3).permute(0, 2, 1)).reshape(-1, 3, 3)
       src_rot_mat = torch.linalg.inv(src_rot_mat)

       src_trans = src_trans.expand(-1, num_points, -1)

       # src_pc = R X_{gt} - T
       # X_{gt} = R^{-1} @ (src_pc + T)
       src_pc = src_pc + src_trans
       src_pc = torch.matmul(src_rot_mat.double(), src_pc.double().transpose(-1, -2)) # [2, 3, 1024]

       pred_a, pred_b = src_pc[0], src_pc[1]
       total_pc = np.array(torch.cat([pred_a, pred_b], dim=1).detach().cpu())
       color_mask_src = ['r'] * num_points
       color_mask_tgt = ['g'] * num_points
       total_color = color_mask_src + color_mask_tgt

       fig = plt.figure()
       ax = fig.add_subplot(projection='3d')
       ax.scatter3D(list(total_pc[0]), list(total_pc[1]), list(total_pc[2]), c=total_color, s=10, alpha=1)
       ax.axis('scaled')
       ax.set_zlabel('Z', fontdict={'size': 20, 'color': 'red'})
       ax.set_ylabel('Y', fontdict={'size': 20, 'color': 'red'})
       ax.set_xlabel('X', fontdict={'size': 20, 'color': 'red'})


       fig.savefig(os.path.join(vis_dir, f"batch_{str(iter_counts+i).zfill(4)}_output"))
       # fig.savefig(os.path.join(vis_dir, 'batch_{}_{}_output'.format(iter_counts,i)))
       plt.close(fig)

def debug_vis_gt(batch_data, cfg, pred_data, iter_counts=None):
    length = len(batch_data['tgt_pc'])
    for i in range(length):
   # for i in range(cfg.exp.batch_size):
       save_dir = cfg.exp.vis_dir
       vis_dir = os.path.join(save_dir, cfg.data.dataset, 'se_sot_gt')
       if not os.path.exists((vis_dir)):
           os.mkdir(vis_dir)


       tgt_a, tgt_b = batch_data['tgt_pc'][i][0], batch_data['tgt_pc'][i][1]
       total_pc = np.array(torch.cat([tgt_a, tgt_b], dim=1).detach().cpu())

       num_points = tgt_a.shape[1]
       # total_pc = np.array(torch.cat([src_pc, tgt_pc], dim=1).detach().cpu())
       color_mask_src = ['r'] * num_points
       color_mask_tgt = ['g'] * num_points
       total_color = color_mask_src + color_mask_tgt

       fig = plt.figure()
       ax = fig.add_subplot(projection='3d')
       ax.scatter3D(list(total_pc[0]), list(total_pc[1]), list(total_pc[2]), c=total_color, s=10, alpha=1)
       ax.axis('scaled')
       ax.set_zlabel('Z', fontdict={'size': 20, 'color': 'red'})
       ax.set_ylabel('Y', fontdict={'size': 20, 'color': 'red'})
       ax.set_xlabel('X', fontdict={'size': 20, 'color': 'red'})

       fig.savefig(os.path.join(vis_dir, f"batch_{str(iter_counts+i).zfill(4)}_gt"))
       # fig.savefig(os.path.join(vis_dir, 'batch_{}_{}_output'.format(iter_counts,i)))
       plt.close(fig)



class ShapeAssemblyNet_SE3_SOT(nn.Module):
    def __init__(self, cfg, data_features):
        super().__init__()
        self.cfg = cfg
        self.encoder = self.init_encoder()
        # self.pose_predictor_rot = self.init_pose_predictor_rot()
        # self.pose_predictor_trans = self.init_pose_predictor_trans()
        self.pose_predictor = self.init_pose_predictor()

        self.R = torch.tensor([[0.26726124, -0.57735027, 0.77151675],
                               [0.53452248, -0.57735027, -0.6172134],
                               [0.80178373, 0.57735027, 0.15430335]], dtype=torch.float64).unsqueeze(0)
        self.close_eps = self.cfg.model.close_eps
        self.iters = 0
        self.iter_counts = 0
        self.flag = True

        self.chamLoss = dist_chamfer_3D.chamfer_3DDist()
    def init_encoder(self):
        encoder = SOT_Encoder(feat_dim=self.cfg.model.pc_feat_dim,
                              null_dim=self.cfg.model.null_dim)
        return encoder


    def init_pose_predictor(self):
        if self.cfg.model.pose_predictor_rot == "original":
            pose_predictor = Ori_Regressor_ours(pc_feat_dim=self.cfg.model.pc_feat_dim)
            return pose_predictor
        if self.cfg.model.pose_predictor_rot == "vnn_se3so3":
            pose_predictor = VN_Regressor_ours(pc_feat_dim=self.cfg.model.pc_feat_dim) # dir: models/se3/...
            return pose_predictor

    def init_discriminator(self):
        return Discriminator(num_points=self.cfg.data.num_pc_points)
        # return Discriminator()

    def check_equiv(self, x, R, xR, name):
        mean_diff = torch.mean(torch.abs(torch.matmul(x, R) - xR))
        if mean_diff > self.close_eps:
            print(f"---[Equiv check]--- {name}: {mean_diff}")
        return

    def check_inv(self, x, R, xR, name):
        mean_diff = torch.mean(torch.abs(x - xR))
        if mean_diff > self.close_eps:
            print(f"---[Equiv check]--- {name}: {mean_diff}")
        return


    def check_network_property(self, gt_data, pred_data):
        with torch.no_grad():
            B, P, N, _ = gt_data["src_pc"].shape
            pcs = gt_data["src_pc"].reshape(B * P, N, 3)
            R = self.R.float().repeat(B * P, 1, 1).to(pcs.device)
            pcs_R = torch.matmul(pcs, R).reshape(B, P, N, 3)
            data_R = copy.deepcopy(gt_data)
            data_R["src_pc"] = pcs_R
            pred_data_R = self.forward(data_R)
            #! check pointcloud equivariance (should be naturally equivariant)
            self.check_equiv(pcs, R, pcs_R.reshape(B * P, N, 3), "pc")

            #! check equivariance of equivariant features
            equiv_feats = pred_data["equiv_feats"].reshape(B * P, -1, 3)
            equiv_feats_R = pred_data_R["equiv_feats"].reshape(B * P, -1, 3)
            self.check_equiv(equiv_feats, R, equiv_feats_R, "equiv_feats")

            equiv_R = pred_data["rot"].reshape(B * P, 3, 3)
            equiv_R_R = pred_data_R["rot"].reshape(B * P, 3, 3)
            # self.check_equiv(equiv_R, R, equiv_R_R, 'rotation')

            #! check invariance of invariant features
            inv_feats = pred_data["inv_feats"]
            c = inv_feats.shape[2]
            inv_feats = inv_feats.reshape(B * P, c, c)
            inv_feats_R = pred_data_R["inv_feats"].reshape(B * P, c, c)

            trans = pred_data["trans"].reshape(B * P, 3)
            trans_R = pred_data_R["trans"].reshape(B * P, 3)
            # self.check_inv(trans, R, trans_R, 'translation')
            self.check_inv(inv_feats, R, inv_feats_R, "inv_feats")
        return

    def _extract_part_feats(self, part_pcs, part_valids):
        """Extract per-part point cloud features."""
        # part valid (B, P)
        B, P, _, N = part_pcs.shape  # [B, P, 3, N]
        # print(B, P, N)
        valid_mask = part_valids == 1
        # shared-weight encoder
        valid_pcs = part_pcs[valid_mask]  # [n, 3, N]
        # pdb.set_trace()
        valid_feats_equiv, valid_feats_inv, trans_pred = self.encoder(valid_pcs) # [2 batch, ...]

        equiv_pc_feats = torch.zeros(B, P, self.cfg.model.pc_feat_dim * 2, 3).type_as(
            valid_feats_equiv
        )
        equiv_pc_feats[valid_mask] = valid_feats_equiv

        inv_pc_feats = torch.zeros(
            B, P, self.cfg.model.pc_feat_dim * 2, self.cfg.model.pc_feat_dim * 2
        ).type_as(valid_feats_inv)
        inv_pc_feats[valid_mask] = valid_feats_inv
        return equiv_pc_feats, inv_pc_feats, trans_pred

    def _extract_part_feats_ours(self, part_pcs, part_valids):
        """Extract per-part point cloud features."""
        # part valid (B, P)
        B, P, _, N = part_pcs.shape  # [B, P, 3, N]
        # print(B, P, N)
        valid_mask = part_valids == 1
        # shared-weight encoder
        valid_pcs = part_pcs[valid_mask]  # [n, 3, N]
        # pdb.set_trace()
        t_equiv, r_equiv, inv = self.encoder(valid_pcs) # [batch, 1024, 3], [batch, 1024, 3], [batch, 1024, 1024]

        return t_equiv.view(B, P, N, 3), r_equiv.view(B, P, N, 3), inv.view(B, P, N, N)



    def _extract_total_feats(self, batch_data):
        part_pcs = batch_data["src_pc"]
        # part_valids = batch_data["part_valids"]
        B, P, _, N = part_pcs.shape  # [B, P, 3, N]

        # Ground truths
        rot_gt = batch_data["tgt_rot"].to_rmat()
        trans_gt = batch_data["tgt_trans"].float()

        total_pt = utils_se3.transform_pc(trans_gt, rot_gt, part_pcs, rot_type="rmat").reshape(
            B, -1, 3
        )
        idx = furthest_point_sample(
            total_pt[:, :, :3].contiguous(), self.cfg.data.num_pc_points
        ).long()
        idx = idx.view(*idx.shape, 1).repeat_interleave(total_pt.shape[-1], dim=2)
        sampled_points = torch.gather(total_pt, dim=1, index=idx)
        total_equiv_feats, total_inv_feats, _ = self.encoder(
            sampled_points.permute(0, 2, 1)
        )

        return torch.bmm(
            total_inv_feats, total_equiv_feats
        )  # (B, self.cfg.model.num_feats * 2, 3)

    def _predict_pose(self, equiv_feats, part_valids):
        """Predict per-part poses."""
        # part valid (B, P)
        # equiv_feats (B, P, 2*feat_dim, 3)
        B, P, C, _ = equiv_feats.shape
        valid_mask = part_valids == 1
        valid_equiv_feats = equiv_feats[valid_mask]  # [n, 2*feat_dim, 3]
        valid_R_6d, valid_trans = self.pose_predictor(
            valid_equiv_feats
        )  # [n, 2, 3], [n, 3]
        R_6d = torch.zeros(B, P, 2, 3).type_as(valid_R_6d)
        R_6d[valid_mask] = valid_R_6d
        trans = torch.zeros(B, P, 3).type_as(valid_trans)
        trans[valid_mask] = valid_trans

        return R_6d, trans

    def _predict_pose_ours(self, r_equiv_feats, t_equiv_feats, part_valids):
        """Predict per-part poses."""
        # part valid (B, P)
        # equiv_feats (B, P, 2*feat_dim, 3)
        B, P, C, _ = r_equiv_feats.shape
        valid_mask = part_valids == 1
        r_valid_equiv_feats = r_equiv_feats[valid_mask]  # [n, 2*feat_dim, 3]
        # valid_R_6d = self.rot_predictor(r_valid_equiv_feats)  # [n, 2, 3]

        valid_mask = part_valids == 1
        t_valid_equiv_feats = t_equiv_feats[valid_mask]  # [n, 2*feat_dim, 3]
        # valid_trans = self.trans_predictor(t_valid_equiv_feats)  # [n, 3]
        valid_R_6d, valid_trans = self.pose_predictor(r_valid_equiv_feats, t_valid_equiv_feats)

        R_6d = torch.zeros(B, P, 2, 3).type_as(valid_R_6d)
        R_6d[valid_mask] = valid_R_6d
        trans = torch.zeros(B, P, 3).type_as(valid_trans)
        trans[valid_mask] = valid_trans

        return R_6d, trans

    def _recon_pts(self, inv_feats, part_valids):
        # inv_feats (B, P, 2*feat_dim, 2*feat_dim)
        # part_valids (B, P)
        B, P, C, _ = inv_feats.shape
        valid_mask = part_valids == 1
        valid_inv_feats = inv_feats[valid_mask]  # [n, 2*feat_dim, 2*feat_dim]
        global_inv_feats = torch.sum(
            inv_feats, dim=1, keepdims=False
        )  # [B, 2*feat_dim, 2*feat_dim]
        return global_inv_feats  # (batch_size, num_parts, N, 3), (batch_size, N, 3), (batch_size, 2*feat_dim, 2*feat_dim)

    def forward(self, batch_data):
        part_pcs = batch_data["src_pc"]
        B, P, _, _ = part_pcs.shape  # [B, P, N, 3]
        part_valids = batch_data["part_valids"]
        part_pcs = part_pcs.permute(0, 1, 3, 2)
        #! calc equiv and inv feats for each part

        # equiv_feats, inv_feats, trans_pred = self._extract_part_feats(
        #     part_pcs, part_valids
        # )  # (batch_size, num_parts, 2*feat_dim, 3), (batch_size, num_parts, 2*feat_dim, 2*feat_dim)

        t_equiv_feats, r_equiv_feats, inv_feats = self._extract_part_feats_ours(
            part_pcs, part_valids
        )  # (batch_size, num_parts, 2*feat_dim, 3), (batch_size, num_parts, 2*feat_dim, 3), (batch_size, num_parts, 2*feat_dim, 2*feat_dim)
        global_inv_feats = self._recon_pts(inv_feats, part_valids)
        global_inv_feats = global_inv_feats.unsqueeze(1).repeat(1, P, 1, 1)

        # (batch_size,2*feat_dim, 2*feat_dim)
        #! calc global equiv feats arter correlation
        # if self.cfg.model.with_corr:
        # SE3-assembly paper : correlation
        GF = torch.bmm(
            global_inv_feats.reshape(
                -1, self.cfg.model.pc_feat_dim * 2, self.cfg.model.pc_feat_dim * 2
            ),
            r_equiv_feats.reshape(-1, self.cfg.model.pc_feat_dim * 2, 3),
        ).reshape(
            B, P, -1, 3
        )  # (batch_size, num_parts, 2*feat_dim, 3)
        # print(global_inv_feats.shape)
        # else:
        #     GF = equiv_feats
        # GF = t_equiv_feats + r_equiv_feats
        # R_6d, trans = self._predict_pose(
        #     equiv_feats, part_valids
        # )  # (batch_size, num_parts, 2, 3), (batch_size, num_parts, 3)

        R_6d, trans = self._predict_pose_ours(
            GF, t_equiv_feats, part_valids
        )  # (batch_size, num_parts, 2, 3), (batch_size, num_parts, 3)
        R_9d = self.recover_R_from_6d(R_6d)

        pred_dict = {
            "equiv_feats": GF,
            "part_F": GF,
            "inv_feats": inv_feats,
            "rot": R_9d,
            "rot_6d": R_6d,
            "trans": trans, # (batch, num_parts, 3)  # trans, # trans_pred, # trans, #
            # 'recon_pts': recon_pts,
            # 'whole_recon_pcs': whole_recon_pcs,
        }

        if self.cfg.model.translation_embedding == True:
            total_equiv_feats = self._extract_total_feats(batch_data)
            pred_dict["total_equiv_feats"] = total_equiv_feats
        return pred_dict


    def compute_point_loss(self, batch_data, pred_data, mode):
        part_pcs = batch_data["src_pc"]
        valids = batch_data["part_valids"]
        # Ground truths
        rot_gt = batch_data["tgt_rot"]
        trans_gt = batch_data["tgt_trans"].float()

        # Model predictions
        pred_rot = pred_data["rot"]# bgs(pred_data["rot"].reshape(-1, 2, 3).permute(0, 2, 1)).permute(0, 2, 1)
        rot_pred = utils_se3.Rotation3D(pred_rot.float(), rot_type="rmat")
        # print(rot_gt.shape)
        # print(pred_rot.shape)
        # print(rot_pred.shape)
        # ToDo: 2025.07.18 모델 아웃풋 사이즈 조절 필요함.
        trans_pred = pred_data["trans"].float()

        if self.cfg.model.pointloss == "L2":
            # trans_: [B, 2, 3]
            # rot_: [B, 2, 6] -> [B, 2, 3, 3]
            # rot_pred.rot: [B, 2, 3, 3]
            # pc_{gt, pred}: [B, 2, # points, 3]
            # valids: [B, 2]
            rot_gt = bgs(rot_gt.reshape(-1, 2, 3).permute(0, 2, 1)).permute(0, 2, 1).reshape(-1, 2, 3, 3)
            pc_gt = utils_se3.transform_pc(trans_gt.squeeze(), rot_gt, part_pcs, rot_type="rmat")
            pc_pred = utils_se3.transform_pc(trans_pred, rot_pred.rot, part_pcs, rot_type="rmat")
            loss_per_data = (pc_gt - pc_pred).pow(2).sum(-1).mean(-1)  # [B, P]
            loss_per_data = utils_se3._valid_mean(loss_per_data, valids)
            return loss_per_data, pc_pred, pc_gt

        elif self.cfg.model.pointloss == "cham":
            transform_pt_cd_loss, pred_pts, gt_pts = utils_se3.shape_cd_loss(
                part_pcs, trans_pred, trans_gt, rot_pred.rot, rot_gt, valids, ret_pts=True
            )
            return transform_pt_cd_loss, pred_pts, gt_pts

    def compute_trans_loss(self, batch_data, pred_data):
        # pdb.set_trace()
        # Ground truths
        # [batch, 2, N_feat, 3, P, neighbor]
        trans_gt = batch_data["tgt_trans"].float().squeeze()  # [batch, num_parts, 3]
        # trans_gt = trans_gt.unsqueeze(2).unsqueeze(-1).unsqueeze(-1) #[batch, num_parts, 1, 3, 1, 1]
        # Model predictions
        trans_pred = pred_data["trans"]  # [batch, num_parts, N_feat, 3, P, neighbor]
        # Compute loss
        part_valids = batch_data["part_valids"]
        trans_loss = (trans_gt - trans_pred).pow(2).sum(-1)
        trans_loss = utils_se3._valid_mean(trans_loss, part_valids)
        return trans_loss.mean()

    def compute_rot_loss(self, batch_data, pred_data):


        R_9d = bgs(batch_data["tgt_rot"].reshape(-1, 2, 3).permute(0, 2, 1)).reshape(-1, 2, 3, 3)# .to_rmat()
        part_valids = batch_data["part_valids"]
        B, P = part_valids.shape[:2]
        R_9d_pred = pred_data["rot"]
        rot_loss =utils.new_get_6d_rot_loss(R_9d, R_9d_pred, self.cfg.model.rot_loss)
        rot_loss = utils_se3._valid_mean(rot_loss, part_valids)
        return rot_loss.mean()

    def compute_rot_loss_symmetry(self, batch_data, pred_data, device, only_eval=False):
        partA_symmetry_type = batch_data['partA_symmetry_type']

        src_R_6d = batch_data['tgt_rot']

        src_R_6d_pred = pred_data['rot']


        src_rot_loss = utils_se3.get_6d_rot_loss_symmetry(src_R_6d, src_R_6d_pred, partA_symmetry_type, device)
        if only_eval:
            return src_rot_loss
        else:
            src_rot_loss = torch.mean(src_rot_loss)
            return src_rot_loss

        # rot_loss = src_rot_loss


    def compute_recons_loss(self, batch_data, pred_data):
        recons_pts = pred_data["recon_pts"]  # (batch_size, num_parts, N, 3)
        whole_recon_pcs = pred_data["whole_recon_pcs"]  # (batch_size, N, 3)
        part_pcs = batch_data["src_pc"]
        B, P, N, _ = part_pcs.shape  # [B, P, N, 3]
        recon_pcs = recons_pts.reshape(B * P, N, 3)

        part_valids = batch_data["part_valids"]

        # Ground truths
        rot_gt = batch_data["tgt_rot"].to_rmat()
        trans_gt = batch_data["tgt_trans"].float()

        transformed_pc_gt = utils_se3.transform_pc(
            trans_gt, rot_gt, part_pcs, rot_type="rmat"
        ).reshape(B * P, N, 3)
        dist1, dist2 = utils_se3.chamfer_distance(transformed_pc_gt, recon_pcs)

        whole_pc_gt = transformed_pc_gt.reshape(B, P, N, 3).reshape(B, -1, 3)
        dist3, dist4 = utils_se3.chamfer_distance(whole_pc_gt, whole_recon_pcs)
        part_cham_loss = torch.mean(dist1, dim=1) + torch.mean(dist2, dim=1)
        part_cham_loss = part_cham_loss.view(B, -1).type_as(recon_pcs)  # [B, P]
        part_cham_loss = utils_se3._valid_mean(part_cham_loss, part_valids)
        whole_cham_loss = torch.mean(dist3, dim=1) + torch.mean(dist4, dim=1)  # [B]
        cham_loss = part_cham_loss + whole_cham_loss
        return cham_loss

    def compute_embedding_loss(self, batch_data, pred_data):
        total_equiv_feats = pred_data[
            "total_equiv_feats"
        ]  # (batch_size, 2*self.cfg.data.feat_dim, 3)
        part_equiv_feats = pred_data[
            "part_F"
        ]  # (batch_size, num_parts, 2*self.cfg.data.feat_dim, 3)
        B, P = part_equiv_feats.shape[:2]
        pred_total_equiv_feats = torch.sum(
            part_equiv_feats, dim=1
        )  # (batch_size, 2*self.cfg.data.feat_dim, 3)
        embedding_loss = torch.mean(
            (abs(total_equiv_feats - pred_total_equiv_feats)), dim=(1, 2)
        )
        return embedding_loss

    def compute_adv_loss(self, batch_data, pred_data, pred_pts, gt_pts):
        #! this function is used only when training with adversarial loss
        # pred_pts, gt_pts: (B, P, N, 3)
        B, P, N, _ = pred_pts.shape
        total_gt = gt_pts.reshape(B, -1, 3)
        idx1 = furthest_point_sample(
            total_gt[:, :, :3].contiguous(), self.cfg.data.num_pc_points
        ).long()
        idx1 = idx1.view(*idx1.shape, 1).repeat_interleave(total_gt.shape[-1], dim=2)
        sampled_points_gt = torch.gather(total_gt, dim=1, index=idx1)

        total_pred = gt_pts.reshape(B, -1, 3)
        idx2 = furthest_point_sample(
            total_pred[:, :, :3].contiguous(), self.cfg.data.num_pc_points
        ).long()
        idx2 = idx2.view(*idx2.shape, 1).repeat_interleave(total_pred.shape[-1], dim=2)
        sampled_points_pred = torch.gather(total_pred, dim=1, index=idx2)
        pg_label = self.discriminator(sampled_points_gt.permute(0, 2, 1)).squeeze(
            1
        )  # (bs, 1)
        pp_label = self.discriminator(sampled_points_pred.permute(0, 2, 1)).squeeze(
            1
        )  # (bs, 1)

        gp_label = torch.zeros(B).to(pp_label.device)
        gg_label = torch.ones(B).to(pp_label.device)
        #! label is 0 for fake and 1 for real

        adv_loss_G = self.advLoss(pp_label, gg_label)
        adv_loss_D = self.advLoss(pg_label, gg_label) + self.advLoss(pp_label, gp_label)
        acc_p = (pp_label < 0.5).float()
        acc_g = (pg_label > 0.5).float()
        return adv_loss_G, adv_loss_D, acc_p, acc_g

    def check_recover(self):
        bs = 32
        R = self.R.cpu().float()
        R_6d = F.normalize(torch.rand(bs, 2, 3), p=2, dim=2)
        R_6d_R = R_6d.bmm(R)

        # self.check_equiv(R_6d.to(self.R.device), R_6d_R.to(self.R.device), 'Check Recover 6d')

        R_9d = self.recover_R_from_6d(R_6d)
        R_9d_R = self.recover_R_from_6d(R_6d_R)

        self.check_equiv(
            R_9d.to(self.R.device), R_9d_R.to(self.R.device), "Check Recover 9d"
        )

    def recover_R_from_6d(self, R_6d):
        # R_6d: (bs, P, 2, 3) or (bs, P, 6)
        B = R_6d.shape[0]
        P = R_6d.shape[1]
        R_6d = R_6d.reshape(-1, 2, 3)
        R = bgs(R_6d.reshape(-1, 2, 3).permute(0, 2, 1))# .permute(0, 2, 1)
        R = R.reshape(B, P, 3, 3)
        return R

    def training_step(self, batch_data, device, batch_idx):
        self.iter_counts += 1
        loss_dict, pred_data = self._loss_function(batch_data, out_dict={}, optimizer_idx=-1, mode="train")
        return loss_dict
        # return {"total_loss": total_loss,
        #         "point_loss": point_loss,
        #         "rot_loss": rot_loss,
        #         "trans_loss": trans_loss,
        #         "recon_loss": recon_loss,
        #         }

    def _loss_function(self, data_dict, out_dict={}, optimizer_idx=-1, mode="train", iter_counts=None, only_eval=False):
        pred_data = self.forward(data_dict)
        self.iters += 1
        if self.cfg.model.check_equiv == True:
            self.check_network_property(data_dict, pred_data)


        # # 1) Grab the controlling TTY device
        # tty_name = os.ctermid()          # e.g. "/dev/tty"
        # fd_tty  = os.open(tty_name, os.O_RDWR)

        # # 2) Dup it onto the real stdin/stdout FDs (0 and 1)
        # os.dup2(fd_tty, sys.stdin.fileno())
        # os.dup2(fd_tty, sys.stdout.fileno())
        # # (Optionally dup onto sys.stderr as well:
        # # os.dup2(fd_tty, sys.stderr.fileno()))

        # # 3) Now a plain pdb.set_trace() will talk to your terminal
        # import pdb; pdb.set_trace()

        rot_loss = self.compute_rot_loss(data_dict, pred_data)
        trans_loss = self.compute_trans_loss(data_dict, pred_data)

        # recons_loss = self.compute_recons_loss(data_dict, pred_data)
        if mode == "val" and only_eval:
            debug_vis_input(data_dict, self.cfg, pred_data, iter_counts=iter_counts)
            debug_vis_output(data_dict, self.cfg, pred_data, iter_counts=iter_counts)
            debug_vis_gt(data_dict, self.cfg, pred_data, iter_counts=iter_counts)

        loss_dict = {}
        # loss_dict['point_loss'] = point_loss
        loss_dict["rot_loss"] = rot_loss
        loss_dict["trans_loss"] = trans_loss

        # loss_dict['recons_loss'] = recons_loss
        if self.cfg.model.with_adv:
            point_loss, pred_pts, gt_pts = self.compute_point_loss(data_dict, pred_data, self.cfg.model.point_loss)
            adv_loss_G, adv_loss_D, acc_p, acc_g = self.compute_adv_loss(
                data_dict, pred_data, pred_pts, gt_pts
            )
            acc = (torch.mean(acc_g) + torch.mean(acc_p)) / 2.0
            if mode == "val":
                loss_dict["adv_G_loss"] = adv_loss_G
                loss_dict["adv_D_loss"] = adv_loss_D
            else:
                # print(optimizer_idx)
                # print(f'[train]accuracy of prediction ',torch.mean(acc_p))
                # print(f'[train]accuracy of gt ',torch.mean(acc_g))
                # if self.iters > 1:
                #     for key in self.encoder.state_dict().keys():
                #         if self.encoder.state_dict()[key].equal(self.unchange_param[key]) == False:
                #             print(f'encoder {key} changed')
                #     for key in self.discriminator.state_dict().keys():
                #         if self.discriminator.state_dict()[key].equal(self.change_param[key]) == False:
                #             print(f'discriminator {key} changed')
                # self.change_param = self.discriminator.state_dict()
                # self.unchange_param = self.encoder.state_dict()
                if optimizer_idx == 0:  #! idx 0 is for encoder
                    loss_dict["adv_G_loss"] = adv_loss_G
                elif optimizer_idx == 1:  #! idx 1 is for discriminator
                    loss_dict = {}
                    loss_dict["adv_D_loss"] = adv_loss_D
            loss_dict["adv_accuracy"] = acc.unsqueeze(0).repeat(adv_loss_G.shape[0])

        # todo: strict loss 추가.
        row_vector_weight_sum = self.encoder.sum_row_vectors()
        loss_dict["strict_loss"] = row_vector_weight_sum

        if self.cfg.model.with_adv:
            loss_dict["total_loss"] = rot_loss + trans_loss + adv_loss_G + adv_loss_D
        else:
            loss_dict["total_loss"] = rot_loss + trans_loss +  row_vector_weight_sum



        # # 1) Grab the controlling TTY device
        # tty_name = os.ctermid()          # e.g. "/dev/tty"
        # fd_tty  = os.open(tty_name, os.O_RDWR)

        # # 2) Dup it onto the real stdin/stdout FDs (0 and 1)
        # os.dup2(fd_tty, sys.stdin.fileno())
        # os.dup2(fd_tty, sys.stdout.fileno())
        # # (Optionally dup onto sys.stderr as well:
        # # os.dup2(fd_tty, sys.stderr.fileno()))

        # # 3) Now a plain pdb.set_trace() will talk to your terminal
        # import pdb; pdb.set_trace()

        #! all terms in loss_dict should be (B)

        if self.cfg.model.translation_embedding:
            embedding_loss = self.compute_embedding_loss(data_dict, pred_data)
            loss_dict["embedding_loss"] = embedding_loss
        if not self.training or mode == 'val':
            device = rot_loss.device
            # pred_data["rot"] = utils_se3.Rotation3D(pred_data["rot"], rot_type="rmat")
            # eval_dict = self.calculate_metrics(data_dict, pred_data, device=device)


            return (self.calculate_metrics(data_dict, pred_data, device=device, only_eval=only_eval),
                    loss_dict["total_loss"], None, rot_loss, trans_loss)
            # loss_dict.update(eval_dict)
        return loss_dict, pred_data

    def calculate_metrics(self, batch_data, pred_data, device, only_eval=False):
        GD = self.compute_rot_loss_symmetry(batch_data, pred_data, device, only_eval=only_eval)
        rot_error = self.compute_rot_loss_symmetry(batch_data, pred_data, device, only_eval=only_eval)

        src_pc = batch_data['src_pc'].float()
        src_quat_gt = batch_data['tgt_rot'].float()

        src_Rs = utils.bgs(src_quat_gt.reshape(-1, 2, 3).permute(0, 2, 1)).reshape(-1, 2, 3, 3)


        src_trans_gt = batch_data['tgt_trans'].float()
        with torch.no_grad():
            transformed_src_pc_gt = batch_data['tgt_pc'].float().transpose(-1,-2) # torch.matmul(src_pc, src_Rs) + src_trans_gt
        gt_pts = transformed_src_pc_gt.view(-1, 1024, 3)# .permute(0, 2, 1)

        pred_R_src = pred_data['rot'] # self.recover_R_from_6d(pred_data['rot'])
        pred_R_src = torch.linalg.inv(pred_R_src)
        pred_t_src = pred_data['trans'].view(-1, 2, 1, 3)

        # gt_euler_src = pytorch3d.transforms.matrix_to_euler_angles(src_Rs, convention="XYZ")

        # pred_euler_src = pytorch3d.transforms.matrix_to_euler_angles(pred_R_src, convention="XYZ")

        with torch.no_grad():
            transformed_src_pc_pred = torch.matmul(pred_R_src, (src_pc + pred_t_src).transpose(-1, -2)).transpose(-1, -2)

        recon_pts = transformed_src_pc_pred.view(-1, 1024, 3)# .permute(0, 2, 1)


        dist1, dist2, idx1, idx2 = self.chamLoss(gt_pts, recon_pts)
        # PA = torch.mean(dist1, dim=-1) + torch.mean(dist2, dim=-1)
        CD_1 = torch.mean(dist1, dim=-1) + torch.mean(dist2, dim=-1)
        # pdb.set_trace()
        # PA = torch.mean(dist1, dim=-1) + torch.mean(dist2, dim=-1) # dist: [B, 1024]
        thre = 0.1
        pa1, pa2 = dist1 < thre, dist2 < thre
        pa1, pa2 = pa1.sum(dim=-1) / pa1.size(1), pa2.sum(dim=-1) / pa2.size(1)
        PA = 0.5 * (pa1 + pa2)



        # thre = 0.0001
        # acc = (PA < thre)
        PA_threshold = PA.sum(-1) / PA.shape[0]

        RMSE_T_1 = (pred_t_src - src_trans_gt).pow(2).mean(dim=-1) ** 0.5

        RMSE_T = RMSE_T_1

        # dist_a1, dist_a2, idx_a1, idx_a2 = self.chamLoss(transformed_src_pc_gt.view(-1, 1024, 3),
        #                                                  transformed_src_pc_pred.view(-1, 1024, 3))
        #
        # CD_1 = torch.mean(dist_a1, dim=-1) + torch.mean(dist_a2, dim=-1)

        return GD, rot_error, RMSE_T, PA_threshold, PA, CD_1













