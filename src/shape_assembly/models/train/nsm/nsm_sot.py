import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from pytorch3d.transforms import quaternion_to_matrix

import os
import sys
import copy
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '../../'))


from src.shape_assembly.models.encoder.reti_vn_dgcnn import SOT_Encoder
from src.shape_assembly.models.encoder.layers.transformer import Transformer

import utils
import utils_se3

# ToDo: 따로 설치 필요함.
from pointnet2_ops.pointnet2_utils import furthest_point_sample
from pdb import set_trace

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
from ..ChamferDistancePytorch.chamfer3D import dist_chamfer_3D

class Regressor(nn.Module):
    def __init__(self, pc_feat_dim):
        super().__init__()
        self.fc_layers_rot = nn.Sequential(
            nn.Linear(2*pc_feat_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2)
        )
        self.fc_layers_trans = nn.Sequential(
            nn.Linear(2*pc_feat_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2)
        )

        # Rotation prediction head
        self.rot_head = nn.Linear(128, 6)

        # Translation prediction head
        self.trans_head = nn.Linear(128, 3)

    def forward(self, r, t):
        batch_size = r.shape[0]
        r = self.fc_layers_rot(r)
        rot = self.rot_head(r)
        rot = F.normalize(rot, p=2, dim=1)
        rot = rot.reshape(batch_size, 2, 3)
        # quat = quat / torch.norm(quat, p=2, dim=1, keepdim=True)
        t = self.fc_layers_trans(t)
        trans  = self.trans_head(t)
        # trans  = torch.unsqueeze(trans, dim=-1)
        return rot, trans


def debug_vis_input(batch_data, cfg, pred_data, iter_counts=None):
    length = len(batch_data['tgt_pc'])
    for i in range(length):
   # for i in range(cfg.exp.batch_size):
       save_dir = cfg.exp.vis_dir
       vis_dir = os.path.join(save_dir, 'nsm_sot_input')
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
       vis_dir = os.path.join(save_dir, 'nsm_sot_output')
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
       vis_dir = os.path.join(save_dir, 'nsm_sot_gt')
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


def bgs(d6s):
    bsz = d6s.shape[0]
    b1 = F.normalize(d6s[:, :, 0], p=2, dim=1)
    a2 = d6s[:, :, 1]
    b2 = F.normalize(a2 - torch.bmm(b1.view(bsz, 1, -1), a2.view(bsz, -1, 1)).view(bsz, 1) * b1, p=2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=1).permute(0, 2, 1)




class Neural_Shape_Mating_VNDGCNN_Ours_Null(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.encoder = self.init_encoder()
        self.corr_module = self.init_corr_module()
        self.pose_predictor = self.init_pose_predictor()


        self.iters = 0
        self.iter_counts = 0
        self.chamLoss = dist_chamfer_3D.chamfer_3DDist()

        self.linear_rot = nn.Linear(3, self.cfg.model.pc_feat_dim)
        self.linear_trans = nn.Linear(3, self.cfg.model.pc_feat_dim)


    def init_encoder(self):
        if self.cfg.model.encoder == "ours":
            encoder = SOT_Encoder(feat_dim=self.cfg.model.pc_feat_dim,
                                  null_dim=self.cfg.model.null_dim)
            return encoder

    def init_corr_module(self):
        corr_module = Transformer(cfg=self.cfg)
        return corr_module

    def init_pose_predictor(self):
        pose_predictor = Regressor(pc_feat_dim=self.cfg.model.pc_feat_dim)
        return pose_predictor

    def recover_R_from_6d(self, R_6d):
        # R_6d: (bs, P, 2, 3) or (bs, P, 6)
        B = R_6d.shape[0]
        P = R_6d.shape[1]
        R_6d = R_6d.reshape(-1, 2, 3)
        R = bgs(R_6d.reshape(-1, 2, 3).permute(0, 2, 1))  # .permute(0, 2, 1)
        R = R.reshape(B, P, 3, 3)
        return R

    def forward(self, batch_data):
        part_pcs = batch_data["src_pc"] # [B, N, 1024, 3]
        B, N, P, _ = part_pcs.size()
        part_valids = batch_data["part_valids"]
        part_pcs = part_pcs.permute(0, 1, 3, 2).contiguous().view(B*N, 3, P) # [B, N, 3, 1024] --> [BN, 3, 1024]

        trans_feat, rot_feat, _ = self.encoder(part_pcs, merge=True) # [B*N, P, 3], [B*N, P, 3], [B*N, P, 2*D]

        # for rotation
        rot_feat = self.linear_rot(rot_feat).transpose(-1, -2) # [B*N, P, D] --> [B*N, D, P]
        rot_feat = rot_feat.contiguous().view(B, N, -1, P) # [B*N, D, P] --> [B, N, D, P]
        src_rot_feat = rot_feat[:, 0] # [B, D, P]
        tgt_rot_feat = rot_feat[:, 1] # [B, D, P]

        src_rot_corr_feat = self.corr_module(src_rot_feat, tgt_rot_feat) # [B, D, P]
        tgt_rot_corr_feat = self.corr_module(tgt_rot_feat, src_rot_feat) # [B, D, P]

        src_rot_concat_feat = torch.cat((src_rot_feat, src_rot_corr_feat), dim=1) # [B, P, P]
        tgt_rot_concat_feat = torch.cat((tgt_rot_feat, tgt_rot_corr_feat), dim=1) # [B, P, P]

        src_rot_feat = torch.max(src_rot_concat_feat, dim=2)[0] # [B, P, P]
        tgt_rot_feat = torch.max(tgt_rot_concat_feat, dim=2)[0] # [B, P, P]

        # for translation
        trans_faet = self.linear_trans(trans_feat).transpose(-1, -2) # [B*N, P, D] --> [B*N, D, P]
        trans_faet = trans_faet.contiguous().view(B, N, -1, P) # [B*N, D, P] --> [B, N, D, P]
        src_trans_feat = trans_faet[:, 0] # [B, D, P]
        tgt_trans_feat = trans_faet[:, 1] # [B, D, P]

        src_trans_corr_feat = self.corr_module(src_trans_feat, tgt_trans_feat) # [B, D, P]
        tgt_trans_corr_feat = self.corr_module(tgt_trans_feat, src_trans_feat) # [B, D, P]

        src_trans_concat_feat = torch.cat((src_trans_feat, src_trans_corr_feat), dim=1) # [B, P, P]
        tgt_trans_concat_feat = torch.cat((tgt_trans_feat, tgt_trans_corr_feat), dim=1) # [B, P, P]

        src_trans_feat = torch.max(src_trans_concat_feat, dim=2)[0] # [B, P, P]
        tgt_trans_feat = torch.max(tgt_trans_concat_feat, dim=2)[0] # [B, P, P]

        src_quat, src_trans = self.pose_predictor(src_rot_feat, src_trans_feat) # [B, 2, 3], [B, 3]
        tgt_quat, tgt_trans = self.pose_predictor(tgt_rot_feat, tgt_trans_feat) # [B, 2, 3], [B, 3]

        R_6d = torch.stack([src_quat, tgt_quat], dim=1) # [B, 2(num parts), 2, 3]
        trans = torch.stack([src_trans, tgt_trans], dim=1) # [B, 2(num_parts), 3]
        R_9d = self.recover_R_from_6d(R_6d)

        pred_dict = {
            "rot": R_9d,
            "rot_6d": R_6d,
            "trans": trans,
        }

        return pred_dict

    def compute_point_loss(self, batch_data, pred_data):

        tgt_pc = batch_data['tgt_pc'].float().transpose(-1, -2).contiguous().view(-1, 1024, 3) # [B, 1024, 3]
        src_pc = batch_data['src_pc'].float()

        pred_R_src = pred_data['rot']
        pred_R_src = torch.linalg.inv(pred_R_src)
        pred_t_src = pred_data['trans'].view(-1, 2, 1, 3)

        transformed_src_pc_pred = torch.matmul(pred_R_src, (src_pc + pred_t_src).transpose(-1, -2)).transpose(-1, -2).contiguous().view(-1, 1024, 3)

        point_loss = torch.mean(torch.sum((transformed_src_pc_pred - tgt_pc) ** 2, axis=1))

        return point_loss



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


    def training_step(self, batch_data, batch_idx):
        self.iter_counts += 1
        loss_dict, pred_data = self.forward_pass(batch_data, mode='train')
        return loss_dict

    def validation_step(self, batch_data, batch_idx):
        total_loss = self.forward_pass(batch_data, mode='val')
        return total_loss

    def forward_pass(self, batch_data, mode=None, iter_counts=None, only_eval=False):

        loss_dict = {}
        # Forward pass
        pred_data  = self.forward(batch_data)
        self.iters += 1

        # Point loss
        point_loss = self.compute_point_loss(batch_data, pred_data)

        # Pose loss
        rot_loss  = self.compute_rot_loss(batch_data, pred_data)
        trans_loss = self.compute_trans_loss(batch_data, pred_data)


        row_vector_weight_sum = self.encoder.sum_row_vectors()
        loss_dict["strict_loss"] = row_vector_weight_sum

        if mode == "val" and only_eval:
            debug_vis_input(batch_data, self.cfg, pred_data, iter_counts=iter_counts)
            debug_vis_output(batch_data, self.cfg, pred_data, iter_counts=iter_counts)
            debug_vis_gt(batch_data, self.cfg, pred_data, iter_counts=iter_counts)

        # Total loss
        total_loss = point_loss + rot_loss + trans_loss + row_vector_weight_sum


        loss_dict["rot_loss"] = rot_loss
        loss_dict["trans_loss"] = trans_loss
        loss_dict["point_loss"] = point_loss
        loss_dict["total_loss"] = total_loss

        if not self.training or mode == 'val':
            device = rot_loss.device
            return (self.calculate_metrics(batch_data, pred_data, device=device, only_eval=only_eval),
                    loss_dict["total_loss"], None, rot_loss, trans_loss)
        # Logger
        # self.log("{}/total loss".format(mode), total_loss, logger=True)
        # self.log("{}/point loss".format(mode), point_loss, logger=True)
        # self.log("{}/quat loss".format(mode),  quat_loss,  logger=True)
        # self.log("{}/trans loss".format(mode), trans_loss, logger=True)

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







