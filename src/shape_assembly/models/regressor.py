import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace
import os
import sys
import copy
import math
import numpy as np
import pytorch_lightning as pl
from src.shape_assembly.models.encoder.layers.vn_layers import VNLinearLeakyReLU, VNStdFeature, VNMaxPool, mean_pool, VNLinear, VNLeakyReLU

def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # (batch_size, num_points, k)
    return idx

def get_graph_feature(x, k=20, idx=None, x_coord=None):
    batch_size = x.size(0)
    num_points = x.size(3)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        if x_coord is None:  # dynamic knn graph
            idx = knn(x, k=k)
        else:  # fixed knn graph with input point coordinates
            idx = knn(x_coord, k=k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()
    num_dims = num_dims // 3

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims, 3)
    x = x.view(batch_size, num_points, 1, num_dims, 3).repeat(1, 1, k, 1, 1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 4, 1, 2).contiguous()

    return feature
class VN_DGCNN(pl.LightningModule):

    def __init__(self, feat_dim):
        super(VN_DGCNN, self).__init__()
        self.n_knn = 20
        # num_part = feat_dim  # 原版是做partseg,所以num_part=feat_dim

        pooling = 'mean'

        self.conv1 = VNLinearLeakyReLU(2, 64 // 3)
        self.conv2 = VNLinearLeakyReLU(64 // 3, 64 // 3)
        self.conv3 = VNLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.conv4 = VNLinearLeakyReLU(64 // 3, 64 // 3)
        self.conv5 = VNLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.VnInv = VNStdFeature(2 * feat_dim, dim=3, normalize_frame=False)

        if pooling == 'max':
            self.pool1 = VNMaxPool(64 // 3)  # max_pooling层没有得到梯度
            self.pool2 = VNMaxPool(64 // 3)
            self.pool3 = VNMaxPool(64 // 3)
            self.pool4 = VNMaxPool(2 * feat_dim)
        elif pooling == 'mean':
            self.pool1 = mean_pool
            self.pool2 = mean_pool
            self.pool3 = mean_pool
            self.pool4 = mean_pool

        self.conv6 = VNLinearLeakyReLU(64 // 3 * 3, feat_dim, dim=4, share_nonlinearity=True)
        self.linear0 = nn.Linear(3, 2 * feat_dim)

    def forward(self, x):

        # x: (batch_size, 3, num_points)
        # l: (batch_size, 1, 16)

        batch_size = x.size(0)
        num_points = x.size(2)
        l = x[:, 0, 0:16].reshape(batch_size, 1, 16)

        x = x.unsqueeze(1) # (32, 1, 3, 1024)

        x = get_graph_feature(x, k=self.n_knn) # (32, 2, 3, 1024, 20)

        x = self.conv1(x) # (32, 21, 3, 1024, 20)
        x = self.conv2(x) # (32, 21, 3, 1024, 20)
        x1 = self.pool1(x) # (32, 21, 3, 1024)

        x = get_graph_feature(x1, k=self.n_knn)
        x = self.conv3(x)
        x = self.conv4(x)
        x2 = self.pool2(x)

        x = get_graph_feature(x2, k=self.n_knn)
        x = self.conv5(x)
        x3 = self.pool3(x)

        x123 = torch.cat((x1, x2, x3), dim=1)

        x = self.conv6(x123)
        x_mean = x.mean(dim=-1, keepdim=True).expand(x.size())
        x = torch.cat((x, x_mean), 1)
        x = self.pool4(x)  # [batch, feature_dim, 3]
        x1, z0 = self.VnInv(x)
        x1 = self.linear0(x1)
        return x, x1  # [batch, 1024, 3], [batch, 1024, 1024]
        # transpose后x.shape: (batch_size, num_points, feat_dim())

class MLPDecoder(pl.LightningModule):
    def __init__(self, feat_dim, num_points):
        super().__init__()
        self.np = num_points
        self.fc_layers = nn.Sequential(
            nn.Linear(feat_dim * 2, num_points * 2),
            nn.BatchNorm1d(num_points * 2),
            nn.LeakyReLU(0.2),
            nn.Linear(num_points * 2, num_points * 3),
        )

    def forward(self, x):
        # x.shape: (bs, np, 1024)
        batch_size = x.shape[0]
        x = torch.mean(x, dim=1) # (bs, 1024)
        f = self.fc_layers(x)
        return f.reshape(batch_size, self.np, 3)


class VN_Regressor(pl.LightningModule):
    def __init__(self, pc_feat_dim):
        super().__init__()
        self.fc_layers = nn.Sequential(
            VNLinear(512, 1024),
            VNLeakyReLU(in_channels=1024, negative_slope=0.2),
            VNLinear(1024, 512),
            VNLeakyReLU(in_channels=512, negative_slope=0.2),
        )
        # Rotation prediction head
        self.rot_head = VNLinear(512, 2)

        # Translation prediction head
        self.VnInv = VNStdFeature(512, dim=3, normalize_frame=False)
        self.trans_head = nn.Linear(512 * 3, 3)

    def forward(self, x):
        bs = x.shape[0]
        f = self.fc_layers(x)

        rot = self.rot_head(f) # (bs, 2, 3)
        rot = rot.reshape(bs, 2, 3)
        # rot = F.normalize(rot, p=2, dim=2)
        trans, _ = self.VnInv(f)
        trans  = self.trans_head(trans.reshape(-1, 512 * 3))
        return rot, trans  # (bs, 2, 3), (bs, 3)


class VN_Regressor_ours(pl.LightningModule):
    def __init__(self, pc_feat_dim):
        super().__init__()
        self.fc_layers_rot = nn.Sequential(
            VNLinear(1024, 512),
            VNLeakyReLU(in_channels=512, negative_slope=0.2),
            VNLinear(512, 512),
            VNLeakyReLU(in_channels=512, negative_slope=0.2),
            VNLinear(512, 256),
            VNLeakyReLU(in_channels=256, negative_slope=0.2),
        )
        # self.fc_layers_trans = nn.Sequential(
        #     VNTLinearLeakyReLU(1024, 512),
        #     # VNTLeakyReLU(in_channels=1024, negative_slope=0.2),
        #     VNTLinearLeakyReLU(512, 512),
        #     # VNTLeakyReLU(in_channels=512, negative_slope=0.2),
        # )

        self.fc_layers_trans = nn.Sequential(
            nn.Linear(pc_feat_dim * 3 * 2 , 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )
        # Rotation prediction head
        self.rot_head = nn.Sequential(
            VNLinear(256, 128),
            VNLeakyReLU(in_channels=128, negative_slope=0.2),
            VNLinear(128, 2),
        )

        # Translation prediction head
        # self.VnInv = VNTStdFeature(512, dim=3, normalize_frame=False)
        # self.trans_head = VNTLinear(512, 1)


        # Translation prediction head
        self.trans_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 3),
        )
    def forward(self, r, t):
        # r, t: (batch, pointcloud, 3) --> (batch, point cloud, 3, 1)
        r = r.unsqueeze(-1).unsqueeze(-1) # (batch, point cloud, 3, 1, 1)
        bs = r.shape[0]
        r = self.fc_layers_rot(r)

        rot = self.rot_head(r) # (bs, 2, 3)
        rot = rot.reshape(bs, 2, 3)
        # rot = F.normalize(rot, p=2, dim=2)

        # t = self.fc_layers_trans(t)
        # trans  = self.trans_head(t).squeeze()
        batch_size = t.shape[0]
        num_feat = t.shape[1]
        t = t.reshape(batch_size, num_feat * 3)  # (bs, np*3)
        t = self.fc_layers_trans(t)
        trans = self.trans_head(t)
        return rot, trans  # (bs, 2, 3), (bs, 3)



class Ori_Regressor_ours(pl.LightningModule):
    def __init__(self, pc_feat_dim):
        super().__init__()
        self.fc_layers_rot = nn.Sequential(
            nn.Linear(pc_feat_dim * 3 * 2 , 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )

        self.fc_layers_trans = nn.Sequential(
            nn.Linear(pc_feat_dim * 3 * 2 , 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )

        # Rotation prediction head
        self.rot_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 6),
        )

        # Translation prediction head
        self.trans_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 3),
        )

    def forward(self, r, t):
        # x.shape: (bs, np, 3) --> (batch, 2, pointcloud, 3)
        batch_size = r.shape[0]
        num_feat = r.shape[1]
        r = r.reshape(batch_size, num_feat * 3)  # (bs, np*3)
        r = self.fc_layers_rot(r)
        rot = self.rot_head(r)
        rot = F.normalize(rot, p=2, dim=1)
        rot = rot.reshape(batch_size, 2, 3)


        batch_size = t.shape[0]
        num_feat = t.shape[1]
        t = t.reshape(batch_size, num_feat * 3)  # (bs, np*3)
        t = self.fc_layers_trans(t)
        trans = self.trans_head(t)
        return rot, trans

class Ori_Regressor(pl.LightningModule):
    def __init__(self, pc_feat_dim):
        super().__init__()
        self.fc_layers = nn.Sequential(
            nn.Linear(pc_feat_dim * 3 * 2 , 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )

        # Rotation prediction head
        self.rot_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 6),
        )

        # Translation prediction head
        self.trans_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 3),
        )


    def forward(self, x):
        # x.shape: (bs, np, 3)
        batch_size = x.shape[0]
        num_feat = x.shape[1]
        x = x.reshape(batch_size, num_feat * 3)  # (bs, np*3)
        f = self.fc_layers(x)
        rot = self.rot_head(f)
        rot = F.normalize(rot, p=2, dim=1)
        rot = rot.reshape(batch_size, 2, 3)

        trans = self.trans_head(f) # [B, 3]
        return rot, trans

class Ori_Regressor_trans(pl.LightningModule):

    def __init__(self, pc_feat_dim):
        super().__init__()
        self.fc_layers = nn.Sequential(
            nn.Linear(pc_feat_dim * 3 * 2 , 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )

        # Translation prediction head
        self.trans_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        # x.shape: (bs, np, 3)
        batch_size = x.shape[0]
        num_feat = x.shape[1]
        x = x.reshape(batch_size, num_feat * 3)  # (bs, np*3)
        f = self.fc_layers(x)

        trans = self.trans_head(f)
        return trans


class Discriminator(pl.LightningModule):
    def __init__(self, num_points):
        super().__init__()
        self.dgcnn = DGCNN_cls(output_channels=1)

        # self.m = nn.Sigmoid()
        self.t = nn.Tanh()

    def forward(self, x):
        # x.shape: (bs, 3, 2048)
        batch_size = x.shape[0]
        # f = self.m(self.dgcnn(x))

        f = self.t(self.dgcnn(x))
        f = (f + 1) / 2

        return f


class DGCNN_cls(nn.Module):
    def __init__(self, output_channels=40):
        super(DGCNN_cls, self).__init__()
        self.k = 20

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(128)

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64 * 2, 128, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128 * 2, 256, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, 128, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.linear1 = nn.Linear(128 * 2, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(512, 256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(256, 128)
        self.linear4 = nn.Linear(128, 32)
        self.linear5 = nn.Linear(32, output_channels)

    def forward(self, x):
        batch_size = x.size(0)
        x = get_graph_feature(x, k=self.k)  # (batch_size, 3, num_points) -> (batch_size, 3*2, num_points, k)
        x = self.conv1(x)  # (batch_size, 3*2, num_points, k) -> (batch_size, 64, num_points, k)
        x1 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)

        x = get_graph_feature(x1, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv2(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 64, num_points, k)
        x2 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 64, num_points, k) -> (batch_size, 64, num_points)

        x = get_graph_feature(x2, k=self.k)  # (batch_size, 64, num_points) -> (batch_size, 64*2, num_points, k)
        x = self.conv3(x)  # (batch_size, 64*2, num_points, k) -> (batch_size, 128, num_points, k)
        x3 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 128, num_points, k) -> (batch_size, 128, num_points)

        x = get_graph_feature(x3, k=self.k)  # (batch_size, 128, num_points) -> (batch_size, 128*2, num_points, k)
        x = self.conv4(x)  # (batch_size, 128*2, num_points, k) -> (batch_size, 256, num_points, k)
        x4 = x.max(dim=-1, keepdim=False)[0]  # (batch_size, 256, num_points, k) -> (batch_size, 256, num_points)

        x = torch.cat((x1, x2, x3, x4), dim=1)  # (batch_size, 64+64+128+256, num_points)

        x = self.conv5(x)  # (batch_size, 64+64+128+256, num_points) -> (batch_size, emb_dims, num_points)
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size,
                                              -1)  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size,
                                              -1)  # (batch_size, emb_dims, num_points) -> (batch_size, emb_dims)
        x = torch.cat((x1, x2), 1)  # (batch_size, emb_dims*2)

        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)  # (batch_size, emb_dims*2) -> (batch_size, 512)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)  # (batch_size, 512) -> (batch_size, 256)
        x = self.dp2(x)
        x = self.linear3(x)  # (batch_size, 256) -> (batch_size, 128)
        x = self.linear4(x)  # (batch_size, 128) -> (batch_size, 32)
        x = self.linear5(x)  # (batch_size, 32) -> (batch_size, 1)

        return x