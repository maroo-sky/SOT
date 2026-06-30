import os
import pdb
import warnings
import argparse
import wandb
import matplotlib.pyplot as plt

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch
import torch.nn.functional as F

import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '../../..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.append(os.path.join(BASE_DIR, '..'))
# sys.path.append(os.path.join(BASE_DIR, '../shape_assembly'))
from src.shape_assembly.config import get_cfg_defaults



from src.shape_assembly.datasets.dataloader.BB import BreakingBad
from src.shape_assembly.datasets.dataloader.SN import ShapeNet
from src.shape_assembly.datasets.dataloader.TBT import TBTDataset
from src.shape_assembly.models.train.se3_assembly.se3_vndgcnn import ShapeAssemblyNet_SE3_VNDGCNN

import random
import numpy as np
import pandas as pd

orange = '\033[38;5;214m'
reset = '\033[0m'

def setup(rank, world_size, cfg):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '52997'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def set_seed():
    # date = datetime.now()
    # args.seed = int(date.strftime("%H%M%S"))
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    # if args.n_gpu > 0:
    torch.cuda.manual_seed_all(1)

def bgs(d6s):
    bsz = d6s.shape[0]
    b1 = F.normalize(d6s[:, :, 0], p=2, dim=1)
    a2 = d6s[:, :, 1]
    b2 = F.normalize(a2 - torch.bmm(b1.view(bsz, 1, -1), a2.view(bsz, -1, 1)).view(bsz, 1) * b1, p=2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=1).permute(0, 2, 1)

def save_results_csv(path, gd, r, t, cd, pa, start_index: int = 0):
    # 1) CPU numpy로 변환 + 1D 평탄화
    to_np = lambda x: (x.detach().flatten().cpu().numpy()
                       if isinstance(x, torch.Tensor) else np.asarray(x).flatten())
    gd, r, t, cd, pa = map(to_np, (gd, r, t, cd, pa))
    N = len(gd)
    assert len(r)==N and len(t)==N and len(cd)==N  and len(pa)==N, "All result arrays must have same length."

    # 2) 샘플 번호 열 (0부터면 start_index=0, 1부터면 1)
    sample_id = np.arange(start_index, start_index + N, dtype=np.int64)

    # 3) DataFrame → CSV
    df = pd.DataFrame({
        "sample_id": sample_id,
        "gd": gd,
        "r": r,
        "t": t,
        "cd": cd,
        "pa": pa,
    })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)



def train(rank, world_size, conf):
    set_seed()
    # create the log_file
    os.makedirs(conf.exp.log_dir, exist_ok=True)

    # create the vis file
    os.makedirs(conf.exp.vis_dir, exist_ok=True)

    setup(rank, world_size, conf)

    data_features = ['src_pc', 'src_rot', 'src_trans', 'tgt_pc', 'tgt_rot', 'tgt_trans', 'part_valids',
                     'partA_symmetry_type', 'partB_symmetry_type', 'predicted_partB_rotation',
                     'predicted_partB_position', 'predicted_partA_rotation', 'predicted_partA_position']

    network = ShapeAssemblyNet_SE3_VNDGCNN(cfg=conf, data_features=data_features)
    network.cuda(rank)


    # Load pretrained weights for network_B
    # pdb.set_trace()
    network.load_state_dict(torch.load(os.path.join(conf.exp.log_dir, 'ckpts', 'best-network.pth')))

    for param in network.parameters():
        param.requires_grad = False


    if conf.data.dataset == 'twobytwo':
        # Initialize train dataloader
        train_data = TBTDataset(
            data_root_dir=conf.data.root_dir,
            data_csv_file=conf.data.train_csv_file,
            data_features=data_features,
            num_points=conf.data.num_pc_points
        )
        train_data.load_data()

        print('Len of Train Data: ', len(train_data))

        train_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank)
        train_dataloader = DataLoader(
            dataset=train_data,
            batch_size=conf.exp.batch_size,
            num_workers=conf.exp.num_workers,
            pin_memory=True,
            shuffle=False,
            drop_last=False,
            sampler=train_sampler
        )

        # Initialize val dataloader
        val_data = TBTDataset(
            data_root_dir=conf.data.root_dir,
            data_csv_file=conf.data.val_csv_file,
            data_features=data_features,
            num_points=conf.data.num_pc_points
        )
        val_data.load_data()

        # Output the distribution of the validation data
        print('Len of Val Data: ', len(val_data))

        val_sampler = DistributedSampler(val_data, num_replicas=world_size, rank=rank)
        val_dataloader = DataLoader(
            dataset=val_data,
            batch_size=conf.exp.batch_size,
            num_workers=conf.exp.num_workers,
            pin_memory=True,
            # shuffle=True,
            shuffle=False,
            drop_last=False,
            sampler=val_sampler
        )

    elif conf.data.dataset == 'shapenet':
        # Initialize train dataloader
        train_data = ShapeNet(
            data_root_dir=conf.data.root_dir,
            data_csv_file=conf.data.train_csv_file,
            data_features=data_features,
            num_points=conf.data.num_pc_points,
            subset='train'
        )
        train_data.load_data()

        print('Len of Train Data: ', len(train_data))

        train_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank)
        train_dataloader = DataLoader(
            dataset=train_data,
            batch_size=conf.exp.batch_size,
            num_workers=conf.exp.num_workers,
            pin_memory=True,
            shuffle=False,
            drop_last=False,
            sampler=train_sampler
        )

        # Initialize val dataloader
        val_data = ShapeNet(
            data_root_dir=conf.data.root_dir,
            data_csv_file=conf.data.val_csv_file,
            data_features=data_features,
            num_points=conf.data.num_pc_points,
            subset='test'
        )
        val_data.load_data()

        # Output the distribution of the validation data
        print('Len of Val Data: ', len(val_data))

        val_sampler = DistributedSampler(val_data, num_replicas=world_size, rank=rank)
        val_dataloader = DataLoader(
            dataset=val_data,
            batch_size=conf.exp.batch_size,
            num_workers=conf.exp.num_workers,
            pin_memory=True,
            # shuffle=True,
            shuffle=False,
            drop_last=False,
            sampler=val_sampler
        )

    elif conf.data.dataset == 'breakingbad':

        train_data = BreakingBad(
            data_root_dir=conf.data.root_dir,
            data_fn='data_split/everyday.train.txt',
            data_features=data_features,
            num_points=conf.data.num_pc_points,
            min_num_part=conf.data.min_num_part,
            max_num_part=conf.data.max_num_part,
            shuffle_parts=True,
            overfit=conf.data.overfit
        )

        train_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank)

        train_dataloader = DataLoader(
            dataset=train_data,
            batch_size=conf.exp.batch_size,
            num_workers=conf.exp.num_workers,
            pin_memory=True,
            shuffle=False,
            drop_last=False,
            sampler=train_sampler
        )

        val_data = BreakingBad(
            data_root_dir=conf.data.root_dir,
            data_fn='data_split/everyday.val.txt',
            data_features=data_features,
            num_points=conf.data.num_pc_points,
            min_num_part=conf.data.min_num_part,
            max_num_part=conf.data.max_num_part,
            shuffle_parts=False,
            overfit=conf.data.overfit
        )

        val_sampler = DistributedSampler(val_data, num_replicas=world_size, rank=rank)

        val_dataloader = DataLoader(
            dataset=val_data,
            batch_size=conf.exp.batch_size,
            num_workers=conf.exp.num_workers,
            pin_memory=True,
            # shuffle=True,
            shuffle=False,
            drop_last=False,
            sampler=val_sampler
        )

    print(f"\033[33mNumber of batches in val_dataloader: {len(val_dataloader)}\033[0m")
    print(f"\033[33mNumber of samples in val_data: {len(val_data)}\033[0m")

    # === Evaluation ===
    tot, tot_gd, tot_r, tot_t, tot_PA, tot_CD, tot_CD_B = 0., 0., 0., 0., 0., 0., 0.

    network.eval()

    all_gd, all_r, all_t, all_cd, all_pa = [], [], [], [], []
    set_seed()
    network.iter_counts = 0
    for val_batch_ind, val_batch in enumerate(val_dataloader):
        for key in val_batch.keys():
            if key not in ['category_name', 'cut_name', 'shape_id', 'result_id']:
                val_batch[key] = val_batch[key].to(rank)
        with torch.no_grad():

            part_eval_metric, part_total_loss, part_point_loss, part_rot_loss, part_trans_loss = network._loss_function(data_dict=val_batch, mode="val", iter_counts=network.iter_counts, only_eval=True)
            GD_A, R_error_A, RMSE_T_A, PA_threshold_A, PA_A, CD_A = part_eval_metric

            network.iter_counts += len(val_batch['tgt_pc'])

            all_gd.append(GD_A.detach().cpu())
            all_r.append(R_error_A.detach().cpu()) # [B]
            all_t.append(RMSE_T_A.mean(dim=1).squeeze().detach().cpu()) # [B, 2, 1] --> [B]
            all_cd.append(CD_A.view(-1, 2).mean(dim=1).detach().cpu()) # [2B] --> [B]
            all_pa.append(PA_A.view(-1, 2).mean(dim=1).detach().cpu()) # [2B] --> [B]

            tot += 1
            tot_gd += GD_A.mean()
            tot_r += R_error_A.mean()
            tot_t += RMSE_T_A.mean()
            tot_PA += PA_A.mean()
            tot_CD += CD_A.mean()

    result_dir = os.path.join(conf.exp.log_dir, 'sample_wise_results_se3_vndgcnn.csv')
    all_gd = torch.cat(all_gd, dim=0)
    all_r = torch.cat(all_r, dim=0)
    all_t = torch.cat(all_t, dim=0)
    all_cd = torch.cat(all_cd, dim=0)
    all_pa = torch.cat(all_pa, dim=0)
    save_results_csv(result_dir, all_gd, all_r, all_t, all_cd, all_pa, start_index=0)

    if dist.get_rank() == 0:
        print(f"\033[1;32m[Eval Results]\033[0m")
        print(f"avg_gd: {tot_gd / tot}")
        print(f"avg_r: {tot_r / tot}")
        print(f"avg_t: {tot_t / tot}")
        print(f"avg_PA: {tot_PA / tot}")
        print(f"avg_CD: {tot_CD / tot}")

    dist.barrier()
    cleanup()


def main(cfg):
    world_size = len(cfg.gpus)

    # mp.spawn(train, args=(world_size, cfg), nprocs=world_size, join=True)
    train(rank=0, world_size=world_size, conf=cfg)
if __name__ == '__main__':

    # wandb.login()

    parser = argparse.ArgumentParser(description="Training script")
    parser.add_argument('--cfg_file', default='', type=str)
    parser.add_argument('--gpus', nargs='+', default=-1, type=int)

    args = parser.parse_args()
    args.cfg_file = os.path.join(PROJECT_ROOT, 'src/config/se3_assembly', args.cfg_file)
    # args.cfg_file = os.path.join('./config', args.cfg_file)

    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.cfg_file)

    cfg.gpus = cfg.exp.gpus

    cfg.freeze()
    print(cfg)

    main(cfg)
















































