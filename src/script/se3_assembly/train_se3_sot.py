"""
train network_A based on partB's ground truth
"""


import os
import warnings
import argparse
import wandb
from copy import deepcopy
# wandb.require("core")

os.environ['TORCH_CUDA_ARCH_LIST']  = '8.6'

# Suppress specific warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*TORCH_CUDA_ARCH_LIST.*')

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch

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
from src.shape_assembly.models.train.se3_assembly.se3_sot import ShapeAssemblyNet_SE3_SOT
import utils
from tqdm import tqdm
import random
import numpy as np

orange = '\033[38;5;214m'
reset = '\033[0m'

def setup(rank, world_size, cfg):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '13013'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

# Todo: set seed
def set_seed():
    # date = datetime.now()
    # args.seed = int(date.strftime("%H%M%S"))
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    # if args.n_gpu > 0:
    torch.cuda.manual_seed_all(1)

def train(rank, world_size, conf):
    set_seed()
    os.makedirs(conf.exp.log_dir, exist_ok=True)
    os.makedirs(conf.exp.vis_dir, exist_ok=True)
    setup(rank, world_size, conf)


    if dist.get_rank() == 0:
        name = 'batch_{}_epoch_{}_lr_{}_wd_{}'.format(conf.exp.batch_size, conf.exp.num_epochs, conf.optimizer.lr, conf.optimizer.weight_decay)
        wandb.init(project='Train_SE3_assembly_SOT_{}'.format(conf.data.dataset), name=name, entity=None)
    #     wandb.define_metric("test/epoch/*", step_metric="test/epoch/epoch")
    #     wandb.define_metric("train/network_A/*", step_metric="train/network_A/step")

    data_features = ['src_pc', 'src_rot', 'src_trans', 'tgt_pc', 'tgt_rot', 'tgt_trans', 'part_valids', 'partA_symmetry_type', 'partB_symmetry_type','predicted_partB_rotation', 'predicted_partB_position', 'predicted_partA_rotation', 'predicted_partA_position']

    network = ShapeAssemblyNet_SE3_SOT(cfg=conf, data_features=data_features)
    network.cuda(rank)
    network = DDP(network, device_ids=[rank])

    # Initialize train dataloader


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

    network_opt = torch.optim.Adam(list(network.parameters()), lr=conf.optimizer.lr,
                                   weight_decay=conf.optimizer.weight_decay)
    val_num_batch = len(val_dataloader)
    print(f"\033[33mNumber of batches in val_dataloader: {len(val_dataloader)}\033[0m")
    print(f"\033[33mNumber of samples in val_data: {len(val_data)}\033[0m")
    train_num_batch = len(train_dataloader)


    val_step = 0
    eval_best = {}
    tr_total_loss, logging_total_loss = 0.0, 0.0
    tr_rot_loss, logging_rot_loss = 0.0, 0.0
    tr_trans_loss, logging_trans_loss = 0.0, 0.0
    tr_strict_loss, logging_strict_loss = 0.0, 0.0

    for epoch in tqdm(range(1, conf.exp.num_epochs + 1)):
        print("\033[1;32m", "Epoch {} In training".format(epoch), "\033[0m")
        train_dataloader.sampler.set_epoch(epoch)
        # val_dataloader.sampler.set_epoch(epoch)

        train_batches = enumerate(train_dataloader, 0)
        val_batches = enumerate(val_dataloader, 0)
        val_fraction_done = 0.0
        val_batch_ind = -1

        # train for every batch
        i=0
        for train_batch_ind, batch in train_batches:
            network.train()
            if train_batch_ind % 50 == 0 and dist.get_rank() == 0:
                print("*" * 10)
                print(epoch, train_batch_ind)
                # print("*" * 10)
            train_fraction_done = (train_batch_ind + 1) / train_num_batch
            train_step = epoch * train_num_batch + train_batch_ind

            log_console = True

            # save checkpoint of network_A and network_B
            if epoch % 10 == 0 and train_batch_ind == 0 and dist.get_rank() == 0:
                with torch.no_grad():
                    os.makedirs(os.path.join(conf.exp.log_dir, conf.data.dataset, 'ckpts'), exist_ok=True)
                    torch.save(network.module.state_dict(),
                               os.path.join(conf.exp.log_dir, conf.data.dataset, 'ckpts', '%d-network.pth' % epoch),
                               _use_new_zipfile_serialization=False)

            network.train()
            for key in batch.keys():
                if key not in ['category_name', 'cut_name', 'shape_id', 'result_id']:
                    batch[key] = batch[key].cuda(non_blocking=True)

            part_predictions = network.module.training_step(batch_data=batch, device=rank, batch_idx=train_batch_ind)
            total_loss = part_predictions["total_loss"]
            rot_loss = part_predictions["rot_loss"]
            trans_loss = part_predictions["trans_loss"]
            strict_loss = part_predictions["strict_loss"]

            if train_batch_ind % 50 == 0 and dist.get_rank() == 0:
                print(total_loss.detach().cpu().numpy())

            step = train_step
            if dist.get_rank() == 0:
                i+=1
                tr_total_loss += total_loss.item()
                tr_rot_loss += rot_loss.item()
                tr_trans_loss += trans_loss.item()
                tr_strict_loss += strict_loss.item()
                # wandb.log({'train/SE(3)SO(3)-VNN/00.total_loss': total_loss.item(),
                #            'train/SE(3)SO(3)-VNN/01.rot_loss': rot_loss.item(),
                #            'train/SE(3)SO(3)-VNN/02.trans_loss':trans_loss.item(),
                #            'train/SE(3)SO(3)-VNN/03.step':step})


            total_loss = total_loss

            # optimize one step
            network_opt.zero_grad()
            total_loss.backward()
            network_opt.step()
        if dist.get_rank() == 0:
            wandb.log({'train/SE(3)SO(3)-VNN/00.total_loss': (tr_total_loss - logging_total_loss) / i,
                       'train/SE(3)SO(3)-VNN/01.rot_loss': (tr_rot_loss - logging_rot_loss) / i,
                       'train/SE(3)SO(3)-VNN/02.trans_loss':(tr_trans_loss - logging_trans_loss) / i,
                       'train/SE(3)SO(3)-VNN/03.strict_loss':(tr_strict_loss - logging_strict_loss) / i,
                       'train/SE(3)SO(3)-VNN/03.step':epoch})
            logging_total_loss = tr_total_loss
            logging_rot_loss = tr_rot_loss
            logging_trans_loss = tr_trans_loss
            logging_strict_loss = tr_strict_loss

        dist.barrier()

        """
        In evaluation mode:
        """

        if epoch % 1 == 0:
            tot = 0
            tot_gd_A = 0
            # tot_gd_B = 0
            tot_r_A = 0
            # tot_r_B = 0
            tot_t_A = 0
            # tot_t_B = 0
            tot_pa_A = 0
            # tot_pa_B = 0
            tot_pa = 0
            tot_t = 0
            tot_r = 0
            tot_gd = 0
            tot_pa_threshold = 0
            tot_CD_A = 0
            # tot_CD_B = 0
            tot_pa_threshold_A = 0
            # tot_pa_threshold_B = 0
            val_batches = enumerate(val_dataloader, 0)
            val_fraction_done = 0.0
            val_batch_ind = -1
            # device = torch.device('cuda:0')

            # train for every batch

            total_loss_epoch = 0
            rot_loss_epoch = 0
            trans_loss_epoch = 0

            set_seed()
            for val_batch_ind, val_batch in val_batches:
                if val_batch_ind % 50 == 0:
                    print("*" * 10)
                    print(epoch, val_batch_ind)
                    print("*" * 10)

                network.eval()
                # network_B.train()

                for key in val_batch.keys():
                    if key not in ['category_name', 'cut_name', 'shape_id', 'result_id']:
                        val_batch[key] = val_batch[key].to(rank)
                with torch.no_grad():

                    part_eval_metric, part_total_loss, part_point_loss, part_rot_loss, part_trans_loss = network.module._loss_function(
                        val_batch, mode='val')
                    GD_A, R_error_A, RMSE_T_A, PA_threshold_A, PA_A, CD_A = part_eval_metric

                    total_loss_epoch += part_total_loss.item()
                    rot_loss_epoch += part_rot_loss.item()
                    trans_loss_epoch += part_trans_loss.item()

                val_step += 1

                tot_gd_A += GD_A.mean()
                # tot_gd_B += GD_B.mean()
                tot_r_A += R_error_A.mean()  # the rotation loss for each batch
                # tot_r_B += R_error_B.mean()   # the rotation loss for each batch
                tot_t_A += RMSE_T_A.mean()
                # tot_t_B += RMSE_T_B.mean()s
                tot_pa_threshold_A += PA_threshold_A.mean()
                # tot_pa_threshold_B += PA_threshold_B.mean()
                tot_pa_A += PA_A.mean()
                # tot_pa_B += PA_B.mean()
                tot_CD_A += CD_A.mean()
                # tot_CD_B += CD_B.mean()

                tot_r = tot_r_A
                # tot_r = tot_r_A
                tot_t = tot_t_A
                # tot_t = tot_t_A
                tot_gd = tot_gd_A
                tot += 1

            if dist.get_rank() == 0:
                print("\033[1;32m", "Epoch {} In validation".format(epoch), "\033[0m")

                print("avg_gd: ", tot_gd / tot)
                print("avg_r: ", tot_r / tot)
                print("avg_t: ", tot_t / tot)

                print("avg_CD_1: ", tot_CD_A / tot)

                log_data = {
                    'test/epoch/00.avg_gd': (tot_gd / tot).item(),
                    'test/epoch/01.avg_r': (tot_r / tot).item(),
                    'test/epoch/02.avg_t': (tot_t / tot).item(),
                    'test/epoch/03.avg_CD_A': (tot_CD_A / tot).item(),
                    'test/epoch/04.total_loss': total_loss_epoch,
                    'test/epoch/05.rot_loss': rot_loss_epoch,
                    'test/epoch/06.trans_loss': trans_loss_epoch,
                    'test/epoch/07.epoch': epoch
                }

                # if dist.get_rank() == 0:
                wandb.log(
                    log_data
                )
                # todo: save best case model during training, instead last epoch model.
                if epoch == 1:
                    eval_best = log_data
                    with torch.no_grad():
                        os.makedirs(os.path.join(conf.exp.log_dir, conf.data.dataset, 'ckpts'), exist_ok=True)
                        torch.save(network.module.state_dict(),
                                   os.path.join(conf.exp.log_dir, conf.data.dataset,  'ckpts', 'best-network.pth'),
                                   _use_new_zipfile_serialization=False)
                else:
                    if log_data['test/epoch/01.avg_r'] <= eval_best['test/epoch/01.avg_r'] and log_data['test/epoch/02.avg_t'] <= eval_best['test/epoch/02.avg_t'] + 0.1:
                        eval_best = log_data
                        with torch.no_grad():
                            os.makedirs(os.path.join(conf.exp.log_dir, conf.data.dataset, 'ckpts'), exist_ok=True)
                            torch.save(network.module.state_dict(),
                                       os.path.join(conf.exp.log_dir, conf.data.dataset, 'ckpts', 'best-network.pth'),
                                       _use_new_zipfile_serialization=False)
                            print('Update New Best Network')

                print("Evaluation Best Epoch")
                print("best_avg_gd: ", eval_best["test/epoch/00.avg_gd"])
                print("best_avg_r: ", eval_best["test/epoch/01.avg_r"])
                print("best_avg_t: ", eval_best["test/epoch/02.avg_t"])
                print("best_avg_CD: ", eval_best["test/epoch/03.avg_CD_A"])

            dist.barrier()
    if dist.get_rank() == 0:
        print("Last Evaluation Best Epoch")
        print("best_avg_gd: ", eval_best["test/epoch/00.avg_gd"])
        print("best_avg_r: ", eval_best["test/epoch/01.avg_r"])
        print("best_avg_t: ", eval_best["test/epoch/02.avg_t"])
        print("best_avg_CD: ", eval_best["test/epoch/03.avg_CD_A"])
    cleanup()

def main(cfg):
    world_size = len(cfg.gpus)

    mp.spawn(train, args=(world_size, cfg), nprocs=world_size, join=True)
    # train(rank=0, world_size=world_size, conf=cfg)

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