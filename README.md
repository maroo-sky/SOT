This is the implementation of the SOT-Encoder.


## Set up
```
conda env create -f retivn.yml
```
move to `./src/shape_assembly/models/encoder/pontnet2/poinetnet2_ops_lib`
```
pip install -e .
```
move to `src/shape_assembly/models`
```
git clone https://github.com/ThibaultGROUEIX/ChamferDistancePytorch.git

pip install wandb
```

## Training and Evaluation

#### Dataset Set up
Within the config file located in `./src/config/se3_assembly/`

##### TwoByTwo dataset
```
# please modify the data path to the path of the generated point cloud
data:
    dataset: 'twobytwo'
    root_dir: '/home/dir/datasets/twobytwo/PointCloud/Shape_Data_All_pc'
    train_csv_file: '/home/dir/datasets/twobytwo/PointCloud/Shape_Data_All_pc/stats/Train_all.txt'
    val_csv_file: '/home/dir/datasets/twobytwo/PointCloud/Shape_Data_All_pc/stats/Test_all.txt'
    num_pc_points: 1024
    translation: ''
```

##### ShapeNet dataset
```
# please modify the data path to the path of the generated point cloud
data:
    dataset: 'shapenet'
    root_dir: '/home/dir/datasets/ShapeNet_split'
    num_pc_points: 1024
```

##### Breaking Bad dataset
```
# please modify the data path to the path of the generated point cloud
data:
    dataset: 'breakingbad'
    root_dir: '/home/dir/datasets/BreakingBad'
    num_pc_points: 1024
```

#### Baselines
```
cd src

# for training
python script/se3_assembly/{trin_se3_dgcnn.py, train_se3_finet.py, train_se3_vndgcnn.py}

# for evaluation
python script/se3_assembly/{eval_se3_dgcnn.py, eval_se3_finet.py, eval_se3_vndgcnn.py}
```

#### SOT-Encoder

```
cd src

# for training
python script/se3_assembly/train_se3_sot.py

# for evaluation
python script/se3_assembly/eval_se3_sot.py
```





