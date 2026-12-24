# 点云降噪赛题 Baseline

## 环境安装
```bash
# 安装计图
conda create -n jittor python=3.9 -y
conda activate jittor
conda install -c conda-forge gcc=10 gxx=10 -y # 确保gcc、g++版本不高于10
conda install -c conda-forge libgomp -y # 确保OpenMP runtime存在

# 安装依赖
python -m pip install -r requirements.txt
pip install jittor numpy trimesh scipy omegaconf point-cloud-utils
```

## 数据准备
1. 将训练数据 `dataset_train.tar.gz` 解压到本目录下：
   ```bash
   tar xzf dataset_train.tar.gz
   ```
   解压后目录：`dataset_train/shapenet/<synset_id>/<model_id>/models/model_normalized.obj`

2. 将测试数据 `dataset_test_noisy.zip` 解压到本目录下：
   ```bash
   unzip dataset_test_noisy.zip
   ```
   解压后目录：`dataset_test_noisy/shapenet/<synset_id>/<model_id>/noisy.npy`

## 训练
```bash
python run.py --task configs/task/train_vm.yaml
```
训练权重保存在 `experiments/` 目录下。

## 推理（生成提交文件）
修改 `configs/task/predict_vm.yaml` 中的 `load_ckpt` 为你的最佳权重路径，然后运行：
```bash
python run.py --task configs/task/predict_vm.yaml
```
降噪结果保存在 `results/` 目录下，格式为 `.npy` (float32, shape (N,3))。

## 打包提交
```bash
cd results/dataset_test_noisy
zip -r ../../result.zip shapenet/
```

## 提交格式
每个测试样本一个 `denoised.npy`，目录结构与测试集一致，打包为 `result.zip`：
```
result.zip
  shapenet/
    <synset_id>/
      <model_id>/
        denoised.npy    # np.float32, shape (N, 3)
```

## 本地评测（需要 GT 数据，仅组委会持有）
```bash
python evaluate.py \
    --pred_dir ./results/dataset_test_noisy \
    --gt_dir ./test_gt \
    --noisy_dir ./dataset_test_noisy \
    --mesh_dir ./dataset_train \
    --workers 8
```

### WSL2 上的 RTX 5050 Laptop

本机发行版注册名为 Ubuntu-22.04，系统实际为 Ubuntu 24.04.3，使用 GCC 13.3、Python 3.9.25、Jittor 1.3.11.0 和 CUDA 12.8。从 `code/` 运行。新建环境时执行以下命令。

```bash
conda create -n computer_graphic python=3.9 pip -y
conda activate computer_graphic
python -m pip install -r requirements.txt 'numpy<2' jittor==1.3.11.0
conda install -c nvidia cuda-nvcc=12.8 cuda-cudart-dev=12.8 libcublas-dev=12.8 libcurand-dev=10.3.9 libnpp-dev=12.3 -y
ln -s lib "$CONDA_PREFIX/lib64"
```

每次启动 shell 后执行以下命令。`conv_opt=1` 只加载 cuBLAS 和 cuRAND。Jittor 这一版本默认将编译目标限制到 sm_90，因此给 NVCC 追加 sm_120，并单独缓存编译结果。

```bash
conda activate computer_graphic
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib
export nvcc_path=$CONDA_PREFIX/bin/nvcc conv_opt=1 cache_name=hw2_sm120
export NVCC_APPEND_FLAGS=-gencode=arch=compute_120,code=sm_120
python run.py --task configs/task/debug.yaml --seed 123
```

`debug` 从训练清单抽取两个 OBJ，batch 为 1，主进程加载并执行 VM 采样。三个清单的末行均无换行符。按有效路径计数，训练、验证和测试各有 15,733、100 和 200 条，均无重复、缺失或跨划分重叠。测试集每例 50,000 点，以包围盒中心计算的半径为 0.9944 至 1.0792，推理直接使用输入坐标。

### 固定验证集与两例推理

从 `code/` 执行。`prepare_validation.py` 读取 `datalist/validate.txt` 的 100 个网格，每个网格按面面积采样 50,000 点。`validation/geometry/` 保存同序面法向、有效掩码、中心和半径。`gaussian` 和 `laplace` 各自复用同一份标准化噪声，目录名表示单位球下每坐标的标准差。`clean.npy` 和 `noisy.npy` 均采用原网格坐标。`full.txt` 包含全部模型，`quick.txt` 每类 5 个，`smoke.txt` 每类 1 个。

`predict_validation.yaml` 默认读取本机两例训练生成的 `experiments/p1/checkpoint_0.pkl`。可将 `load_ckpt` 改为已有 VM 权重，并为每次运行指定独立的 `writer.save_dir`。空变换直接读取 NPY。验证任务启用 `normalize_prediction: true`，用含噪输入的包围盒中心和最大半径映射到单位球，合并 patch 后恢复输入坐标。测试任务默认关闭这项变换。评测时 `--manifest` 指定样本范围，缺少任一文件或指标无效时退出。

```bash
python prepare_validation.py --seed 123
python run.py --task configs/task/predict_validation.yaml --seed 123
base=validation/gaussian/0.010
python evaluate.py --manifest validation/smoke.txt \
  --pred_dir experiments/p3/normalized/$base --gt_dir "$base" \
  --noisy_dir "$base" --mesh_dir ./dataset_train --workers 2
```

### E0 本机训练与快验

先生成固定验证集，再从 `code/` 运行。`train_vm_local.yaml` 使用 `predict.yaml` 中与 VM 相同的训练增强和空推理变换。默认训练 20 轮，每轮取 5,000 个 patch，batch 16，4 个 worker。`trainer.quick_every: 5` 表示每 5 轮和末轮用 `validation/quick.txt` 的 10 例 Gaussian 0.010 做整云快验。默认值 0 关闭快验。`patience: 2` 和 `min_delta: 0.5` 表示连续两次快验较此前最佳分数提升不足 0.5 分就停止，默认 `patience: 0` 关闭早停。

```bash
python run.py --task configs/task/train_vm_local.yaml --seed 123
```

`experiments/e0/checkpoint_0.pkl` 对应第 1 轮。`quick/epoch_010/metrics.json` 记录第 10 轮逐模型指标，`best.pkl` 按快验平均分选择。重跑实验时，在 `configs/system/vm_local.yaml` 和任务的 `writer.save_dir` 中指定新的输出目录。

`trainer.accumulation_steps` 默认为 1。每组按实际 batch 大小加权，尾组单独更新。拆分 batch 会影响 BatchNorm 和 Dropout，E0 使用完整 batch。`trainer.save_state` 默认关闭，开启后每轮原子替换 `training_state.pkl`。将 `trainer.resume_from` 指向该文件可恢复模型、Adam、采样游标和随机状态，`epochs` 仍表示总轮数。`load_ckpt` 只加载模型。跨进程恢复尚未达到逐参数一致，正式长训从共同初始状态开始。

### E0 与积分器

`python run.py --task configs/task/predict_validation.yaml --seed 123` 使用第 30 轮 `experiments/e0_converge/checkpoint_29.pkl`。`configs/model/vm.yaml` 中 `solver` 支持 `euler`、`heun` 和 `midpoint`。`step_weights` 默认为四次等步长，显式指定时各段等时且总和为 1。`patch_batch_size` 指定并行 patch 数，默认沿用原分块大小。FPS 从首点开始，每块按含噪 KNN 中心平移，恢复中心后按归一化平方距离取最近块。平局保留先出现的块，未覆盖点保留输入位置。

### 配对数据实验

在 `code/` 执行 `python run.py --task configs/task/train_e1_b.yaml --seed 123`。替换为 `train_e1_c.yaml` 或 `train_e2.yaml` 运行等方差 Laplace 或同步增强对照。每组 2 轮，每轮 625 次更新后快验。实际筛选时将三份任务的 `load_ckpt` 都指向同一份自建随机初始权重，分别输出到 `experiments/e1_b`、`experiments/e1_c`、`experiments/e2`。

`normal_angle` 以度为单位，超过阈值的顶点法向无效。`shared_time` 让整块共用插值时刻。`distribution` 选择 Gaussian 或 Laplace，两者使用实际标准差 0.020。`sync_samples` 同步变换点对和法向。B/C 共享随机数流，含噪邻域随噪声变化。

### 训练网格法向缓存

在 WSL 的 `code/` 下执行 `python prepare_normals.py --workers 3`，按 `datalist/train.txt` 预计算静态法向。默认读取 `configs/transform/vm_gaussian.yaml`，可用 `--transform` 指定其他配置。B、C 和同步增强组共用 `sample.normal_cache` 指定的 `experiments/normal_cache/`。省略 `normal_cache` 即可关闭缓存。

缓存键包括解析后的顶点、面索引、法向角度阈值和算法版本。修改法向算法时同步更新 `src/data/normal_cache.py` 的版本。零向量保留无效标记。缺失或损坏的条目在采样时重建，多进程通过原子替换发布完整文件。预计算中断后可重复执行同一命令。每次训练仍按原流程读取 OBJ，执行随机采样、加噪、增强与邻域查询。

### 几何加权 VM

`python run.py --task configs/task/train_vm_geo.yaml --seed 123` 在 B 的数据上测试 `normal_ratio: 2`。该值为法向与切向误差权重比，`motion_ratio` 为切向速度正则与切向误差权重比。设为 1 和 0 可复现普通 MSE。快验 `metrics.json` 中 `geometry` 使用固定点序和干净点云的单位球尺度，分别记录法向误差平方均值、切向误差平方均值、切向位移平方均值与有效法向比例。

### 双段速度场

选择 E5 的权重后，在 `configs/model/cvm.yaml` 设定 `vm_checkpoint`、选中的 `normal_ratio`、`motion_ratio`，在 `configs/task/train_cvm.yaml` 选择相应的 transform。执行 `python run.py --task configs/task/train_cvm.yaml --seed 123`。`shared: false` 从同一权重加载两套独立网络，设为 true 复用第一套参数。`handoff_weight` 为中点误差权重，默认 10。`log_components` 将每批四个入口的速度损失和交接误差写入日志。每批 4 块，累积 4 批更新一次。对照实验需分别设置权重和快验输出目录。

### 剩余距离估计

设置 `configs/model/dm.yaml` 的 `cvm_checkpoint` 指向双 VM 的 E6 权重，选择与 E6 一致的数据变换。运行 `python run.py --task configs/task/train_dm.yaml --seed 123`。冻结速度网络，仅训练距离估计器，每批 2 块，累积 8 批。`endpoint_weight` 乘终点坐标误差，`endpoint_ratio` 为该误差的法向和切向权重比。`python run.py --task configs/task/predict_cvm_dm.yaml --seed 123` 使用 `experiments/dm/best.pkl` 对两例验证输入做独立推理。正式实验需要先完成对应父权重训练。
