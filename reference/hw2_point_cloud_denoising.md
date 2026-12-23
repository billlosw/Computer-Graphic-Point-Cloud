# 计算机图形学第二次大作业 · 基于深度学习的点云降噪

整理自[习题课课件](hw2_point_cloud_denoising.pptx)第 17–22 页，任务定义和 baseline 说明补充自第 6、16 页。

## 任务与限制（第 6、18、22 页）

给定含噪点云，网络为每个点预测位移。将位移加到原坐标上，使点靠近真实表面，同时保留点数和表面采样分布。

- **基础要求**：训练课程提供的 baseline，完成训练和推理实验。
- **提高要求**：在 baseline 上改进网络，提高降噪效果和评测得分。
- **框架和数据**：深度学习框架仅限计图（Jittor）。只能使用课程提供的数据集，禁止使用预训练模型。

课件第 16 页给出的 baseline 使用单个 `VelocityModule`，推理时做 4 步 Euler 积分，每步更新 `x += v / 4`。可选改进方向包括耦合多个速度模块、用 `DistanceModule` 控制步长，或调整网络结构、训练策略和步数调度。

## ShapeNet 子集（第 19 页）

| 划分 | 样本数 | 数据 |
| --- | ---: | --- |
| train | 15,732 | 干净网格 `model_normalized.obj` |
| validate | 99 | 与训练集相同结构的干净网格 |
| test | 199 | 含噪点云 `noisy.npy`，`float32`，形状 `(N, 3)` |

共 14 类物体，训练集覆盖 13 类，测试集覆盖 12 类。每个点云约 50,000 个点。归一化到单位球后，噪声水平为 $\sigma \in [0.005, 0.020]$。

本项目以 `code/` 为工作目录，保留课件指定的相对路径。

```text
dataset_train/shapenet/<synset>/<model>/models/model_normalized.obj
dataset_test_noisy/shapenet/<synset>/<model>/noisy.npy
```

## 评测（第 20–22 页）

**Chamfer Distance（CD）** 衡量预测点云 $A$ 与干净点云 $B$ 的分布差异。根据 GT 点云确定单位球归一化变换，对预测点云施加同一变换。分别计算两个方向的平均最近邻平方距离，再相加。

$$
\mathrm{CD}(A,B)=
\frac{1}{|A|}\sum_{a\in A}\min_{b\in B}\|a-b\|_2^2
+\frac{1}{|B|}\sum_{b\in B}\min_{a\in A}\|b-a\|_2^2
$$

**Point-to-Surface（P2S）** 衡量预测点云 $P$ 与真实网格表面 $S$ 的贴合程度。对每个点查询网格表面上的最近点，计算平方距离并取平均。可用 BVH 加速查询。

$$
\mathrm{P2S}(P,S)=\frac{1}{|P|}\sum_{p\in P}\min_{q\in S}\|p-q\|_2^2
$$

两项距离越小越好，作业分数与 CD、P2S 的改善程度正相关。本地评测需自行准备真值（GT），可从提供的训练集中划分样本。

## 提交内容（第 22 页）

- **代码**：提交基于课程 baseline 改进的 Jittor 代码，包含完整的训练和推理流程。
- **报告**：描述方法和实验设置，展示降噪结果，给出 CD、P2S 指标并分析结果。实验须可复现。
