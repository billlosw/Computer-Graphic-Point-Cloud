# 计算机图形学 HW2 · 点云降噪

开始任务前先读[作业要求](reference/hw2_point_cloud_denoising.md)。课程要求以[原课件](reference/hw2_point_cloud_denoising.pptx)第 17–22 页为准。环境安装和运行示例见 [starter README](code/README.md)。

使用 Jittor，在课程提供的 baseline 上训练和改进。只用课程数据，禁止使用预训练模型。保留可单独运行的 baseline，便于在相同条件下比较改进效果。

## 目录和入口

实现放在 `code/` 下，运行命令前进入该目录。先沿 `run.py` 和任务配置查找现有实现及调用方，再在对应模块补充功能。

| 路径（相对 `code/`） | 职责 |
| --- | --- |
| `run.py`、`configs/task/` | 选择运行模式，组装数据、变换、模型和训练系统 |
| `configs/{data,transform,model,system}/` | 管理各组件参数，实验差异通过配置体现 |
| `src/data/` | 读取数据、采样、加噪和坐标变换 |
| `src/model/` | 特征提取、网络结构和前向计算 |
| `src/system/` | 组织训练、验证和推理，管理权重和预测结果 |
| `evaluate.py` | 按统一口径计算 CD、P2S 和得分 |

保留 `datalist/` 中的原始划分和[数据目录结构](reference/hw2_point_cloud_denoising.md)。按 `<synset>/<model>` 对齐输入、预测和真值。将派生数据、权重和预测结果写到独立目录，避免覆盖原始数据或先前实验。

## 代码可读性

- 让读者能从任务配置找到报告中每个方法的实现。沿用 starter 的组件接口和命名，复用已有流程，避免复制整套训练脚本。
- 函数按算法步骤划分。用能区分含噪点、干净点、速度和位移的变量名。将邻域查询、特征聚合、坐标更新等复杂操作拆成有含义的中间结果。
- 在关键接口说明张量形状、坐标系和单位。对归一化与逆变换、监督目标和积分步长，注释说明公式与代码的对应关系及选择依据。
- 将影响实验结果的超参数放在对应配置中。新增配置项时说明取值含义，并同步更新受影响的运行说明。

## 实验与提交检查

从 `code/` 运行 starter。训练后，将 `configs/task/predict_vm.yaml` 的 `load_ckpt` 指向本次实验选定的权重，再执行推理。

```bash
python run.py --task configs/task/train_vm.yaml
python run.py --task configs/task/predict_vm.yaml
```

1. 修改后先用少量样本跑通受影响的流程。检查预测坐标是否有限、点数是否与输入一致、输出是否恢复到输入坐标系。
2. 本地评测使用有真值的留出样本。比较 baseline 与改进方法时固定样本、噪声和评测设置。记录运行命令、环境、随机种子、配置、权重、样本编号及实测指标，区分原始距离和换算得分。报告中的图表应能追溯到对应实验。
3. 核对实际输出路径。[默认推理配置](code/configs/task/predict_vm.yaml) 使用 `writer.save_dir: tmp_predict` 和 `writer.save_name: predict`，而 `evaluate.py` 默认读取 `denoised.npy`。按 README 打包时，将这两项分别设为 `results` 和 `denoised`，核对每个测试样本都有一个 `float32`、形状为 `(N, 3)` 的数组。
4. 课件要求提交改进代码和报告，报告须包含降噪结果及 CD、P2S 分析。若按 starter 说明另行打包 `result.zip`，压缩包内路径应为 `shapenet/<synset>/<model>/denoised.npy`，根目录直接放 `shapenet/`。
