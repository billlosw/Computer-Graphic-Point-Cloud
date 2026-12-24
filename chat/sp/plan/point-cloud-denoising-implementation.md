# 点云降噪实施计划

**执行方式**　用户审阅后，在当前会话用 `superpowers:executing-plans` 逐项实施。每步验证通过后勾选 `[x]`，每个任务结束核对设计、计划和实际改动。每完成一个任务提交一次 Git。

**目标**　在本机 8 GB 显存内跑通课程 baseline、几何损失、CVM 和 DM，用配对消融量化精度、时间和显存变化。

**架构**　复用 `run.py` 和 YAML 组装数据、模型和系统。数据层提供同序点对与可选法向，模型层计算速度、距离和积分，系统层管理训练和输出，`evaluate.py` 统一评分。

**技术栈**　WSL2 Ubuntu 24.04.3、Python、Jittor CUDA、NumPy、SciPy、Trimesh、OmegaConf、point-cloud-utils。

**设计依据**　[设计与实验口径](../spec/point-cloud-denoising-design.md)规定数学定义、E0–E9 对照和筛选规则。以下路径均相对 `code/`。

## 全局约束

- 只使用课程数据、原始划分及本实验训练的权重。保持 `train_vm.yaml` 和 `predict_vm.yaml` 可单独运行。
- FP32，种子 123，patch 1,000 点，KNN 16，特征维度 256。有效 batch 16。目标峰值 6.5–7 GiB，实测决定 micro-batch。
- 每组单独保存配置、权重、日志和预测。每次添加配置项同步更新 `README.md` 的取值、单位、默认行为和命令。
- 每项修改先沿入口检查相关调用方，先用小样本复现问题或建立数值基准，再做改动和回归。遇到改变监督目标、接口职责或实验范围的取舍，先与用户确认并同步两份文档。

## 重点检查

| 风险 | 验收条件 | 任务 |
|---|---|---|
| NPY 误走网格增强、逆变换遗漏 | 零速度下整云逐点还原，文件键与输入一致 | 2、4 |
| 显存不足或累积更新改变训练预算 | 每次更新处理相同有效样本数，记录显存与参数差异 | 3 |
| 非均匀缩放、退化面或顶点导致法向错误 | 法向垂直于变换后的切面，无效点退回 MSE | 5、6 |
| 双 VM 交接错误或冻结后 DM 梯度中断 | 常速度命中交接点和终点，DM 有梯度，CVM 参数固定 | 7、8 |
| 评测只取交集导致遗漏样本 | 逐键核对预测、GT、输入、网格和有效 P2S 数 | 2、10 |

## 任务 1 · P0 环境与数据基准

涉及 `README.md`、`requirements.txt`、`datalist/*.txt`、`configs/task/debug.yaml`。产物为 `experiments/<run_id>/` 下的环境记录和样本清单。

- [x] 在 WSL2 记录 `nvidia-smi`、`nvcc --version`、`gcc --version`、Python、可用内存和磁盘。优先按 starter 的 Python 3.9 配置独立环境，核实编译器能为本机计算能力 12.0 生成代码。用 Jittor 实际编译并执行 CUDA 前向、反传、KNN 和 scatter，记录通过的版本组合。
- [x] 检查 `requirements.txt` 与运行时导入，核对 `tqdm`、`point-cloud-utils`。跑 `python run.py --task configs/task/debug.yaml --seed 123` 的小样本配置，确认 OBJ 加载与采样在 WSL2 正常。
- [x] 逐键检查三个清单和对应 OBJ、NPY，核实 15,733 / 100 / 200 条、重复项、文件缺失、交集、类别分布和点数。保存结果，调查与课件的差异。记录测试输入包围盒和半径，确定统一的推理坐标设置。

## 任务 2 · P1 建立固定验证集并打通推理

涉及 `src/data/{utils,datapath,augment}.py`、`src/system/vm.py`、`configs/task/predict_vm.yaml`、`configs/transform/predict.yaml`、`evaluate.py`。新增 `prepare_validation.py`、`configs/data/validation.yaml` 和 `configs/task/predict_validation.yaml`。复用 `sample_vertex_groups` 和 `evaluate_single`。

- [x] 从训练清单选两个 OBJ，以 batch 1、单轮跑通原 VM，保存独立的冒烟测试权重。用一个真实测试 NPY 追踪 `NpyLazyAsset.load → transform → process_fn → predict_step → VMWriter`。原预测任务引用 `vm` 变换，确认采样器收到缺少网格的输入后，改接已有空推理变换 `predict`。用同一权重检查 NPY 无二次采样、无额外加噪。
- [x] 定义 `prepare_validation.py --seed 123`。按类别和模型标识稳定排序后固定抽样，每类选 5 个快验模型。每个模型固定采样 50,000 个干净点并保存法向、掩码、中心和半径。噪声在单位球生成，再还原至原网格坐标。每种分布复用标准化随机样本生成三档噪声。保存 `validation/<分布>/<标准差>/shapenet/<synset>/<model>/{clean,noisy}.npy` 和独立清单。
- [x] 用 `python run.py --task configs/task/predict_validation.yaml --seed 123` 跑两例。配置 `load_ckpt` 指向小样本权重，writer 使用相对输入路径和 `save_name: denoised`。按实际落盘位置确定 `pred_dir`。检查 `float32 (N,3)`、有限值、输入顺序和坐标范围。
- [x] 分别用 GT 和原噪声作预测，传入 `evaluate.py` 的 `--pred_dir`、`--gt_dir`、`--noisy_dir`、`--mesh_dir ./dataset_train`。GT 对自身 CD 应接近零，含噪输入对自身改善得分应为零。故意漏掉一个临时预测，确认评测前检查能指出缺失键。保留原评分公式。

## 任务 3 · P0/P1 测吞吐量并训练 E0

- [x] 验证时按含噪输入计算单位球变换，整云合并后恢复原坐标。测试集保留恒等映射。用零速度和两例验证集检查坐标与点序。

涉及 `src/system/spec.py` 的 `DummySystem.train`、`run.py`、`configs/{data/train,task/train_vm,system/vm}.yaml`。新增本机配置 `configs/{data/train_local,task/train_vm_local}.yaml`，沿用现有训练循环。

- [x] 先以 2 个 patch 跑前向、反传、Adam 更新和保存重载。逐级测试 4、8、16。对 VM、后续 CVM 和 DM 各自记录编译时间、稳态显存峰值、每秒 patch 数和同步后每次有效更新耗时。推理另测 4、8、16。显存超限则减半并从最后有效状态重试。
- [x] 给 `trainer` 增加 `accumulation_steps`，默认 1。每组清梯度一次，每个 micro-batch 按实际样本占比反传，最后更新一次。固定输入、监督点和状态，对比整批与分批的一次参数更新，检查尾批和批统计差异。无法验证等价时统一各对照的实际 batch 并披露差异。
- [x] 保持 `load_ckpt` 加载模型用于推理或新的微调。续训独立保存模型、Adam 状态、epoch、更新计数、采样顺序及可恢复的随机状态。用连续两轮和首轮后重启对照下一批样本及参数。若不能复现，短程结果只用于选型，长训各组从相同初始状态起跑。
- [x] 在候选 batch 下预热并测至少 50 次有效更新。按设计第 4 节计算 E0、每组 1,250 次更新和 600 个验证输入的成本。首轮结束复核 ETA。出现数据等待时比较 2、4、8 个 worker 的吞吐和 WSL 内存，再固定配置。
- [x] 默认设置能运行时执行 `python run.py --task configs/task/train_vm.yaml --seed 123`，否则用 `train_vm_local.yaml` 记录调整。按 20 轮 × 5,000 个 patch 的预算训练，每 5 轮及末轮快验，连续两次提升不足 0.5 分时停止。E0 从第 6 轮的 3,750 次更新续训 8 轮，首轮结束核对权重和 Adam 步数，保存最佳权重和最终权重。先存一份固定输入、FPS 索引及逐点输出，供任务 4 对照。

E0 追加训练至第 40 轮早停。第 30 轮快验 30.5296，固定 `experiments/e0_converge/checkpoint_29.pkl`，以 `reference.npz` 核对推理。

## 任务 4 · P2 解耦求解器和 patch 推理

涉及 `src/model/vm.py`、新文件 `src/model/solver.py` 和 `src/model/patch.py`、`configs/model/vm.yaml`。保留 `denoise_langevin_dynamics` 的原返回形式和旧配置默认值。

- [x] 记录原函数四步更新及 `patch_based_denoise` 的中心、邻域和最终选择。用常速度、零速度和线性场建立数值参照。对 $v(x)=x$、$x_0=1$、$h=1$，Euler 应为 2，Heun 和 Midpoint 应为 2.5。
- [x] 在 `vm.py` 提供 `velocity(points) → jt.Var[B,M,3]`。在 `solver.py` 定义 `integrate(points, fields, distance, method, weights) → jt.Var[B,M,3]`，`fields` 按段排列，`distance` 为可广播的 `[B,1,1]`。校验权重和为 1、分段时间相等。梯度开关由调用方控制。检查 NFE 和每段调用次序。
- [x] 将 FPS、KNN、`patch_based_denoise` 移入 `patch.py`，沿用已有参数，增加 `patch_batch_size` 控制并行块数。对固定索引逐点比对重构前后结果，检查尾批、平局、重叠及未覆盖点。零速度在非零中心和非单位尺度下应恢复原坐标，FP32 单位球最大绝对差目标 $10^{-5}$。
- [x] 用 E0 原权重跑 `python run.py --task configs/task/predict_vm.yaml --seed 123` 的小样本版本。通过整云一致性检查后再启用其他积分策略。

固定 FPS 和网络输出后，50,000 点重放最大差为 0。独立 GPU 前向超过目标容差，原版自身重跑最大差 0.000259，保留此限制。

## 任务 5 · P3 构造 B、C 和同步增强

涉及 `src/data/{asset,utils,augment,dataset}.py`、`src/model/vm.py` 的 `process_fn` 和 `configs/transform/{vm,vm_gaussian,vm_laplace}.yaml`。在原数据通路增加可选 `normal [B,M,3]`、`normal_valid [B,M,1]`、`t [B,1,1]`，形状以合并 patch 维后为准。

- [x] 用单个平面、直角折痕和退化面检查法向。按设计第 2 节生成顶点与面法向，传给现有采样器并保存同序结果。验证角度阈值、法向翻转、无效掩码和 patch 索引对齐。
- [x] B、C 使用共享 `t` 和相同端点标准差。验证 `t=0`、`t=1`、中点插值、共同中心平移和实际噪声方差。用固定种子重复抽样，逐项对比两组模型编号、干净点和监督索引。A 继续走原始逐点时间分支。
- [x] 在同步增强分支验证旋转、非均匀缩放后法向与切向点积接近零，点对位移按同一线性矩阵变化。通过 `process_fn` 和 `_collate_fn` 核查训练与验证字段一致。
- [x] 在 WSL 预计算训练网格法向，核对命中、失效、损坏恢复、同种子训练字段和同样本耗时。
- [ ] 生成 E1-B、E1-C 和 E2 的任务配置，按设计各跑 1,250 次更新，每 625 次快验。保存同一初始权重和数据顺序。记录 B/C 分布对照、B/E2 增强对照，固定后续增强选择。

## 任务 6 · P4 验证几何损失 E3–E5

新增 `src/model/geometry.py`，接入 `src/model/vm.py` 的 `get_supervised_loss` 和 `configs/model/vm_geo.yaml`、`configs/task/train_vm_geo.yaml`。沿用系统的 `loss` 键，诊断值单独记录。

- [x] 定义 `geometry_loss(error, normal, valid, ratio, motion=None, motion_ratio=0) → jt.Var`。用 $n=(0,0,1)$、$e=(3,4,2)$ 验证法向项 4、切向项 25、普通 MSE 29。检查法向翻转、无效值回退、$r=1$ 时的数值和梯度。运动项使用预测速度。
- [x] 同步抽取 128 个监督点及法向。仅 VM 速度损失应用一次 `dsm_sigma` 缩放。用同一组权重和样本验证 A 与普通 MSE 分支的一致性。
- [x] 在固定验证结果上计算 $E_n,E_t,M_t$ 和有效点比例。GT 预测的前两项应接近零，原输入预测的运动项应为零。检查配对顺序及单位球尺度。
- [ ] 按设计筛选 E3 的 $r=1,2,4$ 和 E4 的正则比 0、0.25。只有完全相同的条件才能复用已有结果。若普通 MSE 领先，仍保留表现最好的非平凡几何组做 E5，报告实测差异。
- [ ] E5 普通 MSE 与几何组各训练至 约 6,250 次有效更新。相同轮次快验，保存配对分差、各类退化案例和选定权重。记录 E6 使用的唯一父权重。

## 任务 7 · P5 耦合微调 E6

新增 `src/model/cvm.py`、`configs/model/cvm.yaml`、`configs/task/train_cvm.yaml`，在 `src/model/parse.py` 注册 `CoupledVelocityModule`。沿用 `ModelSpec` 的批处理、训练和预测接口。

- [ ] 用常速度验证 $t=0,0.5,1$ 时的两段交接点和终点。两个 VM 从同一个 E5 加载，核对初值相同、参数独立，第二段接收第一段实际输出。检查仅对第二段终点求导时第一段能收到梯度。
- [ ] 通过 `integrate` 分段执行两步 Euler。记录每次入口速度损失和交接误差，按设计第 3 节组合。用同一个 VM 重复调用构造参数共享对照，保持 NFE、样本、父权重和更新次数一致。
- [ ] 从 micro-batch 1 测完整反传，目标 4。两组各先跑 1,250 次，按快验规则同步追加。记录每组总 GPU 时间、均值、分类分差及最佳权重。

接口预检以 E0 第 30 轮为临时输入，两段各 28 组参数更新，micro-batch 1 和 4 均完成反传。正式 E6 仍依赖 E5 选型。

## 任务 8 · P6 剩余距离估计 E7

新增 `src/model/dm.py`、`configs/model/dm.yaml`、`configs/task/train_dm.yaml` 和 `configs/task/predict_cvm_dm.yaml`。在 `src/model/parse.py` 注册组合模型，复用 `feature.py` 的特征提取和 `solver.py`。

- [x] 定义 `DistanceModule.execute(points) → jt.Var[B,1,1]`。检查 `FeatureExtraction` 的尺度处理，输入保留单位球尺度。池化后回归一个比例。构造不同 $t$ 的 batch，逐块验证目标 $1-t$，检查广播和调用次数。
- [x] 冻结 E6 参数及运行统计，优化器仅接收 DM 参数。只打开终点损失，使用非零常速度和偏离目标的比例，验证 DM 梯度有限且非零。更新后比较 CVM 权重及统计量。
- [ ] 从 micro-batch 1 实测四步反传，目标 2。若 1 仍超限，先定位 KNN 中间张量和计算图峰值，需改变训练目标时重新确认。分别以普通和加权终点训练，对照同权重 $d=1$。重载组合权重验证只给含噪输入即可预测。

预检使用 E0 初始化的双 VM 跑通 micro-batch 1、2，冻结的 64 项完全一致，组合权重单独加载后两例各输出 50,000 点。正式 E7 对照仍等待 E6 权重。

## 任务 9 · P7 求解器和推理性能 E8–E9

涉及 `src/model/{solver,patch}.py`、`configs/model/` 和 `configs/task/predict_cvm_dm.yaml`。

- [ ] 固定权重、输入、FPS 和合并规则。按设计第 3 节比较 NFE 为 4 的三种求解器，再单列步数与非均匀调度。记录实际网络调用、DM 开销、CD、P2S 和整云耗时。
- [ ] 分段计时 FPS、KNN、网络积分、合并与写盘。用原合并作参照，按原始点索引对候选归约，批量取回最佳 patch 的坐标，消除逐点 `.item()` 和稠密选择矩阵。固定平局次序，检查未覆盖和重复索引。
- [ ] 逐点核对精度、点数和顺序后，预热并重复计时，报告相同 batch 的耗时中位数、峰值显存和优化前后差值。单独测批量变化的吞吐，保留正确性通过且有收益的实现。

## 任务 10 · P7 完整评测和交付

涉及 `evaluate.py`、`README.md`、`experiments/<run_id>/`、`results/<run_id>/`。按设计第 4 节冻结入围配置。

- [ ] 对每组核实 100 个模型 × 2 种分布 × 3 档噪声。复用时核对输入摘要、配置、权重和采样索引。逐键确认双向 CD、P2S、几何诊断和评分，分别汇总全量、独立 90 个模型、已见类与未见类。
- [ ] 保存配对差值、训练曲线、耗时显存表和同视角降噪图。列出改善与退化案例。报告中标明每张图表的运行编号、样本、噪声、权重和评测命令，区分短程筛选与完整实验。
- [ ] 对照核实后的 test 清单执行最终预测。逐文件检查有限值、`float32 (N,3)`、同点数和原坐标系。需要打包时设置 `writer.save_dir` 为独立的 `results` 输出位置、`save_name` 为 `denoised`，核对压缩包根目录直接包含 `shapenet/<synset>/<model>/denoised.npy`。
- [ ] 从 README 重走 baseline 与改进模型的训练、权重加载、预测和评测小样本流程。核对任务勾选、实际偏差、源码改动及交付清单，整理建议提交说明。
