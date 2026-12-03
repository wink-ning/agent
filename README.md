# PHEME 多智能体传播仿真

基于 EcoLANG 提供的 PHEME 场景，比较回复概率基线、三维特征融合、交叉门控和 ACT-R 启发式认知映射。动作包括回复源帖和不采取行动。批量实验按事件留出，OASIS 接口可以回放一个示例场景。

## 环境与数据

建议使用 Python 3.11。安装 Python 依赖。

    python -m pip install -r requirements.txt

准备 [EcoLANG](https://github.com/xymou/EcoLANG) 的 data/pheme 目录和本地 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 模型目录。将下面的路径换成实际位置。运行产生的模型特征缓存和实验结果均可留在 runs 目录。

## 运行

生成场景清单和观测窗口特征。

    python calibrated_study.py prepare --data path/to/data/pheme --model path/to/qwen --cache runs/cache --prepared runs/scenes.json

执行六组模型对照、消融和机制检查。

    python run_experiment.py --data path/to/data/pheme --model path/to/qwen --cache runs/cache --pilot runs/scenes.json --output runs/actr

在 OASIS 中回放刚生成的示例。数据库路径应指向一个新文件。

    python run_experiment.py --data path/to/data/pheme --model path/to/qwen --cache runs/cache --pilot runs/scenes.json --output runs/actr --verify-oasis runs/oasis-replay.db

原有概率模型在 calibrated_policy.py，PHEME 仿真入口在 run_pilot.py 和 run_calibrated_oasis.py，新原型在 cognitive_mapping.py 和 actr_engine.py。

实验只用前 10 分钟已回复的用户构造候选集。传播曲线只评价候选用户的后续回复，关注图来自数据集提供的快照。
