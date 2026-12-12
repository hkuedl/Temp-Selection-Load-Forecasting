# 预测基线

各模型的源码按名称集中在独立目录中。主方法的六种预测骨干仍位于项目根目录的 `model/`。

```text
benchmark/
├── vanilla/        # 原 hongtao：标准化设计矩阵的 OLS
│   └── model.py
├── recency_l48/    # 历史温度特征 + 48 小时滞后负荷
│   ├── model.py
│   └── baseline.py
├── hdd_cdd_bpnn/
│   ├── model.py
│   └── baseline.py
├── dflnet/         # 原 dflnet_t
│   ├── model.py
│   ├── config.py
│   ├── data.py
│   ├── baseline.py
│   └── run.py
├── fnn_spline/
│   ├── model.py
│   ├── config.py
│   ├── data.py
│   ├── baseline.py
│   └── run.py
└── tft/            # 原 tft_direct24
    ├── model.py
    ├── config.py
    ├── data.py
    └── baseline.py
```

每个目录还包含 `__init__.py`。

- `model.py`：模型结构、特征及拟合/预测接口。
- `config.py`：模型专用配置和命令行参数。
- `data.py`：模型专用数据窗口、特征及划分。
- `baseline.py`：独立实验流程，或使用共享 DataModule 的输入适配与辅助函数。
- `run.py`：可单独执行的入口。

Vanilla 使用共享 DataModule 和 notebook 的通用基线流程，只需要 model.py；Recency-L48、HDD/CDD-BPNN 另有输入适配函数，不额外拆出 config/data 文件。Vanilla 的温度和负荷使用 DataModule 仅根据训练段拟合的标准化参数；OLS 设计矩阵的 StandardScaler 在 train+val 拟合数据上拟合，不使用测试数据。预测负荷逆变换后计算指标。Recency-L48 的特征实现已集中在自身目录，保留原有标准化、精确 48 小时滞后负荷和完整测试时间轴记录；只支持 `forecast_horizon=24`、`pred_len=1`。不再额外训练普通 Recency 或生成其共同样本对比结果。

## 运行

在项目根目录中运行：

```bash
python run_experiments.py --models vanilla --datasets yueyang --max-runs 1
python run_experiments.py --models recency_l48 --datasets yueyang --max-runs 1
python run_experiments.py --models dflnet,fnn_spline,tft --dry-run --max-runs 3
python -m benchmark.dflnet.run --help
python -m benchmark.fnn_spline.run --help
```

`main.ipynb` 使用相同的模型名称。批处理中的 DflNet 和 TFT 参数前缀相应改为 `--dflnet-…`、`--tft-…`，notebook 的 HPARAMS 使用 `--dflnet_…`、`--tft_…`；用 `--help` 查看具体选项。新运行的目录、配置字段和结果文件也使用新名称。

```python
from benchmark.dflnet.config import DflNetTConfig
from benchmark.dflnet.model import DflNetT
from benchmark.tft.model import TFTDirect24
```

模型类名保留架构含义，例如 `DflNetT`、`TFTDirect24`；实验选择名称分别为 `dflnet`、`tft`。

## 精简与兼容

已删除普通 `recency`、原始量纲版本 `hongtao_original`、`nre` 以及 `gamlf_sl_m1/m2/m3`。原 `hongtao` 的标准化实现改名为 `vanilla`。`recency_l48` 保留。`MIGRATION.csv` 记录本次删除与改名。

`_compat.py` 为保留模型提供历史模块路径兼容，供旧 pickle/joblib 对象导入使用；不注册已删除算法。旧命令行模型名称和旧参数名称不再作为运行接口，旧结果目录也不会自动迁移。
