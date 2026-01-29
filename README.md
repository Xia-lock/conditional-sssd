# EMG-Mobile-Net 项目

本项目是一个使用Python和相关机器学习库，基于EMG（肌电）信号进行处理、生成、和评估的深度学习项目。项目核心为SSSD模型，并采用Mobile-Net架构进行优化。

## 功能模块

*   **数据预处理**: `preprocess_physics.py` 和 `preprocess_global.py` 提供了对原始数据进行物理和全局预处理的功能。
*   **数据生成**: `generate_sssd.py` 用于生成SSSD模型所需的数据。
*   **模型评估**: `evaluate_sssd.py` 和 `evaluate_sssd_v2.py` 用于评估SSSD模型的性能。
*   **数据可视化**: `visualize_data_insight.py` 提供数据洞察的可视化功能。
*   **统一模型**: `SSSD_Unified.py` 是一个统一的SSSD模型实现。

## 如何运行

项目的主要入口点是 `main.py`，它提供了命令行接口来调用不同的功能模块。

### 命令行参数

*   `--preprocess_physics`: 运行物理预处理。
*   `--preprocess_global`: 运行全局预处理。
*   `--generate_easy`: 生成 "easy" 模式下的数据。
*   `--evaluate_easy`: 评估 "easy" 模式下的模型。
*   `--evaluate_hard`: 评估 "hard" 模式下的模型。
*   `--evaluate_robustness`: 评估模型的鲁棒性。

### 示例用法

```bash
# 运行物理预处理
python main.py --preprocess_physics

# 生成 "easy" 模式数据
python main.py --generate_easy

# 评估 "easy" 模式模型
python main.py --evaluate_easy
```

## 依赖管理

本项目使用 `uv` 进行Python包管理。

### 安装依赖

```bash
uv pip install -r requirements.txt
```

如果 `requirements.txt` 不存在, 你可以根据 `pyproject.toml`手动安装, 或者通过 `uv pip freeze > requirements.txt` 生成。
主要依赖包括 `torch`, `numpy`, `scipy`, `matplotlib` 等。

### 添加新依赖

```bash
uv pip install <package_name>
```
