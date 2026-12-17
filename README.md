# 双月数据上的 DDIM 与流匹配少步采样

在解压后的项目根目录使用 Python 3.12。原实验使用 Windows 11，CPU 双线程，训练无需下载数据或使用 GPU。绘图使用微软雅黑，其他系统请将 figures.py 中的字体换成本机中文字体。

## 复现

1. python -m pip install -r requirements.txt
2. python experiment.py
3. python figures.py
4. python check.py

第二步重新训练，覆盖 results 中的同名文件。建议在副本中运行。已有权重和指标时可跳过第二步。训练完成后再绘图。计时受负载影响，浮点结果会随环境有细微差异。

## 结果

- results/scores.csv 为三个种子、四种配置、七档调用次数的 84 条记录。ms 是每批 1024 个样本的中位耗时，mmd2 为三个带宽结果的均值，radius95 为半径的 95% 分位数。
- summary.csv 为分组均值，sd 为 MMD² 的样本标准差。报告表格将误差及标准差乘以 1000。
- pt 为各模型权重，txt 为逐步训练损失。npy 保存种子 11 的参考样本与轨迹，第一帧为初始噪声。Q 表示二次时间网格，复用对应均匀网格模型。
- run.log 记录原始训练秒数及最后 200 步平均损失。check.log 每组首行是种子、真实集间 MMD²、参考半径，其后依次是方法、首步预测项系数、平均首步位移和平均路径长度。
- 代码和实验整理使用 OpenAI Codex 辅助。
