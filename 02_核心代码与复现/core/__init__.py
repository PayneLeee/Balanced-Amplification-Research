"""
核心共享模块（对应论文第 2.1–2.4 节：Materials and Methods）
================================================================
包含：
1. `models.py`           : 16 方向 E-I 平衡放大网络 (BA) 及 6 类神经/工程滤波对照模型（20 子步 RK2）
2. `readout_channels.py` : 四类下游读出信道（64-bit 浮点 / 高斯读出噪 / 有限群体二项脉冲 / 确定性 4-bit ADC）
3. `causal_frontend.py`  : 零真值泄漏的因果 RGB 模板跟踪、本体运动学遮挡掩码与局部光流编码前端
4. `camera_geometry.py`  : 固定平面相机透视反投影矩阵与 OSC_POSE 连续速度前馈映射算子
5. `libero_env.py`       : LIBERO-Dynamic 动态往返仿真环境封装（严格隔离因果观测与评分真值）
"""
