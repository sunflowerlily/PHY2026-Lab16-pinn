# -*- coding: utf-8 -*-
import torch
import numpy as np

def get_analytical_solution(t, mu=0.4, k=4.0):
    """
    阻尼谐振子解析解 (欠阻尼情形)
    方程: u'' + mu*u' + k*u = 0
    初始条件: u(0)=1, u'(0)=0
    """
    delta = mu / 2.0
    omega0 = np.sqrt(k)
    omega = np.sqrt(omega0**2 - delta**2)
    # 解析解公式: u(t) = exp(-delta*t) * (cos(omega*t) + (delta/omega)*sin(omega*t))
    return np.exp(-delta * t) * (np.cos(omega * t) + (delta/omega) * np.sin(omega * t))

def generate_training_data(n_u=1, n_f=10000, t_max=4.0):
    """
    任务 A：物理模型与采样策略
    实现要求：
    1. 生成初始条件点 (t=0)
    2. 生成全时域物理配点 (Collocation Points)
    """
    # --- TODO: 1. 初始条件采样 ---
    # 提示：定义 t=0 处的张量，并设置 requires_grad=True (因为要算初始速度导数)
    t_data = None 
    u_data = None 

    # --- TODO: 2. 物理配点采样 ---
    # 提示：在 [0, t_max] 区间内随机撒下 n_f 个点
    # 使用 torch.rand 或 torch.linspace，记得设置 requires_grad=True
    t_physics = None 
    
    return t_data, u_data, t_physics

if __name__ == "__main__":
    # 测试代码
    t_d, u_d, t_p = generate_training_data()
    print(f"数据点形状: {t_d.shape}, 物理配点形状: {t_p.shape}")
    print(f"t_p 是否开启梯度: {t_p.requires_grad}")
