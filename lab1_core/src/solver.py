# -*- coding: utf-8 -*-
import torch
import torch.nn as nn

class PINNSolver(nn.Module):
    """
    任务 B：构建物理大脑 (神经网络架构)
    """
    def __init__(self, n_hidden=32):
        super().__init__()
        # TODO: 定义一个 3 层的 MLP，注意激活函数必须选 Tanh
        self.net = nn.Sequential(
            nn.Linear(1, n_hidden), nn.Tanh(),
            nn.Linear(n_hidden, n_hidden), nn.Tanh(),
            nn.Linear(n_hidden, 1)
        )
    
    def forward(self, t):
        return self.net(t)

def compute_physics_loss(model, t_physics, mu=0.4, k=4.0):
    """
    计算物理方程残差损失: u'' + mu*u' + k*u = 0
    """
    u = model(t_physics)
    
    # --- TODO: 利用 torch.autograd.grad 计算导数 ---
    # 提示：
    # 1. 计算一阶导 du/dt，记得设置 create_graph=True
    # 2. 计算二阶导 d2u/dt2
    # 3. 构造残差 f = u'' + mu*u' + k*u
    
    # [STUDENT_CODE_HERE]
    
    # 占位返回 (学生需修改此处)
    return torch.tensor(0.0, requires_grad=True)

def compute_data_loss(model, t_data, u_data):
    """
    计算初始条件损失：u(0)=1, u'(0)=0
    """
    u_pred = model(t_data)
    
    # 1. 位移偏差: (u_pred - 1.0)^2
    loss_u = torch.mean((u_pred - u_data)**2)
    
    # --- TODO: 补充初始速度 u'(0)=0 的误差计算 ---
    # 提示：需要对 t_data 处的输出求导
    # [STUDENT_CODE_HERE]
    loss_v = torch.tensor(0.0) # 占位
    
    return loss_u + loss_v
