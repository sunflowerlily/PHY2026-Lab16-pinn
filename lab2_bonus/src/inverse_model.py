# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import numpy as np

class InversePINNSolver(nn.Module):
    """
    任务 D：参数反演 (逆问题)
    """
    def __init__(self, n_hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, n_hidden), nn.Tanh(),
            nn.Linear(n_hidden, n_hidden), nn.Tanh(),
            nn.Linear(n_hidden, 1)
        )
        
        # --- TODO: 将物理参数定义为可训练变量 ---
        # 提示：使用 nn.Parameter()。假设真实 k=4.0, mu=0.4，请设置合理的初始猜测值。
        self.k = None 
        self.mu = None 

    def forward(self, t):
        return self.net(t)

def compute_inverse_loss(model, t_physics):
    """
    计算逆问题的物理残差损失
    注意：此时 model.k 和 model.mu 是变量
    """
    u = model(t_physics)
    
    # --- TODO: 计算带有未知参数的物理残差 ---
    # f = u'' + model.mu * u' + model.k * u
    # 提示：需要使用 torch.autograd.grad
    
    # [STUDENT_CODE_HERE]
    
    return torch.tensor(0.0, requires_grad=True)
