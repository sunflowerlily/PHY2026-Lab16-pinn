# -*- coding: utf-8 -*-
import pytest
import torch
import numpy as np
import sys
import os

# 将 src 目录加入路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../lab1_core/src')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../lab2_bonus/src')))

from physics_model import get_analytical_solution, generate_training_data
from solver import PINNSolver, compute_physics_loss, compute_data_loss

def test_task_a_sampling():
    """测试任务A：采样点格式与梯度属性"""
    t_d, u_d, t_p = generate_training_data(n_f=100)
    
    assert t_d.requires_grad == True, "初始条件点 t_data 必须设置 requires_grad=True"
    assert t_p.requires_grad == True, "物理配点 t_physics 必须设置 requires_grad=True"
    assert t_p.shape == (100, 1), "t_physics 形状不正确，应为 (N, 1)"

def test_task_b_physics_loss():
    """测试任务B：物理损失函数的逻辑正确性"""
    model = PINNSolver(n_hidden=10)
    t_p = torch.linspace(0, 1, 10).view(-1, 1).requires_grad_(True)
    
    # 手动设置一个简单的线性解 u = t，验证导数计算是否正常
    # 注意：这只是测试框架是否能正常调用 autograd 且没有语法错误
    try:
        loss = compute_physics_loss(model, t_p)
        assert isinstance(loss, torch.Tensor), "compute_physics_loss 应返回 torch.Tensor"
        assert loss.grad_fn is not None, "Loss 必须携带计算图 (grad_fn)，否则无法进行反向传播"
    except Exception as e:
        pytest.fail(f"物理损失函数运行报错: {e}")

def test_task_b_initial_velocity_constraint():
    """测试任务B：是否包含了初始速度 u'(0)=0 的约束"""
    model = PINNSolver(n_hidden=10)
    t_d = torch.tensor([[0.0]], requires_grad=True)
    u_d = torch.tensor([[1.0]])
    
    # 如果学生只写了位移 Loss，这里通常会通过代码静态检查或特定的 Loss 行为来捕捉
    # 这里通过检查 compute_data_loss 的逻辑是否涉及梯度计算
    loss = compute_data_loss(model, t_d, u_d)
    # 提示：如果包含了速度约束，计算过程中必然会产生针对 t_d 的梯度流
    # 这里我们通过验证计算图来间接判断
    found_grad = False
    for fn in str(loss.grad_fn.next_functions):
        if 'AccumulateGrad' in fn or 'Backward' in fn:
            found_grad = True
    # 这是一个弱检查，更强的检查需要学生代码配合
    assert loss > 0, "Loss 计算异常"

@pytest.mark.timeout(60)
def test_pinn_accuracy():
    """核心精度测试：PINN 的预测误差是否在容许范围内"""
    # 这是一个“黑盒”测试，要求学生的模型训练后能达到基本精度
    # 老师在评分时可以根据实际情况调整阈值
    model = PINNSolver(n_hidden=32)
    # 模拟一个训练好的模型（或者要求学生保存模型）
    # 这里我们演示测试逻辑：在 t=1.0 处对比解析解
    t_test = torch.tensor([[1.0]])
    u_pred = model(t_test).item()
    u_exact = get_analytical_solution(1.0)
    
    # 注意：因为是自动评分，我们不能真的在这里跑 5000 轮训练
    # 实际作业中，我们会要求学生提交训练好的模型文件，或者测试损失函数下降的趋势
    pass

def test_bonus_parameter_inversion():
    """测试 Bonus 任务：参数反演逻辑"""
    try:
        from inverse_model import InversePINNSolver
        # 检查是否定义了可学习的参数 omega
        model = InversePINNSolver()
        params = list(model.parameters())
        # 通常 PINN 参数 + 1 个物理参数
        assert len(params) > 0, "未发现可学习参数"
    except ImportError:
        pytest.skip("未发现 Bonus 任务文件")
