# -*- coding: utf-8 -*-
import os
import subprocess
import sys

def run_tests():
    print("="*50)
    print("  第 16 周实验自动评分系统：物理信息神经网络 (PINN)")
    print("="*50)

    # 检查环境
    try:
        import pytest
        import torch
    except ImportError:
        print("[错误] 缺少必要库：请运行 'pip install pytest torch' ")
        return

    # 运行 pytest (注意：autograde.py 移动到了 .github 目录下，需要上溯一级寻找 tests)
    test_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../tests/test_pinn.py"))
    result = subprocess.run([sys.executable, "-m", "pytest", test_path, "-v"], capture_output=True, text=True)

    print(result.stdout)

    if result.returncode == 0:
        print("\n" + "*"*30)
        print("  恭喜！你通过了所有基础代码测试。")
        print("  请继续完成报告中的物理分析部分。")
        print("*"*30)
    else:
        print("\n" + "!"*30)
        print("  测试未完全通过，请检查上述错误信息。")
        print("  重点检查：requires_grad 设置、导数计算逻辑、Loss 构成。")
        print("!"*30)

if __name__ == "__main__":
    run_tests()
