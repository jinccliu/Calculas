import torch

def riemann_sum(func_values, delta_v):
    """
    TODO: Implement a universal Riemann Sum that supports arbitrary dimensions.
    Formula: Integral is approximately the sum of function values multiplied by micro volume element
    
    Parameters:
    - func_values: A tensor of any shape representing function heights.
    - delta_v: A scalar. 1D represents length dx, 2D represents area dA which equals dx multiplied by dy.
    """
    if func_values is None:
        return 0.0

    # --- CODE START ---
    # 黎曼和的觀念:把曲線下面積切成很多小塊,每一塊面積 = 高度 × 寬度,
    # 再把所有小塊加總起來,就近似於積分值。
    #   - func_values 是每一點的「高度」(可能是 1D 的一排,也可能是 2D 的一整面)
    #   - delta_v 是每一小塊的「微小體積/面積/長度」(1D 是 dx,2D 是 dA = dx*dy)
    # 不論幾維,公式都一樣:先把所有高度加起來,再乘上單一小塊的大小。
    return torch.sum(func_values) * delta_v
    # --- CODE END ---


