import torch
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 這個檔案專門負責「畫圖」,把訓練結果視覺化存成 PNG。實驗一二用平滑曲線,
# 實驗三用散點,實驗四用 3D 曲面。這裡的程式不影響訓練,只是呈現結果。

def plot_gan_curves(x_smooth, p_data_smooth, p_g_smooth, d_model, title, filename=None):
    """畫出 1D 的平滑曲線圖(實驗一、二用):真實分佈、假分佈、以及訓練後的 D(x)。"""
    plt.figure(figsize=(10, 6))
    # torch.no_grad():只是要拿 D 的輸出來畫圖,不需要算梯度,關掉可省記憶體、加速。
    with torch.no_grad():
        d_smooth = d_model(x_smooth)

    # 綠線:真實資料分佈 p_data(.numpy() 是因為 matplotlib 看不懂 tensor,要轉成 numpy)。
    plt.plot(x_smooth.numpy(), p_data_smooth.numpy(), 'g-', label='p data Real', linewidth=2)
    # 紅線:假資料分佈 p_g(只有當它有實際數值時才畫)。
    if torch.sum(p_g_smooth) > 0:
        plt.plot(x_smooth.numpy(), p_g_smooth.numpy(), 'r-', label='p g Fake', linewidth=2)
    # 藍虛線:訓練好的判別器 D(x),代表「判定為真」的機率。
    plt.plot(x_smooth.numpy(), d_smooth.numpy(), 'b--', label='D of x Trained Model', linewidth=2)

    # 畫一條 0.5 的水平參考線(D=0.5 代表判別器「分不出真假」)。
    plt.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
    # 在 D(x) 曲線下方塗淡藍色,讓判別器的「信心區域」更明顯。
    plt.fill_between(x_smooth.numpy(), 0, d_smooth.numpy(), color='blue', alpha=0.1)

    plt.title(title)
    plt.ylim(-0.05, 1.1)        # 固定 y 軸範圍(機率介於 0~1)
    plt.legend()
    plt.grid(True, alpha=0.3)   # 加上淡淡的網格線方便閱讀
    if filename:
        plt.savefig(filename)   # 存成圖檔
        print("Image exported successfully")
    plt.close()                 # 關閉圖,釋放記憶體(避免一次開太多張圖)

def plot_gan_curves_approx(x_smooth, p_data_smooth, g_model, d_model, title, filename=None):
    """
    畫實驗三的圖:生成器是「離散取樣」的,所以假資料用散點呈現。
    每個散點的高度(Y)用 NumPy 直方圖(histogram)估出該位置的「密度」,藉此近似 p_g 曲線。
    """
    plt.figure(figsize=(10, 6))

    with torch.no_grad():
        d_smooth = d_model(x_smooth)
        # 生成器用蒙地卡羅方式抽出 3000 個假資料點(點越多,密度估計越平滑)。
        fake_samples = g_model.sample_fake(3000).numpy()

    # 1. 先畫真實資料的連續綠色曲線當背景參考。
    plt.plot(x_smooth.numpy(), p_data_smooth.numpy(), 'g-', label='p data Real', linewidth=2)

    # 2. 取出 x 範圍上下界,後面直方圖與座標軸都用這個固定範圍。
    x_min, x_max = x_smooth.min().item(), x_smooth.max().item()

    # 3. 用直方圖把 x 範圍切成 60 個格子,density=True 會把次數換算成「機率密度」。
    #    指定 range 固定格子寬度,避免 mode collapse(點全擠一起)時高度爆衝。
    bins_count = 60
    densities, bin_edges = np.histogram(
        fake_samples, bins=bins_count, density=True, range=[x_min, x_max]
    )

    # 找出每個假資料點落在「第幾個格子」(digitize 回傳 1 起算,所以 -1 變成 0 起算)。
    bin_indices = np.digitize(fake_samples, bin_edges) - 1

    # 安全防護:把超出範圍的點夾回最邊邊的格子,避免索引超界報錯。
    bin_indices = np.clip(bin_indices, 0, bins_count - 1)
    # 每個點的高度 = 它所在格子的密度值。
    fake_densities = densities[bin_indices]

    # 4. 把假資料畫成紅色散點,Y 座標就是上面算出的密度高度。
    plt.scatter(fake_samples, fake_densities, color='red', alpha=0.25, s=8,
                label='p g Fake (Discrete Sample Probabilities)')

    # 5. 畫出訓練好的判別器 D(x) 信心曲線(藍虛線)。
    plt.plot(x_smooth.numpy(), d_smooth.numpy(), 'b--', label='D of x Trained Model', linewidth=2)
    
    plt.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
    plt.fill_between(x_smooth.numpy(), 0, d_smooth.numpy(), color='blue', alpha=0.1)
    
    plt.title(title + " (Discrete Point Density Approximation)")
    plt.ylim(-0.05, 1.1)
    plt.xlim(x_min, x_max)  # 固定 x 軸範圍,讓視窗和直方圖範圍一致
    plt.legend()
    plt.grid(True, alpha=0.3)
    if filename:
        plt.savefig(filename)
        print("1D Point-Density Approximation Image exported successfully")
    plt.close()

def plot_gan_curves_2d_approx(X_grid, Y_grid, p_data_2d, g_model, d_model, title, filename=None):
    """
    畫實驗四的 3D 圖:左圖比較「真實 2D 分佈曲面」與「生成假資料的 3D 點雲」,
    右圖畫出判別器 D(x, y) 在整個平面上的「地形圖」。
    """
    fig = plt.figure(figsize=(15, 6))
    fig.suptitle(title + " (2D Point Density Matrix Convergence)", fontsize=14)

    # 把整片格子攤平成座標清單,算出 D 在每個格子的輸出,再 reshape 回網格(右圖用)。
    grid_points = torch.stack([X_grid.ravel(), Y_grid.ravel()], dim=1)
    with torch.no_grad():
        Z_D = d_model(grid_points).reshape(X_grid.shape).numpy()
        # 抽 1500 個假資料點,在 3D 空間形成清楚的點雲(左圖用)。
        z_sample = torch.randn(1500)
        x_fake_samples = g_model(z_sample).numpy()

    X_np, Y_np = X_grid.numpy(), Y_grid.numpy()

    # --- 估計每個假資料點的「高度」(密度),當作 3D 圖的 Z 座標 ---
    # 用 2D 直方圖把平面切成 35×35 格,density=True 換算成機率密度;range 固定邊界防止高度爆衝。
    bins_count = 35
    densities, x_edges, y_edges = np.histogram2d(
        x_fake_samples[:, 0], x_fake_samples[:, 1],
        bins=bins_count, density=True,
        range=[[X_np.min(), X_np.max()], [Y_np.min(), Y_np.max()]]
    )

    # 找出每個點落在哪一格(x 方向、y 方向各一個格子索引)。
    x_indices = np.digitize(x_fake_samples[:, 0], x_edges) - 1
    y_indices = np.digitize(x_fake_samples[:, 1], y_edges) - 1

    # 安全防護:把超出邊界的索引夾回合法範圍,避免報錯。
    x_indices = np.clip(x_indices, 0, bins_count - 1)
    y_indices = np.clip(y_indices, 0, bins_count - 1)

    # 取出每個點對應格子的密度值,當作該點在 3D 空間中的高度(Z)。
    z_fake_densities = densities[x_indices, y_indices]
    # ---------------------------------------------------------------

    # 左子圖:真實分佈的綠色平滑曲面 vs 生成假資料的紅色 3D 點雲。
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    # 畫出真實資料的數學 PDF 曲面(兩座小山)。
    ax1.plot_surface(X_np, Y_np, p_data_2d.numpy(), cmap='YlGn', alpha=0.4, edgecolor='none')

    # 用剛算好的 z_fake_densities 當高度,把假資料點投影進 3D 空間。
    ax1.scatter(x_fake_samples[:, 0], x_fake_samples[:, 1], zs=z_fake_densities,
                c='red', alpha=0.5, s=6, label='Generated 3D Densities')

    ax1.set_title("Real Densities Curve p data vs Fake 3D Points")
    ax1.set_zlim(0, 0.15)
    ax1.view_init(elev=28, azim=-50)   # 設定 3D 視角(仰角、方位角)
    ax1.legend()

    # 右子圖:判別器 D(x, y) 的地形圖,顏色越紅代表越判定為真、越藍代表越假。
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    surf = ax2.plot_surface(X_np, Y_np, Z_D, cmap='coolwarm', alpha=0.6, edgecolor='none')
    ax2.set_title("Discriminator Surface Topography Map D of x and y")
    ax2.set_zlim(-0.05, 1.05)
    fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=12)   # 旁邊加上色條對照高度
    ax2.view_init(elev=28, azim=-50)

    plt.tight_layout()
    if filename:
        plt.savefig(filename)
        print("3D Approximation Maps exported successfully")
    plt.close()


# =====================================================================
#  以下三個函式是 BONUS(加分題)專用的繪圖工具。
# =====================================================================

def plot_activation_comparison(x_smooth, p_data_smooth, p_g_smooth, d_curves, title, filename=None):
    """BONUS:把「第一層用 Sigmoid」和「第一層用 ReLU」訓練出的判別器並排比較。

    d_curves 是一個字典:{"sigmoid": D曲線, "relu": D曲線}。左右各畫一張,方便直接對照。
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))   # 一列兩欄,左右並排
    fig.suptitle(title, fontsize=14)
    x = x_smooth.numpy()

    for ax, act in zip(axes, ["sigmoid", "relu"]):
        # 每張子圖都畫:真實分佈(綠)、假分佈(紅)、訓練後的 D(x)(藍虛線)。
        ax.plot(x, p_data_smooth.numpy(), 'g-', label='p data Real', linewidth=2)
        ax.plot(x, p_g_smooth.numpy(), 'r-', label='p g Fake', linewidth=2)
        ax.plot(x, d_curves[act].numpy(), 'b--', label='D of x', linewidth=2)
        ax.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
        ax.fill_between(x, 0, d_curves[act].numpy(), color='blue', alpha=0.1)
        ax.set_title(f"Hidden activation = {act}")   # 標出這張用的是哪種激活
        ax.set_ylim(-0.05, 1.1)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if filename:
        plt.savefig(filename)
        print("Bonus activation comparison image exported successfully")
    plt.close()


def plot_seed_variation(x_smooth, p_data_smooth, runs, title, filename=None):
    """BONUS 1:把多次(不固定種子)的 GAN 結果排成網格,一眼看出每次差多少。

    runs 是一個清單,每個元素是 (D曲線, 假資料樣本)。每跑一次畫一格。
    """
    n = len(runs)
    cols = 2
    rows = (n + cols - 1) // cols   # 無條件進位,算出需要幾列
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4.5 * rows))
    fig.suptitle(title + " (every run differs because the seed is NOT fixed)", fontsize=14)
    axes = np.array(axes).reshape(-1)   # 不論幾列幾欄,攤平成一維方便用索引取用

    x = x_smooth.numpy()
    x_min, x_max = x.min(), x.max()
    for i, (d_curve, fake) in enumerate(runs):
        ax = axes[i]
        # 真實分佈(綠)當背景參考
        ax.plot(x, p_data_smooth.numpy(), 'g-', label='p data Real', linewidth=2)
        # 用直方圖把假資料樣本估成密度曲線(紅),方便和真實分佈比形狀
        densities, edges = np.histogram(fake, bins=60, density=True, range=[x_min, x_max])
        centers = (edges[:-1] + edges[1:]) / 2   # 每個格子的中心點當 x 座標
        ax.plot(centers, densities, 'r-', alpha=0.7, label='p g Fake (approx)')
        # 訓練後的 D(x)(藍虛線)
        ax.plot(x, d_curve.numpy(), 'b--', label='D of x', linewidth=2)
        ax.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
        ax.set_title(f"Run {i + 1}")
        ax.set_ylim(-0.05, 1.1)
        ax.set_xlim(x_min, x_max)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # 如果格子數比實際跑的次數多,把多出來的空白格關掉。
    for j in range(n, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    if filename:
        plt.savefig(filename)
        print("Bonus 1 seed variation image exported successfully")
    plt.close()


def plot_sample_size_comparison(x_smooth, p_data_smooth, results, spreads, title, filename=None):
    """BONUS 2:每個 M_samples 一張子圖,把該 M 多次跑出的假資料分佈疊起來。

    疊得越「集中一致」代表越穩定;越「散亂分歧」代表越不穩定。
    results:{M: [多筆假資料樣本]};spreads:{M: 不穩定數值指標}。
    """
    Ms = list(results.keys())
    fig, axes = plt.subplots(1, len(Ms), figsize=(6 * len(Ms), 5), sharey=True)
    if len(Ms) == 1:        # 只有一個 M 時,subplots 不會回傳清單,補成清單方便迴圈
        axes = [axes]
    fig.suptitle(title, fontsize=14)

    x = x_smooth.numpy()
    x_min, x_max = x.min(), x.max()
    for ax, M in zip(axes, Ms):
        # 真實分佈(綠)當共同參考
        ax.plot(x, p_data_smooth.numpy(), 'g-', label='p data Real', linewidth=2)
        # 把這個 M 的每一次結果都畫成一條密度曲線,疊在一起比較分散程度
        for run_idx, fake in enumerate(results[M]):
            densities, edges = np.histogram(fake, bins=60, density=True, range=[x_min, x_max])
            centers = (edges[:-1] + edges[1:]) / 2
            ax.plot(centers, densities, alpha=0.6, label=f'run {run_idx + 1}')
        # 標題同時顯示 M 與不穩定指標(spread 越小越穩定)
        ax.set_title(f"M_samples = {M}\nrun-to-run spread = {spreads[M]:.3f}")
        ax.set_xlim(x_min, x_max)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if filename:
        plt.savefig(filename)
        print("Bonus 2 sample size image exported successfully")
    plt.close()
