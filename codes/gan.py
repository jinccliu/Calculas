import torch
import torch.optim as optim
import integral
import discriminators
import generators
import data
import visualizer
import time
import argparse

def calculate_losses(d_model, g_model, mode, **kwargs):
    """
    Core Adversarial Calculus Loss Function.
    Supported Modes:
    - riemann 1d: Both paths evaluated using 1D Riemann Sums.
    - monte carlo 1d: Real path uses Riemann Sum, Fake path uses Monte Carlo expectation.
    - riemann 2d: Real path uses 2D Double Riemann Sum grid, Fake path uses Monte Carlo.
    - monte carlo 2d: Real path switched to Uniform Sampled Monte Carlo Integration.
    """
    # epsilon 是一個很小的數,加在 log 裡面防止 log(0) 變成負無窮大(數值穩定用)。
    epsilon = 1e-8
    # 先把兩個損失初始化為 0;下面會依照 mode 算出真正的值。
    d_loss, g_loss = torch.tensor(0.0), torch.tensor(0.0)

    if mode == "riemann_1d":
        # 取出要評估的 x 取樣點,並算出判別器對這些點的輸出 D(x)。
        x_samples = kwargs['x_samples']
        d_real = d_model(x_samples)
        # --- CODE START ---
        # 判別器損失公式:L_D = -[ ∫ p_data(x)·ln D(x) dx + ∫ p_g(x)·ln(1 - D(x)) dx ]
        # 這裡兩個積分都用「黎曼和」近似(把曲線下面積切小塊再加總)。
        #
        # 第一項(真資料):希望 D 對真資料輸出接近 1,所以 ln D(x) 要越大越好。
        loss_real = -integral.riemann_sum(kwargs['p_data_train'] * torch.log(d_real + epsilon), kwargs['delta_x'])
        # 第二項(假資料):希望 D 對假資料輸出接近 0,所以 ln(1 - D(x)) 要越大越好。
        loss_fake = -integral.riemann_sum(kwargs['p_g_train'] * torch.log(1 - d_real + epsilon), kwargs['delta_x'])
        # 前面有負號,所以「最小化 d_loss」就等於「最大化分辨真假的能力」。
        d_loss = loss_real + loss_fake
        # --- CODE END ---
        
    elif mode == "monte_carlo_1d":
        # 真資料這條路一樣用黎曼和(我們知道 p_data 的公式,可以精算)。
        x_samples = kwargs['x_samples']
        d_real = d_model(x_samples)
        loss_real = -integral.riemann_sum(kwargs['p_data_train'] * torch.log(d_real + epsilon), kwargs['delta_x'])

        # --- CODE START ---
        # 真資料用黎曼和(上一行),但假資料這邊改用「蒙地卡羅」:
        # 因為我們不知道生成器的機率公式 p_g(x),只能用「抽一堆樣本再取平均」來估計期望值。
        # 1. 從生成器抽出 M 個假資料點。
        M = kwargs['M_samples']
        x_fake = g_model.sample_fake(M)

        # 2. 算「判別器」的損失:用 .detach() 把假資料切斷梯度,
        #    這樣這一步只會更新 D,不會去動到 G(訓練 D 時要把 G 當成固定的)。
        #    D 希望對假資料輸出接近 0,所以 ln(1 - D) 越大越好。
        d_fake_for_d = d_model(x_fake.detach())
        loss_fake = -torch.mean(torch.log(1 - d_fake_for_d + epsilon))
        d_loss = loss_real + loss_fake

        # 3. 算「生成器」的損失:這次「不要」detach,保留計算圖讓梯度能傳回 G。
        #    G 希望騙過 D,讓 D 對假資料輸出接近 1,所以 ln D 越大越好。
        d_fake_for_g = d_model(x_fake)
        g_loss = -torch.mean(torch.log(d_fake_for_g + epsilon))
        # --- CODE END ---
        
    elif mode == "riemann_2d":
        # 2D 版本:把整個平面切成格子點 (X, Y)。
        X, Y = kwargs['X_grid'], kwargs['Y_grid']
        # ravel() 把 2D 網格攤平成一長串,再 stack 成 (格子數, 2) 的座標清單。
        grid_points = torch.stack([X.ravel(), Y.ravel()], dim=1)
        # 算出 D 在每個格子點的輸出,再 reshape 回原本的網格形狀,方便和 p_data_2d 相乘。
        d_real = d_model(grid_points).reshape(X.shape)
        p_data_2d = kwargs['p_data_2d']
        
        # --- CODE START ---
        # 2D 真資料的積分:從「單重積分」變成「雙重積分」∫∫ p_data(x,y)·ln D(x,y) dA。
        # 一樣用黎曼和,只是現在每一小塊是「面積」 dA = dx*dy(kwargs['delta_A']),
        # riemann_sum 會把整個網格上的值加總起來。
        loss_real = -integral.riemann_sum(p_data_2d * torch.log(d_real + epsilon), kwargs['delta_A'])
        # --- CODE END ---

        M = kwargs['M_samples']
        z = torch.randn(M)
        x_fake = g_model(z)

        # --- CODE START ---
        # 假資料部分跟 1D 一樣用蒙地卡羅(取樣本平均)。
        # 判別器損失:detach 切斷梯度,只更新 D,希望 D 對假資料輸出接近 0。
        d_fake_for_d = d_model(x_fake.detach())
        loss_fake = -torch.mean(torch.log(1 - d_fake_for_d + epsilon))
        d_loss = loss_real + loss_fake

        # 生成器損失:不 detach,保留梯度傳回 G,希望 D 對假資料輸出接近 1。
        d_fake_for_g = d_model(x_fake)
        g_loss = -torch.mean(torch.log(d_fake_for_g + epsilon))
        # --- CODE END ---

    elif mode == "monte_carlo_2d":
        data_dist = kwargs['data_dist']
        M = kwargs['M_samples']
        
        # --- CODE START ---
        # 這個模式連「真資料的積分」也改用蒙地卡羅,看跟黎曼和比起來快多少。
        # 1. 在整個 2D 方框範圍內,均勻隨機灑 M 個座標點 (x, y)。
        #    torch.rand 給的是 [0,1),乘上區間寬度再加上最小值,就平移縮放到 [x_min, x_max)。
        x_rand = torch.rand(M) * (data_dist.x_max - data_dist.x_min) + data_dist.x_min
        y_rand = torch.rand(M) * (data_dist.x_max - data_dist.x_min) + data_dist.x_min
        coords = torch.stack([x_rand, y_rand], dim=1)   # 組成 (M, 2) 的座標,每列一個點

        # 2. 查詢這些隨機點上的真實機率密度 p_data,並算出 D 在這些點的輸出。
        p_data_rand = data_dist.get_p_data_2d(x_rand, y_rand)
        d_real = d_model(coords).squeeze(-1)            # (M,1) 壓成 (M,) 方便相乘

        # 3. 蒙地卡羅估積分:∫∫ f dA ≈ 面積 × (所有樣本 f 值的平均)。
        #    這裡 f = p_data·ln D,所以要乘上整塊取樣面積 total_area。
        loss_real = -kwargs['total_area'] * torch.mean(p_data_rand * torch.log(d_real + epsilon))
        # --- CODE END ---

        z = torch.randn(M)
        x_fake = g_model(z)

        # --- CODE START ---
        # 假資料部分跟前面完全一樣的寫法。
        # 判別器損失:detach 切斷梯度,只更新 D,希望 D 對假資料輸出接近 0。
        d_fake_for_d = d_model(x_fake.detach())
        loss_fake = -torch.mean(torch.log(1 - d_fake_for_d + epsilon))
        d_loss = loss_real + loss_fake

        # 生成器損失:不 detach,讓梯度傳回 G,希望 D 對假資料輸出接近 1。
        d_fake_for_g = d_model(x_fake)
        g_loss = -torch.mean(torch.log(d_fake_for_g + epsilon))
        # --- CODE END ---

    return d_loss, g_loss

def print_fake_sample_summary(g_model, label, num_samples=5000):
    """Print simple diagnostics so mode collapse is visible in terminal output."""
    with torch.no_grad():
        fake = g_model.sample_fake(num_samples)

    if fake.dim() == 1:
        left = (fake < -1).float().mean().item()
        middle = ((fake >= -1) & (fake <= 1)).float().mean().item()
        right = (fake > 1).float().mean().item()
        print(
            f"{label} fake samples: "
            f"min={fake.min().item():.3f}, max={fake.max().item():.3f}, "
            f"mean={fake.mean().item():.3f}, std={fake.std().item():.3f}, "
            f"left(<-1)={left:.2%}, middle={middle:.2%}, right(>1)={right:.2%}"
        )
    else:
        means = fake.mean(dim=0)
        stds = fake.std(dim=0)
        print(
            f"{label} fake samples: "
            f"x_mean={means[0].item():.3f}, y_mean={means[1].item():.3f}, "
            f"x_std={stds[0].item():.3f}, y_std={stds[1].item():.3f}"
        )

def run_experiment(exp_num):
    # 建立真實資料分佈物件。
    data_dist = data.RealDataDistribution()
    # x_smooth:畫圖用的「密集取樣點」(500 點),讓曲線看起來平滑。
    x_smooth = torch.linspace(data_dist.x_min, data_dist.x_max, 500)
    p_data_smooth = data_dist.get_p_data_1d(x_smooth)

    print(f"Running Experiment {exp_num}")

    if exp_num == 1:
        # 實驗一:最陽春組合 —— 單神經元判別器 + 固定單峰生成器(只訓練 D)。
        d_model = discriminators.SingleNeuronD()
        g_model = generators.StaticSinglePeakG()
        # 只需要一個優化器來更新 D;Adam 是常用的自動調整學習率的優化器,lr 是學習率(步伐大小)。
        optimizer_D = optim.Adam(d_model.parameters(), lr=0.1)
        # delta_x:黎曼和每一小塊的寬度 =(總範圍)/(切片數 200)。
        delta_x = (data_dist.x_max - data_dist.x_min) / 200
        # x_samples:訓練/積分用的 200 個取樣點(比畫圖的 500 點稀疏,夠用即可)。
        x_samples = torch.linspace(data_dist.x_min, data_dist.x_max - delta_x, 200)
        # 先算好真實與假資料在這些取樣點上的機率密度(訓練時重複使用,不必每輪重算)。
        p_data_train = data_dist.get_p_data_1d(x_samples)
        p_g_train = g_model.get_pdf(x_samples)
        
        for _ in range(1000):
            optimizer_D.zero_grad()
            d_loss, _ = calculate_losses(d_model, g_model, "riemann_1d", x_samples=x_samples, p_data_train=p_data_train, p_g_train=p_g_train, delta_x=delta_x)
            # 標準的「梯度下降」三步驟:
            d_loss.backward()      # 1. 反向傳播:算出每個參數對損失的影響(梯度)
            optimizer_D.step()     # 2. 依梯度更新判別器的參數 w, b
            # (上方迴圈開頭的 optimizer_D.zero_grad() 是第 0 步:把上一輪的梯度清掉)

        # 訓練結束後,畫出真實分佈、假分佈、以及訓練好的 D(x) 曲線並存檔。
        p_g_smooth = g_model.get_pdf(x_smooth)
        visualizer.plot_gan_curves(x_smooth, p_data_smooth, p_g_smooth, d_model, "Exp 1 1D Data and Single Neuron D", "exp1_result.png")

    elif exp_num == 2:
        # 實驗二:把判別器升級成兩層的 DoubleNeuronD,其餘和實驗一相同(仍只訓練 D)。
        d_model = discriminators.DoubleNeuronD(input_dim=1)
        g_model = generators.StaticSinglePeakG()
        optimizer_D = optim.Adam(d_model.parameters(), lr=0.02)
        delta_x = (data_dist.x_max - data_dist.x_min) / 200
        x_samples = torch.linspace(data_dist.x_min, data_dist.x_max - delta_x, 200)
        p_data_train = data_dist.get_p_data_1d(x_samples)
        p_g_train = g_model.get_pdf(x_samples)
        
        for _ in range(1000):
            optimizer_D.zero_grad()
            d_loss, _ = calculate_losses(d_model, g_model, "riemann_1d", x_samples=x_samples, p_data_train=p_data_train, p_g_train=p_g_train, delta_x=delta_x)
            # 跟實驗一相同的更新步驟,差別只在判別器換成兩層的 DoubleNeuronD。
            d_loss.backward()      # 反向傳播算梯度
            optimizer_D.step()     # 更新判別器參數

        p_g_smooth = g_model.get_pdf(x_smooth)
        visualizer.plot_gan_curves(x_smooth, p_data_smooth, p_g_smooth, d_model, "Exp 2 1D Data and Double Neuron D", "exp2_result.png")

    elif exp_num == 3:
        # 實驗三:完整的 1D GAN 對抗 —— D 和 G 都是會學習的神經網路,互相較勁。
        d_model = discriminators.DoubleNeuronD(input_dim=1)
        g_model = generators.DoubleNeuronG(output_dim=1)

        # --- CODE START ---
        # 現在 G 也是可訓練的神經網路了,所以 D 和 G 各自需要一個獨立的優化器,
        # 各管各的參數,輪流更新(這就是 GAN 的「對抗」)。
        optimizer_D = optim.Adam(d_model.parameters(), lr=0.02)
        optimizer_G = optim.Adam(g_model.parameters(), lr=0.02)
        # --- CODE END ---

        delta_x = (data_dist.x_max - data_dist.x_min) / 200
        x_samples = torch.linspace(data_dist.x_min, data_dist.x_max - delta_x, 200)
        p_data_train = data_dist.get_p_data_1d(x_samples)
        # 註:這裡不需要事先算 p_g_train,因為假資料改用「即時抽樣」的蒙地卡羅方式。

        for _ in range(1000):
            # --- CODE START ---
            # GAN 的訓練是「你一拳我一腳」輪流進行:
            # 1. 先訓練判別器 D(讓它更會分辨真假):
            optimizer_D.zero_grad()                       # 清掉上輪梯度
            d_loss, _ = calculate_losses(d_model, g_model, "monte_carlo_1d",
                                         x_samples=x_samples, p_data_train=p_data_train,
                                         delta_x=delta_x, M_samples=200)
            d_loss.backward()                             # 算 D 的梯度
            optimizer_D.step()                            # 更新 D

            # 2. 再訓練生成器 G(讓它更會騙過 D):
            #    要重新呼叫 calculate_losses,因為 D 剛剛被更新過了,要用新的 D 來算 G 的損失。
            optimizer_G.zero_grad()                       # 清掉上輪梯度
            _, g_loss = calculate_losses(d_model, g_model, "monte_carlo_1d",
                                         x_samples=x_samples, p_data_train=p_data_train,
                                         delta_x=delta_x, M_samples=200)
            g_loss.backward()                             # 算 G 的梯度
            optimizer_G.step()                            # 更新 G
            # --- CODE END ---

        # 訓練完畫圖:這次生成器是離散取樣,所以用「散點+密度估計」的方式呈現假資料。
        visualizer.plot_gan_curves_approx(x_smooth, p_data_smooth, g_model, d_model, "Exp 3 1D Full GAN Game Equilibrium", "exp3_result.png")
        print_fake_sample_summary(g_model, "Exp 3")

    elif exp_num == 4:
        # 實驗四:把整個 GAN 搬到 2D 空間(資料是平面座標 (x, y))。
        # 重點在比較「雙重黎曼和」與「蒙地卡羅」兩種積分法的執行速度。
        # ticks:單一軸上的 200 個刻度;用 meshgrid 把 x、y 兩軸交叉成 200×200 的格子。
        ticks = torch.linspace(data_dist.x_min, data_dist.x_max, 200)
        X, Y = torch.meshgrid(ticks, ticks, indexing='ij')
        # 先算好整片格子上的真實機率密度(雙重黎曼和會用到)。
        p_data_2d = data_dist.get_p_data_2d(X, Y)
        # delta_v:每一小格的面積 dA = dx*dy =(刻度間距)的平方。
        delta_v = (ticks[1] - ticks[0]) ** 2

        def train_2d_gan(integration_mode):
            """Train one fresh 2D GAN so runtime comparisons do not share model state."""
            d_model = discriminators.DoubleNeuronD(input_dim=2)
            g_model = generators.DoubleNeuronG(output_dim=2)

            # 跟實驗三一樣,D 和 G 各自一個優化器,只是這次資料變成 2D。
            optimizer_D = optim.Adam(d_model.parameters(), lr=0.02)
            optimizer_G = optim.Adam(g_model.parameters(), lr=0.02)

            start = time.time()
            for _ in range(1000):
                optimizer_D.zero_grad()
                if integration_mode == "riemann_2d":
                    d_loss, _ = calculate_losses(d_model, g_model, "riemann_2d",
                                                 X_grid=X, Y_grid=Y, p_data_2d=p_data_2d,
                                                 delta_A=delta_v, M_samples=200)
                else:
                    d_loss, _ = calculate_losses(d_model, g_model, "monte_carlo_2d",
                                                 data_dist=data_dist, M_samples=200,
                                                 total_area=data_dist.total_area)
                d_loss.backward()
                optimizer_D.step()

                optimizer_G.zero_grad()
                if integration_mode == "riemann_2d":
                    _, g_loss = calculate_losses(d_model, g_model, "riemann_2d",
                                                 X_grid=X, Y_grid=Y, p_data_2d=p_data_2d,
                                                 delta_A=delta_v, M_samples=200)
                else:
                    _, g_loss = calculate_losses(d_model, g_model, "monte_carlo_2d",
                                                 data_dist=data_dist, M_samples=200,
                                                 total_area=data_dist.total_area)
                g_loss.backward()
                optimizer_G.step()

            return d_model, g_model, time.time() - start

        # 分開訓練兩組 fresh model,避免 Monte Carlo 接在 Riemann 後面繼續訓練造成比較不公平。
        _, _, time_riemann = train_2d_gan("riemann_2d")
        print("Double Riemann calculation finished")

        d_model_mc, g_model_mc, time_mc = train_2d_gan("monte_carlo_2d")
        print("Monte Carlo calculation finished")
        print(f"Riemann time: {time_riemann:.4f}s")
        print(f"Monte Carlo time: {time_mc:.4f}s")
        if time_mc > 0:
            print(f"Speedup: {time_riemann / time_mc:.2f}x")
        
        # 畫 3D 圖時改用較稀疏的 50×50 格子(點太多會畫很慢且雜亂)。
        ticks_3d = torch.linspace(data_dist.x_min, data_dist.x_max, 50)
        X_3d, Y_3d = torch.meshgrid(ticks_3d, ticks_3d, indexing='ij')
        p_data_2d_3d = data_dist.get_p_data_2d(X_3d, Y_3d)
        visualizer.plot_gan_curves_2d_approx(X_3d, Y_3d, p_data_2d_3d, g_model_mc, d_model_mc, "Exp 4 2D GAN Space Optimization Analysis", "exp4_3d_result.png")
        print_fake_sample_summary(g_model_mc, "Exp 4 Monte Carlo 2D")

# =====================================================================
#  以下是 BONUS(加分題)。都是獨立的函式,不會影響上面必做的實驗一~四。
# =====================================================================

def _train_full_gan_1d(data_dist, iters=1000, M=200, lr=0.02):
    """共用工具:訓練一個完整的 1D GAN(就是實驗三的核心流程),回傳訓練好的 (d_model, g_model)。

    把訓練迴圈包成一個函式,BONUS 1、2 才能重複呼叫,不必一直複製貼上。
    注意:這裡「故意不固定亂數種子」,所以每次呼叫的初始權重和取樣都不同。
    """
    # 和實驗三一樣:判別器 D 和生成器 G 都是會學習的神經網路。
    d_model = discriminators.DoubleNeuronD(input_dim=1)
    g_model = generators.DoubleNeuronG(output_dim=1)
    # D 和 G 各自一個優化器,各管各的參數,輪流更新(這就是 GAN 的「對抗」)。
    optimizer_D = optim.Adam(d_model.parameters(), lr=lr)
    optimizer_G = optim.Adam(g_model.parameters(), lr=lr)

    # delta_x:黎曼和每一小塊的寬度 =(總範圍)/(切片數 200)。
    delta_x = (data_dist.x_max - data_dist.x_min) / 200
    # x_samples:真資料積分用的 200 個取樣點。
    x_samples = torch.linspace(data_dist.x_min, data_dist.x_max - delta_x, 200)
    # 先算好真資料在這些取樣點上的機率密度(訓練時重複使用,不必每輪重算)。
    p_data_train = data_dist.get_p_data_1d(x_samples)

    for _ in range(iters):
        # GAN 的訓練是「你一拳我一腳」輪流進行:
        # 1. 先訓練判別器 D(讓它更會分辨真假):
        optimizer_D.zero_grad()                       # 清掉上輪梯度
        d_loss, _ = calculate_losses(d_model, g_model, "monte_carlo_1d",
                                     x_samples=x_samples, p_data_train=p_data_train,
                                     delta_x=delta_x, M_samples=M)
        d_loss.backward()                             # 算 D 的梯度
        optimizer_D.step()                            # 更新 D

        # 2. 再訓練生成器 G(讓它更會騙過 D):
        #    要重新呼叫 calculate_losses,因為 D 剛剛被更新過了,要用新的 D 來算 G 的損失。
        optimizer_G.zero_grad()                       # 清掉上輪梯度
        _, g_loss = calculate_losses(d_model, g_model, "monte_carlo_1d",
                                     x_samples=x_samples, p_data_train=p_data_train,
                                     delta_x=delta_x, M_samples=M)
        g_loss.backward()                             # 算 G 的梯度
        optimizer_G.step()                            # 更新 G

    return d_model, g_model


def run_bonus_activation():
    """BONUS(激活函數):比較雙神經元判別器第一層用 Sigmoid vs ReLU 的差別。

    用實驗二的設定(生成器固定、只訓練 D),兩種激活各自訓練一次,最後並排畫圖比較
    D(x) 曲線的形狀。報告可討論:哪一種讓判別器學得比較好/比較合理?
    """
    # 建立真實資料分佈,並準備畫圖用的密集取樣點(500 點,和實驗一~二相同)。
    data_dist = data.RealDataDistribution()
    x_smooth = torch.linspace(data_dist.x_min, data_dist.x_max, 500)
    p_data_smooth = data_dist.get_p_data_1d(x_smooth)
    # 生成器用固定的單峰(實驗二的設定,本 BONUS 只訓練 D)。
    g_model = generators.StaticSinglePeakG()
    p_g_smooth = g_model.get_pdf(x_smooth)

    # delta_x:黎曼和每一小塊的寬度;x_samples:訓練/積分用的 200 個取樣點。
    delta_x = (data_dist.x_max - data_dist.x_min) / 200
    x_samples = torch.linspace(data_dist.x_min, data_dist.x_max - delta_x, 200)
    # 先算好真實與假資料在取樣點上的機率密度(訓練時重複使用)。
    p_data_train = data_dist.get_p_data_1d(x_samples)
    p_g_train = g_model.get_pdf(x_samples)

    d_curves = {}  # 存兩種激活訓練後的 D(x) 曲線,最後一起畫圖比較
    # 跑兩次:第一次隱藏層用 sigmoid,第二次用 relu,其餘流程完全相同(這樣才能公平比較)。
    for act in ["sigmoid", "relu"]:
        # 建立判別器時,用 activation 參數指定第一層(隱藏層)的激活函數。
        d_model = discriminators.DoubleNeuronD(input_dim=1, activation=act)
        optimizer_D = optim.Adam(d_model.parameters(), lr=0.02)
        for _ in range(1000):
            # 和實驗二相同的「梯度下降三步驟」更新判別器:
            optimizer_D.zero_grad()                   # 清掉上輪梯度
            d_loss, _ = calculate_losses(d_model, g_model, "riemann_1d",
                                         x_samples=x_samples, p_data_train=p_data_train,
                                         p_g_train=p_g_train, delta_x=delta_x)
            d_loss.backward()                         # 反向傳播算梯度
            optimizer_D.step()                        # 更新判別器參數
        # 訓練完,記錄這種激活下訓練好的 D(x) 曲線(no_grad:畫圖純取值、不需梯度)。
        with torch.no_grad():
            d_curves[act] = d_model(x_smooth)

    # 把兩種激活的結果並排畫出來比較並存檔。
    visualizer.plot_activation_comparison(
        x_smooth, p_data_smooth, p_g_smooth, d_curves,
        "Bonus Activation Sigmoid vs ReLU", "bonus_activation.png")
    print("Bonus (activation) finished")


def run_bonus_seed_variation(num_runs=4):
    """BONUS 1:不固定亂數種子,重複跑完整 1D GAN(實驗三)num_runs 次,觀察每次差多少。

    因為權重是隨機初始化、訓練取樣也是隨機的,每次跑出來的 D 曲線與假資料分佈都會不同
    (有時兩個峰都抓到、有時只抓到一個峰=mode collapse)。報告可附這張圖討論不穩定性。
    """
    # 建立真實資料分佈與畫圖用的密集取樣點(和實驗一~四相同)。
    data_dist = data.RealDataDistribution()
    x_smooth = torch.linspace(data_dist.x_min, data_dist.x_max, 500)
    p_data_smooth = data_dist.get_p_data_1d(x_smooth)

    runs = []  # 每個元素是 (D 曲線, 假資料樣本),收集每一次的結果
    for r in range(num_runs):
        # 每跑一次都重新訓練一個全新的 1D GAN(種子沒固定 → 每次起點都不同)。
        d_model, g_model = _train_full_gan_1d(data_dist)
        # 訓練完,取出這次的 D(x) 曲線與 3000 個假資料樣本(no_grad:純取值、不需梯度)。
        with torch.no_grad():
            d_curve = d_model(x_smooth)
            fake = g_model.sample_fake(3000).numpy()
        runs.append((d_curve, fake))
        print(f"  seed-variation run {r + 1}/{num_runs} done")

    # 把多次結果排成網格畫出來,直接比較每次的差異並存檔。
    visualizer.plot_seed_variation(
        x_smooth, p_data_smooth, runs,
        "Bonus 1 Seed Variation", "bonus1_seed_variation.png")
    print("Bonus 1 (seed variation) finished")


def run_bonus_sample_size(M_list=(50, 200, 1000), runs_per_M=3):
    """BONUS 2:用不同的 M_samples 各跑數次,分析「樣本數越大是否讓 GAN 更穩定」。

    蒙地卡羅是用「抽樣本取平均」來估積分,樣本越多,估計的雜訊應該越小、結果越穩定。
    對每個 M,我們重複跑 runs_per_M 次,把多次的假資料分佈疊在同一張圖:
      - 疊起來越「集中一致」→ 越穩定;越「散亂分歧」→ 越不穩定。
    另外用一個數值指標量化:多次結果的平均位置的標準差(越小越穩定)。
    """
    # 建立真實資料分佈與畫圖用的密集取樣點。
    data_dist = data.RealDataDistribution()
    x_smooth = torch.linspace(data_dist.x_min, data_dist.x_max, 500)
    p_data_smooth = data_dist.get_p_data_1d(x_smooth)

    results = {}   # M -> 該 M 跑出的多筆假資料樣本
    spreads = {}   # M -> 不穩定指標(越小越穩)
    # 外層:逐一嘗試不同的樣本數 M。
    for M in M_list:
        fakes = []
        # 內層:同一個 M 重複跑 runs_per_M 次,才能看出「多次之間穩不穩定」。
        for _ in range(runs_per_M):
            # 用指定的 M 訓練一個 1D GAN(這裡只需要生成器,看它最後產生的假資料分佈)。
            _, g_model = _train_full_gan_1d(data_dist, M=M)
            with torch.no_grad():
                fakes.append(g_model.sample_fake(3000).numpy())
        results[M] = fakes
        # 不穩定指標:把每次假資料的「平均位置」收集起來,看它們彼此差多少(標準差,越小越穩定)。
        means = torch.tensor([float(f.mean()) for f in fakes])
        spreads[M] = means.std(unbiased=False).item()
        print(f"  M={M}: run-to-run mean spread = {spreads[M]:.3f}")

    # 把每個 M 的多次結果疊在一起畫出來比較,並存檔。
    visualizer.plot_sample_size_comparison(
        x_smooth, p_data_smooth, results, spreads,
        "Bonus 2 Sample Size Stability", "bonus2_sample_size.png")
    print("Bonus 2 (sample size) finished")


def main():
    parser = argparse.ArgumentParser(description="Run the calculus GAN experiments.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--required", action="store_true", help="Run experiments 1-4 only. This is the default.")
    group.add_argument("--bonus", action="store_true", help="Run bonus experiments only.")
    group.add_argument("--all", action="store_true", help="Run required and bonus experiments.")
    group.add_argument("--experiment", type=int, choices=range(1, 5), metavar="N", help="Run one required experiment: 1, 2, 3, or 4.")
    args = parser.parse_args()

    if args.experiment:
        run_experiment(args.experiment)
        return

    if args.bonus:
        run_bonus_activation()
        run_bonus_seed_variation()
        run_bonus_sample_size()
        return

    # 預設只跑必做實驗,避免助教只想檢查 required code 時被迫等待 bonus。
    for i in range(1, 5):
        run_experiment(i)

    if args.all:
        run_bonus_activation()
        run_bonus_seed_variation()
        run_bonus_sample_size()


if __name__ == "__main__":
    main()
