import torch
import torch.nn as nn

# 這個檔案是「生成器(Generator)」:負責產生「假資料」去模仿真實資料。
# 實驗一、二用「固定不訓練」的版本當對照組;實驗三、四用「會學習」的神經網路版本。

class StaticSinglePeakG:
    """固定(不可訓練)的單峰假資料分佈,當作實驗一、二的對照基準。"""
    def __init__(self, mean=0.0, std=1.2):
        # 這個生成器很單純:就是一個固定的單峰高斯,中心在 0、標準差 1.2。
        # 它不會學習、不會改變(沒有任何可訓練參數),只用來和真實雙峰做對比。
        self.mean = mean
        self.std = std

    def get_pdf(self, x):
        # 直接回傳這個固定高斯在 x 上的機率密度(借用 data.py 寫好的 1D 高斯公式)。
        import data
        return data.get_pdf_1d(x, self.mean, self.std)


class DoubleNeuronG(nn.Module):
    """可訓練的雙神經元生成器:把標準常態雜訊「變形」成假資料。"""
    def __init__(self, output_dim=1):
        super().__init__()
        # 網路結構:1 維雜訊 → 線性層(2 個神經元)→ ReLU → 線性層(輸出 output_dim 維)。
        #   - nn.Linear(1, 2):把 1 個數字轉成 2 個(自動內含權重與偏差,會被訓練)。
        #   - nn.ReLU():非線性激活,負的變 0、正的保留,讓網路能學「彎曲」的轉換。
        #   - nn.Linear(2, output_dim):輸出 1 維(1D 實驗)或 2 維(2D 實驗)的假資料。
        self.net = nn.Sequential(
            nn.Linear(1, 2),
            nn.ReLU(),
            nn.Linear(2, output_dim)
        )

    def forward(self, z):
        """把雜訊 z 映射到生成的資料空間(即產生假資料)。"""
        # z 進來是一排數字 (N,),unsqueeze(1) 變成 (N, 1) 才能餵進 nn.Linear。
        out = self.net(z.unsqueeze(1))
        # 若輸出是 1 維 (N,1),壓回 (N,) 方便後續使用;若是 2 維就保持 (N, 2)。
        return out.squeeze(1) if out.shape[1] == 1 else out

    def sample_fake(self, num_samples):
        # --- CODE START ---
        # 生成器產生假資料的兩步驟:
        # 1. 先用 torch.randn 抽出 num_samples 個「隨機雜訊」z(標準常態分佈,平均 0、標準差 1)。
        z = torch.randn(num_samples)
        # 2. 把雜訊丟進神經網路 forward,網路會把雜訊「變形」成假資料。
        return self.forward(z)
        # --- CODE END ---
