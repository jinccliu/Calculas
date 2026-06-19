import torch
import torch.nn as nn

# 這個檔案是「判別器(Discriminator)」:負責判斷一筆資料「是真的還是假的」。
# 輸出是 0~1 的機率,越接近 1 代表越認為「這是真資料」。
# 兩種版本:單神經元(最陽春)、雙神經元(兩層、比較聰明)。

class SingleNeuronD(nn.Module):
    """單神經元判別器:D(x) = Sigmoid(w*x + b)。"""
    def __init__(self):
        super().__init__()
        # nn.Parameter = 「可訓練的參數」,訓練時 PyTorch 會自動幫它算梯度並更新。
        # torch.randn(1) 用隨機值初始化(每次執行的起點都不同)。
        self.w = nn.Parameter(torch.randn(1))   # 權重 w(斜率)
        self.b = nn.Parameter(torch.randn(1))   # 偏差 b(平移)

    def forward(self, x):
        # --- CODE START ---
        # 一個神經元的判別器:先做一條直線 z = w*x + b(線性轉換),
        # 再用 sigmoid 把 z 壓進 (0, 1) 之間,當作「這筆資料是真的」的機率。
        # sigmoid(z) = 1 / (1 + e^(-z)),輸出越接近 1 代表越像真資料。
        return torch.sigmoid(self.w * x + self.b)
        # --- CODE END ---

class DoubleNeuronD(nn.Module):
    """
    兩層判別器:1 個隱藏神經元 + 1 個輸出神經元。
    這裡刻意「手動」寫出每一層的權重與偏差,讓你看清楚矩陣運算的核心(而非用 nn.Linear 包起來)。
    """
    def __init__(self, input_dim=1, activation="sigmoid"):
        super().__init__()
        # activation:第一層(隱藏層)要用哪一種激活函數。
        #   預設 "sigmoid"(作業要求),所以必做的實驗一~四行為完全不變;
        #   BONUS 想比較時可傳 "relu"。
        self.activation = activation

        # 第一層參數:把「輸入維度 input_dim」轉成「1 個隱藏神經元」。
        #   1D 實驗時 input_dim=1;2D 實驗時 input_dim=2(輸入是座標 (x, y))。
        self.w1 = nn.Parameter(torch.randn(input_dim, 1))   # 權重矩陣,形狀 (input_dim, 1)
        self.b1 = nn.Parameter(torch.randn(1))              # 偏差

        # 第二層參數:把「1 個隱藏神經元」轉成「1 個輸出」(最終的真假機率)。
        self.w2 = nn.Parameter(torch.randn(1, 1))
        self.b2 = nn.Parameter(torch.randn(1))

    def forward(self, x):
        # 形狀調整:矩陣乘法需要 2D 形狀 (N, 特徵數)。
        # 如果傳進來的是一排 1D 數字 (N,),先用 unsqueeze(1) 補一個維度變成 (N, 1)。
        is_1d = (x.dim() == 1)
        if is_1d:
            x = x.unsqueeze(1)
            
        # --- CODE START ---
        # 兩層的判別器,概念跟單神經元一樣,只是疊兩層、變更聰明。
        # 第一層:先把輸入 x 經過 w1, b1 做線性轉換。
        #   torch.matmul 是矩陣乘法,可以一次處理一整批資料(每列一筆)。
        z1 = torch.matmul(x, self.w1) + self.b1
        # 再依 self.activation 選擇激活函數,把線性結果變成「隱藏神經元」的值:
        if self.activation == "relu":
            # ReLU:負的變 0、正的保留(像水閘,只放正值通過)。BONUS 用來和 sigmoid 比較。
            hidden = torch.relu(z1)
        else:
            # Sigmoid(作業預設):把值壓進 (0, 1) 之間,呈平滑的 S 形。
            hidden = torch.sigmoid(z1)

        # 第二層:把隱藏層的輸出再做一次線性轉換 (w2, b2),
        #   最後固定用 sigmoid 壓到 (0, 1),輸出最終「這筆是真資料」的機率
        #   (這層一定要 sigmoid,因為輸出必須是 0~1 的機率)。
        out = torch.sigmoid(torch.matmul(hidden, self.w2) + self.b2)
        # --- CODE END ---

        # 如果一開始輸入是 1D,輸出再壓回 1D,維持和輸入一致的形狀。
        if is_1d:
            out = out.squeeze(1)
        return out
