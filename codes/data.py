import torch

# 這個檔案負責「真實資料」的機率分佈(我們要讓生成器去模仿的目標)。
# 整個作業的真實資料是「雙峰」分佈:想像資料集中在兩個地方,中間是空的。

def get_pdf_1d(x, mu, std):
    """計算 1D 高斯(常態)分佈的機率密度值(PDF)。"""
    # 高斯分佈公式:f(x) = 1 / (std * sqrt(2π)) * e^(-0.5 * ((x - mu)/std)^2)
    #   - mu(平均值):決定鐘形曲線的「中心位置」在哪裡。
    #   - std(標準差):決定鐘形曲線「胖瘦」,越大越扁、越小越尖。
    # 直覺:離中心 mu 越遠,機率(高度)就以指數方式快速下降。
    return (1.0 / (std * (2.0 * torch.pi)**0.5)) * torch.exp(-0.5 * ((x - mu) / std)**2)

def get_pdf_2d(x, y, mu1, std1, mu2, std2, w1=0.5, w2=0.5):
    """計算 2D 雙峰高斯混合分佈的機率密度值(在平面上有兩座小山)。"""
    # 2D 高斯就像桌面上的一座小山丘,(x, y) 離中心越遠,高度越低。
    # 第一座山:中心在 (mu1, mu1),胖瘦由 std1 決定。
    pdf_peak1 = (1.0 / (2.0 * torch.pi * std1**2)) * torch.exp(-0.5 * (((x - mu1)/std1)**2 + ((y - mu1)/std1)**2))
    # 第二座山:中心在 (mu2, mu2),胖瘦由 std2 決定。
    pdf_peak2 = (1.0 / (2.0 * torch.pi * std2**2)) * torch.exp(-0.5 * (((x - mu2)/std2)**2 + ((y - mu2)/std2)**2))
    # 用權重 w1, w2 把兩座山「加權混合」成一個雙峰分佈(w1+w2 通常=1)。
    return w1 * pdf_peak1 + w2 * pdf_peak2

class RealDataDistribution:
    """提供 1D 與 2D 雙峰資料的「標準答案」機率分佈,以及繪圖/計算用的範圍設定。"""
    def __init__(self):
        # 第一個峰:中心在 -3,標準差 0.8,權重 0.5(佔一半)。
        self.mu1, self.std1, self.w1 = -3.0, 0.8, 0.5
        # 第二個峰:中心在 +3,標準差 0.8,權重 0.5(佔一半)。
        self.mu2, self.std2, self.w2 = 3.0, 0.8, 0.5
        # 我們關注的座標範圍:x 從 -8 到 8(畫圖、積分都在這個範圍內進行)。
        self.x_min, self.x_max = -8.0, 8.0
        # 2D 取樣方框的總面積 = 寬 × 高 =(16)×(16)= 256,蒙地卡羅積分時會用到。
        self.total_area = (self.x_max - self.x_min) * (self.x_max - self.x_min)

    def get_p_data_1d(self, x):
        # 1D 真實分佈 = 兩個 1D 高斯,各乘上權重後相加(就是雙峰)。
        return self.w1 * get_pdf_1d(x, self.mu1, self.std1) + \
               self.w2 * get_pdf_1d(x, self.mu2, self.std2)

    def get_p_data_2d(self, x, y):
        # 2D 真實分佈:直接呼叫上面的雙峰高斯混合函式。
        return get_pdf_2d(x, y, self.mu1, self.std1, self.mu2, self.std2, self.w1, self.w2)
