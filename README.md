# 2023100068-Zidonghua-Liuchongji-coursework4
import cv2
import numpy as np
import matplotlib.pyplot as plt

# -------------------------- 1. 图像分块函数 --------------------------
def split_image(img, block_size=32):
    h, w = img.shape
    blocks = []
    coords = []
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = img[i:i+block_size, j:j+block_size]
            if block.shape == (block_size, block_size):
                blocks.append(block)
                coords.append((i,j))
    return np.array(blocks), coords

# -------------------------- 2. FFT法计算95%能量最高频率 --------------------------
def fft_95_freq(block, pixel_size=1.0):
    h, w = block.shape
    f = np.fft.fft2(block)
    f_shift = np.fft.fftshift(f)
    power = np.abs(f_shift)**2
    total_energy = np.sum(power)
    
    u = np.fft.fftfreq(w, d=pixel_size)
    v = np.fft.fftfreq(h, d=pixel_size)
    u, v = np.meshgrid(np.fft.fftshift(u), np.fft.fftshift(v))
    freq = np.sqrt(u**2 + v**2)
    
    sorted_idx = np.argsort(freq.flatten())
    sorted_power = power.flatten()[sorted_idx]
    sorted_freq = freq.flatten()[sorted_idx]
    cum_energy = np.cumsum(sorted_power)
    f95 = sorted_freq[np.argmax(cum_energy >= 0.95 * total_energy)]
    
    frms_fft = np.sqrt(np.sum(power * freq**2) / total_energy)
    return f95, frms_fft

# -------------------------- 3. 空域梯度法计算近似rms频率 --------------------------
def gradient_rms_freq(block, pixel_size=1.0, operator="sobel"):
    if operator.lower() == "sobel":
        grad_x = cv2.Sobel(block, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(block, cv2.CV_64F, 0, 1, ksize=3)
    elif operator.lower() == "prewitt":
        kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
        kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
        grad_x = cv2.filter2D(block, cv2.CV_64F, kernel_x)
        grad_y = cv2.filter2D(block, cv2.CV_64F, kernel_y)
    elif operator.lower() == "roberts":
        kernel_x = np.array([[1, 0], [0, -1]], dtype=np.float64)
        kernel_y = np.array([[0, 1], [-1, 0]], dtype=np.float64)
        grad_x = cv2.filter2D(block, cv2.CV_64F, kernel_x)
        grad_y = cv2.filter2D(block, cv2.CV_64F, kernel_y)
    else:
        raise ValueError(f"不支持的算子: {operator}，请选择sobel/prewitt/roberts")
    
    grad_mag_sq = grad_x**2 + grad_y**2
    E_grad_sq = np.mean(grad_mag_sq)
    frms_grad = np.sqrt(E_grad_sq) / (2 * np.pi * pixel_size)
    return frms_grad

# -------------------------- 4. 主函数：完整对比+原图可视化 --------------------------
def compare_freq_methods(img_path, block_size=32, pixel_size=1.0, grad_operator="sobel"):
    # 1. 读取灰度图像
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {img_path}，请检查路径是否正确")
    img = img.astype(np.float64)
    h, w = img.shape
    print(f"成功读取图像，尺寸: {w}x{h}，分块大小: {block_size}x{block_size}")

    # 2. 图像分块
    blocks, coords = split_image(img, block_size)
    print(f"共划分 {len(blocks)} 个完整子块")

    # 3. 遍历子块，计算两种方法的频率
    fft_f95_list = []
    fft_frms_list = []
    grad_frms_list = []
    for idx, block in enumerate(blocks):
        f95, frms_fft = fft_95_freq(block, pixel_size)
        frms_grad = gradient_rms_freq(block, pixel_size, grad_operator)
        fft_f95_list.append(f95)
        fft_frms_list.append(frms_fft)
        grad_frms_list.append(frms_grad)
        if (idx + 1) % 100 == 0:
            print(f"已完成 {idx+1}/{len(blocks)} 个子块计算")

    # 4. 转为numpy数组
    fft_f95 = np.array(fft_f95_list)
    fft_frms = np.array(fft_frms_list)
    grad_frms = np.array(grad_frms_list)

    # 5. 计算一致性指标
    corr_frms = np.corrcoef(fft_frms, grad_frms)[0, 1]
    mae_frms = np.mean(np.abs(fft_frms - grad_frms))
    corr_95_grad = np.corrcoef(fft_f95, grad_frms)[0, 1]

    # 6. 打印核心结果
    print("\n===== 一致性分析结果 =====")
    print(f"FFT rms频率 与 梯度rms频率 相关系数: {corr_frms:.4f}")
    print(f"FFT rms频率 与 梯度rms频率 平均绝对误差: {mae_frms:.6f} (1/pixel)")
    print(f"FFT 95%能量最高频率 与 梯度rms频率 相关系数: {corr_95_grad:.4f}")

    # 初始化热力图矩阵（和原图尺寸一致）
    fft_f95_heatmap = np.zeros_like(img)
    fft_frms_heatmap = np.zeros_like(img)
    grad_frms_heatmap = np.zeros_like(img)
    
    # 把每个块的频率值填充到热力图中
    for idx, (i, j) in enumerate(coords):
        fft_f95_heatmap[i:i+block_size, j:j+block_size] = fft_f95[idx]
        fft_frms_heatmap[i:i+block_size, j:j+block_size] = fft_frms[idx]
        grad_frms_heatmap[i:i+block_size, j:j+block_size] = grad_frms[idx]

    # 7. 完整可视化（原图+热力图+统计对比图）
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 第一行：原图 + 频率热力图（体现图片变化）
    fig = plt.figure(figsize=(18, 12))
    # 子图1: 原始灰度图
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(img, cmap='gray')
    ax1.set_title('原始图像', fontsize=14)
    ax1.axis('off')
    
    # 子图2: FFT 95%最高频率热力图
    ax2 = fig.add_subplot(2, 3, 2)
    im2 = ax2.imshow(fft_f95_heatmap, cmap='hot')
    ax2.set_title('FFT法 95%能量最高频率热力图', fontsize=14)
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, shrink=0.8, label='频率 (1/pixel)')
    
    # 子图3: 梯度法 rms频率热力图
    ax3 = fig.add_subplot(2, 3, 3)
    im3 = ax3.imshow(grad_frms_heatmap, cmap='hot')
    ax3.set_title('梯度法 rms频率热力图', fontsize=14)
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, shrink=0.8, label='频率 (1/pixel)')

    # 第二行：原有的3张统计对比图
    # 子图4: FFT rms vs 梯度rms
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.scatter(fft_frms, grad_frms, alpha=0.6, s=15, c='#1f77b4')
    max_val = max(np.max(fft_frms), np.max(grad_frms))
    ax4.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5, label='y=x 参考线')
    ax4.set_xlabel('FFT法 rms频率 (1/pixel)', fontsize=10)
    ax4.set_ylabel('梯度法 rms频率 (1/pixel)', fontsize=10)
    ax4.set_title(f'rms频率对比\n相关系数: {corr_frms:.3f}', fontsize=12)
    ax4.legend()
    ax4.grid(alpha=0.3)

    # 子图5: FFT 95%频率 vs 梯度rms
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.scatter(fft_f95, grad_frms, alpha=0.6, s=15, c='#ff7f0e')
    ax5.set_xlabel('FFT法 95%能量最高频率 (1/pixel)', fontsize=10)
    ax5.set_ylabel('梯度法 rms频率 (1/pixel)', fontsize=10)
    ax5.set_title(f'95%最高频率 vs 梯度近似频率\n相关系数: {corr_95_grad:.3f}', fontsize=12)
    ax5.grid(alpha=0.3)

    # 子图6: 误差分布直方图
    ax6 = fig.add_subplot(2, 3, 6)
    error = grad_frms - fft_frms
    ax6.hist(error, bins=30, alpha=0.7, color='#2ca02c', edgecolor='black')
    ax6.axvline(0, color='r', linestyle='--', linewidth=1.5, label='零误差线')
    ax6.set_xlabel('梯度rms - FFT rms (1/pixel)', fontsize=10)
    ax6.set_ylabel('子块数量', fontsize=10)
    ax6.set_title(f'误差分布\n平均绝对误差: {mae_frms:.6f}', fontsize=12)
    ax6.legend()
    ax6.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    # 8. 返回所有结果
    return {
        "fft_f95": fft_f95,
        "fft_frms": fft_frms,
        "grad_frms": grad_frms,
        "corr_frms": corr_frms,
        "mae_frms": mae_frms,
        "corr_95_grad": corr_95_grad,
        "coords": coords,
        "fft_f95_heatmap": fft_f95_heatmap,
        "grad_frms_heatmap": grad_frms_heatmap
    }

# -------------------------- 9. 代码运行入口 --------------------------
if __name__ == "__main__":
    IMAGE_PATH = "test_image.jpg"
    BLOCK_SIZE = 32
    PIXEL_SIZE = 1.0
    GRAD_OPERATOR = "sobel"

    result = compare_freq_methods(
        img_path=IMAGE_PATH,
        block_size=BLOCK_SIZE,
        pixel_size=PIXEL_SIZE,
        grad_operator=GRAD_OPERATOR
    )
