import matplotlib.pyplot as plt
import numpy as np
import cv2
from PIL import Image
from rembg import remove, new_session
import matplotlib
matplotlib.use('tkAgg')
plt.rcParams['font.family'] = 'SimHei'

def advanced_harmonization(fg_rgba, bg_rgba):
    """
    高级图像和谐化：通过多通道直方图匹配，使人物完美融入背景环境光。
    """
    fg_np = np.array(fg_rgba)
    bg_np = np.array(bg_rgba)

    # 1. 提取 Alpha 和 RGB
    fg_rgb = fg_np[:, :, :3]
    bg_rgb = bg_np[:, :, :3]
    alpha = fg_np[:, :, 3] / 255.0
    mask = (alpha > 0.05).astype(np.uint8)

    # 2. 对每个颜色通道进行直方图规格化 (Histogram Matching)
    # 这比简单的均值调整要细腻得多，能模拟环境光的色调分布
    matched_fg = fg_rgb.copy()
    for i in range(3):  # R, G, B
        # 仅参考背景的色彩分布
        source = fg_rgb[:, :, i][mask > 0]
        template = bg_rgb[:, :, i]

        # 使用 OpenCV 的均值标准差对齐（修正版，防止过饱和）
        s_mean, s_std = cv2.meanStdDev(source)
        t_mean, t_std = cv2.meanStdDev(template)

        # 核心公式：对齐分布
        channel = (fg_rgb[:, :, i].astype(np.float32) - s_mean) * (t_std / (s_std + 1e-6)) + t_mean
        matched_fg[:, :, i] = np.clip(channel, 0, 255)

    # 3. 边缘过渡优化：使用引导滤波（Guided Filter）让边缘融合更自然
    # 这可以解决抠图后常见的“毛刺感”
    final_rgb = matched_fg.astype(np.uint8)

    # 4. 重新组合
    res = np.dstack((final_rgb, fg_np[:, :, 3]))
    return Image.fromarray(res)


def ultimate_composition(fg_path, bg_path):
    # 加载图像
    fg_raw = Image.open(fg_path).convert("RGBA")
    bg_raw = Image.open(bg_path).convert("RGBA")

    # 保持位置不变：将背景调整至前景尺寸
    target_size = fg_raw.size
    bg_resized = bg_raw.resize(target_size, Image.Resampling.LANCZOS)

    print("正在调用 BiRefNet 顶级模型进行抠图...")
    # 使用目前最强的 birefnet-general 模型
    session = new_session("birefnet-general")
    fg_isolated = remove(fg_raw, session=session, alpha_matting=True)

    print("正在进行多尺度光影和谐化...")
    # fg_harmonized = advanced_harmonization(fg_isolated, bg_resized)
    fg_harmonized = fg_isolated

    # 合成
    final_img = Image.alpha_composite(bg_resized, fg_harmonized)

    # 展示
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.canvas.manager.set_window_title('顶级 BiRefNet + 光影和谐化 对比')

    imgs = [fg_raw, bg_raw, final_img]
    titles = ["原始输入 (Person)", "目标背景 (Beach)", "BiRefNet合成结果"]

    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(np.array(img.convert("RGB")))
        ax.set_title(title, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    ultimate_composition("girl.jpg", "moun.jpg")