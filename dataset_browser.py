"""
=============================================================================
  数据集浏览器: MNIST & FashionMNIST 对比
  ──────────────────────────────────────
  可视化两个 28×28 灰度数据集的内容、类别和统计特征.

  双视图模式 (按 Tab 切换):
    [概览] 面板 ①②③④ — 类别网格、平均图像、像素分布
    [浏览] 面板 ⑤     — 逐页浏览全部图像，支持翻页和类别筛选

  快捷键:
    Tab        切换概览 ↔ 浏览
    ← / →      上一页 / 下一页
    Home / End 首页 / 末页
    D          切换数据集
    0-9        筛选类别
    A          显示全部类别
=============================================================================
"""

import torch
from torchvision import datasets, transforms
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Button
import numpy as np
import platform

# ─── 中文字体配置 ─────────────────────────────────────────────────────────────
if platform.system() == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['STHeiti', 'Songti SC', 'Arial Unicode MS']
elif platform.system() == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei',
                                       'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ─── 类别名称 ──────────────────────────────────────────────────────────────────
FASHION_CLASSES = [
    'T恤/上衣', '裤子', '套头衫', '连衣裙', '外套',
    '凉鞋', '衬衫', '运动鞋', '包', '踝靴',
]
MNIST_CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']

# ─── 浏览器配置 ────────────────────────────────────────────────────────────────
BROWSER_ROWS = 4
BROWSER_COLS = 8
IMAGES_PER_PAGE = BROWSER_ROWS * BROWSER_COLS  # 32


# =============================================================================
# 数据加载
# =============================================================================

def load_mnist():
    """加载 MNIST, 优先本地缓存"""
    transform = transforms.ToTensor()
    try:
        return datasets.MNIST('./data', train=True, download=False,
                              transform=transform)
    except RuntimeError:
        datasets.MNIST.mirrors = [
            'https://ossci-datasets.s3.amazonaws.com/mnist/',
            'https://storage.googleapis.com/cvdf-datasets/mnist/',
        ] + datasets.MNIST.mirrors
        return datasets.MNIST('./data', train=True, download=True,
                              transform=transform)


def load_fashion_mnist():
    """加载 FashionMNIST, 失败时返回 None"""
    transform = transforms.ToTensor()
    try:
        return datasets.FashionMNIST('./data', train=True, download=False,
                                     transform=transform)
    except RuntimeError:
        try:
            return datasets.FashionMNIST('./data', train=True, download=True,
                                         transform=transform)
        except Exception as e:
            print(f"⚠ FashionMNIST 加载失败: {e}")
            print("  面板②③④ 中 FashionMNIST 部分将留空.")
            return None


# =============================================================================
# 数据处理
# =============================================================================

def get_class_samples(dataset, n_per_class=8):
    """从数据集中按类抽取样本, 返回 dict { class_id: (n, 28, 28) }"""
    class_indices = {}
    targets = (dataset.targets if isinstance(dataset.targets, torch.Tensor)
               else torch.tensor(dataset.targets))
    for c in range(10):
        indices = (targets == c).nonzero(as_tuple=True)[0].numpy()
        chosen = np.random.choice(indices,
                                  min(n_per_class, len(indices)),
                                  replace=False)
        images = []
        for idx in chosen:
            img, _ = dataset[idx]
            images.append(img[0].numpy())
        class_indices[c] = np.stack(images)
    return class_indices


def compute_class_means(dataset):
    """计算每个类别的平均图像, 返回 (10, 28, 28)"""
    targets = (dataset.targets if isinstance(dataset.targets, torch.Tensor)
               else torch.tensor(dataset.targets))
    means = np.zeros((10, 28, 28))
    for c in range(10):
        indices = (targets == c).nonzero(as_tuple=True)[0]
        imgs = []
        for idx in indices[:2000]:
            img, _ = dataset[idx.item()]
            imgs.append(img[0].numpy())
        means[c] = np.mean(imgs, axis=0)
    return means


def get_all_pixels(dataset, max_samples=10000):
    """取部分样本的像素值用于直方图"""
    indices = np.random.choice(len(dataset),
                               min(max_samples, len(dataset)),
                               replace=False)
    pixels = []
    for idx in indices:
        img, _ = dataset[idx]
        pixels.append(img.numpy().flatten())
    return np.concatenate(pixels)


# =============================================================================
# 静态面板可视化 (①②③④)
# =============================================================================

def plot_class_grid(ax, samples, class_names, title):
    """面板①②: 10 类 × 8 样本网格"""
    n_classes, n_cols, gap = 10, 8, 2
    img_h = n_classes * 28 + (n_classes - 1) * gap
    img_w = n_cols * 28 + (n_cols - 1) * gap
    canvas = np.ones((img_h, img_w)) * 0.15

    for row in range(n_classes):
        imgs = samples[row]
        for col in range(min(n_cols, len(imgs))):
            r = row * (28 + gap)
            c = col * (28 + gap)
            canvas[r:r + 28, c:c + 28] = imgs[col]

    ax.imshow(canvas, cmap='gray', vmin=0, vmax=1)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.axis('off')
    for row in range(n_classes):
        y = row * (28 + gap) + 14
        ax.text(-5, y, class_names[row], ha='right', va='center',
                fontsize=7, color='0.3', fontweight='bold')


def plot_mean_images(ax, mnist_means, fashion_means, fashion_ok):
    """面板③: 各类平均图像"""
    n_classes, gap, row_gap = 10, 3, 8
    img_w = n_classes * 28 + (n_classes - 1) * gap
    n_rows = 2 if fashion_ok else 1
    img_h = n_rows * 28 + (n_rows - 1) * row_gap
    canvas = np.ones((img_h, img_w)) * 0.15

    for i in range(n_classes):
        c = i * (28 + gap)
        canvas[0:28, c:c + 28] = mnist_means[i]
    if fashion_ok and fashion_means is not None:
        for i in range(n_classes):
            c = i * (28 + gap)
            r = 28 + row_gap
            canvas[r:r + 28, c:c + 28] = fashion_means[i]

    ax.imshow(canvas, cmap='gray', vmin=0, vmax=1)
    ax.set_title('③ 各类平均图像', fontsize=13, fontweight='bold')
    ax.axis('off')
    ax.text(-5, 14, 'MNIST', ha='right', va='center', fontsize=8,
            color='steelblue', fontweight='bold')
    if fashion_ok:
        ax.text(-5, 28 + row_gap + 14, 'Fashion', ha='right', va='center',
                fontsize=8, color='indianred', fontweight='bold')
    for i in range(n_classes):
        x = i * (28 + gap) + 14
        ax.text(x, img_h + 3, str(i), ha='center', va='top',
                fontsize=6, color='0.4')


def plot_statistics(ax, mnist_pixels, fashion_pixels, fashion_ok):
    """面板④: 像素分布直方图"""
    ax.hist(mnist_pixels, bins=50, alpha=0.6, color='steelblue',
            label='MNIST', density=True, edgecolor='none')
    if fashion_ok and fashion_pixels is not None:
        ax.hist(fashion_pixels, bins=50, alpha=0.6, color='indianred',
                label='FashionMNIST', density=True, edgecolor='none')
    ax.set_xlabel('像素值 (0=黑, 1=白)', fontsize=10)
    ax.set_ylabel('密度', fontsize=10)
    ax.set_title('④ 像素强度分布', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    mnist_nz = (mnist_pixels > 0.01).mean() * 100
    text = f'MNIST 非零像素: {mnist_nz:.1f}%'
    if fashion_ok and fashion_pixels is not None:
        fashion_nz = (fashion_pixels > 0.01).mean() * 100
        text += f'\nFashion 非零像素: {fashion_nz:.1f}%'
    ax.text(0.97, 0.95, text, transform=ax.transAxes, ha='right', va='top',
            fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.5))


# =============================================================================
# ⑤ 交互式图像浏览器 (含双视图管理)
# =============================================================================

class ImageBrowser:
    """管理概览/浏览双视图 以及 图像浏览的状态和交互"""

    def __init__(self, fig, overview_axes, browser_axes, info_ax,
                 mnist, fashion, fashion_ok):
        self.fig = fig
        self.overview_axes = overview_axes      # [ax_mnist, ax_fashion, ...]
        self.browser_axes = browser_axes        # BROWSER_ROWS × BROWSER_COLS
        self.info_ax = info_ax
        self.current_view = 'overview'          # 'overview' | 'browser'

        # 浏览面板所有 axes (用于 set_visible)
        self._browser_flat = [info_ax]
        for row in browser_axes:
            self._browser_flat.extend(row)

        # ── 数据集 ──
        self.all_datasets = {}
        self.all_targets = {}
        self.all_class_names = {}

        self.all_datasets['MNIST'] = mnist
        t = (mnist.targets if isinstance(mnist.targets, torch.Tensor)
             else torch.tensor(mnist.targets))
        self.all_targets['MNIST'] = t
        self.all_class_names['MNIST'] = MNIST_CLASSES

        if fashion_ok and fashion is not None:
            self.all_datasets['FashionMNIST'] = fashion
            t = (fashion.targets
                 if isinstance(fashion.targets, torch.Tensor)
                 else torch.tensor(fashion.targets))
            self.all_targets['FashionMNIST'] = t
            self.all_class_names['FashionMNIST'] = FASHION_CLASSES

        self.dataset_names = list(self.all_datasets.keys())
        self.current_ds_idx = 0
        self.current_class = -1                 # -1 = 全部类别
        self.page = 0

        # 按钮引用 (防止 GC)
        self.buttons = []
        self.class_btn_objs = []                # [(class_id, Button), ...]
        self.view_btn_overview = None            # 由 main() 设置
        self.view_btn_browser = None

        self._build_index()
        # 不在构造时 refresh — 浏览面板初始隐藏

    # ── 属性 ──────────────────────────────────────────────────────────────

    @property
    def ds_name(self):
        return self.dataset_names[self.current_ds_idx]

    # ── 视图切换 ─────────────────────────────────────────────────────────

    def show_overview(self, event=None):
        """切换到概览视图"""
        for ax in self.overview_axes:
            ax.set_visible(True)
        for ax in self._browser_flat:
            ax.set_visible(False)
        self.current_view = 'overview'
        self._update_view_buttons()
        self.fig.canvas.draw_idle()

    def show_browser(self, event=None):
        """切换到浏览视图"""
        for ax in self.overview_axes:
            ax.set_visible(False)
        for ax in self._browser_flat:
            ax.set_visible(True)
        self.current_view = 'browser'
        self._update_view_buttons()
        self.refresh()                          # 刷新图像内容

    def toggle_view(self, event=None):
        if self.current_view == 'overview':
            self.show_browser()
        else:
            self.show_overview()

    def _update_view_buttons(self):
        """高亮当前视图的按钮"""
        ov, br = self.view_btn_overview, self.view_btn_browser
        if ov is None or br is None:
            return
        if self.current_view == 'overview':
            ov.color, ov.hovercolor = '#4a90d9', '#5a9fe9'
            br.color, br.hovercolor = '#e0e0e0', '#d0d0d0'
        else:
            ov.color, ov.hovercolor = '#e0e0e0', '#d0d0d0'
            br.color, br.hovercolor = '#4a90d9', '#5a9fe9'

    # ── 索引管理 ──────────────────────────────────────────────────────────

    def _build_index(self):
        """根据当前数据集和类别构建索引"""
        targets = self.all_targets[self.ds_name]
        if self.current_class == -1:
            self.indices = list(range(len(targets)))
        else:
            self.indices = ((targets == self.current_class)
                            .nonzero(as_tuple=True)[0].tolist())
        self.total = len(self.indices)
        self.max_page = max(0, (self.total - 1) // IMAGES_PER_PAGE)
        self.page = min(self.page, self.max_page)

    # ── 刷新浏览面板 ─────────────────────────────────────────────────────

    def refresh(self):
        """刷新浏览器的图像网格和信息栏"""
        ds = self.all_datasets[self.ds_name]
        class_names = self.all_class_names[self.ds_name]
        start = self.page * IMAGES_PER_PAGE
        end = min(start + IMAGES_PER_PAGE, self.total)

        idx_in_page = 0
        for r in range(BROWSER_ROWS):
            for c in range(BROWSER_COLS):
                ax = self.browser_axes[r][c]
                ax.clear()
                ax.axis('off')
                if start + idx_in_page < end:
                    global_idx = self.indices[start + idx_in_page]
                    img, label = ds[global_idx]
                    ax.imshow(img[0].numpy(), cmap='gray', vmin=0, vmax=1)
                    ax.set_title(f'{class_names[label]}  #{global_idx}',
                                 fontsize=7, pad=2)
                idx_in_page += 1

        # 信息栏
        self.info_ax.clear()
        self.info_ax.axis('off')
        cls_text = ('全部' if self.current_class == -1
                    else class_names[self.current_class])
        info = (f'⑤ 图像浏览器   |   数据集: {self.ds_name}   |   '
                f'类别: {cls_text}   |   '
                f'第 {start + 1}–{end} 张 / 共 {self.total} 张   |   '
                f'页 {self.page + 1}/{self.max_page + 1}')
        self.info_ax.text(
            0.5, 0.5, info, transform=self.info_ax.transAxes,
            ha='center', va='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#eef3f8',
                      edgecolor='#b0c4de', alpha=0.9))
        self.fig.canvas.draw_idle()

    # ── 辅助: 自动切换到浏览视图 ─────────────────────────────────────────

    def _ensure_browser(self):
        """若当前在概览视图, 先切换到浏览视图"""
        if self.current_view != 'browser':
            self.show_browser()

    # ── 翻页回调 ─────────────────────────────────────────────────────────

    def on_next(self, event=None):
        self._ensure_browser()
        if self.page < self.max_page:
            self.page += 1
            self.refresh()

    def on_prev(self, event=None):
        self._ensure_browser()
        if self.page > 0:
            self.page -= 1
            self.refresh()

    def on_first(self, event=None):
        self._ensure_browser()
        self.page = 0
        self.refresh()

    def on_last(self, event=None):
        self._ensure_browser()
        self.page = self.max_page
        self.refresh()

    def on_switch_dataset(self, event=None):
        self._ensure_browser()
        self.current_ds_idx = ((self.current_ds_idx + 1)
                               % len(self.dataset_names))
        self.page = 0
        self._build_index()
        self._highlight_active_class()
        self.refresh()

    def make_class_handler(self, class_id):
        """为每个类别按钮创建独立的回调闭包"""
        def handler(event=None):
            self._ensure_browser()
            self.current_class = class_id
            self.page = 0
            self._build_index()
            self._highlight_active_class()
            self.refresh()
        return handler

    def _highlight_active_class(self):
        """高亮当前选中的类别按钮"""
        for cid, btn in self.class_btn_objs:
            if cid == self.current_class:
                btn.color = '#4a90d9'
                btn.hovercolor = '#5a9fe9'
            else:
                btn.color = '#e0e0e0'
                btn.hovercolor = '#d0d0d0'

    # ── 键盘快捷键 ───────────────────────────────────────────────────────

    def on_key(self, event):
        if event.key == 'tab':
            self.toggle_view()
            return
        # 以下快捷键自动切换到浏览视图
        if event.key == 'right':
            self.on_next()
        elif event.key == 'left':
            self.on_prev()
        elif event.key == 'home':
            self.on_first()
        elif event.key == 'end':
            self.on_last()
        elif event.key == 'd':
            self.on_switch_dataset()
        elif event.key == 'a':
            self.make_class_handler(-1)()
        elif event.key in [str(i) for i in range(10)]:
            self.make_class_handler(int(event.key))()


# =============================================================================
# 主函数
# =============================================================================

def main():
    print("正在加载数据集...")

    # ── 加载数据 ──
    mnist = load_mnist()
    print(f"  ✓ MNIST: {len(mnist)} 张训练图像")

    fashion = load_fashion_mnist()
    fashion_ok = fashion is not None
    if fashion_ok:
        print(f"  ✓ FashionMNIST: {len(fashion)} 张训练图像")

    # ── 准备数据 ──
    print("正在处理数据...")
    np.random.seed(42)

    mnist_samples = get_class_samples(mnist)
    fashion_samples = get_class_samples(fashion) if fashion_ok else None

    print("  正在计算各类平均图像...")
    mnist_means = compute_class_means(mnist)
    fashion_means = compute_class_means(fashion) if fashion_ok else None

    print("  正在统计像素分布...")
    mnist_pixels = get_all_pixels(mnist)
    fashion_pixels = get_all_pixels(fashion) if fashion_ok else None

    # ══════════════════════════════════════════════════════════════════════
    # 创建图形 — figsize=(16, 12), 与其他 tutorial 一致
    # ══════════════════════════════════════════════════════════════════════
    print("正在生成可视化...")
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('数据集浏览器: MNIST & FashionMNIST 对比',
                 fontsize=16, fontweight='bold', y=0.97)

    # 两个 GridSpec 共享同一区域, 通过 set_visible 切换
    AREA = dict(left=0.08, right=0.97, top=0.93, bottom=0.12)

    # ── 概览视图 axes (①②③④) ────────────────────────────────────────────
    ov_gs = gridspec.GridSpec(2, 2,
                              height_ratios=[55, 45],
                              hspace=0.35, wspace=0.25, **AREA)

    ax_mnist   = fig.add_subplot(ov_gs[0, 0])
    ax_fashion = fig.add_subplot(ov_gs[0, 1])
    ax_means   = fig.add_subplot(ov_gs[1, 0])
    ax_stats   = fig.add_subplot(ov_gs[1, 1])
    overview_axes = [ax_mnist, ax_fashion, ax_means, ax_stats]

    # 绑制概览面板 (一次性, 数据不变)
    plot_class_grid(ax_mnist, mnist_samples, MNIST_CLASSES,
                    '① MNIST 手写数字 (10 类 × 8 样本)')
    if fashion_ok:
        plot_class_grid(ax_fashion, fashion_samples, FASHION_CLASSES,
                        '② FashionMNIST 服饰 (10 类 × 8 样本)')
    else:
        ax_fashion.text(
            0.5, 0.5,
            'FashionMNIST\n加载失败\n\n请运行:\npython -c "from torchvision '
            "import datasets; datasets.FashionMNIST('./data', download=True)\"",
            ha='center', va='center', fontsize=12, color='gray',
            transform=ax_fashion.transAxes)
        ax_fashion.set_title('② FashionMNIST (未加载)', fontsize=13)
        ax_fashion.axis('off')

    plot_mean_images(ax_means, mnist_means, fashion_means, fashion_ok)
    plot_statistics(ax_stats, mnist_pixels, fashion_pixels, fashion_ok)

    # ── 浏览视图 axes (⑤) ───────────────────────────────────────────────
    br_gs = gridspec.GridSpec(
        BROWSER_ROWS + 1, BROWSER_COLS,
        height_ratios=[8] + [23] * BROWSER_ROWS,
        hspace=0.35, wspace=0.08, **AREA)

    info_ax = fig.add_subplot(br_gs[0, :])      # 信息栏 (跨全行)
    info_ax.axis('off')

    browser_axes = []
    for r in range(BROWSER_ROWS):
        row = []
        for c in range(BROWSER_COLS):
            ax = fig.add_subplot(br_gs[r + 1, c])
            ax.axis('off')
            row.append(ax)
        browser_axes.append(row)

    # 初始: 浏览面板隐藏
    for ax in [info_ax] + [a for row in browser_axes for a in row]:
        ax.set_visible(False)

    # ── 创建浏览器实例 ──
    browser = ImageBrowser(fig, overview_axes, browser_axes, info_ax,
                           mnist, fashion, fashion_ok)

    # ══════════════════════════════════════════════════════════════════════
    # 底部按钮栏
    # ══════════════════════════════════════════════════════════════════════
    btn_y = 0.04
    btn_h = 0.035

    # ── 视图切换 ──
    ax_ov = fig.add_axes([0.03, btn_y, 0.05, btn_h])
    b_ov = Button(ax_ov, '概览', color='#4a90d9', hovercolor='#5a9fe9')
    b_ov.on_clicked(browser.show_overview)
    browser.view_btn_overview = b_ov
    browser.buttons.append(b_ov)

    ax_br = fig.add_axes([0.085, btn_y, 0.05, btn_h])
    b_br = Button(ax_br, '浏览', color='#e0e0e0', hovercolor='#d0d0d0')
    b_br.on_clicked(browser.show_browser)
    browser.view_btn_browser = b_br
    browser.buttons.append(b_br)

    # ── 翻页 ──
    x = 0.155
    for label, w, callback in [
        ('⏮',      0.03, browser.on_first),
        ('◀ 上一页', 0.065, browser.on_prev),
        ('下一页 ▶', 0.065, browser.on_next),
        ('⏭',      0.03, browser.on_last),
    ]:
        ax_btn = fig.add_axes([x, btn_y, w, btn_h])
        b = Button(ax_btn, label, color='#e0e0e0', hovercolor='#c8c8c8')
        b.on_clicked(callback)
        browser.buttons.append(b)
        x += w + 0.005

    # ── 数据集切换 ──
    ax_ds = fig.add_axes([x + 0.01, btn_y, 0.085, btn_h])
    b = Button(ax_ds, '数据集 [D]', color='#b8d4e3', hovercolor='#98c0d8')
    b.on_clicked(browser.on_switch_dataset)
    browser.buttons.append(b)

    # ── 类别筛选 ──
    fig.text(0.48, btn_y + btn_h / 2, '类别:',
             fontsize=9, ha='right', va='center',
             fontweight='bold', color='0.4')

    class_labels = ['全部'] + [str(i) for i in range(10)]
    class_ids = [-1] + list(range(10))
    x = 0.485
    for label, cid in zip(class_labels, class_ids):
        w = 0.038 if label == '全部' else 0.03
        ax_cls = fig.add_axes([x, btn_y, w, btn_h])
        color = '#4a90d9' if cid == -1 else '#e0e0e0'
        b = Button(ax_cls, label, color=color, hovercolor='#c8c8c8')
        b.on_clicked(browser.make_class_handler(cid))
        browser.buttons.append(b)
        browser.class_btn_objs.append((cid, b))
        x += w + 0.004

    # ── 键盘事件 ──
    fig.canvas.mpl_connect('key_press_event', browser.on_key)

    # ── 快捷键提示 ──
    fig.text(0.5, 0.008,
             '快捷键:  Tab 切换视图  |  ← → 翻页  |  Home/End 首末页  |  '
             'D 切换数据集  |  A 全部  |  0-9 筛选类别',
             ha='center', va='bottom', fontsize=8, color='0.5',
             style='italic')

    print("✓ 完成! Tab 切换概览/浏览视图. 关闭窗口退出.")
    plt.show()


if __name__ == '__main__':
    main()
