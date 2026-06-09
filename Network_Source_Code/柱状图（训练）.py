
# 73分开也是这个


import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.patches as patches


class CustomBarChart:
    def __init__(self):
        """初始化自定义柱状图类"""
        # 类别名称 - 现在有5个类别
        self.categories = ['', '', '', '', '']

        # 柱状图数据 (5个类别，每个类别10个值)
        self.bar_data = [
            # #TRS 新
            # [100, 90, 100, 95.24, 85, 90, 95, 100, 100, 95],  # 组合一
            # [100, 100, 100, 85.71, 65, 90, 100, 95, 100, 80],  # 组合二
            # [100, 100, 100, 100, 60, 100, 100, 90, 90.48, 90],  # 组合三
            # [100, 100, 100, 95.24, 90, 40, 100, 95, 100, 90],  # 组合四
            # [100, 100, 95, 100, 100, 100, 100, 100, 90.48, 95]  # 组合五       改完了

            # # GCN 旧
            # [100,	100,	100,	90.91,	60,	90,	100,	100,	100,	100,],  # 组合一
            # [100,	90,	100,	81.82,	20,	100,	100,	100,	90.91,	90,],  # 组合二
            # [100,	90,	100,	81.82,	100,	80,	100,	80,	90.91,	90,],  # 组合三
            # [100,	90,	100,	81.82,	40,	100,	100,	100,	90.91,	100,],  # 组合四
            # [100,	80,	100,	90.91,	100,	100,	100,	100,	100,	100,]  # 组合五

            # # GCN 新
            # [100, 100, 100, 85, 60, 80, 100, 100, 100, 95],  # 组合一
            # [100, 100, 96, 65, 60, 80, 100, 100, 90, 80],  # 组合二
            # [100, 100, 90, 80, 85, 70, 100, 100, 100, 100],  # 组合三
            # [100, 100, 100, 75, 95, 90, 100, 100, 90, 95],  # 组合四
            # [95, 95, 95, 90, 95, 95, 90, 95, 100, 100]  # 组合五      改完了

            # GCN 旧
            # [90,	100,	100,	90,	90,	70,	100,	100,	100,	90],  # 组合一
            # [100,	81.82,	90.91,	90.91,	81.82,	54.55,	90,	100,	80,	100],  # 组合二
            # [100,	100,	100,	100,	60,	80,	100,	100,	90,	100],  # 组合三
            # [100,	100,	100,	90,	90,	90,	100,	100,	70,	80],  # 组合四
            # [100,	80,	100,	70,	100,	100,	100,	100,	100,	90]  # 组合五

            # DG-STA 新
            # [100, 100, 100, 100, 75, 95, 100, 100, 95, 100],  # 组合一
            # [100, 100, 100, 90, 95, 70, 100, 95, 95, 100],  # 组合二
            # [100, 100, 75, 100, 100, 85, 100, 100, 100, 95],  # 组合三
            # [90, 100, 100, 100, 85, 100, 100, 95, 100, 95],  # 组合四
            # [90, 95, 90, 100, 100, 100, 100, 100, 100, 100]  # 组合五     改完了

            # DG-STA 旧
            # [100,	100,	100,	100,	70,	70,	100,	100,	100,	100],  # 组合一
            # [100,	100,	100,	90,	80,	70,	100,	100,	100,	90],  # 组合二
            # [100,	100,	100,	100,	70,	90,	100,	100,	100,	90],  # 组合三
            # [100,	100,	100,	100,	100,	70,	100,	100,	100,	60],  # 组合四
            # [100,	100,	100,	90,	80,	100,	100,	100,	100,	90]  # 组合五

            # DD-NET 新
            # [100, 100, 100, 81.25, 100, 82.35, 100, 100, 82.35, 82.35],  # 组合一
            # [81.25, 100, 100, 100, 94.44, 94.44, 100, 94.12, 100, 100],  # 组合二
            # [78.57, 77.78, 87.5, 87.5, 93.33, 100, 92.31, 88.24, 76.47, 76.47],  # 组合三
            # [100, 100, 87.5, 93.75, 93.33, 100, 100, 94.12, 100, 100],  # 组合四
            # [100, 88.89, 100, 100, 100, 100, 100, 94.44, 94.44, 100]  # 组合五    改完了

            # DD-NET 旧
            # [100,	87.5,	100,	100,	100,	77.78,	100,	100,	66.67,	100],  # 组合一
            # [100,	100,	100,	75,	44.4,	100,	100,	75,	55.56,	100],  # 组合二
            # [100,	87.5,	85.71,	100,	55.56,	88.89,	100,	87.5,	55.56,	100],  # 组合三
            # [100,	75,	71.43,	87.5,	100,	100,	100,	37.5,	100,	100],  # 组合四
            # [100,	75,	100,	87.5,	100,	100,	100,	75,	100,	100]  # 组合五

            # # TRS新（73分开）
            # [99.97,	99.99,	99.39,	96.91,	96.91,	90.08,	99.88,	98.49,	96.36,	93.15],  # 组合一
            # [99.21,	99.24,	94.87,	94.99,	88.94,	74.81,	99.88,	98.33,	98.33,	84.37],  # 组合二
            # [99.32,	99.93,	99.46,	98.38,	90.67,	74.67,	99.89,	99.67,	98.72,	87.06],  # 组合三
            # [96.73,	96.81,	98.38,	97.90,	89.86,	75.08,	99.11,	98.58,	93.11,	82.22],  # 组合四
            # [98.59,	99.96,	99.99,	100,	100,	100,	99.51,	99.28,	99.28,	99.61]  # 组合五

            # # GCN新（73分开）
            # [98.62, 97.50, 96.62, 94.42, 91.22, 93.57, 99.27, 96.99, 91.78, 95.22],  # 组合一
            # [99.65, 98.65, 94.67, 96.40, 80.97, 74.64, 95.21, 94.83, 88.72, 81.06],  # 组合二
            # [99.62, 99.41, 98.44, 93.26, 90.83, 70.71, 98.65, 98.65, 97.72, 91.63],  # 组合三
            # [99.12, 98.21, 97.91, 98.71, 95.58, 74.29, 99.48, 98.06, 97.31, 89.04],  # 组合四
            # [96.97, 97.84, 97.33, 98.90, 98.08, 95.56, 98.92, 97.72, 95.57, 92.15]  # 组合五

            # DG-STA新（73分开）
            [98.48, 99.56, 96.75, 95.04, 59.36, 67.86, 97.46, 92.32, 81.82, 86.06],  # 组合一
            [96.12, 99.96, 98.98, 92.87, 59.94, 52.75, 99.83, 92.35, 59.91, 67.96],  # 组合二
            [95.14, 99.09, 97.70, 95.44, 91.36, 74.46, 98.15, 94.23, 78.70, 81.30],  # 组合三
            [99.59, 99.61, 96.51, 97.47, 91.67, 85.44, 99.65, 96.37, 85.55, 85.19],  # 组合四
            [93.89, 98.59, 95.40, 99.65, 98.94, 99.96, 98.91, 96.31, 97.10, 98.94]  # 组合五

            # # DD-NET新（73分开）
            # [99.98, 100.00, 100.00, 99.43, 79.81, 95.78, 98.53, 97.69, 75.28, 74.56],  # 组合一
            # [50.37, 95.28, 52.52, 48.72, 28.33, 87.58, 91.65, 73.01, 78.79, 71.13],  # 组合二
            # [60.62, 73.12, 57.38, 62.22, 30.53, 59.06, 73.02, 74.44, 81.04, 74.70],  # 组合三
            # [84.54, 95.91, 70.26, 50.32, 43.11, 80.24, 98.02, 80.81, 74.56, 79.33],  # 组合四
            # [95.49, 98.24, 97.90, 99.97, 99.64, 99.96, 95.65, 98.51, 95.35, 99.22]  # 组合五
        ]

        # 圆点数据和标签 - 现在有5个
        # TRS 新
        # self.point_data = [95.02, 91.57, 93.05, 91.02, 98.04]         #改完了
        # self.point_labels = ['', '', '', '', '']

        # # TRS 旧
        # self.point_data = [94.091, 87.273, 91.273, 90.273, 97.091]
        # self.point_labels = ['94.091', '87.273', '91.273', '90.273', '97.091']

        # GCN 新
        # self.point_data = [92, 87, 92.5, 94.5, 95]      #改完了
        # self.point_labels = ['', '', '', '', '']

        # GCN 旧
        # self.point_data = [93, 87.001, 93, 92, 94]
        # self.point_labels = ['93', '87.001', '93', '92', '94']

        # DG-STA 新
        # self.point_data = [96.5, 94.5, 95.5, 96.5, 97.5]     #改完了
        # self.point_labels = ['', '', '', '', '']

        # DG-STA 旧
        # self.point_data = [94, 93, 95, 93, 96]
        # self.point_labels = ['94', '93', '95', '93', '96']

        # DD-NET 新
        # self.point_data = [92.83, 96.42, 85.81, 96.87, 97.78]    #改完了
        # self.point_labels = ['', '', '', '', '']
        #
        # # DD-NET 旧
        # self.point_data = [93.195, 84.996, 86.072, 87.143, 93.75]
        # self.point_labels = ['93.195', '84.996', '86.072', '87.143', '93.75']

        # TRS新（73分开）
        # self.point_data = [97.11, 93.297, 94.777, 92.778, 99.622]
        # self.point_labels = ['', '', '', '', '']       #归一化结果

        # # GCN新（73分开）
        # self.point_data = [95.52, 90.48, 93.89, 94.77, 96.90]
        # self.point_labels = ['', '', '', '', '']           #归一化结果

        # DG-STA新（73分开）
        self.point_data = [87.47, 82.06, 90.55, 93.70, 97.76]
        self.point_labels = ['', '', '', '', '']              #归一化结果

        # # DD-NET新（73分开）
        # self.point_data = [92.106, 67.738, 64.613, 75.71, 97.993]
        # self.point_labels = ['', '', '', '', '']                #归一化结果   红点上面的数字

        # 每个类别的柱状图颜色 - 现在有5种颜色
        self.bar_colors = ['#8ECFC9', '#E7DAD2', '#82B0D2', '#BEB8DC', '#FFBE7A']  # 粉、青、蓝、绿、黄

        # 圆点和连线颜色
        self.point_color = '#ea4335'
        self.point_line_color = '#ea4335'

        # 图形设置
        self.figsize = (14, 7)  # 增加宽度以适应5个类别
        self.dpi = 100
        self.point_size = 200  # 圆点大小 (scatter用的s参数)
        self.line_width = 2  # 连接线宽度
        self.label_fontsize = 18  # 圆点标签字体大小

    def set_categories(self, categories):
        """设置类别名称"""
        if len(categories) == 5:  # 改为5个类别
            self.categories = categories
        else:
            raise ValueError("必须提供5个类别名称")

    def set_bar_data(self, bar_data):
        """设置柱状图数据"""
        if len(bar_data) == 5 and all(len(data) == 10 for data in bar_data):  # 改为5个类别
            self.bar_data = bar_data
        else:
            raise ValueError("必须提供5个类别的数据，每个类别包含10个值")

    def set_point_data(self, point_data, point_labels=None):
        """设置圆点数据和标签"""
        if len(point_data) == 5:  # 改为5个圆点
            self.point_data = point_data
            if point_labels and len(point_labels) == 5:
                self.point_labels = point_labels
            else:
                self.point_labels = [f'{val}' for val in point_data]
        else:
            raise ValueError("必须提供5个圆点数据")

    def set_bar_colors(self, bar_colors):
        """设置每个类别的柱状图颜色"""
        if len(bar_colors) == 5:  # 改为5个颜色
            self.bar_colors = bar_colors
        else:
            raise ValueError("必须提供5个颜色")

    def set_point_colors(self, point_color=None, point_line_color=None):
        """设置圆点和连线颜色"""
        if point_color:
            self.point_color = point_color
        if point_line_color:
            self.point_line_color = point_line_color

    def set_point_style(self, point_size=None, line_width=None, label_fontsize=None):
        """设置圆点大小、连接线宽度和标签字体大小"""
        if point_size is not None:
            self.point_size = point_size
        if line_width is not None:
            self.line_width = line_width
        if label_fontsize is not None:
            self.label_fontsize = label_fontsize

    def draw_chart(self, save_path=None, show_plot=True, save_dpi=1200):
        """绘制图表"""
        # 创建图形和子图
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        # ------------------- 修改开始 -------------------
        # 设置全局字体为新罗马 (Times New Roman)
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']

        # 解决负号显示问题
        plt.rcParams['axes.unicode_minus'] = False
        # ------------------- 修改结束 -------------------

        # 计算位置参数
        bar_width = 0.9  # 增加柱体宽度
        category_spacing = 12
        bar_spacing = 0.05  # 减少柱子间距，给宽柱子腾空间

        # 存储圆点位置
        point_positions = []

        # 绘制每个类别的柱状图
        for cat_idx, category in enumerate(self.categories):
            # 计算当前类别的起始位置
            category_start = cat_idx * category_spacing

            # 绘制10个柱子，每个类别使用不同颜色
            for bar_idx in range(10):
                x_pos = category_start + bar_idx * (bar_width + bar_spacing)
                height = self.bar_data[cat_idx][bar_idx]

                # 绘制柱子，使用对应类别的颜色
                bar = ax.bar(x_pos, height, bar_width, color=self.bar_colors[cat_idx],
                             edgecolor='white', linewidth=0.5, alpha=0.8)

                # 在柱子中间添加数字标签
                ax.text(x_pos, height / 2, str(bar_idx), ha='center', va='center',
                        color='black', fontweight='bold', fontsize=10)

            # 计算类别中心位置
            category_center = category_start + (9 * (bar_width + bar_spacing)) / 2

            # 添加类别标签
            ax.text(category_center, -1, category, ha='center', va='top',
                    fontsize=18, fontweight='bold')

            # 记录圆点位置
            point_y = self.point_data[cat_idx]
            point_positions.append((category_center, point_y))

        # 绘制圆点之间的连接线
        if len(point_positions) > 1:
            x_coords = [pos[0] for pos in point_positions]
            y_coords = [pos[1] for pos in point_positions]
            ax.plot(x_coords, y_coords, color=self.point_line_color, linewidth=self.line_width, zorder=5)

        # 绘制圆点和标签
        for i, (x, y) in enumerate(point_positions):
            # 使用scatter绘制完美的圆形点
            ax.scatter(x, y, s=self.point_size, color=self.point_color, zorder=6, edgecolors='white', linewidth=1)

            # 添加标签，使用可调节的字体大小
            ax.text(x, y + 3, self.point_labels[i], ha='center', va='bottom',
                    fontsize=self.label_fontsize, fontweight='bold', color=self.point_color)

        # 设置坐标轴
        ax.set_ylim(0, 105)  # 稍微增加上限给标签留空间
        ax.set_xlim(-1, len(self.categories) * category_spacing)

        # 设置Y轴刻度
        ax.set_yticks(range(0, 101, 10))
        ax.set_yticklabels([])

        ax.tick_params(
            axis='y',  # 作用于Y轴
            direction='in',  # 朝向：'in' (向内), 'out' (向外), 'inout' (穿过)
            length=6,  # 刻度线长度
            width=1,  # 刻度线宽度
            colors='black',  # 颜色（建议与你的坐标轴颜色一致）
            pad=5  # 刻度与轴的距离（虽然没字，但保留个习惯）
        )
        # 隐藏X轴刻度
        ax.set_xticks([])

        # 添加网格
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)

        # 设置标签
        ax.set_ylabel('', fontsize=18, fontweight='bold')
        # ax.set_xlabel('模型类别', fontsize=14, fontweight='bold')

        # 设置标题
        ax.set_title('', fontsize=19, fontweight='bold', pad=20)

        # 美化图表
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')

        # 调整布局
        plt.tight_layout()

        # 保存图片
        if save_path:
            plt.savefig(save_path, dpi=save_dpi, bbox_inches='tight')
            print(f"图表已保存到: {save_path} (DPI: {save_dpi})")

        # 显示图表
        if show_plot:
            plt.show()

        return fig, ax


def main():
    """主函数 - 直接创建和绘制图表"""
    print("生成自定义柱状图")

    # 创建图表对象
    chart = CustomBarChart()

    # 可选：自定义每个类别的柱状图颜色
    # chart.set_bar_colors(['#F9CCE0', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFD93D'])  # 粉、青、蓝、绿、黄

    # 可选：自定义圆点和连线颜色
    # chart.set_point_colors(point_color='#ea4335', point_line_color='#ea4335')

    # 调整圆点和线条样式
    chart.set_point_style(
        point_size=200,  # 圆点大小：100-500
        line_width=2,  # 连接线宽度：1-5
        label_fontsize=18  # 标签字体大小：10-20
    )

    # 绘制并保存图表
    chart.draw_chart(
        save_path = 'C:/Users/lenovo/Desktop/hand_detect_project/Network_Source_Code/训练柱状图.png',
        save_dpi=300
    )

    print("图表生成完成！")


if __name__ == "__main__":
    main()





