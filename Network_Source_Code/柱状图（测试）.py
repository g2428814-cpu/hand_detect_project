import matplotlib.pyplot as plt

class CustomBarChart:
    def __init__(self):
        self.categories = ['TRS', 'GCN', 'DGSTA', 'DDNET']
        # self.bar_data = [
        #     [98.07, 96.57, 96.36, 94.2, 99.48],
        #     [98.62, 98.44, 98.05, 98.29, 99.27],
        #     [96.57, 96.23, 95.56, 95.87, 97.69],
        #     [97.5, 74.57, 69.4, 83.71, 98.1]
        # ]
        # self.bar_labels = [
        #     ["3776/3850", "3718/3850", "3710/3850", "3627/3850", "3830/3850"],
        #     ["3797/3850", "3790/3850", "3775/3850", "3784/3850", "3822/3850"],
        #     ["3718/3850", "3705/3850", "3679/3850", "3691/3850", "3761/3850"],
        #     ["3754/3850", "2871/3850", "2672/3850", "3223/3850", "3777/3850"]
        # ]

        self.bar_data = [
            [97.95, 95.88, 97.43, 95.33, 99.53],
            [97.95, 95.88, 97.43, 95.33, 99.53],
            [97.95, 95.88, 97.43, 95.33, 99.53],
            [97.95, 95.88, 97.43, 95.33, 99.53]
        ]
        self.bar_labels = [
            ["135754/138600", "132896/138600", "135044/138600", "132123/138600", "137949/138600"],
            ["3797/3850", "3790/3850", "3775/3850", "3784/3850", "3822/3850"],
            ["3718/3850", "3705/3850", "3679/3850", "3691/3850", "3761/3850"],
            ["3754/3850", "2871/3850", "2672/3850", "3223/3850", "3777/3850"]
        ]



        self.point_data = self.bar_data
        self.bar_colors_matrix = [
            ['#F9CCE0', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFD93D'],
            ['#F9CCE0', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFD93D'],
            ['#F9CCE0', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFD93D'],
            ['#F9CCE0', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFD93D']
        ]
        self.point_shapes = ['o', 'D', '^', 's', '*']
        self.line_styles = ['-', '--', ':', '-.', (0, (3, 1, 1, 1))]
        self.line_widths = [2, 2.5, 2, 2.5, 3]
        self.point_colors = ['#F9CCE0', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFD93D']
        self.figsize = (16, 8)
        self.dpi = 100
        self.point_size = 150
        self.label_fontsize = 13
        self.point_value_fontsize = 15
        self.top_label_fontsize = 15  # 顶部分子分母的字体

    def draw_chart(self, save_path=None, show_plot=True, save_dpi=1200):
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        bar_width = 1.2
        category_spacing = 8
        bar_spacing = 0.2
        feature_points = [[] for _ in range(5)]

        # 柱子本身
        for cat_idx, category in enumerate(self.categories):
            category_start = cat_idx * category_spacing
            for bar_idx in range(5):
                x_pos = category_start + bar_idx * (bar_width + bar_spacing)
                height = self.bar_data[cat_idx][bar_idx]
                bar_color = self.bar_colors_matrix[cat_idx][bar_idx]
                ax.bar(x_pos, height, bar_width, color=bar_color,
                       edgecolor='white', linewidth=0.5, alpha=0.85)
                feature_points[bar_idx].append((x_pos, height))

        # ===== 计算每组的中心x坐标（用于横坐标模型标签） =====
        category_centers = []
        for cat_idx in range(len(self.categories)):
            category_start = cat_idx * category_spacing
            bar_positions = [category_start + bar_idx * (bar_width + bar_spacing) for bar_idx in range(5)]
            center_x = sum(bar_positions) / 5
            category_centers.append(center_x)

        # ===== 绘制分式标签：所有分数标签同一高度，居中 =====
        fixed_label_y = 64  # 分式标签的y坐标，可根据图形调整
        gap = 1.3            # 分子-分母行间隔
        line_halfwidth = 0.8 # 横线两端距离

        for cat_idx, category in enumerate(self.categories):
            category_start = cat_idx * category_spacing
            for bar_idx in range(5):
                x_pos = category_start + bar_idx * (bar_width + bar_spacing)
                label = self.bar_labels[cat_idx][bar_idx]
                numerator, denominator = label.split('/')

                numerator_y = fixed_label_y + gap/2
                denominator_y = fixed_label_y - gap/2

                # 分子
                ax.text(x_pos, numerator_y, numerator, ha='center', va='bottom',
                        color='black', fontweight='bold', fontsize=self.top_label_fontsize,
                        bbox=None)

                # 分母
                ax.text(x_pos, denominator_y, denominator, ha='center', va='top',
                        color='black', fontweight='bold', fontsize=self.top_label_fontsize,
                        bbox=None)

                # 横线
                ax.plot([x_pos - line_halfwidth/2, x_pos + line_halfwidth/2],
                        [fixed_label_y, fixed_label_y], color='black', linewidth=1.8, zorder=10)

        # 点和百分比
        for feature_idx in range(5):
            points = feature_points[feature_idx]
            if len(points) > 1:
                x_coords = [p[0] for p in points]
                y_coords = [p[1] for p in points]
                ax.plot(x_coords, y_coords,
                        color=self.point_colors[feature_idx],
                        linewidth=self.line_widths[feature_idx],
                        linestyle=self.line_styles[feature_idx],
                        zorder=5, alpha=0.9)
            for x, y in points:
                ax.scatter(x, y, s=self.point_size,
                           color=self.point_colors[feature_idx],
                           marker=self.point_shapes[feature_idx],
                           edgecolors='white', linewidth=2, zorder=6)
                ax.text(x, y + 1.2, f"{y:.2f}%",
                        ha='center', va='bottom',
                        fontsize=self.point_value_fontsize, color=self.point_colors[feature_idx], fontweight='bold',zorder=10)

        # ===== 坐标轴和网格 =====
        ax.set_ylim(50, 103)
        ax.set_xlim(-1, len(self.categories) * category_spacing + 1)
        ax.set_yticks(range(50, 101, 5))
        ax.set_yticklabels([f'{i}%' for i in range(50, 101, 5)], fontsize=19)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)

        # ===== X轴下方模型标签 =====
        ax.set_xticks(category_centers)
        ax.set_xticklabels(self.categories, fontsize=19, fontweight='bold', color='black')

        ax.set_ylabel('准确率 (%)', fontsize=17, fontweight='bold')
        ax.set_xlabel('模型类别', fontsize=19, fontweight='bold')
        ax.set_title('各模型与各特征组合测试数据集准确率对比图', fontsize=19, fontweight='bold', pad=20)

        legend_elements = []
        feature_names = ['特征组合1', '特征组合2', '特征组合3', '特征组合4', '特征组合5']
        for i in range(5):
            legend_elements.append(plt.Line2D([0], [0], marker=self.point_shapes[i],
                                              color=self.point_colors[i], linewidth=self.line_widths[i],
                                              linestyle=self.line_styles[i], markersize=10,
                                              label=feature_names[i]))
        ax.legend(handles=legend_elements, loc='lower right', fontsize=12, framealpha=0.9)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=save_dpi, bbox_inches='tight')
            print(f"图表已保存到: {save_path} (DPI: {save_dpi})")
        if show_plot:
            plt.show()
        return fig, ax

def main():
    print("生成自定义柱状图（分式标签+底部类别标签）")
    chart = CustomBarChart()
    chart.draw_chart(
        save_path='C:\\Users/lenovo/Desktop/hand_detect_project/Network_Source_Code\\各模型与各特征组合测试数据集准确率对比图.png',
        save_dpi=1200
    )
    print("图表生成完成！")

if __name__ == "__main__":
    main()
