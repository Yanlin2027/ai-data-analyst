
"""
AI数据分析助手 (AI Data Analyst Assistant)
============================================
一个基于Python的AI数据分析智能体，支持自然语言查询、数据分析、可视化、报告生成。

适合场景：电商数据分析、用户行为分析、RFM用户分层
技术栈：Python + pandas + matplotlib + numpy

作者：颜霖
日期：2026-07-09
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
from datetime import datetime


class AI_Data_Analyst:
    """
    AI数据分析助手

    核心功能：
    1. 自然语言查询接口 - 理解用户意图，调用相应分析
    2. 用户分布分析 - 性别、城市、年龄统计
    3. 购买行为分析 - 销售额、品类分布、VIP分析
    4. RFM用户价值分层 - 基于最近购买、频率、金额的用户分层
    5. 可视化图表生成 - 城市分布、品类销售、年龄分布、VIP对比
    6. 完整报告生成 - 综合分析报告，含洞察建议

    产品亮点：
    - 意图识别：解析自然语言，匹配分析功能
    - 结构化输出：JSON格式数据，便于前端展示
    - 自动化报告：一键生成完整数据分析报告
    - 可扩展：易于添加新的分析模块
    """

    def __init__(self, data_path='ecommerce_data.csv'):
        """
        初始化，加载数据

        Args:
            data_path: CSV数据文件路径
        """
        self.df = pd.read_csv(data_path)
        self.df['purchase_date'] = pd.to_datetime(self.df['purchase_date'])
        print(f"✅ 数据加载完成：{len(self.df)}条记录")

    # ========== 核心分析功能 ==========

    def analyze_user_distribution(self):
        """
        用户分布分析

        Returns:
            dict: 包含总用户数、性别分布、城市分布、年龄统计
        """
        result = {
            'total_users': len(self.df),
            'gender_dist': self.df['gender'].value_counts().to_dict(),
            'city_dist': self.df['city'].value_counts().to_dict(),
            'age_stats': {
                'mean': round(self.df['age'].mean(), 1),
                'median': int(self.df['age'].median()),
                'min': int(self.df['age'].min()),
                'max': int(self.df['age'].max())
            }
        }
        return result

    def analyze_purchase_behavior(self):
        """
        购买行为分析

        Returns:
            dict: 包含总销售额、平均客单价、品类分布、VIP占比
        """
        result = {
            'total_amount': round(self.df['purchase_amount'].sum(), 2),
            'avg_amount': round(self.df['purchase_amount'].mean(), 2),
            'median_amount': round(self.df['purchase_amount'].median(), 2),
            'category_dist': self.df.groupby('category')['purchase_amount'].agg(['sum', 'mean', 'count']).round(2).to_dict(),
            'vip_ratio': round(self.df['is_vip'].mean() * 100, 1)
        }
        return result

    def rfm_analysis(self):
        """
        RFM用户价值分层模型

        R: Recency (最近购买时间)
        F: Frequency (购买频率)  
        M: Monetary (购买金额)

        分层规则：
        - 重要价值客户：R高、F高、M高
        - 重要保持客户：R高、F中高
        - 重要发展客户：F高
        - 新客户：R高
        - 一般客户：其他

        Returns:
            dict: 包含各分层用户数量、Top用户列表
        """
        latest_date = self.df['purchase_date'].max()

        # 计算RFM指标
        rfm = self.df.groupby('user_id').agg({
            'purchase_date': lambda x: (latest_date - x.max()).days,
            'purchase_amount': ['count', 'sum']
        }).reset_index()

        rfm.columns = ['user_id', 'recency', 'frequency', 'monetary']

        # 分箱打分（1-5分）
        rfm['r_score'] = pd.qcut(rfm['recency'], 5, labels=[5,4,3,2,1], duplicates='drop')
        rfm['f_score'] = pd.qcut(rfm['frequency'].rank(method='first'), 5, labels=[1,2,3,4,5], duplicates='drop')
        rfm['m_score'] = pd.qcut(rfm['monetary'], 5, labels=[1,2,3,4,5], duplicates='drop')

        # 用户分层
        def segment_user(row):
            r, f, m = int(row['r_score']), int(row['f_score']), int(row['m_score'])
            if r >= 4 and f >= 4 and m >= 4:
                return '重要价值客户'
            elif r >= 4 and f >= 3:
                return '重要保持客户'
            elif f >= 4:
                return '重要发展客户'
            elif r >= 4:
                return '新客户'
            else:
                return '一般客户'

        rfm['segment'] = rfm.apply(segment_user, axis=1)
        segment_dist = rfm['segment'].value_counts().to_dict()

        return {
            'segment_distribution': segment_dist,
            'top_users': rfm.nlargest(5, 'monetary')[['user_id', 'recency', 'frequency', 'monetary', 'segment']].to_dict('records')
        }

    # ========== 可视化功能 ==========

    def create_visualizations(self):
        """
        生成可视化图表

        生成4个子图：
        1. 用户城市分布 - 柱状图
        2. 品类销售额分布 - 柱状图
        3. 用户年龄分布 - 直方图
        4. VIP vs 非VIP平均消费 - 对比柱状图
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 城市分布
        city_counts = self.df['city'].value_counts()
        axes[0, 0].bar(city_counts.index, city_counts.values, color='steelblue')
        axes[0, 0].set_title('用户城市分布', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('用户数')

        # 2. 品类销售额
        category_sales = self.df.groupby('category')['purchase_amount'].sum().sort_values(ascending=False)
        axes[0, 1].bar(category_sales.index, category_sales.values, color='coral')
        axes[0, 1].set_title('品类销售额分布', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('销售额')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # 3. 年龄分布
        axes[1, 0].hist(self.df['age'], bins=20, color='lightgreen', edgecolor='black')
        axes[1, 0].set_title('用户年龄分布', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('年龄')
        axes[1, 0].set_ylabel('用户数')

        # 4. VIP vs 非VIP消费对比
        vip_comparison = self.df.groupby('is_vip')['purchase_amount'].mean()
        axes[1, 1].bar(['非VIP', 'VIP'], vip_comparison.values, color=['gray', 'gold'])
        axes[1, 1].set_title('VIP vs 非VIP平均消费', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('平均消费金额')

        plt.tight_layout()
        plt.savefig('analysis_report.png', dpi=150, bbox_inches='tight')
        print("✅ 可视化图表已保存：analysis_report.png")
        plt.show()

    # ========== 自然语言查询接口（Agent核心） ==========

    def query(self, user_input):
        """
        自然语言查询接口

        模拟AI Agent的意图识别和工具调用：
        1. 解析用户输入，识别意图
        2. 调用相应分析功能
        3. 格式化输出结果

        Args:
            user_input: 用户自然语言输入

        Returns:
            str: 结构化分析结果
        """
        user_input = user_input.lower()

        # 意图识别（关键词匹配）
        if '用户' in user_input or '分布' in user_input:
            return self._format_response('用户分布分析', self.analyze_user_distribution())

        elif '购买' in user_input or '消费' in user_input or '行为' in user_input:
            return self._format_response('购买行为分析', self.analyze_purchase_behavior())

        elif 'rfm' in user_input or '价值' in user_input or '分层' in user_input:
            return self._format_response('RFM用户价值分析', self.rfm_analysis())

        elif '可视化' in user_input or '图表' in user_input or '画图' in user_input:
            self.create_visualizations()
            return "✅ 已生成可视化图表！"

        elif '报告' in user_input or '总结' in user_input:
            return self.generate_full_report()

        else:
            # 默认回复，引导用户
            return """
🤖 AI数据分析助手

我可以帮您分析：
1. 用户分布分析 - 输入"用户分布"
2. 购买行为分析 - 输入"购买行为"或"消费分析"
3. RFM用户价值分层 - 输入"RFM"或"用户价值"
4. 生成可视化图表 - 输入"可视化"或"画图"
5. 生成完整报告 - 输入"报告"或"总结"

请告诉我您想了解什么？
            """

    def _format_response(self, title, data):
        """格式化输出JSON数据"""
        return f"""
📊 {title}
{'=' * 40}
{json.dumps(data, ensure_ascii=False, indent=2)}
{'=' * 40}
        """

    def generate_full_report(self):
        """
        生成完整数据分析报告

        整合所有分析模块，输出结构化报告，含核心洞察和建议。

        Returns:
            str: 完整报告文本
        """
        user_dist = self.analyze_user_distribution()
        purchase = self.analyze_purchase_behavior()
        rfm = self.rfm_analysis()

        report = f"""
📈 AI数据分析报告
生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'=' * 50}

一、用户概览
• 总用户数：{user_dist['total_users']}
• 性别分布：男 {user_dist['gender_dist'].get('男', 0)}人，女 {user_dist['gender_dist'].get('女', 0)}人
• 年龄分布：平均{user_dist['age_stats']['mean']}岁，范围{user_dist['age_stats']['min']}-{user_dist['age_stats']['max']}岁

二、消费分析
• 总销售额：¥{purchase['total_amount']}
• 平均客单价：¥{purchase['avg_amount']}
• VIP占比：{purchase['vip_ratio']}%

三、RFM用户分层
• 重要价值客户：{rfm['segment_distribution'].get('重要价值客户', 0)}人
• 重要保持客户：{rfm['segment_distribution'].get('重要保持客户', 0)}人
• 重要发展客户：{rfm['segment_distribution'].get('重要发展客户', 0)}人
• 新客户：{rfm['segment_distribution'].get('新客户', 0)}人
• 一般客户：{rfm['segment_distribution'].get('一般客户', 0)}人

四、核心洞察
1. 高价值客户占比待提升，建议加强VIP运营
2. 电子产品和服装品类销售额领先，可作为重点运营方向
3. 用户年龄集中在25-45岁，符合主力消费群体特征

{'=' * 50}
💡 输入"可视化"查看详细图表
        """

        # 保存报告到文件
        with open('analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)

        print("✅ 完整报告已保存：analysis_report.txt")
        return report


# ========== 使用示例 ==========
if __name__ == '__main__':
    # 1. 创建示例数据（首次运行）
    # create_sample_data()  # 取消注释运行一次

    # 2. 初始化助手
    analyst = AI_Data_Analyst('ecommerce_data.csv')

    # 3. 自然语言查询示例
    print(analyst.query("用户分布"))
    print(analyst.query("购买行为"))
    print(analyst.query("RFM分析"))
    print(analyst.query("生成报告"))

    # 4. 生成可视化
    # analyst.query("可视化")
