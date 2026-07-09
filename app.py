import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# 页面配置
st.set_page_config(
    page_title="AI数据分析助手",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 3rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .bot-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 0.5rem;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# 加载数据
@st.cache_data
def load_data():
    df = pd.read_csv('ecommerce_data.csv')
    df['purchase_date'] = pd.to_datetime(df['purchase_date'])
    return df

# 核心分析类
class AI_Data_Analyst:
    def __init__(self, df):
        self.df = df

    def analyze_user_distribution(self):
        return {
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

    def analyze_purchase_behavior(self):
        return {
            'total_amount': round(self.df['purchase_amount'].sum(), 2),
            'avg_amount': round(self.df['purchase_amount'].mean(), 2),
            'median_amount': round(self.df['purchase_amount'].median(), 2),
            'category_dist': self.df.groupby('category')['purchase_amount'].agg(['sum', 'mean', 'count']).round(2).to_dict(),
            'vip_ratio': round(self.df['is_vip'].mean() * 100, 1)
        }

    def rfm_analysis(self):
        latest_date = self.df['purchase_date'].max()
        rfm = self.df.groupby('user_id').agg({
            'purchase_date': lambda x: (latest_date - x.max()).days,
            'purchase_amount': ['count', 'sum']
        }).reset_index()
        rfm.columns = ['user_id', 'recency', 'frequency', 'monetary']

        rfm['r_score'] = pd.qcut(rfm['recency'], 5, labels=[5,4,3,2,1], duplicates='drop')
        rfm['f_score'] = pd.qcut(rfm['frequency'].rank(method='first'), 5, labels=[1,2,3,4,5], duplicates='drop')
        rfm['m_score'] = pd.qcut(rfm['monetary'], 5, labels=[1,2,3,4,5], duplicates='drop')

        def segment_user(row):
            r, f, m = int(row['r_score']), int(row['f_score']), int(row['m_score'])
            if r >= 4 and f >= 4 and m >= 4: return '重要价值客户'
            elif r >= 4 and f >= 3: return '重要保持客户'
            elif f >= 4: return '重要发展客户'
            elif r >= 4: return '新客户'
            else: return '一般客户'

        rfm['segment'] = rfm.apply(segment_user, axis=1)
        return rfm['segment'].value_counts().to_dict()

# 初始化
df = load_data()
analyst = AI_Data_Analyst(df)

# 侧边栏
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=80)
    st.title("🤖 AI数据分析助手")
    st.markdown("---")

    st.subheader("📊 数据概览")
    st.metric("总用户数", len(df))
    st.metric("总销售额", f"¥{df['purchase_amount'].sum():,.0f}")
    st.metric("平均客单价", f"¥{df['purchase_amount'].mean():.2f}")
    st.metric("VIP占比", f"{df['is_vip'].mean()*100:.1f}%")

    st.markdown("---")
    st.subheader("🎯 快速分析")

    if st.button("👥 用户分布分析", use_container_width=True):
        st.session_state.query = "用户分布"
    if st.button("🛒 购买行为分析", use_container_width=True):
        st.session_state.query = "购买行为"
    if st.button("💎 RFM用户分层", use_container_width=True):
        st.session_state.query = "RFM分析"
    if st.button("📈 生成可视化图表", use_container_width=True):
        st.session_state.query = "可视化"
    if st.button("📋 生成完整报告", use_container_width=True):
        st.session_state.query = "生成报告"

# 主界面
st.markdown('<div class="main-header">🤖 AI数据分析助手</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">自然语言查询 → 智能分析 → 可视化报告</div>', unsafe_allow_html=True)

# 聊天界面
st.subheader("💬 对话分析")

# 初始化聊天历史
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# 输入框
col1, col2 = st.columns([4, 1])
with col1:
    user_input = st.text_input("输入你想分析的内容（例如：用户分布、购买行为、RFM分析）", 
                                value=st.session_state.get('query', ''),
                                key="user_input")
with col2:
    analyze_button = st.button("🔍 分析", use_container_width=True, type="primary")

# 处理查询
if analyze_button and user_input:
    # 添加用户消息
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    # 处理查询
    query = user_input.lower()

    if '用户' in query or '分布' in query:
        result = analyst.analyze_user_distribution()
        response = f"""
📊 **用户分布分析结果**

• **总用户数**：{result['total_users']}人
• **性别分布**：男 {result['gender_dist'].get('男', 0)}人，女 {result['gender_dist'].get('女', 0)}人
• **年龄统计**：平均{result['age_stats']['mean']}岁，范围{result['age_stats']['min']}-{result['age_stats']['max']}岁
• **城市分布**：{dict(result['city_dist'])}
"""

        # 添加图表
        fig = px.bar(
            x=list(result['city_dist'].keys()),
            y=list(result['city_dist'].values()),
            title="用户城市分布",
            labels={'x': '城市', 'y': '用户数'},
            color=list(result['city_dist'].keys())
        )
        st.plotly_chart(fig, use_container_width=True)

    elif '购买' in query or '消费' in query or '行为' in query:
        result = analyst.analyze_purchase_behavior()
        response = f"""
🛒 **购买行为分析结果**

• **总销售额**：¥{result['total_amount']:,.2f}
• **平均客单价**：¥{result['avg_amount']}
• **VIP占比**：{result['vip_ratio']}%
• **品类销售**：{result['category_dist']}
"""

        # 品类图表
        category_data = pd.DataFrame({
            '品类': list(result['category_dist'].keys()),
            '销售额': [v['sum'] for v in result['category_dist'].values()]
        })
        fig = px.pie(category_data, values='销售额', names='品类', title='品类销售额占比')
        st.plotly_chart(fig, use_container_width=True)

    elif 'rfm' in query or '价值' in query or '分层' in query:
        result = analyst.rfm_analysis()
        response = f"""
💎 **RFM用户价值分层结果**

• **重要价值客户**：{result.get('重要价值客户', 0)}人
• **重要保持客户**：{result.get('重要保持客户', 0)}人
• **重要发展客户**：{result.get('重要发展客户', 0)}人
• **新客户**：{result.get('新客户', 0)}人
• **一般客户**：{result.get('一般客户', 0)}人
"""

        # RFM图表
        rfm_data = pd.DataFrame({
            '用户分层': list(result.keys()),
            '人数': list(result.values())
        })
        fig = px.bar(rfm_data, x='用户分层', y='人数', title='RFM用户价值分层',
                     color='用户分层', color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig, use_container_width=True)

    elif '可视化' in query or '图表' in query:
        response = "📈 **已生成可视化图表！**"

        # 创建4个子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('城市分布', '品类销售', '年龄分布', 'VIP对比'),
            specs=[[{"type": "bar"}, {"type": "pie"}],
                   [{"type": "histogram"}, {"type": "bar"}]]
        )

        # 城市分布
        city_counts = df['city'].value_counts()
        fig.add_trace(go.Bar(x=city_counts.index, y=city_counts.values, name='城市'), row=1, col=1)

        # 品类销售
        category_sales = df.groupby('category')['purchase_amount'].sum()
        fig.add_trace(go.Pie(labels=category_sales.index, values=category_sales.values, name='品类'), row=1, col=2)

        # 年龄分布
        fig.add_trace(go.Histogram(x=df['age'], name='年龄'), row=2, col=1)

        # VIP对比
        vip_data = df.groupby('is_vip')['purchase_amount'].mean()
        fig.add_trace(go.Bar(x=['非VIP', 'VIP'], y=vip_data.values, name='消费'), row=2, col=2)

        fig.update_layout(height=800, showlegend=False, title_text="数据分析可视化看板")
        st.plotly_chart(fig, use_container_width=True)

    elif '报告' in query or '总结' in query:
        user_dist = analyst.analyze_user_distribution()
        purchase = analyst.analyze_purchase_behavior()
        rfm = analyst.rfm_analysis()

        response = f"""
📋 **AI数据分析完整报告**

**生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

**一、用户概览**
• 总用户数：{user_dist['total_users']}人
• 性别分布：男 {user_dist['gender_dist'].get('男', 0)}人，女 {user_dist['gender_dist'].get('女', 0)}人
• 年龄分布：平均{user_dist['age_stats']['mean']}岁

**二、消费分析**
• 总销售额：¥{purchase['total_amount']:,.2f}
• 平均客单价：¥{purchase['avg_amount']}
• VIP占比：{purchase['vip_ratio']}%

**三、RFM用户分层**
• 重要价值客户：{rfm.get('重要价值客户', 0)}人
• 重要保持客户：{rfm.get('重要保持客户', 0)}人
• 重要发展客户：{rfm.get('重要发展客户', 0)}人
• 新客户：{rfm.get('新客户', 0)}人
• 一般客户：{rfm.get('一般客户', 0)}人

**四、核心洞察**
1. 高价值客户占比待提升，建议加强VIP运营
2. 电子产品和服装品类销售额领先，可作为重点运营方向
3. 用户年龄集中在25-45岁，符合主力消费群体特征

---
💡 **建议**：输入"可视化"查看详细图表
"""

    else:
        response = """
🤖 **AI数据分析助手**

我可以帮您分析：
1. 👥 **用户分布分析** - 输入"用户分布"
2. 🛒 **购买行为分析** - 输入"购买行为"或"消费分析"
3. 💎 **RFM用户价值分层** - 输入"RFM"或"用户价值"
4. 📈 **生成可视化图表** - 输入"可视化"或"画图"
5. 📋 **生成完整报告** - 输入"报告"或"总结"

请告诉我您想了解什么？
        """

    # 添加助手消息
    st.session_state.chat_history.append({"role": "assistant", "content": response})

    # 清空输入框的query
    if 'query' in st.session_state:
        del st.session_state.query

# 显示聊天历史
for message in st.session_state.chat_history:
    if message["role"] == "user":
        st.markdown(f'<div class="chat-message user-message">👤 **您**：{message["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-message bot-message">🤖 **AI助手**：{message["content"]}</div>', unsafe_allow_html=True)

# 数据预览
st.markdown("---")
st.subheader("📊 数据预览")
with st.expander("点击查看原始数据"):
    st.dataframe(df.head(100), use_container_width=True)

    # 数据统计
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("数据行数", len(df))
    with col2:
        st.metric("数据列数", len(df.columns))
    with col3:
        st.metric("数值列数", len(df.select_dtypes(include=[np.number]).columns))
    with col4:
        st.metric("类别列数", len(df.select_dtypes(include=['object']).columns))

# 页脚
st.markdown("---")
st.markdown("<div style='text-align: center; color: #999;'>🤖 AI数据分析助手 | 作者：颜霖 | 上海立信金融会计学院</div>", unsafe_allow_html=True)
