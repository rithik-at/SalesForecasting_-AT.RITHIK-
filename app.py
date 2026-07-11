import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import os
import logging
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import IsolationForest

# Configure page settings
st.set_page_config(
    page_title="Superstore Demand Intelligence System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Suppress cmdstanpy (Prophet solver logging info)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)

# Injected CSS for a state-of-the-art dark slate design (slate-950 background, glass cards, custom styling)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Typography & Styling */
    html, body, [class*="css"] {
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #090D1A;
        color: #E2E8F0;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0B132B !important;
        border-right: 1px solid #1E293B !important;
    }
    
    [data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }

    /* Custom Header Cards */
    .header-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
    }
    
    .header-title {
        color: #38BDF8;
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 8px;
    }
    
    .header-subtitle {
        color: #94A3B8;
        font-size: 16px;
        font-weight: 400;
    }

    /* Metric Cards */
    .metric-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        border-top: 4px solid #38BDF8;
        transition: transform 0.2s, box-shadow 0.2s, border-top-color 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
        border-top-color: #10B981;
    }
    
    .metric-title {
        font-size: 12px;
        color: #9CA3AF;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .metric-value {
        font-size: 26px;
        color: #F3F4F6;
        font-weight: 700;
        margin-top: 6px;
    }
    
    .metric-footer {
        font-size: 11px;
        color: #6B7280;
        margin-top: 8px;
    }

    /* Strategy Stocking Cards */
    .strategy-card {
        padding: 18px;
        border-radius: 10px;
        margin-bottom: 16px;
        border-left: 5px solid;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    
    .strategy-high-val {
        background: rgba(244, 63, 94, 0.08);
        border-left-color: #F43F5E;
        border: 1px solid rgba(244, 63, 94, 0.15);
        color: #FDA4AF;
    }
    
    .strategy-stagnant {
        background: rgba(148, 163, 184, 0.08);
        border-left-color: #94A3B8;
        border: 1px solid rgba(148, 163, 184, 0.15);
        color: #CBD5E1;
    }
    
    .strategy-growth {
        background: rgba(16, 185, 129, 0.08);
        border-left-color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.15);
        color: #A7F3D0;
    }
    
    .strategy-core {
        background: rgba(56, 189, 248, 0.08);
        border-left-color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.15);
        color: #BAE6FD;
    }

    /* Table styling for dark theme */
    div[data-testid="stTable"] table {
        background-color: #111827 !important;
        color: #E5E7EB !important;
        border-collapse: collapse;
        border-radius: 8px;
        overflow: hidden;
    }
    
    div[data-testid="stTable"] th {
        background-color: #1F2937 !important;
        color: #38BDF8 !important;
        font-weight: 600 !important;
        border: 1px solid #374151 !important;
    }
    
    div[data-testid="stTable"] td {
        border: 1px solid #374151 !important;
        background-color: #111827 !important;
    }
    
    /* Custom tabs background styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #111827 !important;
        border: 1px solid #1F2937 !important;
        padding: 6px !important;
        border-radius: 10px !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #9CA3AF !important;
        font-weight: 500 !important;
        border-radius: 6px !important;
        padding: 8px 16px !important;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #1F2937 !important;
        color: #38BDF8 !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load data with caching
@st.cache_data
def load_data():
    path = 'train.csv'
    if not os.path.exists(path):
        path = 'SalesForecasting_Superstore/train.csv'
    df = pd.read_csv(path)
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y')
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Week_Number'] = df['Order Date'].dt.isocalendar().week
    df['Week Number'] = df['Week_Number']
    df['Day_of_Week'] = df['Order Date'].dt.day_name()
    df['Quarter'] = df['Order Date'].dt.quarter
    
    season_map = {12: 'Winter', 1: 'Winter', 2: 'Winter',
                  3: 'Spring', 4: 'Spring', 5: 'Spring',
                  6: 'Summer', 7: 'Summer', 8: 'Summer',
                  9: 'Autumn', 10: 'Autumn', 11: 'Autumn'}
    df['Season'] = df['Month'].map(season_map)
    df['Ship_Time'] = (df['Ship Date'] - df['Order Date']).dt.days
    return df

try:
    df = load_data()
except Exception as e:
    st.error(f"Error loading train.csv dataset: {e}")
    st.stop()



# Load cluster mapping helper
@st.cache_data
def load_cluster_mapping():
    path = 'cluster_mapping.json'
    if not os.path.exists(path):
        path = 'SalesForecasting_Superstore/cluster_mapping.json'
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

cluster_mapping = load_cluster_mapping()

# Create main page tabs for single-page layout
tab_sales, tab_forecast, tab_anomaly, tab_segments = st.tabs([
    "Sales Overview Dashboard",
    "Forecast Explorer",
    "Anomaly Report",
    "Product Demand Segments"
])

# =====================================================================
# PAGE 1: SALES OVERVIEW DASHBOARD
# =====================================================================
with tab_sales:
    st.markdown("""
    <div class="header-card">
        <div class="header-title">📊 Sales Overview Dashboard</div>
        <div class="header-subtitle">Analyze historical retail operations, performance indicators, and category trends with interactive scoping filters.</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Inline Filters
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        selected_categories = st.multiselect(
            "Filter Category:", 
            options=sorted(df['Category'].unique()), 
            default=list(df['Category'].unique())
        )
    with col_f2:
        selected_regions = st.multiselect(
            "Filter Region:", 
            options=sorted(df['Region'].unique()), 
            default=list(df['Region'].unique())
        )
        
    if not selected_categories or not selected_regions:
        st.warning("Please select at least one Category and Region to view the dashboard.")
    else:
        filtered_df = df[df['Category'].isin(selected_categories) & df['Region'].isin(selected_regions)]
        
        # Render KPI Cards in columns
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Total Revenue</div>'
                f'<div class="metric-value">${filtered_df["Sales"].sum():,.2f}</div>'
                f'<div class="metric-footer">Across filtered scopes</div></div>',
                unsafe_allow_html=True
            )
        with kpi2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Total Orders</div>'
                f'<div class="metric-value">{filtered_df["Order ID"].nunique():,}</div>'
                f'<div class="metric-footer">Unique transaction count</div></div>',
                unsafe_allow_html=True
            )
        with kpi3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Avg Order Value</div>'
                f'<div class="metric-value">${(filtered_df["Sales"].sum() / filtered_df["Order ID"].nunique() if filtered_df["Order ID"].nunique() > 0 else 0):,.2f}</div>'
                f'<div class="metric-footer">Basket size proxy</div></div>',
                unsafe_allow_html=True
            )
        with kpi4:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Avg Fulfillment Delay</div>'
                f'<div class="metric-value">{filtered_df["Ship_Time"].mean():.2f} Days</div>'
                f'<div class="metric-footer">Order date to shipment date</div></div>',
                unsafe_allow_html=True
            )
            
        # Chart Grid
        char_col1, char_col2 = st.columns(2)
        
        with char_col1:
            st.markdown("### Total Sales by Year")
            yearly_sales = filtered_df.groupby('Year')['Sales'].sum().reset_index()
            yearly_sales['Year'] = yearly_sales['Year'].astype(str)
            
            # Plotly Bar chart
            fig_bar = px.bar(
                yearly_sales, 
                x='Year', 
                y='Sales',
                text_auto='.3s',
                color_discrete_sequence=['#38BDF8']
            )
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94A3B8'),
                xaxis=dict(title='Calendar Year', gridcolor='#1E293B'),
                yaxis=dict(title='Sales Revenue ($)', gridcolor='#1E293B'),
                margin=dict(l=20, r=20, t=10, b=20),
                height=350
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with char_col2:
            st.markdown("### Monthly Sales Trend")
            monthly_sales = filtered_df.resample('MS', on='Order Date')['Sales'].sum().reset_index()
            
            # Plotly Line/Area chart
            fig_line = px.line(
                monthly_sales, 
                x='Order Date', 
                y='Sales',
                color_discrete_sequence=['#10B981']
            )
            fig_line.update_traces(line=dict(width=3, shape='spline'))
            fig_line.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94A3B8'),
                xaxis=dict(title='Date', gridcolor='#1E293B'),
                yaxis=dict(title='Sales Revenue ($)', gridcolor='#1E293B'),
                margin=dict(l=20, r=20, t=10, b=20),
                height=350
            )
            st.plotly_chart(fig_line, use_container_width=True)
            
        # Bottom segment breakdown charts
        st.markdown("---")
        st.markdown("### Share of Sales Breakdowns")
        breakdown_col1, breakdown_col2 = st.columns(2)
        
        with breakdown_col1:
            st.markdown("#### Sales by Category")
            cat_sales = filtered_df.groupby('Category')['Sales'].sum().reset_index()
            fig_cat = px.pie(
                cat_sales, 
                values='Sales', 
                names='Category', 
                hole=0.4,
                color_discrete_sequence=['#38BDF8', '#10B981', '#F59E0B']
            )
            fig_cat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94A3B8'),
                margin=dict(l=20, r=20, t=10, b=20),
                height=300
            )
            st.plotly_chart(fig_cat, use_container_width=True)
            
        with breakdown_col2:
            st.markdown("#### Sales by Region")
            reg_sales = filtered_df.groupby('Region')['Sales'].sum().reset_index()
            fig_reg = px.pie(
                reg_sales, 
                values='Sales', 
                names='Region', 
                hole=0.4,
                color_discrete_sequence=['#38BDF8', '#10B981', '#F59E0B', '#EF4444']
            )
            fig_reg.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94A3B8'),
                margin=dict(l=20, r=20, t=10, b=20),
                height=300
            )
            st.plotly_chart(fig_reg, use_container_width=True)

# =====================================================================
# PAGE 2: FORECAST EXPLORER
# =====================================================================
with tab_forecast:
    st.markdown("""
    <div class="header-card">
        <div class="header-title">🔮 Interactive Forecast Explorer</div>
        <div class="header-subtitle">Evaluate upcoming demand trajectory utilizing the system's top-performing SARIMA model.</div>
    </div>
    """, unsafe_allow_html=True)
    
    # 1. Inputs: Segment Type Dropdown and specific category/region dropdown
    col_i1, col_i2 = st.columns(2)
    with col_i1:
        segment_type = st.selectbox("Select Segment Type:", ["Category", "Region"])
    with col_i2:
        if segment_type == "Category":
            segment_name = st.selectbox("Select Target Category:", sorted(df['Category'].unique()))
            ts_data = df[df['Category'] == segment_name].resample('MS', on='Order Date')['Sales'].sum()
        else:
            segment_name = st.selectbox("Select Target Region:", sorted(df['Region'].unique()))
            ts_data = df[df['Region'] == segment_name].resample('MS', on='Order Date')['Sales'].sum()
            
    # 2. Horizon Date Slider
    horizon = st.slider("Select Forecast Horizon (Months Ahead):", min_value=1, max_value=3, value=3)
    
    # Process Model Fitting and Forecaster
    st.markdown(f"### Projections for Segment: **{segment_name}**")
    
    with st.spinner("Fitting SARIMA model & generating predictions..."):
        # We split the segment's data into train/test to get test set MAE & RMSE
        # Test split is the final 3 months in the dataset
        train_seg = ts_data[:-3]
        test_seg = ts_data[-3:]
        
        # Fit SARIMA (1,1,1)x(1,1,1)12 on Train
        try:
            val_model = SARIMAX(
                train_seg, 
                order=(1,1,1), 
                seasonal_order=(1,1,1,12), 
                enforce_stationarity=False, 
                enforce_invertibility=False
            )
            val_res = val_model.fit(disp=False)
        except Exception:
            val_model = SARIMAX(
                train_seg, 
                order=(1,0,0), 
                seasonal_order=(0,1,0,12), 
                enforce_stationarity=False, 
                enforce_invertibility=False
            )
            val_res = val_model.fit(disp=False)
            
        val_pred = val_res.forecast(steps=3)
        
        # Calculate Validation Metrics
        mae = np.mean(np.abs(test_seg.values - val_pred.values))
        rmse = np.sqrt(np.mean((test_seg.values - val_pred.values)**2))
        
        # Now fit on the FULL segment series to generate actual future projections
        try:
            full_model = SARIMAX(
                ts_data, 
                order=(1,1,1), 
                seasonal_order=(1,1,1,12), 
                enforce_stationarity=False, 
                enforce_invertibility=False
            )
            full_res = full_model.fit(disp=False)
        except Exception:
            full_model = SARIMAX(
                ts_data, 
                order=(1,0,0), 
                seasonal_order=(0,1,0,12), 
                enforce_stationarity=False, 
                enforce_invertibility=False
            )
            full_res = full_model.fit(disp=False)
            
        # Get forecast values & confidence intervals
        forecast_res = full_res.get_forecast(steps=horizon)
        forecast_val = forecast_res.predicted_mean
        conf_int = forecast_res.conf_int()
        
        # Generate future dates (from Jan 2019 onwards)
        future_dates = pd.date_range(start='2019-01-01', periods=horizon, freq='MS')
        
    # Plotly forecast representation (Interactive and beautiful)
    # Pull last 18 months of history for context
    hist_subset = ts_data[-18:]
    
    fig_fc = go.Figure()
    
    # 1. Historical data line
    fig_fc.add_trace(go.Scatter(
        x=hist_subset.index,
        y=hist_subset.values,
        mode='lines+markers',
        name='Historical Sales (Last 18M)',
        line=dict(color='#38BDF8', width=3),
        marker=dict(size=6)
    ))
    
    # 2. Future Forecast line
    fig_fc.add_trace(go.Scatter(
        x=future_dates,
        y=forecast_val.values,
        mode='lines+markers',
        name='SARIMA Future Forecast',
        line=dict(color='#F43F5E', width=3, dash='dash'),
        marker=dict(size=8, symbol='square')
    ))
    
    # 3. 95% Confidence Interval band
    fig_fc.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates)[::-1],
        y=list(conf_int.iloc[:, 1]) + list(conf_int.iloc[:, 0])[::-1],
        fill='toself',
        fillcolor='rgba(244, 63, 94, 0.12)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        showlegend=True,
        name='95% Confidence Interval'
    ))
    
    fig_fc.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#94A3B8'),
        xaxis=dict(title='Timeline', gridcolor='#1E293B'),
        yaxis=dict(title='Monthly Sales ($)', gridcolor='#1E293B'),
        margin=dict(l=20, r=20, t=10, b=20),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    st.plotly_chart(fig_fc, use_container_width=True)
    
    # Projections Table & Metrics
    col_tbl, col_m = st.columns([3, 2])
    
    with col_tbl:
        st.markdown("#### Forecast Figures")
        fc_table_df = pd.DataFrame({
            'Forecast Month': [d.strftime('%B %Y') for d in future_dates],
            'Forecasted Sales': [f"${v:,.2f}" for v in forecast_val],
            'Lower Bound (95% CI)': [f"${v:,.2f}" for v in conf_int.iloc[:, 0]],
            'Upper Bound (95% CI)': [f"${v:,.2f}" for v in conf_int.iloc[:, 1]]
        })
        st.table(fc_table_df)
        
    with col_m:
        st.markdown("#### Model Performance (Segment Test Validation)")
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Mean Absolute Error (MAE)</div>'
            f'<div class="metric-value">${mae:,.2f}</div>'
            f'<div class="metric-footer">Lower is better. Captures the average forecast error.</div></div>',
            unsafe_allow_html=True
        )
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Root Mean Squared Error (RMSE)</div>'
            f'<div class="metric-value">${rmse:,.2f}</div>'
            f'<div class="metric-footer">Penalizes larger outliers in forecasting error.</div></div>',
            unsafe_allow_html=True
        )

# =====================================================================
# PAGE 3: ANOMALY REPORT
# =====================================================================
with tab_anomaly:
    st.markdown("""
    <div class="header-card">
        <div class="header-title">🚨 Weekly Sales Anomaly Report</div>
        <div class="header-subtitle">Identify and drill down into operational sales anomalies utilizing statistical and machine learning methodologies.</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### Anomaly Detection Plots from Task 5")
    
    # Expandable Tabs for Task 5 Plots
    tab_if, tab_zs = st.tabs(["Method 1: Isolation Forest (ML)", "Method 2: Rolling Z-Score (Statistical)"])
    
    with tab_if:
        st.markdown("**Technique:** Isolation Forest is an unsupervised machine learning model that isolates anomalies by randomly partitioning feature paths. It catches global volume anomalies.")
        if os.path.exists("charts/anomalies_isolation_forest.png"):
            st.image("charts/anomalies_isolation_forest.png", use_container_width=True)
        else:
            st.warning("Pre-rendered Isolation Forest chart not found in charts/ directory.")
            
    with tab_zs:
        st.markdown("**Technique:** Rolling Z-score measures deviations relative to local trends (12-week window, threshold > 2 standard deviations). It flags contextual/local volatility.")
        if os.path.exists("charts/anomalies_zscore.png"):
            st.image("charts/anomalies_zscore.png", use_container_width=True)
        else:
            st.warning("Pre-rendered Z-Score chart not found in charts/ directory.")
            
    # Dynamic calculations of anomaly dates for table presentation
    ts_weekly = df.resample('W', on='Order Date')['Sales'].sum()
    
    # Fit Isolation Forest
    iso = IsolationForest(contamination=0.05, random_state=42)
    iso.fit(ts_weekly.values.reshape(-1, 1))
    anom_if = iso.predict(ts_weekly.values.reshape(-1, 1)) == -1
    
    # Fit Rolling Z-Score
    roll_m = ts_weekly.rolling(window=12, min_periods=4).mean()
    roll_s = ts_weekly.rolling(window=12, min_periods=4).std()
    z_sc = (ts_weekly - roll_m) / roll_s
    anom_z = np.abs(z_sc) > 2
    
    # Compile anomaly table
    anom_dates_if = ts_weekly.index[anom_if]
    anom_dates_z = ts_weekly.index[anom_z]
    
    all_anom_dates = sorted(list(set(anom_dates_if).union(set(anom_dates_z))))
    
    records = []
    for d in all_anom_dates:
        is_if = d in anom_dates_if
        is_z = d in anom_dates_z
        
        detected_by = "Both" if (is_if and is_z) else ("Isolation Forest" if is_if else "Z-Score")
        sales_val = ts_weekly[d]
        
        # Contextual explanation builder
        if d.month == 11 or d.month == 12:
            explanation = "Holiday/Festive retail spike (Black Friday, Cyber Monday, and corporate year-end orders)."
        elif d.month == 1 or d.month == 2:
            explanation = "Post-holiday seasonal lull. Normal drop in corporate purchasing activity."
        elif d.strftime('%Y-%m-%d') == '2015-03-22':
            explanation = "Major bulk purchase order in the Furniture/Office Supplies segment."
        else:
            explanation = "Contextual sales variation caused by mid-year promotional event or warehouse clearance."
            
        records.append({
            'Week Date': d.strftime('%d %b %Y'),
            'Weekly Sales Volume': sales_val,
            'Algorithm Flag': detected_by,
            'Real-world Business Explanation': explanation
        })
        
    anomaly_df = pd.DataFrame(records)
    
    st.markdown("---")
    st.markdown("### Detected Anomaly Register")
    st.markdown("Below is the register of all flagged weeks with their sales values, algorithm attribution, and probable business reasons:")
    
    # Styled interactive table
    st.dataframe(
        anomaly_df.style.format({'Weekly Sales Volume': '${:,.2f}'}),
        use_container_width=True,
        hide_index=True
    )

# =====================================================================
# PAGE 4: PRODUCT DEMAND SEGMENTS
# =====================================================================
with tab_segments:
    st.markdown("""
    <div class="header-card">
        <div class="header-title">🎯 Product Demand Segmentation (Clustering)</div>
        <div class="header-subtitle">Maximize stocking efficiency and mitigate risk by categorizing product sub-categories into demand clusters via K-Means.</div>
    </div>
    """, unsafe_allow_html=True)
    
    col_ch1, col_ch2 = st.columns(2)
    
    with col_ch1:
        st.markdown("### 2D PCA Cluster Mapping")
        if os.path.exists("charts/demand_clusters_pca.png"):
            st.image("charts/demand_clusters_pca.png", use_container_width=True)
        else:
            st.warning("Pre-rendered PCA Cluster Chart not found in charts/ directory.")
            
    with col_ch2:
        st.markdown("### Clustering Elbow Optimization Curve")
        if os.path.exists("charts/kmeans_elbow_method.png"):
            st.image("charts/kmeans_elbow_method.png", use_container_width=True)
        else:
            st.warning("Pre-rendered Elbow Curve chart not found in charts/ directory.")
            
    st.markdown("---")
    st.markdown("### Product Cluster Categories & Stocking Strategies")
    
    cluster_names = [
        "High Value, High Volatility",
        "Low Volume, Stagnant Demand",
        "High Growth, Stable Demand",
        "High Volume, Core Revenue"
    ]
    
    stock_strategies = {
        'High Value, High Volatility': {
            'desc': "Just-in-Time (JIT) Stocking Strategy",
            'strategy': "Keep baseline safety buffers extremely low to avoid locking capital in high-value, slow-moving lines. Order products only after sales contract sign-offs or major accounts procurement commitments. Ensure suppliers have rapid delivery clauses.",
            'class': "strategy-high-val"
        },
        'Low Volume, Stagnant Demand': {
            'desc': "Rationalization & Clearance Strategy",
            'strategy': "Consolidate stock levels, run bundle clearance events to liquidate existing items, and minimize replenishment rates (target holding <1 week of buffer). Review underperforming categories for inventory phase-out.",
            'class': "strategy-stagnant"
        },
        'High Growth, Stable Demand': {
            'desc': "Aggressive Inventory Accumulation Strategy",
            'strategy': "Increase replenishment frequencies and expand safety stock levels by 15-20% to prevent stockouts of highly desired lines (e.g. Art, Labels). Set up automated procurement trigger margins based on trailing 4-week sales velocity.",
            'class': "strategy-growth"
        },
        'High Volume, Core Revenue': {
            'desc': "Dynamic Safety Stock & Buffer Buffer Strategy",
            'strategy': "Ensure substantial buffer inventory is held locally (1.5 - 2 months worth of sales). Establish long-term supplier Service Level Agreements (SLAs) to guarantee rapid replenishment. Optimize logistics and warehousing for high throughput.",
            'class': "strategy-core"
        }
    }
    
    if cluster_mapping is not None:
        cluster_tabs = st.tabs(cluster_names)
        
        # Load cluster mappings into DataFrame
        c_df = pd.DataFrame(cluster_mapping).T
        
        for idx, c_name in enumerate(cluster_names):
            with cluster_tabs[idx]:
                strat_info = stock_strategies[c_name]
                
                # Show strategy block
                st.markdown(f"""
                <div class="strategy-card {strat_info['class']}">
                    <strong>💡 Recommended Strategy: {strat_info['desc']}</strong><br/>
                    <p style="margin-top: 8px; margin-bottom: 0; line-height: 1.4; font-size: 13.5px;">{strat_info['strategy']}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Filter items belonging to this cluster name
                items_in_cluster = c_df[c_df['Cluster_Name'] == c_name][['Total_Sales', 'YoY_Growth_Rate', 'Volatility', 'Average_Order_Value']].copy()
                
                # Style and present table
                items_in_cluster['Total_Sales'] = items_in_cluster['Total_Sales'].map(lambda x: f"${x:,.2f}")
                items_in_cluster['YoY_Growth_Rate'] = items_in_cluster['YoY_Growth_Rate'].map(lambda x: f"{x*100:+.2f}%")
                items_in_cluster['Volatility'] = items_in_cluster['Volatility'].map(lambda x: f"{x:,.2f}")
                items_in_cluster['Average_Order_Value'] = items_in_cluster['Average_Order_Value'].map(lambda x: f"${x:,.2f}")
                
                st.markdown("#### Segmented Products:")
                st.table(items_in_cluster)
    else:
        st.warning("Cluster mapping database is not available. Please verify cluster_mapping.json is in the workspace.")

