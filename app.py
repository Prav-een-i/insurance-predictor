import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import io
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Insurance Cost Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f0f4f8; }
    .stApp { background: linear-gradient(135deg, #f0f4f8 0%, #e8f0fe 100%); }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        text-align: center;
        border-left: 4px solid #4f8ef7;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1a237e; }
    .metric-label { font-size: 0.85rem; color: #666; margin-top: 4px; }
    .risk-low    { background: linear-gradient(135deg,#e8f5e9,#c8e6c9); border-radius:12px; padding:16px; border-left:4px solid #43a047; }
    .risk-medium { background: linear-gradient(135deg,#fff8e1,#ffe082); border-radius:12px; padding:16px; border-left:4px solid #fb8c00; }
    .risk-high   { background: linear-gradient(135deg,#ffebee,#ffcdd2); border-radius:12px; padding:16px; border-left:4px solid #e53935; }
    .section-header {
        font-size: 1.4rem; font-weight: 700; color: #1a237e;
        border-bottom: 3px solid #4f8ef7; padding-bottom: 8px; margin-bottom: 16px;
    }
    .stButton>button {
        background: linear-gradient(135deg,#4f8ef7,#1a237e);
        color: white; border: none; border-radius: 8px;
        padding: 10px 24px; font-weight: 600; width: 100%;
    }
    .stButton>button:hover { opacity: 0.9; transform: translateY(-1px); }
</style>
""", unsafe_allow_html=True)


# ─── Data Generation ─────────────────────────────────────────────────────────
@st.cache_data
def generate_insurance_data(n=1500):
    np.random.seed(42)
    age    = np.random.randint(18, 65, n)
    sex    = np.random.choice(['male', 'female'], n)
    bmi    = np.round(np.random.normal(30, 6, n).clip(15, 55), 1)
    children = np.random.choice([0,1,2,3,4,5], n, p=[.30,.25,.20,.15,.07,.03])
    smoker = np.random.choice(['yes','no'], n, p=[.20,.80])
    region = np.random.choice(['northeast','northwest','southeast','southwest'], n)

    charges = (
        2500
        + age    * 250
        + bmi    * 120
        + children * 400
        + (smoker == 'yes') * 23000
        + (sex    == 'male') * 500
        + np.random.normal(0, 2000, n)
    ).clip(1000)

    return pd.DataFrame({
        'age':age,'sex':sex,'bmi':bmi,'children':children,
        'smoker':smoker,'region':region,'charges':charges
    })


# ─── Preprocessing ────────────────────────────────────────────────────────────
@st.cache_data
def preprocess(df):
    d = df.copy()
    le = LabelEncoder()
    for c in ['sex','smoker','region']:
        d[c] = le.fit_transform(d[c])
    X = d.drop('charges', axis=1)
    y = d['charges']
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return X, y, Xs, scaler


# ─── Model Training ───────────────────────────────────────────────────────────
@st.cache_resource
def train_models(df):
    X, y, Xs, scaler = preprocess(df)
    X_tr, X_te, Xs_tr, Xs_te, y_tr, y_te = (
        *train_test_split(X, y, test_size=.2, random_state=42),
        *train_test_split(Xs, y, test_size=.2, random_state=42)[:2],
        *train_test_split(y, y, test_size=.2, random_state=42)[:2]
    )
    # redo split cleanly
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, random_state=42)
    Xs_tr, Xs_te           = train_test_split(Xs, test_size=.2, random_state=42)

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression':  Ridge(alpha=10),
        'Random Forest':     RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42),
    }
    results, trained = {}, {}
    for name, m in models.items():
        Xtr = Xs_tr if name != 'Random Forest' else X_tr
        Xte = Xs_te if name != 'Random Forest' else X_te
        m.fit(Xtr, y_tr)
        pred = m.predict(Xte)
        cv   = cross_val_score(m, Xtr, y_tr, cv=5, scoring='r2')
        results[name] = {
            'R²': r2_score(y_te, pred),
            'MAE': mean_absolute_error(y_te, pred),
            'RMSE': np.sqrt(mean_squared_error(y_te, pred)),
            'CV R²': cv.mean(),
            'predictions': pred,
            'actuals': y_te.values
        }
        trained[name] = m
    return trained, results, scaler, X.columns.tolist()


# ─── Load Data & Train ────────────────────────────────────────────────────────
df = generate_insurance_data()
models, results, scaler, feat_cols = train_models(df)
best_model_name = max(results, key=lambda k: results[k]['R²'])


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏥 Insurance Cost Predictor")
    st.markdown("---")
    st.markdown("### 👤 Patient Information")

    age      = st.slider("Age", 18, 65, 35)
    sex      = st.selectbox("Sex", ["male", "female"])
    bmi      = st.slider("BMI", 15.0, 55.0, 28.0, 0.1)
    children = st.selectbox("Number of Children", [0,1,2,3,4,5])
    smoker   = st.selectbox("Smoker", ["no", "yes"])
    region   = st.selectbox("Region", ["northeast","northwest","southeast","southwest"])

    st.markdown("---")
    model_choice = st.selectbox("🤖 Model", list(models.keys()), index=list(models.keys()).index(best_model_name))
    predict_btn  = st.button("🔮 Predict Insurance Cost")

    st.markdown("---")
    st.markdown(f"**Best Model:** `{best_model_name}`")
    st.markdown(f"**R² Score:** `{results[best_model_name]['R²']:.4f}`")


# ═══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='text-align:center; padding:20px 0 10px'>
  <h1 style='color:#1a237e; font-size:2.4rem; font-weight:800'>
    🏥 Medical Insurance Cost Prediction
  </h1>
  <p style='color:#555; font-size:1.05rem'>
    AI-powered risk analysis & cost estimation system
  </p>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🔮 Prediction", "📊 Data Overview", "🤖 Model Comparison", "📈 Feature Importance", "⬇️ Download"])


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    if predict_btn:
        # Encode
        enc = {
            'age': age, 'sex': 1 if sex=='male' else 0,
            'bmi': bmi, 'children': children,
            'smoker': 1 if smoker=='yes' else 0,
            'region': ['northeast','northwest','southeast','southwest'].index(region)
        }
        inp = pd.DataFrame([enc])
        m   = models[model_choice]
        if model_choice != 'Random Forest':
            inp_s = scaler.transform(inp)
            pred  = m.predict(inp_s)[0]
        else:
            pred = m.predict(inp)[0]

        # Risk tier
        if pred < 8000:
            risk, risk_class, risk_emoji = "Low Risk", "risk-low", "🟢"
        elif pred < 18000:
            risk, risk_class, risk_emoji = "Medium Risk", "risk-medium", "🟡"
        else:
            risk, risk_class, risk_emoji = "High Risk", "risk-high", "🔴"

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='metric-value'>${pred:,.0f}</div>
              <div class='metric-label'>Predicted Annual Cost</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='metric-value'>${pred/12:,.0f}</div>
              <div class='metric-label'>Monthly Estimate</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='metric-value'>{risk_emoji}</div>
              <div class='metric-label'>{risk}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='{risk_class}'>
          <h4>{risk_emoji} Risk Assessment: {risk}</h4>
          <p style='margin:0'>
            {"✅ Low medical cost expected. Maintain healthy lifestyle." if risk=="Low Risk"
             else "⚠️ Moderate cost. Consider preventive care." if risk=="Medium Risk"
             else "🚨 High cost expected. Immediate lifestyle changes recommended."}
          </p>
        </div>""", unsafe_allow_html=True)

        # Gauge-style bar
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Cost Position vs Population**")
        pct = min(pred / 50000, 1.0)
        st.progress(pct)
        st.caption(f"Your predicted cost is in the **{pct*100:.0f}th percentile** of all patients.")

        # Key risk factors
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**🔑 Key Risk Factors for Your Profile**")
        factors = []
        if smoker == 'yes': factors.append("🚬 Smoking — highest cost driver (+$23,000 avg)")
        if bmi > 30:        factors.append(f"⚖️ BMI {bmi:.1f} — overweight/obese range")
        if age > 50:        factors.append(f"👴 Age {age} — cost increases with age")
        if children > 2:    factors.append(f"👨‍👩‍👧‍👦 {children} dependents — higher family coverage cost")
        if not factors:     factors.append("✅ No major risk factors detected")
        for f in factors:
            st.markdown(f"- {f}")
    else:
        st.info("👈 Fill in patient details in the sidebar and click **Predict Insurance Cost**")
        # Show sample stats
        col1, col2, col3, col4 = st.columns(4)
        stats = [
            ("Avg Annual Cost", f"${df['charges'].mean():,.0f}", "#4f8ef7"),
            ("Max Annual Cost", f"${df['charges'].max():,.0f}", "#e53935"),
            ("Min Annual Cost", f"${df['charges'].min():,.0f}", "#43a047"),
            ("Dataset Size", f"{len(df):,} records", "#7b1fa2"),
        ]
        for col, (label, val, color) in zip([col1,col2,col3,col4], stats):
            with col:
                st.markdown(f"""
                <div class='metric-card' style='border-left-color:{color}'>
                  <div class='metric-value' style='color:{color}'>{val}</div>
                  <div class='metric-label'>{label}</div>
                </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — DATA OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("<div class='section-header'>📊 Dataset Overview</div>", unsafe_allow_html=True)
    col1, col2 = st.columns([1,2])
    with col1:
        st.dataframe(df.head(20), use_container_width=True, height=420)
    with col2:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        fig.patch.set_facecolor('#f0f4f8')
        palette = ['#4f8ef7','#e53935','#43a047','#fb8c00','#7b1fa2','#00838f']

        # Charges distribution
        axes[0,0].hist(df['charges'], bins=40, color='#4f8ef7', edgecolor='white', alpha=0.85)
        axes[0,0].set_title('Insurance Charges Distribution', fontweight='bold')
        axes[0,0].set_xlabel('Charges ($)'); axes[0,0].set_ylabel('Count')

        # Smoker vs charges
        for s, c in [('yes','#e53935'),('no','#43a047')]:
            axes[0,1].hist(df[df['smoker']==s]['charges'], bins=30, color=c, alpha=0.7, label=s)
        axes[0,1].set_title('Charges by Smoker Status', fontweight='bold')
        axes[0,1].legend(); axes[0,1].set_xlabel('Charges ($)')

        # BMI vs charges scatter
        sc = axes[0,2].scatter(df['bmi'], df['charges'], c=df['age'], cmap='viridis', alpha=0.4, s=10)
        plt.colorbar(sc, ax=axes[0,2], label='Age')
        axes[0,2].set_title('BMI vs Charges (colored by Age)', fontweight='bold')
        axes[0,2].set_xlabel('BMI'); axes[0,2].set_ylabel('Charges ($)')

        # Age distribution
        axes[1,0].hist(df['age'], bins=30, color='#7b1fa2', edgecolor='white', alpha=0.85)
        axes[1,0].set_title('Age Distribution', fontweight='bold')
        axes[1,0].set_xlabel('Age')

        # Region charges boxplot
        regions = ['northeast','northwest','southeast','southwest']
        data_r = [df[df['region']==r]['charges'].values for r in regions]
        bp = axes[1,1].boxplot(data_r, patch_artist=True,
                               boxprops=dict(facecolor='#4f8ef7', alpha=0.6))
        axes[1,1].set_xticklabels([r[:2].upper() for r in regions])
        axes[1,1].set_title('Charges by Region', fontweight='bold')
        axes[1,1].set_ylabel('Charges ($)')

        # Children vs avg charges bar
        avg_ch = df.groupby('children')['charges'].mean()
        axes[1,2].bar(avg_ch.index, avg_ch.values, color=palette[:len(avg_ch)], edgecolor='white')
        axes[1,2].set_title('Avg Charges by # Children', fontweight='bold')
        axes[1,2].set_xlabel('Children'); axes[1,2].set_ylabel('Avg Charges ($)')

        for ax in axes.flat:
            ax.set_facecolor('#fafafa')
            ax.spines[['top','right']].set_visible(False)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Correlation heatmap
    st.markdown("---")
    st.markdown("**📐 Correlation Heatmap**")
    df_enc = df.copy()
    for c in ['sex','smoker','region']:
        df_enc[c] = LabelEncoder().fit_transform(df_enc[c])
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.heatmap(df_enc.corr(), annot=True, fmt='.2f', cmap='RdYlBu_r', ax=ax2,
                linewidths=0.5, square=True)
    ax2.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=13)
    st.pyplot(fig2)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("<div class='section-header'>🤖 Model Performance Comparison</div>", unsafe_allow_html=True)

    # Metrics table
    metrics_df = pd.DataFrame({
        name: {
            'R² Score':  f"{r['R²']:.4f}",
            'MAE ($)':   f"${r['MAE']:,.0f}",
            'RMSE ($)':  f"${r['RMSE']:,.0f}",
            'CV R²':     f"{r['CV R²']:.4f}",
        } for name, r in results.items()
    }).T
    st.dataframe(metrics_df, use_container_width=True)

    col1, col2 = st.columns(2)
    colors = ['#4f8ef7','#e53935','#43a047']

    with col1:
        fig, ax = plt.subplots(figsize=(7,4))
        names = list(results.keys())
        r2s   = [results[n]['R²'] for n in names]
        bars  = ax.bar(names, r2s, color=colors, edgecolor='white', width=0.5)
        ax.set_ylim(0, 1.1)
        ax.set_title('R² Score Comparison', fontweight='bold')
        ax.set_ylabel('R² Score')
        for bar, v in zip(bars, r2s):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f'{v:.3f}', ha='center', fontweight='bold')
        ax.set_facecolor('#fafafa')
        ax.spines[['top','right']].set_visible(False)
        plt.xticks(rotation=15)
        st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7,4))
        maes = [results[n]['MAE'] for n in names]
        bars = ax.bar(names, maes, color=colors, edgecolor='white', width=0.5)
        ax.set_title('Mean Absolute Error Comparison', fontweight='bold')
        ax.set_ylabel('MAE ($)')
        for bar, v in zip(bars, maes):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+50,
                    f'${v:,.0f}', ha='center', fontweight='bold', fontsize=9)
        ax.set_facecolor('#fafafa')
        ax.spines[['top','right']].set_visible(False)
        plt.xticks(rotation=15)
        st.pyplot(fig); plt.close()

    # Actual vs Predicted
    st.markdown("---")
    st.markdown("**📉 Actual vs Predicted Charges**")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, color) in zip(axes, zip(names, colors)):
        act  = results[name]['actuals']
        pred = results[name]['predictions']
        ax.scatter(act, pred, alpha=0.4, s=12, color=color)
        lims = [min(act.min(), pred.min()), max(act.max(), pred.max())]
        ax.plot(lims, lims, 'k--', lw=1.5, label='Perfect Fit')
        ax.set_title(f'{name}\nR²={results[name]["R²"]:.3f}', fontweight='bold')
        ax.set_xlabel('Actual ($)'); ax.set_ylabel('Predicted ($)')
        ax.set_facecolor('#fafafa')
        ax.spines[['top','right']].set_visible(False)
        ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig); plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("<div class='section-header'>📈 Feature Importance Analysis</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # Random Forest feature importance
        rf   = models['Random Forest']
        imp  = rf.feature_importances_
        feat = feat_cols
        idx  = np.argsort(imp)[::-1]

        fig, ax = plt.subplots(figsize=(7, 5))
        palette_imp = ['#e53935' if i==idx[0] else '#4f8ef7' for i in range(len(feat))]
        bars = ax.barh([feat[i] for i in idx[::-1]], [imp[i] for i in idx[::-1]],
                       color=palette_imp[::-1], edgecolor='white')
        ax.set_title('Random Forest Feature Importance', fontweight='bold')
        ax.set_xlabel('Importance Score')
        ax.set_facecolor('#fafafa')
        ax.spines[['top','right']].set_visible(False)
        for bar, v in zip(bars, [imp[i] for i in idx[::-1]]):
            ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
                    f'{v:.3f}', va='center', fontsize=9)
        st.pyplot(fig); plt.close()

    with col2:
        # Linear Regression coefficients
        lr   = models['Linear Regression']
        coef = np.abs(lr.coef_)
        idx2 = np.argsort(coef)[::-1]

        fig, ax = plt.subplots(figsize=(7, 5))
        colors2 = ['#e53935' if i==idx2[0] else '#43a047' for i in range(len(feat))]
        ax.barh([feat[i] for i in idx2[::-1]], [coef[i] for i in idx2[::-1]],
                color=colors2[::-1], edgecolor='white')
        ax.set_title('Linear Regression |Coefficients|', fontweight='bold')
        ax.set_xlabel('|Coefficient| (scaled)')
        ax.set_facecolor('#fafafa')
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown("**🔍 Feature Impact Summary**")
    impact_data = {
        'Feature':   ['smoker','age','bmi','children','sex','region'],
        'Impact':    ['Very High','High','Medium','Low','Low','Very Low'],
        'Direction': ['↑ Cost','↑ Cost','↑ Cost','↑ Cost','Neutral','Regional'],
        'Notes':     [
            'Smokers pay ~3x more on average',
            'Each decade adds ~$2,500',
            'Obesity significantly raises cost',
            'Each child adds ~$400',
            'Slight male premium',
            'Minor regional variation'
        ]
    }
    st.dataframe(pd.DataFrame(impact_data), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown("<div class='section-header'>⬇️ Download Predictions</div>", unsafe_allow_html=True)

    # Generate predictions for full dataset
    df_enc = df.copy()
    for c in ['sex','smoker','region']:
        df_enc[c] = LabelEncoder().fit_transform(df_enc[c])

    X_all = df_enc.drop('charges', axis=1)
    Xs_all = scaler.transform(X_all)

    df_out = df.copy()
    for name, m in models.items():
        inp_ = Xs_all if name != 'Random Forest' else X_all
        df_out[f'pred_{name.lower().replace(" ","_")}'] = m.predict(inp_)

    df_out['best_prediction'] = df_out[f'pred_{best_model_name.lower().replace(" ","_")}']
    df_out['risk_tier'] = df_out['best_prediction'].apply(
        lambda x: 'Low' if x<8000 else ('Medium' if x<18000 else 'High')
    )

    st.markdown(f"**Preview** — {len(df_out):,} records with predictions from all 3 models:")
    st.dataframe(df_out.head(30), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        csv = df_out.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download Full Predictions (CSV)",
            data=csv,
            file_name='insurance_predictions.csv',
            mime='text/csv'
        )
    with col2:
        summary = pd.DataFrame({
            'Model': list(results.keys()),
            'R²':    [f"{results[n]['R²']:.4f}" for n in results],
            'MAE':   [f"${results[n]['MAE']:,.0f}" for n in results],
            'RMSE':  [f"${results[n]['RMSE']:,.0f}" for n in results],
        })
        st.download_button(
            "📥 Download Model Summary (CSV)",
            data=summary.to_csv(index=False).encode('utf-8'),
            file_name='model_summary.csv',
            mime='text/csv'
        )

    st.markdown("---")
    st.markdown("**📊 Risk Distribution in Dataset**")
    risk_counts = df_out['risk_tier'].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    colors_r = {'Low':'#43a047','Medium':'#fb8c00','High':'#e53935'}
    ax.pie(risk_counts.values, labels=risk_counts.index,
           colors=[colors_r[r] for r in risk_counts.index],
           autopct='%1.1f%%', startangle=90,
           wedgeprops=dict(edgecolor='white', linewidth=2))
    ax.set_title('Risk Tier Distribution', fontweight='bold')
    st.pyplot(fig); plt.close()
