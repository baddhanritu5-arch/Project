import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import datetime
# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="BSE Sensex Prediction",
    page_icon="📈",
    layout="wide"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.stApp{
background-image: linear-gradient(
rgba(5,15,35,0.75),
rgba(5,15,35,0.75)
),
url("https://images.unsplash.com/photo-1642790106117-e829e14a795f?auto=format&fit=crop&w=1920&q=80");

background-size:cover;
background-position:center;
background-attachment:fixed;
}
h1,h2,h3{
color:white !important;
}

p{
color:#e2e8f0 !important;
}
}

p{
color:#334155 !important;
}

[data-testid="stMetric"]{
background:rgba(255,255,255,0.12);
backdrop-filter:blur(12px);
border-radius:18px;
padding:20px;
border:1px solid rgba(255,255,255,0.2);
box-shadow:0 8px 25px rgba(0,0,0,0.35);
}
/* Sidebar */
[data-testid="stSidebar"]{
    background: #0B1220;
}

/* Sidebar text */
[data-testid="stSidebar"] *{
    color: white !important;
}

/* Sidebar headings */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3{
    color:#00E676 !important;
}

/* Horizontal line */
[data-testid="stSidebar"] hr{
    border:1px solid #2c3e50;
}
.hero-box{
background:rgba(255,255,255,0.10);
backdrop-filter:blur(12px);

padding:30px;

border-radius:18px;

border:1px solid rgba(255,255,255,0.25);

box-shadow:0px 10px 35px rgba(0,0,0,.25);

margin-bottom:30px;
}

.hero-box h1{

font-size:50px;

color:white;

margin-bottom:10px;
}

.hero-box p{

font-size:20px;

color:#E2E8F0;

line-height:1.7;
}
[data-testid="stMetric"]{

background:rgba(255,255,255,.12);

backdrop-filter:blur(10px);

border-radius:16px;

padding:18px;

box-shadow:0 8px 25px rgba(0,0,0,.30);

border:1px solid rgba(255,255,255,.15);

transition:.3s;
}

[data-testid="stMetric"]:hover{

transform:translateY(-6px);

box-shadow:0 15px 30px rgba(0,0,0,.35);
}
/* Tables */
[data-testid="stDataFrame"]{

background:rgba(255,255,255,.12);

border-radius:18px;

padding:15px;

box-shadow:0 10px 30px rgba(0,0,0,.25);

border:1px solid rgba(255,255,255,.15);
}

/* Table Header */
[data-testid="stTable"] thead tr th{
    background:#16a34a !important;
    color:white !important;
    font-size:18px !important;
    font-weight:bold !important;
    text-align:center !important;
}

/* Table Data */
[data-testid="stTable"] tbody tr td{
    background:#ffffff !important;
    color:#111827 !important;   /* Dark Black */
    font-size:18px !important;
    font-weight:700 !important;
    text-align:center !important;
}

/* Alternate Row */
[data-testid="stTable"] tbody tr:nth-child(even){
    background:#f3f4f6 !important;
}
}
.stDownloadButton>button{

background:#00C853;

color:white;

font-size:18px;

padding:12px 25px;

border-radius:12px;

border:none;

font-weight:bold;
}

.stDownloadButton>button:hover{

background:#009624;

transform:scale(1.05);
}
[data-testid="stTable"] table {
    color: black !important;
}

[data-testid="stTable"] th {
    color: white !important;
    background-color: #16a34a !important;
    text-align: center;
}

[data-testid="stTable"] td {
    color: black !important;
    background-color: white !important;
    text-align: center;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)
# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("📈 Stock Market Dashboard")

st.sidebar.markdown("---")

st.sidebar.write("### Project Details")

st.sidebar.write("📊 Dataset : BSE Sensex")

st.sidebar.write("💻 Language : Python")

st.sidebar.write("📚 Libraries")

st.sidebar.write("- Pandas")

st.sidebar.write("- NumPy")

st.sidebar.write("- Matplotlib")

st.sidebar.write("- Scikit-learn")

st.sidebar.markdown("---")

st.sidebar.success("Machine Learning Project")
st.sidebar.markdown("---")

st.sidebar.subheader("📌 Quick Stats")
# -----------------------------
# Title
# -----------------------------
st.markdown("""
<div class="hero-box">
    <h1>📈 BSE Sensex Market Trend Prediction</h1>
    <p>
        Analyze historical BSE Sensex data, visualize market movements,
        and predict the next-day market trend using Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)
# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("Data/sensex_data.csv")

data["Date"] = pd.to_datetime(data["Date"])
# ======================================
# Prediction Section
# ======================================
# Sidebar Filters
# -----------------------------
st.sidebar.header("📅 Filter Data")

start_date = st.sidebar.date_input(
    "Start Date",
    data["Date"].min()
)

end_date = st.sidebar.date_input(
    "End Date",
    data["Date"].max()
)

filtered_data = data[
    (data["Date"] >= pd.to_datetime(start_date)) &
    (data["Date"] <= pd.to_datetime(end_date))    
]
st.sidebar.write(f"Records : {len(filtered_data)}")

st.sidebar.write(f"Highest : {filtered_data['Close'].max():.2f}")

st.sidebar.write(f"Lowest : {filtered_data['Close'].min():.2f}")
st.sidebar.markdown("---")
st.sidebar.header("📊 Market Status")

latest_close = data["Close"].iloc[-1]
previous_close = data["Close"].iloc[-2]

change = latest_close - previous_close
percent = (change / previous_close) * 100

if change > 0:
    st.sidebar.success(f"🟢 Bullish (+{percent:.2f}%)")
else:
    st.sidebar.error(f"🔴 Bearish ({percent:.2f}%)")

st.sidebar.metric(
    "Latest Close",
    f"{latest_close:.2f}",
    f"{change:.2f}"
)

# -----------------------------
# Machine Learning Data
# -----------------------------

data["Tomorrow_Close"] = data["Close"].shift(-1)

data["Trend"] = (
    data["Tomorrow_Close"] > data["Close"]
).astype(int)
# Previous Day Close
data["Prev_Close"] = data["Close"].shift(1)

# Daily Price Change
data["Price_Change"] = data["Close"] - data["Open"]

# High Low Difference
data["High_Low_Diff"] = data["High"] - data["Low"]

# Moving Averages
data["MA5"] = data["Close"].rolling(5).mean()
data["MA10"] = data["Close"].rolling(10).mean()
data["MA20"] = data["Close"].rolling(20).mean()

# Exponential Moving Average
data["EMA10"] = data["Close"].ewm(span=10).mean()

# Volatility
data["Volatility"] = data["Close"].rolling(5).std()

data = data.dropna()

data = data.dropna()

X = data[["Open","High","Low","Close","Prev_Close","Price_Change","High_Low_Diff","MA5","MA10","MA20","EMA10","Volatility"]]
y = data["Trend"]

y = data["Trend"]
# Split dataset
X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)

prediction=model.predict(X_test)

accuracy=accuracy_score(
    y_test,
    prediction
)

# -----------------------------
# Dashboard
# -----------------------------
st.markdown("""
<h2 style='color:white;font-size:36px;'>
📊 Dashboard Overview
</h2>
""", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Records", len(data))

with col2:
    st.metric("Total Columns", len(data.columns))

with col3:
    st.metric("Starting Year", data["Date"].dt.year.min())

with col4:
    st.metric(
        "Accuracy",
        f"{accuracy*100:.2f}%"
    )
# -----------------------------
# Dataset
# -----------------------------
st.markdown("""
<h2 style="
color:white;
font-size:34px;
margin-top:20px;">
📄 Dataset Preview
</h2>
""",unsafe_allow_html=True)
st.markdown("---")
st.subheader("🏆 Top 10 Highest Closing Prices")

top10 = filtered_data.nlargest(10, "Close")

st.dataframe(
    top10[["Date", "Open", "High", "Low", "Close"]]
)
st.markdown("---")
st.subheader("📉 Top 10 Lowest Closing Prices")

bottom10 = filtered_data.nsmallest(10, "Close")

st.dataframe(
    bottom10[["Date", "Open", "High", "Low", "Close"]]
)
st.markdown("---")
st.subheader("📈 Market Summary")
st.markdown("---")
st.subheader("📅 Monthly Average Closing Price")

monthly_data = filtered_data.copy()

monthly_data["Month"] = monthly_data["Date"].dt.to_period("M").astype(str)

monthly_avg = (
    monthly_data.groupby("Month")["Close"]
    .mean()
    .reset_index()
)

fig5, ax5 = plt.subplots(figsize=(12,5))

ax5.plot(
    monthly_avg["Month"],
    monthly_avg["Close"],
    marker="o"
)

ax5.set_xlabel("Month")
ax5.set_ylabel("Average Closing Price")
ax5.set_title("Monthly Average Closing Price")

plt.xticks(rotation=90)

st.pyplot(fig5)
st.markdown("---")
st.subheader("📆 Year-wise Average Closing Price")

yearly_avg = (
    filtered_data.groupby(
        filtered_data["Date"].dt.year
    )["Close"].mean().reset_index()
)

fig6, ax6 = plt.subplots(figsize=(10,5))

ax6.bar(
    yearly_avg["Date"],
    yearly_avg["Close"]
)

ax6.set_xlabel("Year")
ax6.set_ylabel("Average Closing Price")
ax6.set_title("Year-wise Performance")

st.pyplot(fig6)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Highest Close",
        f"{filtered_data['Close'].max():,.2f}"
    )

with col2:
    st.metric(
        "Lowest Close",
        f"{filtered_data['Close'].min():,.2f}"
    )

with col3:
    st.metric(
        "Average Close",
        f"{filtered_data['Close'].mean():,.2f}"
    )

with col4:
    st.metric(
        "Latest Date",
        filtered_data["Date"].max().strftime("%d-%m-%Y")
    )

st.subheader("📋 Historical Dataset")

st.dataframe(filtered_data)

# -----------------------------
# Dataset Information
# -----------------------------
st.subheader("📌 Dataset Statistics")

st.write(data.describe())

# -----------------------------
# Closing Price Graph
# -----------------------------
st.subheader("📈 Closing Price Trend")

fig,ax=plt.subplots(figsize=(12,5))

ax.plot(
    filtered_data["Date"],
    filtered_data["Close"]
)
ax.set_xlabel("Date")

ax.set_ylabel("Closing Price")

ax.set_title("BSE Sensex Closing Price")

plt.xticks(rotation=45)

st.pyplot(fig)
st.subheader("📊 Open vs Close Prices")

fig3, ax3 = plt.subplots(figsize=(10,5))
st.subheader("📈 High vs Low Prices")

fig2, ax2 = plt.subplots(figsize=(10,5))

ax2.plot(filtered_data["Date"], filtered_data["High"], label="High")
ax2.plot(filtered_data["Date"], filtered_data["Low"], label="Low")

ax2.set_xlabel("Date")
ax2.set_ylabel("Price")
ax2.legend()

st.pyplot(fig2)

ax3.plot(filtered_data["Date"], filtered_data["Open"], label="Open")
ax3.plot(filtered_data["Date"], filtered_data["Close"], label="Close")

ax3.set_xlabel("Date")
ax3.set_ylabel("Price")
ax3.legend()

st.pyplot(fig3)
st.subheader("🗂 Latest 10 Records")
csv = filtered_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Dataset",
    data=csv,
    file_name="BSE_Sensex_Data.csv",
    mime="text/csv"
)

st.dataframe(filtered_data.tail(10))
st.markdown("---")
st.header("🔮 Predict Next Day Market Trend")

open_price = st.number_input(
    "Open Price",
    value=float(data["Open"].iloc[-1])
)

high_price = st.number_input(
    "High Price",
    value=float(data["High"].iloc[-1])
)

low_price = st.number_input(
    "Low Price",
    value=float(data["Low"].iloc[-1])
)

close_price = st.number_input(
    "Close Price",
    value=float(data["Close"].iloc[-1])
)   
prev_close = close_price

price_change = close_price - open_price

high_low_diff = high_price - low_price

ma5 = close_price
ma10 = close_price
ma20 = close_price

ema10 = close_price

volatility = high_low_diff

if st.button("🚀 Predict Trend"):
    with st.spinner("Analyzing Market..."):

        input_data = [[
            open_price,
            high_price,
            low_price,
            close_price,
            prev_close,
            price_change,
            high_low_diff,
            ma5,
            ma10,
            ma20,
            ema10,
            volatility
        ]]

        result = model.predict(input_data)

        confidence = model.predict_proba(input_data)[0].max() * 100

        prediction_data = {
            "Open": open_price,
            "High": high_price,
            "Low": low_price,
            "Close": close_price,
            "Prediction": "UP" if result[0] == 1 else "DOWN"
        }

        st.dataframe(
            pd.DataFrame([prediction_data]),
            use_container_width=True,
            hide_index=True
        )

        if result[0] == 1:
            ...
        else:
            ...

        st.progress(confidence/100)

        st.write(f"🎯 Confidence : {confidence:.2f}%")

        st.write(
            "🕒 Prediction Time:",
            datetime.datetime.now().strftime("%d-%m-%Y %I:%M %p")
        )

        if "history" not in st.session_state:
            st.session_state.history = []

        st.session_state.history.append(prediction_data)
    st.markdown("---")
st.subheader("📊 Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)


fig4, ax4 = plt.subplots(figsize=(8,4))

ax4.bar(
    importance["Feature"],
    importance["Importance"]
)

ax4.set_xlabel("Features")
ax4.set_ylabel("Importance")
ax4.set_title("Feature Importance")

st.pyplot(fig4)
st.markdown("---")
st.subheader("📌 Dataset Insights")

highest_close = filtered_data.loc[
    filtered_data["Close"].idxmax()
]

lowest_close = filtered_data.loc[
    filtered_data["Close"].idxmin()
]

st.success(
    f"📈 Highest Closing Price: {highest_close['Close']:.2f} "
    f"on {highest_close['Date'].strftime('%d-%m-%Y')}"
)

st.error(
    f"📉 Lowest Closing Price: {lowest_close['Close']:.2f} "
    f"on {lowest_close['Date'].strftime('%d-%m-%Y')}"
)
st.markdown("---")

st.markdown(
    """
<div style='text-align:center; color:gray;'>

Developed by <b>Ritika Baddhan</b> 

BSE Sensex Market Trend Prediction using Machine Learning

Python | Pandas | Matplotlib | Scikit-learn | Streamlit

</div>
""",
unsafe_allow_html=True
)