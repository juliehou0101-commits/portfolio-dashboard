import os
import glob
from io import BytesIO
from datetime import datetime
import pandas as pd
import yfinance as yf
import streamlit as st
from pyxirr import xirr

# 網頁基本設定
st.set_page_config(page_title="個人投資組合儀表板", layout="wide")
PORTFOLIO_DIR = "portfolios"

# Baby Bond 固定季息備援清單（僅在 Yahoo Finance 查無配息時啟用）
FIXED_DIVIDEND_FALLBACK = {
    "F-PC":  {"amount": 0.375,    "months": [2, 5, 8, 11], "day": 15},
    "F-PD":  {"amount": 0.40625,  "months": [2, 5, 8, 11], "day": 15},
    "TMUSL": {"amount": 0.390625, "months": [1, 4, 7, 10], "day": 15},
    "NRUC":  {"amount": 0.34375,  "months": [2, 5, 8, 11], "day": 15},
    "RZC":   {"amount": 0.445313, "months": [1, 4, 7, 10], "day": 15},
    "SREA":  {"amount": 0.359375, "months": [1, 4, 7, 10], "day": 15},
}


def parse_trade_date(series: pd.Series) -> pd.Series:
    """安全解析 Yahoo Finance 的 Trade Date（避免 YYYYMMDD 數字被當成 1970 奈秒）"""
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    return pd.to_datetime(cleaned, format="mixed", errors="coerce")


def clean_portfolio_df(df: pd.DataFrame, portfolio_name: str) -> pd.DataFrame:
    """統一清洗單一 CSV 的欄位與買賣方向"""
    if not {"Symbol", "Trade Date", "Quantity", "Purchase Price"}.issubset(df.columns):
        return pd.DataFrame()

    df = df.copy()
    df["Portfolio"] = portfolio_name
    df = df.dropna(subset=["Symbol", "Trade Date", "Quantity", "Purchase Price"])
    df["Trade Date"] = parse_trade_date(df["Trade Date"])
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Purchase Price"] = pd.to_numeric(df["Purchase Price"], errors="coerce")
    df["Commission"] = pd.to_numeric(df.get("Commission", 0), errors="coerce").fillna(0)
    df = df.dropna(subset=["Trade Date", "Quantity", "Purchase Price"])

    # 解析買賣方向（優先抓有實際資料的 Transaction Type / Type / Comment）
    type_col = next(
        (
            c
            for c in ["Transaction Type", "Type", "Comment"]
            if c in df.columns and df[c].notna().any()
        ),
        None,
    )
    if type_col:
        df["Type"] = df[type_col].astype(str).str.strip().str.upper()
        df["Type"] = df["Type"].where(df["Type"].isin(["BUY", "SELL"]), "BUY")
    else:
        df["Type"] = "BUY"

    df.loc[df["Quantity"] < 0, "Type"] = "SELL"
    df["Quantity"] = df["Quantity"].abs()
    df.loc[df["Type"] == "SELL", "Quantity"] *= -1
    return df


def load_uploaded_portfolios(uploaded_files) -> pd.DataFrame:
    """從使用者上傳的 CSV 檔案讀取資料（僅存於記憶體，不寫入硬碟）"""
    df_list = []
    for file in uploaded_files:
        portfolio_name = os.path.splitext(file.name)[0]
        try:
            raw_df = pd.read_csv(file)
            cleaned = clean_portfolio_df(raw_df, portfolio_name)
            if not cleaned.empty:
                df_list.append(cleaned)
        except Exception:
            continue

    if not df_list:
        return pd.DataFrame()
    return pd.concat(df_list, ignore_index=True).sort_values("Trade Date").reset_index(drop=True)


@st.cache_data(ttl=3600)
def load_local_portfolios(folder_path: str) -> pd.DataFrame:
    """本機執行時的備援：讀取 portfolios/ 資料夾內的 CSV"""
    if not os.path.isdir(folder_path):
        return pd.DataFrame()
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    if not all_files:
        return pd.DataFrame()

    df_list = []
    for file in all_files:
        portfolio_name = os.path.splitext(os.path.basename(file))[0]
        try:
            raw_df = pd.read_csv(file)
            cleaned = clean_portfolio_df(raw_df, portfolio_name)
            if not cleaned.empty:
                df_list.append(cleaned)
        except Exception:
            continue

    if not df_list:
        return pd.DataFrame()
    return pd.concat(df_list, ignore_index=True).sort_values("Trade Date").reset_index(drop=True)


def get_fallback_dividends(symbol: str, start_date: pd.Timestamp) -> pd.Series:
    """當 yfinance 抓不到配息時，依持有期間產生 Baby Bond 固定季息"""
    if symbol not in FIXED_DIVIDEND_FALLBACK:
        return pd.Series(dtype="float64", name="Dividends")

    cfg = FIXED_DIVIDEND_FALLBACK[symbol]
    start_ts = pd.to_datetime(start_date).tz_localize(None)
    end_ts = pd.Timestamp.today().normalize()
    dates = []

    for year in range(start_ts.year, end_ts.year + 1):
        for month in cfg["months"]:
            pay_date = pd.Timestamp(year=year, month=month, day=cfg["day"])
            if start_ts <= pay_date <= end_ts:
                dates.append(pay_date)

    if not dates:
        return pd.Series(dtype="float64", name="Dividends")

    return pd.Series(
        data=[cfg["amount"]] * len(dates),
        index=pd.DatetimeIndex(dates, name="Date"),
        name="Dividends",
    )


@st.cache_data(ttl=3600)
def fetch_market_data(symbol: str):
    """抓取單一標的最新收盤價與歷史配息（快取 1 小時）"""
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="5d")
    current_price = float(hist["Close"].iloc[-1]) if not hist.empty else None

    divs = ticker.dividends
    if not divs.empty:
        divs.index = divs.index.tz_localize(None)
    return current_price, divs


def analyze_ticker(sub: pd.DataFrame, symbol: str, tax_rate: float):
    """計算單一標的的配息、收益與 XIRR"""
    current_price, divs = fetch_market_data(symbol)
    if current_price is None:
        return None

    first_buy = sub["Trade Date"].min()
    if not divs.empty:
        divs = divs[divs.index >= first_buy]

    used_fallback = False
    if divs.empty and symbol in FIXED_DIVIDEND_FALLBACK:
        divs = get_fallback_dividends(symbol, first_buy)
        if not divs.empty:
            used_fallback = True

    cashflows = []
    dividend_records = []
    total_buy_cost = 0.0
    total_sell_proceeds = 0.0

    for _, row in sub.iterrows():
        qty = abs(row["Quantity"])
        price = row["Purchase Price"]
        comm = row["Commission"]

        if row["Type"] == "SELL":
            proceeds = (qty * price) - comm
            total_sell_proceeds += proceeds
            cashflows.append((row["Trade Date"].date(), proceeds))
        else:
            cost = (qty * price) + comm
            total_buy_cost += cost
            cashflows.append((row["Trade Date"].date(), -cost))

    total_dividends = 0.0
    for ex_date, div_per_share in divs.items():
        shares_held = sub[sub["Trade Date"] < ex_date]["Quantity"].sum()
        if shares_held > 1e-6:
            net_div = shares_held * float(div_per_share) * (1 - tax_rate)
            total_dividends += net_div
            cashflows.append((ex_date.date(), net_div))
            dividend_records.append({
                "除息日": ex_date.strftime("%Y-%m-%d"),
                "年份": ex_date.year,
                "當時持股": round(shares_held, 4),
                "每股配息": round(float(div_per_share), 4),
                "稅後配息": round(net_div, 2),
            })

    total_shares = sub["Quantity"].sum()
    if abs(total_shares) < 1e-6:
        total_shares = 0.0

    market_value = total_shares * current_price
    capital_gain = market_value + total_sell_proceeds - total_buy_cost
    total_profit = capital_gain + total_dividends
    total_return_pct = (total_profit / total_buy_cost) * 100 if total_buy_cost > 0 else 0.0

    if total_shares > 0:
        cashflows.append((datetime.today().date(), market_value))

    try:
        dates, amounts = zip(*cashflows)
        ann = xirr(dates, amounts)
        ann_pct = ann * 100 if ann is not None and pd.notna(ann) else 0.0
    except Exception:
        ann_pct = 0.0

    purchases_display = sub[
        ["Portfolio", "Trade Date", "Type", "Quantity", "Purchase Price", "Commission"]
    ].copy()
    purchases_display["Trade Date"] = purchases_display["Trade Date"].dt.strftime("%Y-%m-%d")

    return {
        "symbol": symbol,
        "current_price": current_price,
        "purchases": purchases_display,
        "dividends": pd.DataFrame(dividend_records),
        "used_fallback": used_fallback,
        "cashflows": cashflows,
        "summary": {
            "適用稅率(%)": round(tax_rate * 100, 1),
            "總股數": round(total_shares, 4),
            "最新股價": round(current_price, 2),
            "總投入成本": round(total_buy_cost, 2),
            "目前市值": round(market_value, 2),
            "資本利得": round(capital_gain, 2),
            "累計稅後配息": round(total_dividends, 2),
            "總收益(含息)": round(total_profit, 2),
            "總報酬率(%)": round(total_return_pct, 2),
            "年化報酬率 XIRR(%)": round(ann_pct, 2),
        },
    }


def collect_dividend_table(details_map: dict, hide_closed: bool) -> pd.DataFrame:
    """彙整所有篩選標的的配息明細並加上年月欄位"""
    div_frames = []
    for _, detail in sorted(details_map.items()):
        if hide_closed and detail["summary"]["總股數"] == 0:
            continue
        if not detail["dividends"].empty:
            d_df = detail["dividends"].copy()
            pf_name = detail["purchases"]["Portfolio"].iloc[0]
            d_df.insert(0, "投資組合", pf_name)
            d_df.insert(1, "標的", detail["symbol"])
            div_frames.append(d_df)

    if not div_frames:
        return pd.DataFrame(
            columns=["投資組合", "標的", "除息日", "年份", "當時持股", "每股配息", "稅後配息"]
        )

    all_divs = pd.concat(div_frames, ignore_index=True)
    dt = pd.to_datetime(all_divs["除息日"])
    all_divs["年月"] = dt.dt.strftime("%Y-%m")
    all_divs["月份"] = dt.dt.month
    return all_divs.sort_values("除息日").reset_index(drop=True)


def build_monthly_pivot(all_divs: pd.DataFrame) -> pd.DataFrame:
    """建立 年度 × 月份 (1月~12月) 的稅後配息矩陣"""
    if all_divs.empty:
        return pd.DataFrame()
    pivot = all_divs.pivot_table(
        index="年份", columns="月份", values="稅後配息", aggfunc="sum", fill_value=0.0
    )
    pivot = pivot.reindex(columns=range(1, 13), fill_value=0.0)
    pivot.columns = [f"{m}月" for m in range(1, 13)]
    pivot["年度合計"] = pivot.sum(axis=1)
    return pivot.round(2).sort_index(ascending=False)


def build_excel_report(
    kpi_dict: dict,
    summary_df: pd.DataFrame,
    details_map: dict,
    hide_closed: bool,
) -> bytes:
    """將整體 KPI、績效總覽、月配息矩陣、交易與配息明細打包成多工作表 Excel"""
    output = BytesIO()
    kpi_df = pd.DataFrame(list(kpi_dict.items()), columns=["指標", "數值"])

    trade_frames = []
    for _, detail in sorted(details_map.items()):
        if hide_closed and detail["summary"]["總股數"] == 0:
            continue
        t_df = detail["purchases"].copy()
        t_df.insert(1, "標的", detail["symbol"])
        trade_frames.append(t_df)

    all_trades_df = (
        pd.concat(trade_frames, ignore_index=True)
        if trade_frames
        else pd.DataFrame(
            columns=["Portfolio", "標的", "Trade Date", "Type", "Quantity", "Purchase Price", "Commission"]
        )
    )
    all_divs_df = collect_dividend_table(details_map, hide_closed)
    monthly_pivot_df = build_monthly_pivot(all_divs_df)

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        kpi_df.to_excel(writer, sheet_name="整體績效摘要", index=False)
        summary_df.to_excel(writer, sheet_name="持股績效總覽", index=False)
        if not monthly_pivot_df.empty:
            monthly_pivot_df.reset_index().to_excel(
                writer, sheet_name="月配息矩陣", index=False
            )
        all_trades_df.to_excel(writer, sheet_name="交易明細", index=False)
        all_divs_df.drop(columns=["年月", "月份"], errors="ignore").to_excel(
            writer, sheet_name="配息明細", index=False
        )

    return output.getvalue()


# ================= 介面主程式 =================
st.title("📊 個人投資組合績效與配息儀表板")

# --- 左側邊欄：上傳檔案 ---
with st.sidebar:
    st.header("📂 匯入交易紀錄")
    uploaded_files = st.file_uploader(
        "上傳 Yahoo Finance 匯出的 CSV（可多選）",
        type=["csv"],
        accept_multiple_files=True,
        help="每個 CSV 檔名會自動成為一個投資組合名稱。",
    )
    st.caption("🔒 隱私保護：檔案僅於您目前的瀏覽器階段即時計算，不會儲存於伺服器，關閉網頁即清除。")

if uploaded_files:
    df_all = load_uploaded_portfolios(uploaded_files)
else:
    df_all = load_local_portfolios(PORTFOLIO_DIR)

if df_all.empty:
    st.info("👋 歡迎使用！請從左側邊欄上傳您從 **Yahoo Finance** 匯出的投資組合 `.csv` 檔案（支援一次上傳多個券商帳戶）。")
    with st.expander("📖 如何從 Yahoo Finance 匯出 CSV？", expanded=True):
        st.markdown(
            """
            1. 登入 [Yahoo Finance](https://finance.yahoo.com/) 並進入 **My Portfolio**。
            2. 點選您要分析的投資組合，按右上角的 **Export** 下載 `.csv` 檔案。
            3. 將下載的 `.csv` 檔案拖曳到左側上傳區，即可自動計算含息報酬率、XIRR 與月配息現金流。
            """
        )
    st.stop()

# --- 左側邊欄：篩選與設定 ---
with st.sidebar:
    st.divider()
    st.header("篩選條件")
    portfolios = sorted(df_all["Portfolio"].unique().tolist())
    selected_portfolios = st.multiselect(
        "選擇投資組合", options=portfolios, default=portfolios
    )

    st.subheader("顯示與績效計算")
    hide_closed = st.checkbox(
        "隱藏已清倉（0 持股）標的",
        value=False,
        help="勾選後，下方總覽表、圖表與明細選單將只顯示目前仍有持股的標的。",
    )
    include_realized_in_kpi = st.checkbox(
        "整體績效包含已清倉損益",
        value=True,
        help="勾選時，上方整體總投入成本、總收益與整體 XIRR 會納入已清倉標的；取消勾選則僅計算目前持有部位。",
    )

    st.divider()
    tax_pct = st.slider("預設股息預扣稅率 (%)", min_value=0, max_value=35, value=30, step=5)
    default_tax_rate = tax_pct / 100.0

    # --- 個別標的稅率調整表（改存於個人 session_state，多人共用不互蓋） ---
    if "custom_tax_rates" not in st.session_state:
        st.session_state["custom_tax_rates"] = {}

    saved_rates = st.session_state["custom_tax_rates"]
    all_tickers = sorted(df_all["Symbol"].dropna().unique().tolist())
    tax_table_df = pd.DataFrame({
        "標的": all_tickers,
        "稅率 (%)": [float(saved_rates.get(t, tax_pct)) for t in all_tickers],
    })

    with st.expander("🎯 個別標的稅率調整", expanded=False):
        st.caption("可針對退稅或免稅標的個別調整稅率，其餘套用上方預設稅率。")
        edited_tax_df = st.data_editor(
            tax_table_df,
            hide_index=True,
            disabled=["標的"],
            use_container_width=True,
            column_config={
                "稅率 (%)": st.column_config.NumberColumn(
                    min_value=0.0, max_value=35.0, step=1.0, format="%.1f%%"
                )
            },
            key="tax_rate_editor",
        )

    tax_rate_map = {
        row["標的"]: float(row["稅率 (%)"]) / 100.0
        for _, row in edited_tax_df.iterrows()
    }
    st.session_state["custom_tax_rates"] = {
        row["標的"]: float(row["稅率 (%)"])
        for _, row in edited_tax_df.iterrows()
        if float(row["稅率 (%)"]) != float(tax_pct) or row["標的"] in saved_rates
    }

    if st.button("🔄 重新抓取最新股價"):
        st.cache_data.clear()
        st.rerun()

if not selected_portfolios:
    st.warning("請在左側至少選擇一個投資組合。")
    st.stop()

df_filtered = df_all[df_all["Portfolio"].isin(selected_portfolios)]

# --- 計算所有篩選標的 ---
summary_rows = []
all_cashflows = []
details_map = {}

with st.spinner("正在更新股價與配息資料..."):
    for (pf, sym), grp in df_filtered.groupby(["Portfolio", "Symbol"]):
        sym_tax_rate = tax_rate_map.get(sym, default_tax_rate)
        res = analyze_ticker(grp, sym, sym_tax_rate)
        if res:
            row = {"投資組合": pf, "標的": sym}
            row.update(res["summary"])
            summary_rows.append(row)
            all_cashflows.extend(res["cashflows"])
            details_map[f"{sym} ({pf})"] = res

if not summary_rows:
    st.info("目前篩選條件下沒有可計算的標的。")
    st.stop()

summary_df = pd.DataFrame(summary_rows)

# --- 區塊 1：整體 KPI 指標 ---
if include_realized_in_kpi:
    kpi_df = summary_df
    kpi_cashflows = all_cashflows
else:
    kpi_df = summary_df[summary_df["總股數"] > 0]
    kpi_cashflows = [
        cf
        for res in details_map.values()
        if res["summary"]["總股數"] > 0
        for cf in res["cashflows"]
    ]

total_cost = kpi_df["總投入成本"].sum() if not kpi_df.empty else 0.0
total_mv = kpi_df["目前市值"].sum() if not kpi_df.empty else 0.0
total_div = kpi_df["累計稅後配息"].sum() if not kpi_df.empty else 0.0
total_profit = kpi_df["總收益(含息)"].sum() if not kpi_df.empty else 0.0
total_ret = (total_profit / total_cost * 100) if total_cost > 0 else 0.0

if kpi_cashflows:
    try:
        all_dates, all_amounts = zip(*kpi_cashflows)
        overall_xirr = xirr(all_dates, all_amounts)
        overall_xirr_pct = (
            overall_xirr * 100
            if overall_xirr is not None and pd.notna(overall_xirr)
            else 0.0
        )
    except Exception:
        overall_xirr_pct = 0.0
else:
    overall_xirr_pct = 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("總投入成本", f"{total_cost:,.2f}")
c2.metric("目前總市值", f"{total_mv:,.2f}")
c3.metric("累計稅後配息", f"{total_div:,.2f}")
c4.metric("總收益 (含息)", f"{total_profit:,.2f}", f"{total_ret:.2f}%")
c5.metric("整體年化 XIRR", f"{overall_xirr_pct:.2f}%")

st.divider()

# --- 區塊 2：分頁總覽 ---
display_summary_df = (
    summary_df[summary_df["總股數"] > 0].copy()
    if hide_closed
    else summary_df.copy()
)

tab1, tab2, tab3 = st.tabs([
    "📋 持股績效總覽",
    "🔍 單一標的購買與配息明細",
    "📅 月配息現金流",
])

with tab1:
    if display_summary_df.empty:
        st.info("目前沒有持有中的標的（可取消勾選左側「隱藏已清倉（0 持股）標的」查看歷史紀錄）。")
    else:
        kpi_export = {
            "總投入成本": round(total_cost, 2),
            "目前總市值": round(total_mv, 2),
            "累計稅後配息": round(total_div, 2),
            "總收益(含息)": round(total_profit, 2),
            "總報酬率(%)": round(total_ret, 2),
            "整體年化 XIRR(%)": round(overall_xirr_pct, 2),
        }
        excel_bytes = build_excel_report(
            kpi_export, display_summary_df, details_map, hide_closed
        )
        file_name = f"portfolio_report_{datetime.today().strftime('%Y%m%d')}.xlsx"

        st.download_button(
            label="📥 匯出 Excel 報表 (.xlsx)",
            data=excel_bytes,
            file_name=file_name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        st.dataframe(display_summary_df, use_container_width=True, hide_index=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("各標的總收益（含息）")
            chart_profit = display_summary_df.groupby("標的")["總收益(含息)"].sum()
            st.bar_chart(chart_profit)
        with col_right:
            st.subheader("各標的累計稅後配息")
            chart_div = display_summary_df.groupby("標的")["累計稅後配息"].sum()
            st.bar_chart(chart_div)

with tab2:
    filtered_details = {
        (f"{k} [已清倉]" if v["summary"]["總股數"] == 0 else k): v
        for k, v in sorted(details_map.items())
        if not hide_closed or v["summary"]["總股數"] > 0
    }

    if not filtered_details:
        st.info("目前沒有持有中的標的（可取消勾選左側「隱藏已清倉（0 持股）標的」查看歷史紀錄）。")
    else:
        selected_key = st.selectbox("選擇要查看明細的標的", options=list(filtered_details.keys()))
        detail = filtered_details[selected_key]
        s = detail["summary"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("總股數", s["總股數"])
        m2.metric("目前市值", f"{s['目前市值']:,.2f}")
        m3.metric("累計稅後配息", f"{s['累計稅後配息']:,.2f}")
        m4.metric("年化報酬率 XIRR", f"{s['年化報酬率 XIRR(%)']:.2f}%")

        st.subheader("🛒 交易紀錄")
        st.dataframe(detail["purchases"], use_container_width=True, hide_index=True)

        st.subheader("💰 配息紀錄")
        if detail["used_fallback"]:
            st.caption("ℹ️ Yahoo Finance 未收錄此標的配息，以下紀錄為依固定季息自動推算之結果。")
        if detail["dividends"].empty:
            st.info("持有期間無配息紀錄（或 Yahoo Finance 尚未收錄該標的配息）。")
        else:
            st.dataframe(detail["dividends"], use_container_width=True, hide_index=True)
            st.subheader("📅 年度配息統計")
            yearly_div = detail["dividends"].groupby("年份")["稅後配息"].sum()
            st.bar_chart(yearly_div)

with tab3:
    all_divs_df = collect_dividend_table(details_map, hide_closed)

    if all_divs_df.empty:
        st.info("目前篩選條件下尚無任何配息紀錄。")
    else:
        cutoff_12m = pd.Timestamp.today().normalize() - pd.DateOffset(months=12)
        recent_12m_div = all_divs_df[
            pd.to_datetime(all_divs_df["除息日"]) >= cutoff_12m
        ]["稅後配息"].sum()
        avg_monthly_12m = recent_12m_div / 12.0

        monthly_series = all_divs_df.groupby("年月")["稅後配息"].sum().sort_index()
        best_month = monthly_series.idxmax()
        best_month_val = monthly_series.max()

        d1, d2, d3 = st.columns(3)
        d1.metric("近 12 個月總稅後配息", f"{recent_12m_div:,.2f}")
        d2.metric("近 12 個月平均月配息", f"{avg_monthly_12m:,.2f}")
        d3.metric("歷史最高單月配息", f"{best_month_val:,.2f}", best_month)

        st.subheader("📈 每月稅後配息趨勢")
        st.bar_chart(monthly_series)

        st.subheader("🗓️ 年度 × 月份稅後配息矩陣")
        monthly_pivot_df = build_monthly_pivot(all_divs_df)
        st.dataframe(monthly_pivot_df, use_container_width=True)

        st.subheader("🔎 單月配息明細查詢")
        available_months = sorted(all_divs_df["年月"].unique().tolist(), reverse=True)
        selected_ym = st.selectbox("選擇月份", options=available_months)
        month_detail = all_divs_df[all_divs_df["年月"] == selected_ym][
            ["投資組合", "標的", "除息日", "當時持股", "每股配息", "稅後配息"]
        ]
        st.caption(f"{selected_ym} 合計稅後配息：**{month_detail['稅後配息'].sum():,.2f}**")
        st.dataframe(month_detail, use_container_width=True, hide_index=True)