import os
import glob
import json
from io import BytesIO
from datetime import datetime
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.express as px
from pyxirr import xirr

# 網頁基本設定
st.set_page_config(page_title="個人投資組合儀表板", layout="wide")
PORTFOLIO_DIR = "portfolios"
TAX_FILE = "tax_rates.json"

# Baby Bond 固定季息備援清單（僅在 Yahoo Finance 查無配息時啟用）
# amount: 每季每股配息 = 面額 $25 * 票面利率 / 4
# months / day: 估算用的除息月份與日期（可依實際對帳單微調）
FIXED_DIVIDEND_FALLBACK = {
    "F-PC":  {"amount": 0.375,    "months": [2, 5, 8, 11], "day": 15},
    "F-PD":  {"amount": 0.40625,  "months": [2, 5, 8, 11], "day": 15},
    "TMUSL": {"amount": 0.390625, "months": [1, 4, 7, 10], "day": 15},
    "NRUC":  {"amount": 0.34375,  "months": [2, 5, 8, 11], "day": 15},
    "RZC":   {"amount": 0.445313, "months": [1, 4, 7, 10], "day": 15},
    "SREA":  {"amount": 0.359375, "months": [1, 4, 7, 10], "day": 15},
}


def load_custom_tax_rates() -> dict:
    """讀取已儲存的個別標的稅率與隔年退稅設定（單位：%，相容舊版單一數值格式）"""
    if os.path.exists(TAX_FILE):
        try:
            with open(TAX_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            normalized = {}
            for k, v in raw.items():
                if isinstance(v, dict):
                    normalized[k] = {
                        "tax": float(v.get("tax", 30.0)),
                        "refund": float(v.get("refund", 0.0)),
                    }
                else:
                    # 相容舊版格式 {"O": 20.0}
                    normalized[k] = {"tax": float(v), "refund": 0.0}
            return normalized
        except Exception:
            pass
    # 預設值：O 扣 30% 隔年退 10%；GSBD 扣 30% 隔年全額退 30%
    return {
        "O": {"tax": 30.0, "refund": 10.0},
        "GSBD": {"tax": 30.0, "refund": 30.0},
    }


def save_custom_tax_rates(tax_dict: dict):
    """儲存個別標的稅率與退稅設定"""
    with open(TAX_FILE, "w", encoding="utf-8") as f:
        json.dump(tax_dict, f, ensure_ascii=False, indent=2)


def parse_trade_date(series: pd.Series) -> pd.Series:
    """安全解析 Yahoo Finance 的 Trade Date（避免 YYYYMMDD 數字被當成 1970 奈秒）"""
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    return pd.to_datetime(cleaned, format="mixed", errors="coerce")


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
def load_portfolios(folder_path: str) -> pd.DataFrame:
    """讀取資料夾內所有 Yahoo Finance 匯出的 CSV"""
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    if not all_files:
        return pd.DataFrame()

    df_list = []
    for file in all_files:
        portfolio_name = os.path.splitext(os.path.basename(file))[0]
        df = pd.read_csv(file)
        if not {"Symbol", "Trade Date", "Quantity", "Purchase Price"}.issubset(df.columns):
            continue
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

        df_list.append(df)

    if not df_list:
        return pd.DataFrame()
    return pd.concat(df_list, ignore_index=True).sort_values("Trade Date").reset_index(drop=True)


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


def analyze_ticker(
    sub: pd.DataFrame,
    symbol: str,
    tax_rate: float,
    refund_rate: float,
    include_pending_refund: bool,
):
    """計算單一標的的配息、隔年退稅、收益與 XIRR"""
    current_price, divs = fetch_market_data(symbol)
    if current_price is None:
        return None

    first_buy = sub["Trade Date"].min()
    if not divs.empty:
        divs = divs[divs.index >= first_buy]

    # 若 yfinance 查無持有期間配息，且標的在備援清單中，改用固定季息補齊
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

    today_ts = pd.Timestamp.today().normalize()
    total_dividends = 0.0
    total_refunds = 0.0
    refund_by_date = {}  # 依隔年退稅入帳日彙總，用於 XIRR

    for ex_date, div_per_share in divs.items():
        shares_held = sub[sub["Trade Date"] < ex_date]["Quantity"].sum()
        if shares_held > 1e-6:
            gross_div = shares_held * float(div_per_share)
            net_div = gross_div * (1 - tax_rate)
            est_refund = gross_div * refund_rate

            # 假設前一年度退稅於隔年 3 月 15 日統一入帳
            refund_date = pd.Timestamp(year=ex_date.year + 1, month=3, day=15)
            is_received = refund_date <= today_ts
            counted_refund = est_refund if (include_pending_refund or is_received) else 0.0

            total_dividends += net_div
            total_refunds += counted_refund
            cashflows.append((ex_date.date(), net_div))

            if counted_refund > 0:
                r_date = refund_date.date()
                refund_by_date[r_date] = refund_by_date.get(r_date, 0.0) + counted_refund

            dividend_records.append({
                "除息日": ex_date.strftime("%Y-%m-%d"),
                "年份": ex_date.year,
                "當時持股": round(shares_held, 4),
                "每股配息": round(float(div_per_share), 4),
                "稅後配息": round(net_div, 2),
                "隔年退稅": round(est_refund, 2),
                "計入績效退稅": round(counted_refund, 2),
                "退稅入帳日": refund_date.strftime("%Y-%m-%d") if est_refund > 0 else "",
            })

    # 將每年彙總的隔年退稅加入 XIRR 現金流
    for r_date, r_amt in refund_by_date.items():
        cashflows.append((r_date, r_amt))

    total_shares = sub["Quantity"].sum()
    if abs(total_shares) < 1e-6:
        total_shares = 0.0

    market_value = total_shares * current_price
    capital_gain = market_value + total_sell_proceeds - total_buy_cost
    total_profit = capital_gain + total_dividends + total_refunds
    total_return_pct = (total_profit / total_buy_cost) * 100 if total_buy_cost > 0 else 0.0

    # 只有在仍有持股時，才把「今日市值」加入 XIRR 期末現金流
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
            "預扣稅率(%)": round(tax_rate * 100, 1),
            "隔年退稅(%)": round(refund_rate * 100, 1),
            "總股數": round(total_shares, 4),
            "最新股價": round(current_price, 2),
            "總投入成本": round(total_buy_cost, 2),
            "目前市值": round(market_value, 2),
            "資本利得": round(capital_gain, 2),
            "累計稅後配息": round(total_dividends, 2),
            "累計隔年退稅": round(total_refunds, 2),
            "總收益(含息)": round(total_profit, 2),
            "總報酬率(%)": round(total_return_pct, 2),
            "年化報酬率 XIRR(%)": round(ann_pct, 2),
        },
    }


def collect_dividend_table(details_map: dict, hide_closed: bool) -> pd.DataFrame:
    """彙整所有篩選標的的配息與退稅明細並加上年月欄位"""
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
            columns=[
                "投資組合", "標的", "除息日", "年份", "當時持股",
                "每股配息", "稅後配息", "隔年退稅", "計入績效退稅", "退稅入帳日",
            ]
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
            writer, sheet_name="配息與退稅明細", index=False
        )

    return output.getvalue()


# ================= 介面主程式 =================
st.title("📊 個人投資組合績效與配息儀表板")

df_all = load_portfolios(PORTFOLIO_DIR)
if df_all.empty:
    st.error(f"在 `{PORTFOLIO_DIR}/` 資料夾找不到有效的 Yahoo Finance CSV 檔案。")
    st.stop()

# --- 左側邊欄：篩選與設定 ---
with st.sidebar:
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
    include_pending_refund = st.checkbox(
        "績效包含未入帳預估退稅",
        value=True,
        help="勾選時，今年度產生、明年 3 月才入帳的預估退稅會計入總收益與 XIRR；取消勾選則僅計入已入帳退稅。",
    )

    st.divider()
    tax_pct = st.slider("預設股息預扣稅率 (%)", min_value=0, max_value=35, value=30, step=5)
    default_tax_rate = tax_pct / 100.0

    # --- 個別標的稅率與隔年退稅調整表 ---
    saved_rates = load_custom_tax_rates()
    all_tickers = sorted(df_all["Symbol"].dropna().unique().tolist())
    tax_table_df = pd.DataFrame({
        "標的": all_tickers,
        "預扣稅率 (%)": [
            float(saved_rates.get(t, {}).get("tax", tax_pct)) for t in all_tickers
        ],
        "隔年退稅 (%)": [
            float(saved_rates.get(t, {}).get("refund", 0.0)) for t in all_tickers
        ],
    })

    with st.expander("🎯 個別標的稅率與退稅調整", expanded=False):
        st.caption("修改後會自動存檔。隔年退稅 (%) 以「佔原始配息比例」填寫（例：扣 30%、全額退填 30）。")
        edited_tax_df = st.data_editor(
            tax_table_df,
            hide_index=True,
            disabled=["標的"],
            use_container_width=True,
            column_config={
                "預扣稅率 (%)": st.column_config.NumberColumn(
                    min_value=0.0, max_value=35.0, step=1.0, format="%.1f%%"
                ),
                "隔年退稅 (%)": st.column_config.NumberColumn(
                    min_value=0.0, max_value=35.0, step=1.0, format="%.1f%%"
                ),
            },
            key="tax_rate_editor",
        )

    tax_rate_map = {}
    new_saved = {}
    for _, row in edited_tax_df.iterrows():
        t = row["標的"]
        w_pct = float(row["預扣稅率 (%)"])
        # 防呆：隔年退稅率不可超過預扣稅率
        r_pct = min(float(row["隔年退稅 (%)"]), w_pct)
        tax_rate_map[t] = (w_pct / 100.0, r_pct / 100.0)

        if w_pct != float(tax_pct) or r_pct > 0.0 or t in saved_rates:
            new_saved[t] = {"tax": w_pct, "refund": r_pct}

    if new_saved != saved_rates:
        save_custom_tax_rates(new_saved)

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
        sym_tax_rate, sym_refund_rate = tax_rate_map.get(sym, (default_tax_rate, 0.0))
        res = analyze_ticker(
            grp, sym, sym_tax_rate, sym_refund_rate, include_pending_refund
        )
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

# --- 區塊 1：整體 KPI 指標（依「整體績效包含已清倉損益」決定計算範圍） ---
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
total_refund = kpi_df["累計隔年退稅"].sum() if not kpi_df.empty else 0.0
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

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("總投入成本", f"{total_cost:,.2f}")
c2.metric("目前總市值", f"{total_mv:,.2f}")
c3.metric("累計稅後配息", f"{total_div:,.2f}")
c4.metric("累計隔年退稅", f"{total_refund:,.2f}")
c5.metric("總收益 (含息)", f"{total_profit:,.2f}", f"{total_ret:.2f}%")
c6.metric("整體年化 XIRR", f"{overall_xirr_pct:.2f}%")

st.divider()

# --- 區塊 2：績效總覽表與圖表（依「隱藏已清倉標的」決定顯示範圍） ---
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
            "累計隔年退稅": round(total_refund, 2),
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
            st.subheader("各標的累計稅後配息與退稅")
            chart_div = display_summary_df.groupby("標的")[["累計稅後配息", "累計隔年退稅"]].sum()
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

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("總股數", s["總股數"])
        m2.metric("目前市值", f"{s['目前市值']:,.2f}")
        m3.metric("累計稅後配息", f"{s['累計稅後配息']:,.2f}")
        m4.metric("累計隔年退稅", f"{s['累計隔年退稅']:,.2f}")
        m5.metric("年化報酬率 XIRR", f"{s['年化報酬率 XIRR(%)']:.2f}%")

        st.subheader("🛒 交易紀錄")
        st.dataframe(detail["purchases"], use_container_width=True, hide_index=True)

        st.subheader("💰 配息與退稅紀錄")
        if detail["used_fallback"]:
            st.caption("ℹ️ Yahoo Finance 未收錄此標的配息，以下紀錄為依固定季息自動推算之結果。")
        if detail["dividends"].empty:
            st.info("持有期間無配息紀錄（或 Yahoo Finance 尚未收錄該標的配息）。")
        else:
            st.dataframe(
                detail["dividends"].drop(columns=["計入績效退稅"], errors="ignore"),
                use_container_width=True,
                hide_index=True,
            )
            st.subheader("📅 年度配息與退稅統計")
            yearly_div = detail["dividends"].groupby("年份")[["稅後配息", "隔年退稅"]].sum()
            st.bar_chart(yearly_div)

with tab3:
    all_divs_df = collect_dividend_table(details_map, hide_closed)

    if all_divs_df.empty:
        st.info("目前篩選條件下尚無任何配息紀錄。")
    else:
        # 計算近 12 個月配息統計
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

        st.subheader("📈 每月稅後配息與隔年退稅現金流")
        # 1. 稅後實領配息（依除息年月歸戶）
        net_monthly = (
            all_divs_df.groupby("年月", as_index=False)["稅後配息"]
            .sum()
            .rename(columns={"稅後配息": "金額"})
        )
        net_monthly["類型"] = "稅後實領配息"

        # 2. 隔年退稅入帳（依退稅入帳日歸戶）
        refund_rows = all_divs_df[
            (all_divs_df["計入績效退稅"] > 0) & (all_divs_df["退稅入帳日"] != "")
        ].copy()
        if not refund_rows.empty:
            refund_rows["年月"] = pd.to_datetime(refund_rows["退稅入帳日"]).dt.strftime("%Y-%m")
            refund_monthly = (
                refund_rows.groupby("年月", as_index=False)["計入績效退稅"]
                .sum()
                .rename(columns={"計入績效退稅": "金額"})
            )
            refund_monthly["類型"] = "隔年退稅入帳"
            cf_df = pd.concat([net_monthly, refund_monthly], ignore_index=True)
        else:
            cf_df = net_monthly

        cf_df = cf_df.sort_values("年月")

        fig = px.bar(
            cf_df,
            x="年月",
            y="金額",
            color="類型",
            barmode="stack",
            color_discrete_map={
                "稅後實領配息": "#3B82F6",
                "隔年退稅入帳": "#10B981",
            },
        )
        fig.update_layout(
            xaxis_title="月份",
            yaxis_title="金額",
            xaxis={"type": "category"},
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=30, b=20),
        )
        fig.update_traces(hovertemplate="%{y:,.2f}")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("🗓️ 年度 × 月份稅後配息矩陣")
        monthly_pivot_df = build_monthly_pivot(all_divs_df)
        st.dataframe(monthly_pivot_df, use_container_width=True)

        st.subheader("🔎 單月配息明細查詢")
        available_months = sorted(all_divs_df["年月"].unique().tolist(), reverse=True)
        selected_ym = st.selectbox("選擇月份", options=available_months)
        month_detail = all_divs_df[all_divs_df["年月"] == selected_ym][
            ["投資組合", "標的", "除息日", "當時持股", "每股配息", "稅後配息", "隔年退稅", "退稅入帳日"]
        ]
        st.caption(
            f"{selected_ym} 合計稅後配息：**{month_detail['稅後配息'].sum():,.2f}**"
            f" ｜ 該月配息對應之隔年預估退稅：**{month_detail['隔年退稅'].sum():,.2f}**"
        )
        st.dataframe(month_detail, use_container_width=True, hide_index=True)