"""
Pipeline tái tạo bài báo cáo mẫu "Đầu tư tài chính" bằng dữ liệu thực tế
của repository (vnstock qua portfolio_engine_core.py).

Không hard code kết quả: mọi số liệu trong output/ đều được tính từ
dữ liệu giá lấy trực tiếp qua get_price_data()/get_benchmark_prices().

Cấu hình (danh sách cổ phiếu, benchmark, ngày, lãi suất phi rủi ro,
hệ số ngại rủi ro, số vốn giả định) đặt ở đầu file để minh bạch và
dễ chỉnh khi chạy lại.

Chạy: python3 sample_report_pipeline.py
Yêu cầu: có kết nối mạng tới nguồn dữ liệu vnstock (xem README output/).
"""

import os
os.environ.setdefault("MPLBACKEND", "Agg")

import sys
import json
import traceback
from datetime import date, timedelta

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import portfolio_engine_core as core
import sample_report_extensions as ext

# ============================================================
# CẤU HÌNH NGHIÊN CỨU
# ============================================================
# Danh sách cổ phiếu + benchmark: repository không có một bộ mã cố
# định (chỉ có giá trị mặc định trên UI app.py). File Excel tham khảo
# (QLDM_EXCEL.xlsx mới) dùng đúng bộ mã này làm khung bài toán mẫu,
# trùng với mặc định của app.py, nên được chọn làm cấu hình dataset.
TICKERS = ["GMD", "VCG", "CTR", "HAH", "HPG", "DGC"]
BENCHMARK = "VNINDEX"

# Khoảng dữ liệu: lấy toàn bộ lịch sử thực tế có thể lấy được từ
# 2022-01-01 đến ngày chạy pipeline (không phải ngày cố định của bài
# mẫu, vì dữ liệu vnstock là dữ liệu thật tính đến hiện tại).
START_DATE = "2022-01-01"
END_DATE = date.today().strftime("%Y-%m-%d")

# Giai đoạn 2 (kiểm định ngoài mẫu): 45 ngày lịch cuối cùng của dữ
# liệu thực tế lấy được — khớp đúng độ dài giai đoạn kiểm định của
# bài mẫu (01/09/2023-15/10/2023 = 45 ngày), điểm chia xác định từ
# dữ liệu thực tế, không phải ngày cố định.
TEST_PERIOD_DAYS = 45

# Lãi suất phi rủi ro: không có nguồn lãi suất TPCP sống trong
# repository/vnstock. Dùng giá trị tham khảo nhất quán trong file
# Excel tham khảo (0.03 = 3%/năm, xuất hiện ở mọi sheet liên quan).
RISK_FREE_RATE = 0.03

# Hệ số ngại rủi ro dùng để lập Bảng 15 (bài mẫu dùng A=3,4,5).
RISK_AVERSION_GRID = (3, 4, 5)

# Số vốn giả định để mô phỏng lãi/lỗ (Bảng 18), giữ đúng số bài mẫu.
INVESTMENT_AMOUNT = 500_000_000

OUTPUT_DIR = "output"
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

ASSUMPTIONS = {
    "tickers": TICKERS,
    "benchmark": BENCHMARK,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "test_period_days": TEST_PERIOD_DAYS,
    "risk_free_rate": RISK_FREE_RATE,
    "risk_aversion_grid": list(RISK_AVERSION_GRID),
    "investment_amount": INVESTMENT_AMOUNT,
}


def save_table(df, name):
    path = os.path.join(TABLES_DIR, f"{name}.csv")
    df.to_csv(path, encoding="utf-8-sig")
    print(f"  -> {path}")


def save_fig(fig, name):
    path = os.path.join(CHARTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")


def pie_chart(weights, tickers, title, name):
    w = np.asarray(weights, dtype=float)
    mask = w > 1e-6
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(
        w[mask],
        labels=[f"{t}, {v*100:.0f}%" for t, v in zip(np.array(tickers)[mask], w[mask])],
        autopct=None,
    )
    ax.set_title(title)
    save_fig(fig, name)


def main():
    print("=" * 70)
    print("BƯỚC 1: Lấy dữ liệu giá thực tế từ repository (vnstock)")
    print("=" * 70)

    prices = core.get_price_data(TICKERS, START_DATE, END_DATE)
    if prices.empty or prices.shape[1] < 2:
        raise RuntimeError(
            "Không lấy được dữ liệu giá cho các mã cổ phiếu đã cấu hình. "
            "Xem output/BLOCKED_OR_ERROR.md để biết chi tiết."
        )

    bench_prices = core.get_benchmark_prices(BENCHMARK, START_DATE, END_DATE)
    if bench_prices is None or bench_prices.empty:
        raise RuntimeError(f"Không lấy được dữ liệu benchmark {BENCHMARK}.")

    returns_all = core.calculate_returns(prices)
    bench_returns_all = bench_prices.pct_change().dropna()

    stage1_returns, stage2_returns, split_date = ext.split_two_stages(
        returns_all, TEST_PERIOD_DAYS
    )
    bench_stage1, bench_stage2, _ = ext.split_two_stages(
        bench_returns_all, TEST_PERIOD_DAYS
    )

    ASSUMPTIONS["actual_first_date"] = str(returns_all.index.min().date())
    ASSUMPTIONS["actual_last_date"] = str(returns_all.index.max().date())
    ASSUMPTIONS["split_date"] = str(split_date.date())
    ASSUMPTIONS["stage1_trading_days"] = int(len(stage1_returns))
    ASSUMPTIONS["stage2_trading_days"] = int(len(stage2_returns))

    if len(stage1_returns) < 60:
        raise RuntimeError(
            "Giai đoạn 1 (xây dựng danh mục) quá ngắn "
            f"({len(stage1_returns)} phiên) để tối ưu hóa danh mục đáng tin cậy."
        )
    if len(stage2_returns) < 5:
        raise RuntimeError(
            "Giai đoạn 2 (kiểm định) quá ngắn "
            f"({len(stage2_returns)} phiên) để đánh giá ngoài mẫu."
        )

    print(
        f"Giai đoạn 1 (xây dựng): {stage1_returns.index.min().date()} -> "
        f"{stage1_returns.index.max().date()} ({len(stage1_returns)} phiên)"
    )
    print(
        f"Giai đoạn 2 (kiểm định): {stage2_returns.index.min().date()} -> "
        f"{stage2_returns.index.max().date()} ({len(stage2_returns)} phiên)"
    )

    # ============================================================
    # 2.2.1 - 2.2.4: TSSL, Độ lệch chuẩn, Covariance, Correlation, Beta
    # ============================================================
    print("\nBẢNG 5-9, 11: Thống kê tài sản giai đoạn 1")

    bang5 = (stage1_returns.mean() * 100).round(4).to_frame("TSSL trung bình ngày (%)")
    bang5.loc[BENCHMARK] = bench_stage1.mean() * 100
    save_table(bang5, "bang05_tssl_trung_binh_ngay")

    bang6 = (stage1_returns.std() * 100).round(4).to_frame("Độ lệch chuẩn ngày (%)")
    bang6.loc[BENCHMARK] = bench_stage1.std() * 100
    save_table(bang6, "bang06_do_lech_chuan_ngay")

    bang7 = stage1_returns.cov() * core.PERIODS_PER_YEAR
    save_table(bang7, "bang07_covariance_matrix")

    bang8 = ext.correlation_matrix(stage1_returns)
    save_table(bang8, "bang08_correlation_matrix")

    asset_stats_1 = core.calculate_asset_statistics(
        stage1_returns, bench_stage1, RISK_FREE_RATE
    )
    bang9 = asset_stats_1[["Beta"]].round(4)
    save_table(bang9, "bang09_beta")

    bang10 = pd.DataFrame({
        "Chỉ tiêu": ["Risk free rate (giả định, xem ghi chú)"],
        "Giá trị": [RISK_FREE_RATE],
    })
    save_table(bang10, "bang10_risk_free_rate")

    bang11 = (asset_stats_1["Lợi suất năm"] * 100).round(2).to_frame(
        "TSSL kỳ vọng trung bình năm (%)"
    )
    save_table(bang11, "bang11_tssl_ky_vong_nam")

    # ============================================================
    # 2.3: Các phương pháp xây dựng danh mục
    # ============================================================
    print("\nBẢNG 12-14: Tối ưu hóa danh mục (Naive/MinVar/OptimalRisky/MaxReturn)")

    results = core.optimize_portfolios(
        stage1_returns,
        RISK_FREE_RATE,
        risk_aversion=RISK_AVERSION_GRID[0],
        leverage=False,
        target_return=None,
    )

    def weights_table(name):
        w, stats = results[name]
        df = pd.Series(w, index=stage1_returns.columns, name="Tỷ trọng").to_frame()
        df.loc["E(r)"] = stats["return"]
        df.loc["Std"] = stats["volatility"]
        return df

    save_table(weights_table("Naive"), "bang_naive_weights")
    pie_chart(results["Naive"][0], stage1_returns.columns, "Tỷ trọng danh mục Naive", "bieudo01_naive")

    save_table(weights_table("Minimum Variance"), "bang12_minimum_variance")
    pie_chart(
        results["Minimum Variance"][0], stage1_returns.columns,
        "Phân bổ tỷ trọng danh mục Minimum Variance", "bieudo02_minimum_variance",
    )

    save_table(weights_table("Optimal Risky"), "bang13_optimal_risky")
    pie_chart(
        results["Optimal Risky"][0], stage1_returns.columns,
        "Phân bổ tỷ trọng danh mục Optimal Risky", "bieudo03_optimal_risky",
    )

    save_table(weights_table("Maximum Return"), "bang14_maximum_return")
    pie_chart(
        results["Maximum Return"][0], stage1_returns.columns,
        "Phân bổ tỷ trọng danh mục Maximum Return", "bieudo04_maximum_return",
    )

    print("\nBIỂU ĐỒ 5: Efficient Frontier")
    frontier = core.build_efficient_frontier(
        stage1_returns, RISK_FREE_RATE, leverage=False, points=21
    )
    save_table(frontier, "bang_efficient_frontier_points")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(frontier["Risk"], frontier["Return"], label="Efficient Frontier")
    asset_ret = stage1_returns.mean() * core.PERIODS_PER_YEAR
    asset_vol = stage1_returns.std() * np.sqrt(core.PERIODS_PER_YEAR)
    ax.scatter(asset_vol, asset_ret, label="Cổ phiếu")
    for t in stage1_returns.columns:
        ax.annotate(t, (asset_vol[t], asset_ret[t]))
    for label in ["Minimum Variance", "Optimal Risky", "Maximum Return"]:
        _, stats = results[label]
        ax.scatter(stats["volatility"], stats["return"], label=label)
    ax.set_xlabel("Portfolio std.")
    ax.set_ylabel("Portfolio return")
    ax.set_title("Đường biên hiệu quả (Efficient Frontier)")
    ax.legend()
    save_fig(fig, "bieudo05_efficient_frontier")

    # ============================================================
    # 2.3.5 Complete Portfolio: nhiều mức A, CAL, Indifference Curve
    # ============================================================
    print("\nBẢNG 15, BIỂU ĐỒ 6-8: Complete Portfolio")
    orp_w, orp_stats = results["Optimal Risky"]
    bang15, selected = ext.complete_portfolio_for_aversions(
        orp_stats["return"], orp_stats["volatility"], RISK_FREE_RATE, RISK_AVERSION_GRID
    )
    save_table(bang15, "bang15_complete_portfolio_multi_A")

    sigma_max = max(frontier["Risk"].max(), orp_stats["volatility"]) * 1.3
    cal_df, sharpe_orp = ext.capital_allocation_line(
        orp_stats["return"], orp_stats["volatility"], RISK_FREE_RATE, sigma_max
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(frontier["Risk"], frontier["Return"], label="Efficient Frontier")
    ax.plot(cal_df["Volatility"], cal_df["Return"], label="CAL", linestyle="--")
    ax.scatter([orp_stats["volatility"]], [orp_stats["return"]], label="Optimal Risky Portfolio")
    ax.set_xlabel("Portfolio std.")
    ax.set_ylabel("Portfolio return")
    ax.set_title(f"Đường phân bổ vốn tối ưu (CAL: E(rp)={sharpe_orp:.4f}·σp+{RISK_FREE_RATE:.4f})")
    ax.legend()
    save_fig(fig, "bieudo06_cal")

    ic_df = ext.indifference_curve(
        selected["Utility (U)"], selected["Risk Aversion (A)"], sigma_max
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(frontier["Risk"], frontier["Return"], label="Efficient Frontier")
    ax.plot(cal_df["Volatility"], cal_df["Return"], label="CAL", linestyle="--")
    ax.plot(ic_df["Volatility"], ic_df["Return"], label="Indifference Curve", linestyle=":")
    ax.scatter(
        [selected["Complete Volatility"]], [selected["Complete Return"]],
        label="Complete Portfolio", zorder=5,
    )
    ax.set_xlabel("Portfolio std.")
    ax.set_ylabel("Portfolio return")
    ax.set_title(f"Đường cong hữu dụng (A={selected['Risk Aversion (A)']:.0f})")
    ax.legend()
    save_fig(fig, "bieudo07_indifference_curve")

    bang_complete_summary = pd.DataFrame({
        "Complete Portfolio": ["Return", "Std", "Utility"],
        "Giá trị": [
            selected["Complete Return"],
            selected["Complete Volatility"],
            selected["Utility (U)"],
        ],
    })
    save_table(bang_complete_summary, "bieudo08_complete_summary")

    complete_risky_weight = float(selected["Risky Weight (y)"])
    complete_w_full = np.append(orp_w * complete_risky_weight, 1 - complete_risky_weight)
    complete_labels = list(stage1_returns.columns) + ["Risk Free Asset"]
    pie_chart(complete_w_full, complete_labels, "Cơ cấu tỷ trọng danh mục Complete", "bieudo11_complete_weights")

    # ============================================================
    # Chương III: Giai đoạn kiểm định
    # ============================================================
    print("\nBẢNG 16: Hiệu quả từng cổ phiếu, giai đoạn 1 vs giai đoạn 2")
    asset_stats_2 = core.calculate_asset_statistics(
        stage2_returns, bench_stage2, RISK_FREE_RATE
    )
    bang16 = pd.DataFrame({
        "Average daily return 1st": stage1_returns.mean(),
        "Average std 1st": stage1_returns.std(),
        "Average daily return 2nd": stage2_returns.mean(),
        "Average std 2nd": stage2_returns.std(),
        "Beta 1st": asset_stats_1["Beta"],
        "Beta 2nd": asset_stats_2["Beta"],
    })
    save_table(bang16, "bang16_hieu_qua_2_giai_doan")

    print("\nBẢNG 17, BIỂU ĐỒ 9-10: Kiểm tra hiệu quả các danh mục (giai đoạn 2, ngoài mẫu)")
    portfolio_defs = {
        "Naive": results["Naive"][0],
        "Minimum Variance": results["Minimum Variance"][0],
        "Optimal Risky": results["Optimal Risky"][0],
        "Maximum Return": results["Maximum Return"][0],
    }

    bang17_rows = []
    stage2_daily_series = {}
    for name, w in portfolio_defs.items():
        r2 = ext.portfolio_daily_returns(stage2_returns, w)
        stage2_daily_series[name] = r2
        ann_ret = r2.mean() * core.PERIODS_PER_YEAR
        ann_std = r2.std() * np.sqrt(core.PERIODS_PER_YEAR)
        sharpe = (ann_ret - RISK_FREE_RATE) / ann_std if ann_std > 0 else np.nan
        cv = ext.cv_ratio(ann_ret, ann_std)
        bang17_rows.append({
            "Danh mục": name, "Sharpe": sharpe, "CV": cv,
            "Return": ann_ret, "Std": ann_std,
        })

    optimal_daily_stage2 = stage2_daily_series["Optimal Risky"]
    complete_daily_stage2 = ext.complete_portfolio_daily_returns(
        optimal_daily_stage2, complete_risky_weight, RISK_FREE_RATE
    )
    stage2_daily_series["Complete Portfolio"] = complete_daily_stage2
    c_ret = complete_daily_stage2.mean() * core.PERIODS_PER_YEAR
    c_std = complete_daily_stage2.std() * np.sqrt(core.PERIODS_PER_YEAR)
    c_sharpe = (c_ret - RISK_FREE_RATE) / c_std if c_std > 0 else np.nan
    bang17_rows.append({
        "Danh mục": "Complete Portfolio", "Sharpe": c_sharpe,
        "CV": ext.cv_ratio(c_ret, c_std), "Return": c_ret, "Std": c_std,
    })

    bang17 = pd.DataFrame(bang17_rows)
    save_table(bang17, "bang17_kiem_tra_hieu_qua_danh_muc")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(bang17))
    ax.bar(x - 0.2, bang17["Sharpe"], width=0.4, label="Sharpe")
    ax.bar(x + 0.2, bang17["CV"], width=0.4, label="CV")
    ax.set_xticks(x)
    ax.set_xticklabels(bang17["Danh mục"], rotation=20, ha="right")
    ax.set_title("Chỉ số Sharpe và CV của các danh mục (giai đoạn 2)")
    ax.legend()
    save_fig(fig, "bieudo09_sharpe_cv")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.2, bang17["Return"] * 100, width=0.4, label="Return (%)")
    ax.bar(x + 0.2, bang17["Std"] * 100, width=0.4, label="Std (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(bang17["Danh mục"], rotation=20, ha="right")
    ax.set_title("TSSL và độ lệch chuẩn của các danh mục (giai đoạn 2)")
    ax.legend()
    save_fig(fig, "bieudo10_return_std")

    print("\nBIỂU ĐỒ 12, BẢNG 18: Complete Portfolio vs VNINDEX, giai đoạn 2")
    complete_wealth = (1 + complete_daily_stage2).cumprod() * 100
    bench_wealth = (1 + bench_stage2).cumprod() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(complete_wealth.index, complete_wealth.values, label="Complete Portfolio")
    ax.plot(bench_wealth.index, bench_wealth.reindex(complete_wealth.index).values, label=BENCHMARK)
    ax.set_title("Diễn biến danh mục Complete so với VNINDEX (giai đoạn 2)")
    ax.set_ylabel("Giá trị (100 = đầu giai đoạn)")
    ax.legend()
    save_fig(fig, "bieudo12_complete_vs_vnindex")

    bang18_rows = []
    for name, series in stage2_daily_series.items():
        pnl = ext.simulate_pnl(series, INVESTMENT_AMOUNT)
        bang18_rows.append({"Danh mục": name, **pnl})
    bench_pnl = ext.simulate_pnl(bench_stage2, INVESTMENT_AMOUNT)
    bang18_rows.append({"Danh mục": BENCHMARK, **bench_pnl})
    bang18 = pd.DataFrame(bang18_rows)
    save_table(bang18, "bang18_lai_lo_gia_dinh")

    print("\nĐối chiếu benchmark_comparison() (giai đoạn 2)")
    # Complete Portfolio có 1 chân tài sản phi rủi ro nên không đưa được
    # thẳng vào benchmark_comparison() (hàm này giả định w áp lên đúng
    # returns.columns của cổ phiếu). Chạy benchmark_comparison() riêng
    # cho 4 danh mục thuần cổ phiếu để tái sử dụng đúng hàm gốc.
    bm_table, bm_bench_row, _, _ = core.benchmark_comparison(
        portfolio_defs, stage2_returns, bench_stage2, RISK_FREE_RATE
    )
    save_table(pd.concat([bm_table, bm_bench_row], ignore_index=True), "bang_benchmark_comparison_giai_doan_2")

    # ============================================================
    # Ghi lại giả định cấu hình
    # ============================================================
    with open(os.path.join(OUTPUT_DIR, "assumptions.json"), "w", encoding="utf-8") as f:
        json.dump(ASSUMPTIONS, f, ensure_ascii=False, indent=2)

    print("\nHOÀN THÀNH. Toàn bộ bảng/biểu đồ đã lưu vào thư mục output/.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, "BLOCKED_OR_ERROR.md"), "w", encoding="utf-8") as f:
            f.write("# Pipeline dừng do lỗi lấy dữ liệu hoặc lỗi thực thi\n\n")
            f.write(f"Lỗi: {e}\n\n")
            f.write("```\n")
            f.write(traceback.format_exc())
            f.write("```\n")
        print(f"\nLỖI: {e}")
        print("Xem output/BLOCKED_OR_ERROR.md để biết chi tiết.")
        sys.exit(1)
