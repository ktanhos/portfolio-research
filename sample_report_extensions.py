"""
Bổ sung tối thiểu cho việc tái tạo bài báo cáo mẫu.

Các hàm ở đây KHÔNG thay thế, KHÔNG sửa đổi bất kỳ hàm nào trong
portfolio_engine_core.py. Chúng chỉ lấp đúng những phần bài báo cáo mẫu
cần mà engine hiện có chưa cung cấp sẵn:

    - Ma trận correlation đầy đủ giữa các cổ phiếu (engine hiện chỉ có
      correlation của từng mã với benchmark).
    - CV Ratio (Return/Risk, không trừ lãi suất phi rủi ro).
    - Complete Portfolio với nhiều mức hệ số ngại rủi ro A.
    - Đường phân bổ vốn (Capital Allocation Line).
    - Đường cong hữu dụng (Indifference Curve).
    - Mô phỏng lãi/lỗ theo một số vốn đầu tư giả định.

Mọi hàm đều nhận dữ liệu đã tính sẵn từ portfolio_engine_core
(returns, risk-free rate, kết quả optimize_portfolios...) làm tham số,
không tự lấy dữ liệu, không hard code kết quả.
"""

import numpy as np
import pandas as pd


def correlation_matrix(returns):
    """Ma trận hệ số tương quan N x N giữa các cổ phiếu (Bảng 8)."""
    return returns.corr()


def cv_ratio(annual_return, annual_volatility):
    """
    Coefficient of Variation Ratio = Return / Risk.
    Khác Sharpe ở chỗ không trừ lãi suất phi rủi ro.
    """
    if annual_volatility == 0 or pd.isna(annual_volatility):
        return np.nan
    return annual_return / annual_volatility


def complete_portfolio_for_aversions(
    orp_return,
    orp_volatility,
    risk_free_rate,
    aversions=(3, 4, 5),
):
    """
    Tính Complete Portfolio (kết hợp ORP với tài sản phi rủi ro) tại
    nhiều mức hệ số ngại rủi ro A (Bảng 15).

    y* = (E(rORP) - Rf) / (A * sigma_ORP^2)   [core dùng đúng công thức
    này cho 1 giá trị A ở optimize_portfolios(); ở đây lặp lại cho
    nhiều A để tái tạo Bảng 15 của bài mẫu]

    U = E(rc) - 0.5 * A * sigma_c^2

    Không cho vay ký quỹ / bán khống tài sản phi rủi ro (short Rf):
    y bị giới hạn trong [0, 1], giống ràng buộc của optimize_portfolios.
    """
    rows = []
    for a in aversions:
        theoretical_y = (orp_return - risk_free_rate) / (
            a * orp_volatility ** 2
        )
        y = float(np.clip(theoretical_y, 0.0, 1.0))

        complete_return = y * orp_return + (1 - y) * risk_free_rate
        complete_vol = y * orp_volatility
        utility = complete_return - 0.5 * a * complete_vol ** 2

        rows.append({
            "Risk Aversion (A)": a,
            "Theoretical y*": theoretical_y,
            "Risky Weight (y)": y,
            "Risk Free Weight (1-y)": 1 - y,
            "Complete Return": complete_return,
            "Complete Volatility": complete_vol,
            "Utility (U)": utility,
        })

    table = pd.DataFrame(rows)
    selected = table.loc[table["Utility (U)"].idxmax()]
    return table, selected


def capital_allocation_line(orp_return, orp_volatility, risk_free_rate, sigma_max, points=50):
    """
    Đường phân bổ vốn (CAL): E(rp) = Rf + Sharpe_ORP * sigma_p.
    Trả về DataFrame (Volatility, Return) để vẽ Biểu đồ 6.
    """
    sharpe_orp = (orp_return - risk_free_rate) / orp_volatility
    sigma = np.linspace(0, sigma_max, points)
    er = risk_free_rate + sharpe_orp * sigma
    return pd.DataFrame({"Volatility": sigma, "Return": er}), sharpe_orp


def indifference_curve(utility, risk_aversion, sigma_max, points=50):
    """
    Đường cong hữu dụng tại 1 mức U và A cố định:
    U = E(r) - 0.5*A*sigma^2  =>  E(r) = U + 0.5*A*sigma^2.
    Trả về DataFrame (Volatility, Return) để vẽ Biểu đồ 7.
    """
    sigma = np.linspace(0, sigma_max, points)
    er = utility + 0.5 * risk_aversion * sigma ** 2
    return pd.DataFrame({"Volatility": sigma, "Return": er})


def simulate_pnl(daily_returns, capital):
    """
    Mô phỏng lãi/lỗ giả định khi đầu tư `capital` VND theo một chuỗi
    lợi suất ngày (Bảng 18). Không giả định lãi suất kép khác thực tế:
    dùng đúng chuỗi lợi suất ngày đã tính (calculate_returns) nhân dồn.
    """
    growth = (1 + daily_returns).cumprod()
    final_value = capital * growth.iloc[-1]
    profit = final_value - capital
    return {
        "Capital": capital,
        "Final Value": final_value,
        "Profit": profit,
        "Return %": growth.iloc[-1] - 1,
    }


def portfolio_daily_returns(returns, weights):
    """Chuỗi lợi suất ngày của một danh mục theo tỷ trọng weights."""
    w = np.asarray(weights, dtype=float)
    return returns.mul(w, axis=1).sum(axis=1)


def complete_portfolio_daily_returns(optimal_daily_returns, risky_weight, risk_free_rate):
    """
    Chuỗi lợi suất ngày của Complete Portfolio = y * (lợi suất ORP ngày)
    + (1-y) * (lãi suất phi rủi ro quy đổi ngày), dùng để vẽ Biểu đồ 12
    và mô phỏng P&L (Bảng 18) trong giai đoạn kiểm định.
    """
    daily_rf = (1 + risk_free_rate) ** (1 / 252) - 1
    return risky_weight * optimal_daily_returns + (1 - risky_weight) * daily_rf


def split_two_stages(df, test_days):
    """
    Chia một DataFrame/Series có index ngày thành:
      - stage1: giai đoạn xây dựng danh mục (phần còn lại, dài hơn)
      - stage2: giai đoạn kiểm định ngoài mẫu (test_days ngày lịch cuối)

    Điểm chia được xác định từ chính dữ liệu thực tế đã lấy được
    (ngày cuối cùng có dữ liệu - test_days), không phải ngày cố định
    của bài mẫu.
    """
    last_date = df.index.max()
    split_date = last_date - pd.Timedelta(days=test_days)
    stage1 = df[df.index <= split_date]
    stage2 = df[df.index > split_date]
    return stage1, stage2, split_date
