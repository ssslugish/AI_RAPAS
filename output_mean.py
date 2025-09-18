import numpy as np

def is_leap_year(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)

def day_of_year(date_str):
    date_part = date_str[:8]
    year = int(date_part[:4])
    month = int(date_part[4:6])
    day = int(date_part[6:8])

    # 各月份天数（非闰年）
    month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if is_leap_year(year):
        month_days[1] = 29  # 闰年2月29天

    # 计算天数：累加前几个月的天数，加上当前月的天数
    return sum(month_days[:month-1]) + day

def tflag_num(num_date):
    # 定义参数
    base_date = day_of_year(num_date)+2025000  # 基础日期编码
    tstep = 1       # 2023032 的块数（第二列从 0 到 230000，步长 10000）
    var = 3       # 每个块的行数

    # 生成日期数组
    dates = np.concatenate([
        np.full(tstep, base_date, dtype=int),  # 前 24 个块为 2023032
        np.array([base_date + 1], dtype=int)         # 最后一个块为 2023033
    ])

    # 生成第二列数值数组
    values = np.concatenate([
        np.arange(0, 0, 10000, dtype=int),  # 0, 10000, ..., 230000（共24个）
        np.array([100000], dtype=int)                 # 最后一个块为 0
    ])
    
    # 构建三维数组
    tflag = np.array([
        np.full((var, 2), [date, value], dtype=int)
        for date, value in zip(dates, values)
    ])

    return tflag