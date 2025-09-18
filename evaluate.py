'''
特征筛选两步法的第一步，VIF模块
'''
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
#import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score

def calculate_vif(data):
    n_samples, grid1, grid2, n_features = data.shape
    data_reshaped = data.reshape(n_samples * grid1 * grid2, n_features)
    
    # 为计算VIF添加常数项
    data_with_const = add_constant(data_reshaped)
    
    # 初始化VIF值数组
    vif_values = np.zeros(n_features)
    
    # 计算每个特征的VIF
    for i in range(n_features):
        vif_values[i] = variance_inflation_factor(data_with_const, i + 1)  # +1是因为添加了常数项
    
    return vif_values

'''
特征筛选两步法的第二步，PFI模块
'''
from sklearn.metrics import mean_squared_error
def permutation_importance(model, x_val, y_val, feature_names=None):
    
    y_pred = model.predict(x_val, verbose=0)
    baseline_mse = mean_squared_error(y_val.flatten(), y_pred.flatten())
    
    importance = []
    num_features = x_val.shape[-1]
    
    for feature_idx in range(num_features):
        # 复制数据并打乱当前特征
        x_perm = x_val.copy()
        np.random.shuffle(x_perm[:, :, :, feature_idx].reshape(-1))  # 按空间位置打乱
        
        # 评估打乱后的性能
        #with tf.device('/GPU:0'):
        y_perm_pred = model.predict(x_perm, verbose=0)
        perm_mse = mean_squared_error(y_val.flatten(), y_perm_pred.flatten())
        
        # 重要性 = 打乱后的性能下降值（MSE上升量）
        importance.append(perm_mse - baseline_mse)
        #print(f"特征 {feature_idx} 置换后MSE变化: {perm_mse - baseline_mse:.4f}")
    
    # 排序特征重要性（降序）
    sorted_indices = np.argsort(importance)[::-1]
    if feature_names:
        sorted_features = [feature_names[i] for i in sorted_indices]
    else:
        sorted_features = sorted_indices
    return list(zip(sorted_features, np.array(importance)[sorted_indices]))

'''
相关指标说明
'''

'''
十倍交叉验证
'''
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

def calculate_metrics(data1, data2):
    # 展平数组以便计算
    data1_flat = data1.flatten()
    data2_flat = data2.flatten()
    
    # 计算均值
    mean1 = np.mean(data1_flat)
    mean2 = np.mean(data2_flat)
    
    # 计算R（相关系数）
    # 使用numpy的corrcoef函数计算相关系数矩阵，然后取[0,1]位置的元素
    r = np.corrcoef(data1_flat, data2_flat)[0, 1]
    
    # 计算IOA（一致性指数）
    # 公式: 1 - sum((y - y')^2) / sum((|y' - mean(y)| + |y - mean(y)|)^2)
    numerator = np.sum((data1_flat - data2_flat) ** 2)
    denominator = np.sum((np.abs(data2_flat - mean1) + np.abs(data1_flat - mean1)) ** 2)
    ioa = 1 - (numerator / denominator) if denominator != 0 else np.nan
    
    # 计算MAE（平均绝对误差）
    mae = np.mean(np.abs(data1_flat - data2_flat))
    # 平均偏差 (MB)
    mb = np.mean(data1_flat - data2_flat)
    # 均方根误差 (RMSE)
    rmse = np.sqrt(np.mean((data1_flat - data2_flat) ** 2))
    # 平均绝对偏差百分比 (MABP)
    mabp = mae / np.mean(data1_flat) * 100  # 转换为百分比
    
    return r, ioa, mae, mb, rmse, mabp


def cross_validate_model(x, y, model, n_splits):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    all_metrics = []
    folds = list(kf.split(x))

    # 执行交叉验证
    for fold_idx, (train_index, val_index) in enumerate(folds, 1):  # 从1开始计数

        # 分割训练集和验证集
        x_train, x_val = x[train_index], x[val_index]
        y_train, y_val = y[train_index], y[val_index]

        # 训练模型
        history = model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=50,
            batch_size=2,
            verbose=0
        )

        # 在验证集上评估
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            metrics = calculate_metrics(y_val, y_pred)
            all_metrics.append(metrics)

            # 计算平均指标
            avg_metrics = np.mean(all_metrics, axis=0)
        except Exception as e:
            all_metrics.append(0)

        # 安全检查：确保不会超过10折
        if fold_idx >= n_splits:
            break

    return {
        "R": avg_metrics[0],
        "一致指数 (IOA)": avg_metrics[1],
        "平均绝对偏差 (MAE)": avg_metrics[2],
        "平均偏差 (MB)": avg_metrics[3],
        "均方根误差 (RMSE)": avg_metrics[4],
        "平均绝对偏差百分比 (MABP)": avg_metrics[5]