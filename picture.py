import netCDF4 as nc
import matplotlib.pyplot as plt
import xarray as xr
import matplotlib.cm as cm
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from mpl_toolkits.basemap import Basemap
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.colors import LinearSegmentedColormap

'''
loss曲线
'''
def plot_loss(history, title="loss variance"):
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='loo')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('value')
    plt.legend()
    plt.grid(True)
    plt.savefig('/share/home/fengsz/zhuanghl/AGT_UNet', dpi=300, bbox_inches='tight')

'''
平均效果展示
'''
def plot_mean(path,y_test,y_pred):
    xlat = xr.open_dataset(path).XLAT[:,0]
    xlat = xlat.loc[{'ROW': xlat.ROW[:152], 'COL': xlat.COL[:216]}]
    xlon = xr.open_dataset(path).XLON[:,0]
    xlon = xlon.loc[{'ROW': xlon.ROW[:152], 'COL': xlon.COL[:216]}]
    
    # 创建子图布局
    fig, axes = plt.subplots(1, 3, figsize=(18,3))
    
    # 生成经纬度网格
    lon = xlon[0]
    lat = xlat[0]
    
    # 设置地图参数
    parallels = np.arange(int(lat.min()), int(lat.max())+1, 5)
    meridians = np.arange(int(lon.min()), int(lon.max())+1, 5) 
    
    vmin=min(y_test.min()/1000,y_pred.min()/1000)
    vmax=max(y_test.max()/1000,y_pred.max()/1000)
    norm = plt.Normalize(vmin,vmax)
    
    # 左边子图：原数据
    ax = axes[0]
    m = Basemap(projection='lcc',
        llcrnrlon=lon.min()+9, urcrnrlon=lon.max()+5,
        llcrnrlat=lat.min()-5, urcrnrlat=lat.max(),
        lat_0=lat.mean()-10, lon_0=lon.mean()-2,
        resolution='i', ax=ax)
    
    x, y = m(lon, lat)
    m.drawcoastlines(linewidth=0.6)
    m.drawcountries(linewidth=0.3)
    m.drawstates(linestyle=':')
    m.drawparallels(parallels, labels=[1,0,0,0], fontsize=5)  # 纬度标签显示在左侧
    m.drawmeridians(meridians, labels=[0,0,0,1], fontsize=5)
    
    # 绘制数据
    cs = m.contourf(x, y, (y_test.mean(axis=0))[:,:,0]/1000, cmap='RdBu_r',norm=norm)
    ax.set_title(f'CMAQ Mean',fontsize=10)
    
    # 右边子图：预测值
    ax_pred = axes[1]
    m_pred = Basemap(projection='lcc',
        llcrnrlon=lon.min()+9, urcrnrlon=lon.max()+5,
        llcrnrlat=lat.min()-5, urcrnrlat=lat.max(),
        lat_0=lat.mean()-10, lon_0=lon.mean()-2,
        resolution='i', ax=ax_pred)
    
    #x1, y1 = m_pred(lon, lat)
    m_pred.drawcoastlines(linewidth=0.6)
    m_pred.drawcountries(linewidth=0.3)
    m_pred.drawstates(linestyle=':')
    m_pred.drawparallels(parallels, labels=[1,0,0,0], fontsize=5)  # 纬度标签显示在左侧
    m_pred.drawmeridians(meridians, labels=[0,0,0,1], fontsize=5)
    
    # 绘制预测值
    cs_pred = m_pred.contourf(x, y, (y_pred.mean(axis=0))[:,:,0]/1000, cmap='RdBu_r',norm=norm)
    ax_pred.set_title(f'Predictions Mean',fontsize=10)
    
    
    # Bias绘图，定义颜色区间分界值（假设数据范围在 -0.032 到 0.032 之间）
    levels = np.array([
        -0.008, -0.006, -0.004, -0.002, 
        0.002, 0.004, 0.006, 0.008
    ])
    
    # 2. 定义颜色（中间0附近为白色，两侧红蓝渐变）
    colors = [
        '#2166ac', '#67a9cf', '#d1e5f0',  # 蓝色渐变
        'white',                          # 中间区域 (-0.008, 0.008)
        '#fddbc7', '#ef8a62', '#b2182b'   # 红色渐变
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N)
    
    # ------------------------------------------------------------
    # 原代码修改：应用自定义颜色映射
    # ------------------------------------------------------------
    
    ax_bias = axes[2]
    m_bias = Basemap(
        projection='lcc',
        llcrnrlon=lon.min()+9, urcrnrlon=lon.max()+5,
        llcrnrlat=lat.min()-5, urcrnrlat=lat.max(),
        lat_0=lat.mean()-10, lon_0=lon.mean()-2,
        resolution='i', ax=ax_bias
    )
    
    # 绘制地理要素（保持不变）
    m_bias.drawcoastlines(linewidth=0.3)
    m_bias.drawcountries(linewidth=0.2)
    m_bias.drawstates(linestyle=':')
    m_bias.drawparallels(parallels, labels=[1,0,0,0], fontsize=5)
    m_bias.drawmeridians(meridians, labels=[0,0,0,1], fontsize=5)
    
    # 修改绘图部分：使用自定义 cmap 和 norm
    cs_bias = m_bias.contourf(
        x, y, (y_test[0,:,:,0]-y_pred[0,:,:,0])/1000,
        cmap=cmap,        # 使用自定义颜色映射
        norm=norm,        # 使用分界值标准化
        levels=levels,    # 显式指定分界值
        extend='both'     # 允许超出范围的颜色延伸
    )
    
    ax_bias.set_title(f'Bias', fontsize=10)
    
    # 添加colorbar（保持不变）
    cbar = plt.colorbar(cs_bias, ax=axes[2], orientation='vertical', location='right', pad=0.05)
    cbar.set_label('ppm')
    cbar = plt.colorbar(cs, ax=axes[:1], orientation='vertical', location='left', pad=0.1)
    cbar.set_label('ppm')
    
    # 调整布局并显示图形
    #plt.subplots_adjust(wspace=0)
    #plt.tight_layout()
    plt.savefig(r'C:\Users\DELL\Documents\Data\预测期的平均效果对比图', dpi=300, bbox_inches='tight')

'''
逐日效果展示
'''
def plot_days(path,days,y_test,y_pred):
    xlat = xr.open_dataset(path).XLAT[:,0]
    xlat = xlat.loc[{'ROW': xlat.ROW[:152], 'COL': xlat.COL[:216]}]
    xlon = xr.open_dataset(path).XLON[:,0]
    xlon = xlon.loc[{'ROW': xlon.ROW[:152], 'COL': xlon.COL[:216]}]
    
    # 创建子图布局
    fig, axes = plt.subplots(days, 3, figsize=(15, 3*days))
    # 生成经纬度网格
    lon = xlon[0]
    lat = xlat[0]
    
    # 设置地图参数
    parallels = np.arange(int(lat.min()), int(lat.max())+1, 5)
    meridians = np.arange(int(lon.min()), int(lon.max())+1, 5) 
    
    for i in range(days):
        #norm = plt.Normalize(vmin=vmin,vmax=vmax)
        j = i*24
        #vmin=min(y_test[j:j+23].min(),y_pred[j:j+23].min())
        #vmax=max(y_test[j:j+23].max(),y_pred[j:j+23].max())
        #norm = plt.Normalize(vmin,vmax)
        
        # 左边子图：原数据
        ax = axes[i, 0]
        m = Basemap(projection='lcc',
            llcrnrlon=lon.min()+9, urcrnrlon=lon.max()+5,
            llcrnrlat=lat.min()-5, urcrnrlat=lat.max(),
            lat_0=lat.mean()-10, lon_0=lon.mean()-2,
            resolution='i', ax=ax)
        
        x, y = m(lon, lat)
        m.drawcoastlines(linewidth=0.3)
        m.drawcountries(linewidth=0.2)
        m.drawstates(linestyle=':')
        m.drawparallels(parallels, labels=[1,0,0,0], fontsize=5)  # 纬度标签显示在左侧
        m.drawmeridians(meridians, labels=[0,0,0,1], fontsize=5)
        
        # 绘制数据
        cs = m.contourf(x, y, y_test[j:j+23,:,:,0].mean(axis=0)/1000, cmap='RdBu_r')
        ax.set_title(f'CMAQ Data 2023-01-{i+31-days+1}',fontsize=10)
        
        # 右边子图：预测值
        ax_pred = axes[i, 1]
        m_pred = Basemap(projection='lcc',
            llcrnrlon=lon.min()+9, urcrnrlon=lon.max()+5,
            llcrnrlat=lat.min()-5, urcrnrlat=lat.max(),
            lat_0=lat.mean()-10, lon_0=lon.mean()-2,
            resolution='i', ax=ax_pred)
        
        #x1, y1 = m_pred(lon, lat)
        m_pred.drawcoastlines(linewidth=0.3)
        m_pred.drawcountries(linewidth=0.2)
        m_pred.drawstates(linestyle=':')
        m_pred.drawparallels(parallels, labels=[1,0,0,0], fontsize=5)  # 纬度标签显示在左侧
        m_pred.drawmeridians(meridians, labels=[0,0,0,1], fontsize=5)
        
        # 绘制预测值
        cs_pred = m_pred.contourf(x, y, y_pred[j:j+23,:,:,0].mean(axis=0)/1000, cmap='RdBu_r')
        ax_pred.set_title(f'Predictions 2023-01-{i+31-days+1}',fontsize=10)
    
        #最右边差异
        # Bias绘图，定义颜色区间分界值（假设数据范围在 -0.032 到 0.032 之间）
        levels = np.array([
            -0.016, -0.008, -0.004, -0.002, 
            0.002, 0.004, 0.008, 0.016
        ])
        
        # 2. 定义颜色（中间0附近为白色，两侧红蓝渐变）
        colors = [
            '#2166ac', '#67a9cf', '#d1e5f0',  # 蓝色渐变
            'white',                          # 中间区域 (-0.008, 0.008)
            '#fddbc7', '#ef8a62', '#b2182b'   # 红色渐变
        ]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(levels, cmap.N)
    
        ax_bias = axes[i, 2]
        m_bias = Basemap(projection='lcc',
            llcrnrlon=lon.min()+9, urcrnrlon=lon.max()+5,
            llcrnrlat=lat.min()-5, urcrnrlat=lat.max(),
            lat_0=lat.mean()-10, lon_0=lon.mean()-2,
            resolution='i', ax=ax_bias)
        
        #x1, y1 = m_pred(lon, lat)
        m_bias.drawcoastlines(linewidth=0.3)
        m_bias.drawcountries(linewidth=0.2)
        m_bias.drawstates(linestyle=':')
        m_bias.drawparallels(parallels, labels=[1,0,0,0], fontsize=5)  # 纬度标签显示在左侧
        m_bias.drawmeridians(meridians, labels=[0,0,0,1], fontsize=5)
        
        # 绘制预测值
        cs_bias = m_bias.contourf(
            x, y, (y_test[j:j+23,:,:,0].mean(axis=0)-y_pred[j:j+23,:,:,0].mean(axis=0))/1000,
            cmap=cmap,        # 使用自定义颜色映射
            norm=norm,        # 使用分界值标准化
            levels=levels,    # 显式指定分界值
            extend='both'     # 允许超出范围的颜色延伸
        )
        #cs_bias = m_bias.contourf(x, y, (y_test[j:j+23,:,:,0].mean(axis=0)-y_pred[j:j+23,:,:,0].mean(axis=0))/100, cmap='RdBu_r')
        ax_bias.set_title(f'Bias',fontsize=10)
    
    # 添加colorbar
    for i in range(days):
        cbar = plt.colorbar(cs, ax=axes[i, 0:1], orientation='vertical', location='left', pad=0.1)
        cbar.set_label('ppm')
        cbar = plt.colorbar(cs_bias, ax=axes[i, 2], orientation='vertical', location='right', pad=0.05)
        cbar.set_label('ppm')
    
    # 调整布局并显示图形
    #plt.tight_layout()
    #plt.subplots_adjust(wspace=0.5)
    plt.savefig(r'C:\Users\DELL\Documents\Data\预测期的每日效果对比图', dpi=300, bbox_inches='tight')

'''
散点图和折线图
'''
def plot_math(y_test,y_pred,days):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error
    
    y_test_flat = (y_test).reshape(-1)
    y_pred_flat = (y_pred).reshape(-1)
    
    # 计算相关系数
    correlation = np.corrcoef(y_test_flat, y_pred_flat)[0, 1]
    
    # 计算 MAE
    mae = mean_absolute_error(y_test_flat, y_pred_flat)/1000
    
    # 拟合相关性直线
    # 将数据 reshape 为 (n_samples, 1) 的格式，以适应线性回归模型
    X = y_test_flat.reshape(-1, 1)
    y = y_pred_flat.reshape(-1, 1)
    
    # 创建并拟合线性回归模型
    model = LinearRegression()
    model.fit(X, y)
    
    # 预测值
    y_pred_line = model.predict(X)
    
    #折线图
    y_test_mean=[]
    y_pred_mean=[]
    for j in range(days):
        k=j*24
        y_test_mean.append(np.mean(y_test[k:k+23]/100, axis=(0, 1, 2, 3)))
        y_pred_mean.append(np.mean(y_pred[k:k+23]/100, axis=(0, 1, 2, 3)))

    # 创建散点图
    fig, axes = plt.subplots(1, 2, figsize=(12,6))
    ax1=axes[0]
    ax2=axes[1]
    
    ax1.scatter(y_test_flat, y_pred_flat, c=y_pred_flat, cmap='viridis', s=8, alpha=0.5,label='Data points')
    ax1.axline((0, 0), slope=1, color='black', linewidth=1)
    ax1.plot(X, y_pred_line, color='purple', linestyle=':', label='Fit Line', alpha=0.7, linewidth=1)
    ax1.set_xlabel('CMAQ Values', fontsize=12)
    ax1.set_ylabel('Predictions', fontsize=12)
    ax1.set_title(f'Scatter Plot (R: {correlation:.3f} && MAE: {mae:.6f})', fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()
    ax1.set_xlim(0, 13)
    ax1.set_ylim(0, 13)
    
    # 绘制 y_test 的折线图
    x = ["23-01-25","23-01-26","23-01-27","23-01-28","23-01-29","23-01-30","23-01-31"]
    ax2.plot(x, y_test_mean, label='CMAQ Values', color='black', marker='o', markerfacecolor='black', markersize=14, linewidth=1)
    ax2.plot(x, y_pred_mean, label='Predicted Values', color='purple', marker='s', markerfacecolor='purple', markersize=14, linewidth=1)
    ax2.set_title('Times Sequence', fontsize=10)
    ax2.set_xlabel('Time Steps', fontsize=12)
    ax2.set_ylabel('Values', fontsize=12)
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(r'C:\Users\DELL\Documents\Data\预测期的平均效果评估图', dpi=300, bbox_inches='tight')