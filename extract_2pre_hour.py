import xarray as xr
import numpy as np
import os
from netCDF4 import Dataset
from scipy.spatial import cKDTree
import pandas as pd

st = pd.read_csv("/share/home/fengsz1/zhuanghl/AGT_UNet/station_list_202202.csv")
target_lats = st['lat']
target_lons = st['lon']


def get_station_mask(
        nc_file_path,
        target_lats=target_lats,
        target_lons=target_lons,
        lat_var='XLAT',
        lon_var='XLONG'
):
    # 读取数据
    ds = Dataset(nc_file_path, mode='r')

    # 经纬度 (假设 shape 为 (Time, Layer, ROW, COL)，只取第一个时间点 & 层)
    lats = ds.variables[lat_var][0, 7:159, 0:216]  # shape: (152, 216)
    lons = ds.variables[lon_var][0, 7:159, 0:216]  # shape: (152, 216)

    ds.close()

    H, W = lats.shape

    # 构建 KDTree 进行最近点匹配
    lat_flat = lats.flatten()
    lon_flat = lons.flatten()
    grid_points = np.column_stack((lat_flat, lon_flat))  # shape: (152*216, 2)
    tree = cKDTree(grid_points)

    target_points = np.column_stack((target_lats, target_lons))  # shape: (n, 2)
    distances, indices = tree.query(target_points)

    # 构建掩码数组
    station_mask = np.zeros((H * W,), dtype=np.float32)

    for idx in indices:
        station_mask[idx] = 1.0  # 将匹配位置置为 1

    station_mask = station_mask.reshape(H, W)  # (152, 216)
    station_mask = np.expand_dims(station_mask, axis=(0, -1))  # (1, 152, 216, 1)

    return station_mask


def stard_data(your_data):
    return (your_data - your_data.mean()) / (your_data.std())


def min_max(your_data):
    return (your_data - your_data.min()) / (your_data.max() - your_data.min())


def log1p(x):
    return np.log1p(x)

def data_extract_step1(wrf1_path, wrf2_path, emis_path, cmaq_path):
    wrf1 = xr.open_dataset(wrf1_path)
    wrf2 = xr.open_dataset(wrf2_path)
    wrf_values = xr.concat([wrf1, wrf2], dim='Time')

    LU_INDEX = wrf_values.LU_INDEX[0]
    LU_INDEX = LU_INDEX.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    lu_onehot = np.eye(24)[LU_INDEX.astype(int) - 1]

    VEGFRA = wrf_values.VEGFRA.mean(axis=0)
    VEGFRA = VEGFRA.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    VEGFRA = np.expand_dims(VEGFRA, axis=-1)

    XLONG = wrf_values.XLONG[0]
    XLONG = XLONG.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    XLONG = np.expand_dims(XLONG, axis=-1)

    XLAT = wrf_values.XLAT[0]
    XLAT = XLAT.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    XLAT = np.expand_dims(XLAT, axis=-1)

    cmaq_first_path = os.path.join(cmaq_path, '42')
    for cmaq_first_file in os.listdir(cmaq_first_path):
        if cmaq_first_file.startswith('WRFCMAQ'):
            cmaq_firstfile_path = os.path.join(cmaq_first_path, cmaq_first_file)
            cmaq_first_no2 = xr.open_dataset(cmaq_firstfile_path).NO2[-1, 0]
            cmaq_first_no2 = np.log1p(cmaq_first_no2 * 46 * 1000 / 22.4)

    station_mask = get_station_mask(wrf1_path)

    x_data = []
    for i in range(25):
        T2 = wrf_values.T2[i]
        T2 = T2.isel(south_north=slice(7, 159), west_east=slice(0, 216))

        PSFC = wrf_values.PSFC[i]
        PSFC = PSFC.isel(south_north=slice(7, 159), west_east=slice(0, 216))

        Q2 = wrf_values.Q2[i]
        Q2 = Q2.isel(south_north=slice(7, 159), west_east=slice(0, 216))

        T_c = T2 - 273.15
        e = (Q2 * PSFC) / (0.622 + 0.378 * Q2)
        e_s = 6.112 * np.exp((17.67 * T_c) / (T_c + 243.5)) * 100
        RH = (e / e_s) * 100
        RH = np.clip(RH, 0, 100)

        T2 = min_max(T2)
        PSFC = stard_data(PSFC)
        Q2 = stard_data(Q2)
        RH = min_max(RH)

        U10 = wrf_values.U10[i]
        U10 = U10.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        V10 = wrf_values.V10[i]
        V10 = V10.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        WSPD = np.sqrt(U10 ** 2 + V10 ** 2)
        WSPD = stard_data(WSPD)

        U10 = stard_data(U10)
        V10 = stard_data(V10)

        RAINC = wrf_values.RAINC[i]
        RAINC = RAINC.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        RAINC = stard_data(log1p(RAINC))

        RAINNC = wrf_values.RAINNC[i]
        RAINNC = RAINNC.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        RAINNC = stard_data(log1p(RAINNC))

        PBLH = wrf_values.PBLH[i]
        PBLH = PBLH.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        PBLH = stard_data(PBLH)

        HGT = wrf_values.HGT[i]
        HGT = HGT.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        HGT = stard_data(HGT)

        SWDOWN = wrf_values.SWDOWN[i]
        SWDOWN = SWDOWN.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        SWDOWN = stard_data(SWDOWN)

        ALBEDO = wrf_values.ALBEDO[i]
        ALBEDO = ALBEDO.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        ALBEDO = stard_data(ALBEDO)

        HFX = wrf_values.HFX[i]
        HFX = HFX.isel(south_north=slice(7, 159), west_east=slice(0, 216))
        HFX = stard_data(HFX)

        for emisday_list in os.listdir(emis_path):
            emisday_path = os.path.join(emis_path, emisday_list)
            for wrfout_file in os.listdir(emisday_path):
                if wrfout_file.startswith('emission'):
                    emisfile_path = os.path.join(emisday_path, wrfout_file)
                    emis_area = xr.open_dataset(emisfile_path).area[:, 1].mean(axis=0)

                    emis_area = np.log1p((emis_area))
                    emis_point = xr.open_dataset(emisfile_path).point[:, 1].mean(axis=0)

                    emis_point = np.log1p((emis_point))

                combined_data_1 = np.stack(
                    [T2, PSFC, Q2, RH,
                     U10, V10, WSPD,
                     RAINC, RAINNC,
                     PBLH, HGT, SWDOWN,
                     HFX, ALBEDO,cmaq_first_no2,
                     emis_area, emis_point], axis=2)

                combined_data_1 = np.concatenate([combined_data_1, XLAT, XLONG, VEGFRA, lu_onehot, station_mask[0]],
                                                 axis=-1)
                x_data.append(combined_data_1)

    # x_data = x_data[0:41]
    x_train = np.stack(x_data, axis=0)

    return x_train, station_mask


def data_assemble_step1(path):
    wrf = []
    emis = []
    cmaq = []

    wrf_path = os.path.join(path, 'wrflist')
    for wrf_file in os.listdir(wrf_path):
        if wrf_file.startswith('wrfout_'):
            wrf_file_path = os.path.join(wrf_path, wrf_file)
            wrf.append(wrf_file_path)

    emis_path = os.path.join(path, 'old_en_emis')
    emis.append(emis_path)

    cmaq_path = os.path.join(path, 'cmaq')
    cmaq.append(cmaq_path)

    j = 0
    x_dataset = []
    for i in range(len(wrf) // 2):
        x, mask= data_extract_step1(wrf[j], wrf[j + 1], emis[i], cmaq[i])
        x_dataset.append(x)
        j += 2

    x_test = np.concatenate(x_dataset[:], axis=0)

    return x_test, mask