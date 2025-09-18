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

def data_extract(wrf1_path, wrf2_path, emis_path, cmaq_path):
    y_data = []
    mask = []
    for day_list in os.listdir(cmaq_path):
        day_path = os.path.join(cmaq_path, day_list)
        for CMAQ_file in os.listdir(day_path):
            if CMAQ_file.startswith('WRFCMAQ'):
                CMAQfile_path = os.path.join(day_path, CMAQ_file)
                cmaq_no2 = xr.open_dataset(CMAQfile_path, engine="netcdf4").NO2[:, 0].mean(axis=0)
                cmaq_no2 = cmaq_no2.loc[{'ROW': cmaq_no2.ROW[7:159], 'COL': cmaq_no2.COL[:216]}]
                y_data.append(np.log1p(cmaq_no2 * 1000 * 46 / 22.4))

    y_train = np.stack(y_data, axis=0)
    y_train = np.stack([y_train for i in range(1)], axis=-1)

    wrf1 = xr.open_dataset(wrf1_path, engine="netcdf4")
    wrf2 = xr.open_dataset(wrf2_path, engine="netcdf4")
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

    station_mask = get_station_mask(wrf1_path)
    x_data = []

    T2 = wrf_values.T2.mean(axis=0)
    T2 = T2.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    T2 = np.expand_dims(T2, axis=-1)

    PSFC = wrf_values.PSFC.mean(axis=0)
    PSFC = PSFC.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    PSFC = np.expand_dims(PSFC, axis=-1)

    Q2 = wrf_values.Q2.mean(axis=0)
    Q2 = Q2.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    Q2 = np.expand_dims(Q2, axis=-1)

    T_c = T2 - 273.15
    e = (Q2 * PSFC) / (0.622 + 0.378 * Q2)
    e_s = 6.112 * np.exp((17.67 * T_c) / (T_c + 243.5)) * 100
    RH = (e / e_s) * 100
    RH = np.clip(RH, 0, 100)

    T2 = min_max(T2)
    PSFC = stard_data(PSFC)
    Q2 = stard_data(Q2)
    RH = min_max(RH)

    U10 = wrf_values.U10.mean(axis=0)
    U10 = U10.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    U10 = np.expand_dims(U10, axis=-1)
    V10 = wrf_values.V10.mean(axis=0)
    V10 = V10.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    V10 = np.expand_dims(V10, axis=-1)
    WSPD = np.sqrt(U10 ** 2 + V10 ** 2)
    WSPD = stard_data(WSPD)

    U10 = stard_data(U10)
    V10 = stard_data(V10)

    RAINC = wrf_values.RAINC.mean(axis=0)
    RAINC = RAINC.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    RAINC = np.expand_dims(RAINC, axis=-1)
    RAINC = stard_data(log1p(RAINC))

    RAINNC = wrf_values.RAINNC.mean(axis=0)
    RAINNC = RAINNC.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    RAINNC = np.expand_dims(RAINNC, axis=-1)
    RAINNC = stard_data(log1p(RAINNC))

    PBLH = wrf_values.PBLH.mean(axis=0)
    PBLH = PBLH.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    PBLH = np.expand_dims(PBLH, axis=-1)
    PBLH = stard_data(PBLH)

    HGT = wrf_values.HGT.mean(axis=0)
    HGT = HGT.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    HGT = np.expand_dims(HGT, axis=-1)
    HGT = stard_data(HGT)

    SWDOWN = wrf_values.SWDOWN.mean(axis=0)
    SWDOWN = SWDOWN.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    SWDOWN = np.expand_dims(SWDOWN, axis=-1)
    SWDOWN = stard_data(SWDOWN)

    ALBEDO = wrf_values.ALBEDO.mean(axis=0)
    ALBEDO = ALBEDO.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    ALBEDO = np.expand_dims(ALBEDO, axis=-1)
    ALBEDO = stard_data(ALBEDO)

    HFX = wrf_values.HFX.mean(axis=0)
    HFX = HFX.isel(south_north=slice(7, 159), west_east=slice(0, 216))
    HFX = np.expand_dims(HFX, axis=-1)
    HFX = stard_data(HFX)

    cmaq_first_data = []
    cmaq_first_path = cmaq_path
    for cmaq_first_file in os.listdir(cmaq_first_path):
        day_path = os.path.join(cmaq_first_path, cmaq_first_file)
        for CMAQ_file in os.listdir(day_path):
            if CMAQ_file.startswith('WRFCMAQ'):
                cmaq_firstfile_path = os.path.join(day_path, CMAQ_file)
                cmaq_first_no2 = xr.open_dataset(cmaq_firstfile_path).NO2[0, 0]
            cmaq_first_no2 = cmaq_first_no2.loc[
                {'ROW': cmaq_first_no2.ROW[7:159], 'COL': cmaq_first_no2.COL[0:216]}]
            cmaq_first_no2 = np.log1p(cmaq_first_no2 * 46 * 1000 / 22.4)
            cmaq_first_data.append(cmaq_first_no2)

    cmaq_first = np.stack(cmaq_first_data, axis=0)

    emis_area_ensemble = []
    emis_point_ensemble = []
    for emisday_list in os.listdir(emis_path):
        emisday_path = os.path.join(emis_path, emisday_list)
        for wrfout_file in os.listdir(emisday_path):
            if wrfout_file.startswith('emission'):
                emisfile_path = os.path.join(emisday_path, wrfout_file)
                emis_area = xr.open_dataset(emisfile_path, engine="netcdf4").area[:, 1].mean(axis=0)
                emis_area = emis_area.loc[{'ROW': emis_area.ROW[7:159], 'COL': emis_area.COL[0:216]}]
                emis_area = np.log1p(emis_area)
                emis_area_ensemble.append(emis_area)

                emis_point = xr.open_dataset(emisfile_path, engine="netcdf4").point[:, 1].mean(axis=0)
                emis_point = emis_point.loc[{'ROW': emis_point.ROW[7:159], 'COL': emis_point.COL[0:216]}]
                emis_point = np.log1p(emis_point)
                emis_point_ensemble.append(emis_point)

    area_ensemble = np.stack(emis_area_ensemble, axis=0)
    point_ensemble = np.stack(emis_point_ensemble, axis=0)

    for i in range(24):
        combined_data_1 = np.stack(
            [cmaq_first[i],
             area_ensemble[i],
             point_ensemble[i]], axis=-1)

        combined_data_1 = np.concatenate([combined_data_1,
                                          T2, PSFC, Q2, RH,
                                          U10, V10, WSPD, RAINC, RAINNC,
                                          PBLH, HGT, SWDOWN, HFX, ALBEDO,
                                          XLAT, XLONG, VEGFRA, station_mask[0], lu_onehot], axis=-1)

        x_data.append(combined_data_1)

    x_train = np.stack(x_data, axis=0)

    return x_train, y_train, station_mask

def data_assemble(path, num, startdate, enddate):
    wrf = []
    emis = []
    cmaq = []
    for day_list in os.listdir(path):
        temp = int(day_list)
        if (temp >= startdate) and (temp <= enddate):
            day_path = os.path.join(path, day_list)

            wrf_path = os.path.join(day_path, 'wrflist')
            for wrf_file in os.listdir(wrf_path):
                if wrf_file.startswith('wrfout_d01'):
                    wrf_file_path = os.path.join(wrf_path, wrf_file)
                    wrf.append(wrf_file_path)

            cmaq_path = os.path.join(day_path, 'cmaq')
            cmaq.append(cmaq_path)

            emis_path = os.path.join(day_path, 'emis')
            emis.append(emis_path)

    j = 0
    x_dataset = []
    y_dataset = []
    mask_dataset = []
    for i in range(len(wrf) // 2):
        x, y, m = data_extract(wrf[j], wrf[j + 1], emis[i], cmaq[i])
        x_dataset.append(x)
        y_dataset.append(y)
        j += 2
    if num == 212:
        x_train = np.concatenate(x_dataset[:num], axis=0)
        y_train = np.concatenate(y_dataset[:num], axis=0)
        x_test = []
        y_test = []
    else:
        x_train = np.concatenate(x_dataset[:num], axis=0)
        y_train = np.concatenate(y_dataset[:num], axis=0)
        x_test = np.concatenate(x_dataset[num:], axis=0)
        y_test = np.concatenate(y_dataset[num:], axis=0)
    return x_train, y_train, m