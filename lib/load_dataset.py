import os
import numpy as np
import pandas as pd

def load_st_dataset(dataset):
    #output B, N, D
    if dataset == 'PEMSD3':
        data_path = os.path.join('./data/PeMS03/PEMS03.npz')
        data = np.load(data_path)['data'][:, :, 0]  #onley the first dimension, traffic flow data
    elif dataset == 'PEMSD4':
        data_path = os.path.join('./data/PEMS04/PEMS04.npz')
        data = np.load(data_path)['data'][:, :, 0]  #onley the first dimension, traffic flow data
    elif dataset == 'PEMSD7':
        data_path = os.path.join('./data/PeMS07/PEMS07.npz')
        data = np.load(data_path)['data'][:, :, 0]  #onley the first dimension, traffic flow data
    elif dataset == 'PEMSD8':
        data_path = os.path.join('./data/PEMS08/PEMS08.npz')
        data = np.load(data_path)['data'][:, :, 0]  #onley the first dimension, traffic flow data
    elif dataset == 'PEMSD7(L)':
        data_path = os.path.join('./data/PEMSD7L/PEMSD7L.npz')
        data = np.load(data_path)['data'][:, :, 0]  #onley the first dimension, traffic flow data
    elif dataset == 'PEMSD7(M)':
        data_path = os.path.join('./data/PEMSD7M/PEMSD7M.npz')
        data = np.load(data_path)['data'][:, :, 0]
        # data = np.array(pd.read_csv(data_path,header=None))  #onley the first dimension, traffic flow data
    elif dataset == 'bike_pick':
        data_path = os.path.join('./data/bike_pick.npz')
        data = np.load(data_path)['data'][:, :, 0]
        # data = np.array(pd.read_csv(data_path,header=None))  #onley the first dimension, traffic flow data
    elif dataset == 'bike_drop':
        data_path = os.path.join('./data/bike_drop.npz')
        data = np.load(data_path)['data'][:, :, 0]
        # data = np.array(pd.read_csv(data_path,header=None))  #onley the first dimension, traffic flow data
    elif dataset == 'METRLA':
        data_path = os.path.join('./data/METRLA.npz')
        data = np.load(data_path)['data'][:, :, 0]
    elif dataset == 'PEMSBAY':
        data_path = os.path.join('./data/PEMSBAY.npz')
        # Print all available keys
        # First, load and inspect the NPZ file
        # npz_file = np.load(data_path)
        # print("Available keys in the NPZ file:")
        # print(npz_file.files)  # or list(npz_file.keys())

        # # Check the shape and type of each array
        # for key in npz_file.files:
        #     print(f"{key}: shape={npz_file[key].shape}, dtype={npz_file[key].dtype}")
        data = np.load(data_path)['data'][:, :, 0]
    else:
        raise ValueError
    if len(data.shape) == 2:
        data = np.expand_dims(data, axis=-1)
    if len(data.shape) == 2:
        data = np.expand_dims(data, axis=-1)
        
    # --- Xử lý Linear Interpolation ---
    # 1. Coi các giá trị 0.0 là dữ liệu bị thiếu (NaN)
    data = np.where(data == 0.0, np.nan, data)
    
    # 2. Reshape về 2D để Pandas có thể xử lý (L, N*C)
    L, N, C = data.shape
    data_2d = data.reshape(L, N * C)
    df = pd.DataFrame(data_2d)
    
    # 3. Nội suy tuyến tính (linear interpolation) dọc theo trục thời gian
    df = df.interpolate(method='linear', limit_direction='both')
    
    # 4. Fill các NaN còn sót lại bằng 0.0
    df = df.fillna(0.0)
    
    # 5. Đưa dữ liệu trở lại shape gốc (L, N, C)
    data = df.values.reshape(L, N, C)

    print('Load %s Dataset shaped: ' % dataset, data.shape, data.max(), data.min(), data.mean(), np.median(data))
    return data