import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class LineDataLoaderOnline(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 seasonal_patterns=None, percent=100, output_index=False, stride=1):
        self.flag = flag
        self.output_index = output_index

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]

        seq_feat = ['linked_volume_detail', 'forecast_value', 'volume_detail']
        time_feat = ['month', 'day', 'dayofweek', 'quarter', 'is_weekend']

        train_data_X = pd.read_csv(os.path.join(root_path, 'retrieval_data_X.csv'))
        train_data_y = pd.read_csv(os.path.join(root_path, 'retrieval_data_y.csv'))

        test_data_X = pd.read_csv(os.path.join(root_path, 'combined_data.csv'))
        test_data_y = pd.read_csv(os.path.join(root_path, 'combine_data_y.csv'))

        train_data = train_data_X[seq_feat].values
        train_data_label = train_data_y[seq_feat].values
        test_data = test_data_X[seq_feat].values
        test_data_label = test_data_y[seq_feat].values

        self.test = test_data
        self.val = train_data
        self.test_labels = test_data_label
        self.val_labels = train_data_label

        # 外生变量
        self.test_data_X_time_feat = test_data_X[time_feat].values
        self.test_data_y_time_feat = test_data_y[time_feat].values
        self.val_X_time_feat = train_data_X[time_feat].values
        self.val_y_time_feat = train_data_y[time_feat].values

        print("test:", self.test.shape)
        print("val:", self.val.shape)

    def __len__(self):
        """
        Number of images in the object dataset.
        """
        if self.flag == 'test':
            return self.test.shape[0] // self.seq_len
        else:
            return self.val.shape[0] // self.seq_len

    def __getitem__(self, index):

        s_begin = index * self.seq_len
        s_end = s_begin + self.seq_len
        r_begin = index * self.pred_len
        r_end = r_begin + self.pred_len
        if self.flag == 'test':
            if self.output_index:
                return self.test[s_begin:s_end, :], self.test_labels[r_begin:r_end, :], self.test_data_X_time_feat[s_begin:s_end, :], self.test_data_y_time_feat[r_begin:r_end, :], index
            return self.test[s_begin:s_end, :], self.test_labels[r_begin:r_end, :], self.test_data_X_time_feat[s_begin:s_end, :], self.test_data_y_time_feat[r_begin:r_end, :]
        else:
            # retrieval
            if self.output_index:
                return self.val[s_begin:s_end, :], self.val_labels[r_begin:r_end, :], self.val_X_time_feat[s_begin:s_end, :], self.val_y_time_feat[r_begin:r_end, :], index
            return self.val[s_begin:s_end, :], self.val_labels[r_begin:r_end, :], self.val_X_time_feat[s_begin:s_end, :], self.val_y_time_feat[r_begin:r_end, :]

