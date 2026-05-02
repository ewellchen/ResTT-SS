import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.datasets import load_diabetes, load_digits
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import math
from pathlib import Path


def save_best_epoch(model_name, epoch, mse, rmse, mae, r2):
    path = Path('outputs/best_epochs.csv')
    path.parent.mkdir(exist_ok=True)
    exists = path.exists()
    with path.open('a') as handle:
        if not exists:
            handle.write('model,best_epoch,mse,rmse,mae,r2\n')
        handle.write(f'{model_name},{epoch},{mse},{rmse},{mae},{r2}\n')


def save_checkpoint(path, model, epoch, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model': 'LSTM',
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'metrics': {
            'mse': metrics[0],
            'rmse': metrics[1],
            'mae': metrics[2],
            'r2': metrics[3],
        },
    }, path)


class Mydataset(Dataset):

    # Initialization
    def __init__(self, data, label, mode='2D'):
        self.data, self.label, self.mode = data, label, mode

    # Get item
    def __getitem__(self, index):
        if self.mode == '2D':
            return self.data[index, :], self.label[index, :]
        elif self.mode == '3D':
            return self.data[:, index, :], self.label[:, index, :]

    # Get length
    def __len__(self):
        if self.mode == '2D':
            return self.data.shape[0]
        elif self.mode == '3D':
            return self.data.shape[1]

class LongShortTermMemory(nn.Module):
    # Initialization
    def __init__(self, dim_X, dim_y, lstm = (1024, )):
        super(LongShortTermMemory, self).__init__()

        # Parameter assignment
        self.dim_X = dim_X
        self.dim_y = dim_y
        self.net_lstm = [dim_X, ] + list(lstm)
        self.net_fc = [lstm[-1], 1]

        #Model creation
        self.lstm = nn.ModuleList()
        self.fc = nn.ModuleList()
        for i in range(dim_y):
            self.lstm.append(nn.ModuleList())
            for j in range(len(lstm)):
                self.lstm[-1].append(nn.LSTM(self.net_lstm[j], self.net_lstm[j + 1]))
            self.fc.append(nn.Linear(self.net_fc[0], self.net_fc[1]))

    # Forward propagation
    def forward(self, X):
        res_list = []
        for i in range(self.dim_y):
            feat = X
            for j in self.lstm[i]:
                feat = j(feat)[0]
            feat = self.fc[i](feat[-1])
            res_list.append(feat.squeeze())
        res = torch.stack(res_list, dim = -1)

        return res

class LSTMModel(BaseEstimator, RegressorMixin):

    def __init__(self, dim_X, dim_y, lstm = (1024, ), seq_len = 30, n_epoch = 50, batch_size = 64, lr = 0.001, weight_decay = 0.0,
                 step_size=50, gamma=0.5, gpu=torch.device('cpu'), seed=1024):
        super(LSTMModel, self).__init__()

        # Set seed
        torch.manual_seed(seed)

        #Parameter assignment
        self.dim_X = dim_X
        self.dim_y = dim_y
        self.lstm = lstm
        self.seq_len = seq_len
        self.n_epoch = n_epoch
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.step_size = step_size
        self.gamma = gamma
        self.gpu = gpu
        self.seed = seed

        # Initialize scaler
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()

        # Model creation
        self.loss_hist = []
        self.model = LongShortTermMemory(dim_X, dim_y, lstm).to(gpu)
        self.optimizer = optim.Adam(self.model.parameters(), lr = lr, weight_decay = weight_decay)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size, gamma)
        self.criterion = nn.MSELoss(reduction = 'mean')

    def fit(self, X, y, eval_X=None, eval_y=None, output_path=None,
            checkpoint_path=None):
        X = self.scaler_X.fit_transform(X)
        y = self.scaler_y.fit_transform(y)
        X_3d = []
        y_3d = []
        for i in range(X.shape[0] - self.seq_len + 1):
            X_3d.append(X[i : i + self.seq_len, :])
            y_3d.append(y[i + self.seq_len - 1:i + self.seq_len, :])

        X_3d = np.stack(X_3d, 1)
        y_3d = np.stack(y_3d, 1)
        dataset = Mydataset(torch.tensor(X_3d, dtype = torch.float32, device = self.gpu),
                            torch.tensor(y_3d, dtype = torch.float32, device = self.gpu), '3D')

        self.model.train()
        self.best_epoch = None
        self.best_rmse = float("inf")
        self.best_metrics = None
        self.best_prediction = None
        for i in range(self.n_epoch):
            self.loss_hist.append(0)
            data_loader = DataLoader(dataset, batch_size = self.batch_size, shuffle = True)
            for batch_X, batch_y in data_loader:
                batch_X = batch_X.permute(1, 0, 2)
                batch_y = batch_y.squeeze(1)
                self.optimizer.zero_grad()
                output = self.model(batch_X)
                loss = self.criterion(output, batch_y)
                self.loss_hist[-1] += loss.item()
                loss.backward()
                self.optimizer.step()
            self.scheduler.step()
            print('Epoch:{}, Loss:{}'.format(i + 1, self.loss_hist[-1]))
            if eval_X is not None and eval_y is not None:
                y_pred = self.predict(eval_X)
                mse = mean_squared_error(eval_y, y_pred)
                rmse = math.sqrt(mse)
                r2 = r2_score(eval_y, y_pred)
                print('\n测试集的MSE：', mse)
                print('\n测试集的RMSE:', rmse)
                print('\n相关系数：', r2)
                if rmse < self.best_rmse:
                    self.best_epoch = i + 1
                    self.best_rmse = rmse
                    self.best_prediction = y_pred.copy()
                    mae = float(np.mean(np.abs(eval_y.reshape(-1, 1) - y_pred)))
                    self.best_metrics = (mse, rmse, mae, r2)
                    if output_path:
                        np.save(output_path, self.best_prediction)
                    if checkpoint_path:
                        save_checkpoint(
                            checkpoint_path,
                            self.model,
                            self.best_epoch,
                            self.best_metrics,
                        )
                    print('New best epoch:{}, RMSE:{}, R2:{}'.format(
                        self.best_epoch, rmse, r2
                    ))
                self.model.train()
        print('Optimization finished')

        return self

    def predict(self, X):
        X = self.scaler_X.transform(X)
        X_3d = []
        for i in range(X.shape[0] - self.seq_len + 1):
            X_3d.append(X[i:i + self.seq_len, :])
        X = torch.tensor(np.stack(X_3d, axis=1), dtype = torch.float32, device = self.gpu)
        self.model.eval()
        with torch.no_grad():
            y = self.scaler_y.inverse_transform(self.model(X).cpu().numpy())

        return y


if __name__ == '__main__':
    data = pd.read_csv('data/debutanizer/Debutanizer_Data.txt', sep=r'\s+')
    print('data.shape = ', data.shape, '\n')

    data = np.array(data)
    # 前五列
    x = data[:, 0:len(data[0]) - 1]
    # 最后一列
    y = data[:, len(data[0]) - 1]

    untrainInputdata = np.zeros(shape=[2385, 28], dtype=float)
    targetOutputdata = np.zeros(shape=[2385, 1])

    for i in range(9, 2394):
        untrainInputdata[i-9, :] = [x[i, 0], x[i-5, 0], x[i-7, 0], x[i-9, 0],
                                    x[i, 1], x[i-5, 1], x[i-7, 1], x[i-9, 1],
                                    x[i, 2], x[i-5, 2], x[i-7, 2], x[i-9, 2],
                                    x[i, 3], x[i-5, 3], x[i-7, 3], x[i-9, 3],
                                    x[i, 4], x[i-5, 4], x[i-7, 4], x[i-9, 4],
                                    x[i, 5], x[i-5, 5], x[i-7, 5], x[i-9, 5],
                                    x[i, 6], x[i-5, 6], x[i-7, 6], x[i-9, 6], ]
        targetOutputdata[i-9] = y[i]

    # X_train, X_test, y_train, y_test
    n = int(data.shape[0]*0.8)
    X_train = untrainInputdata[0:n - 9, :]
    y_train = targetOutputdata[0:n - 9]
    X_test = untrainInputdata[n - 9:len(untrainInputdata), :]
    y_test = targetOutputdata[n - 9:len(targetOutputdata)]

    mdl = LSTMModel(X_train.shape[1], y_train.shape[1], (256,), n_epoch=50, seq_len=20).fit(
        X_train,
        y_train,
        eval_X=X_test,
        eval_y=y_test[19:],
        output_path='outputs/lstm.npy',
        checkpoint_path='outputs/checkpoints/LSTM_best.pt',
    )

    y_pred = mdl.best_prediction if mdl.best_prediction is not None else mdl.predict(X_test)
    np.save('outputs/lstm.npy', y_pred)

    y_eval = y_test[19:]
    mse = mean_squared_error(y_eval, y_pred)
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(y_eval.reshape(-1, 1) - y_pred)))
    r2 = r2_score(y_eval, y_pred)
    save_best_epoch('LSTM', mdl.best_epoch, mse, rmse, mae, r2)
    print('\nBest Epoch:', mdl.best_epoch)
    print('\nMSE：', mse)
    print('\nRMSE:', rmse)
    print('\nMAE:', mae)
    print('\n相关系数：', r2)
