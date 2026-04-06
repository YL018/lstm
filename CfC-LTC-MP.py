import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_map = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.recurrent_map = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.init_weights()

    def init_weights(self):
        for w in self.input_map.parameters():
            if w.dim() == 1:
                torch.nn.init.uniform_(w, -0.1, 0.1)
            else:
                torch.nn.init.xavier_uniform_(w)
        for w in self.recurrent_map.parameters():
            if w.dim() == 1:
                torch.nn.init.uniform_(w, -0.1, 0.1)
            else:
                torch.nn.init.orthogonal_(w)

    def forward(self, inputs, states):
        output_state, cell_state = states
        z = self.input_map(inputs) + self.recurrent_map(output_state)
        i, ig, fg, og = z.chunk(4, 1)
        input_activation = self.tanh(i)
        input_gate = self.sigmoid(ig)
        forget_gate = self.sigmoid(fg + 1.0)
        output_gate = self.sigmoid(og)
        new_cell = cell_state * forget_gate + input_activation * input_gate
        output_state = self.tanh(new_cell) * output_gate
        return output_state, new_cell


class LeCun(nn.Module):
    def __init__(self):
        super(LeCun, self).__init__()
        self.tanh = nn.Tanh()

    def forward(self, x):
        return 1.7159 * self.tanh(0.666 * x)


class CfcCell(nn.Module):
    def __init__(self, in_features, hidden_size, hparams):
        super(CfcCell, self).__init__()
        self.in_features = in_features
        self.hidden_size = hidden_size
        self.hparams = hparams
        self._no_gate = hparams.get("no_gate", False)
        self._minimal = hparams.get("minimal", False)

        if self.hparams["backbone_activation"] == "silu":
            backbone_activation = nn.SiLU
        elif self.hparams["backbone_activation"] == "relu":
            backbone_activation = nn.ReLU
        elif self.hparams["backbone_activation"] == "tanh":
            backbone_activation = nn.Tanh
        elif self.hparams["backbone_activation"] == "gelu":
            backbone_activation = nn.GELU
        elif self.hparams["backbone_activation"] == "lecun":
            backbone_activation = LeCun
        else:
            raise ValueError("Unknown activation")

        layer_list = [
            nn.Linear(in_features + hidden_size, self.hparams["backbone_units"]),
            backbone_activation(),
        ]
        for i in range(1, self.hparams["backbone_layers"]):
            layer_list.append(
                nn.Linear(self.hparams["backbone_units"], self.hparams["backbone_units"])
            )
            layer_list.append(backbone_activation())
            if "backbone_dr" in self.hparams.keys():
                layer_list.append(torch.nn.Dropout(self.hparams["backbone_dr"]))
        self.backbone = nn.Sequential(*layer_list)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.ff1 = nn.Linear(self.hparams["backbone_units"], hidden_size)

        if self._minimal:
            self.w_tau = torch.nn.Parameter(
                data=torch.zeros(1, self.hidden_size), requires_grad=True
            )
            self.A = torch.nn.Parameter(
                data=torch.ones(1, self.hidden_size), requires_grad=True
            )
        else:
            self.ff2 = nn.Linear(self.hparams["backbone_units"], hidden_size)
            self.time_a = nn.Linear(self.hparams["backbone_units"], hidden_size)
            self.time_b = nn.Linear(self.hparams["backbone_units"], hidden_size)
        self.init_weights()

    def init_weights(self):
        init_gain = self.hparams.get("init")
        if init_gain is not None:
            for w in self.parameters():
                if w.dim() == 2:
                    torch.nn.init.xavier_uniform_(w, gain=init_gain)

    def forward(self, input, hx, ts):
        batch_size = input.size(0)
        ts = ts.view(batch_size, 1)
        x = torch.cat([input, hx], 1)
        x = self.backbone(x)

        if self._minimal:
            ff1 = self.ff1(x)
            new_hidden = (
                    -self.A
                    * torch.exp(-ts * (torch.abs(self.w_tau) + torch.abs(ff1)))
                    * ff1
                    + self.A
            )
        else:
            ff1 = self.tanh(self.ff1(x))
            ff2 = self.tanh(self.ff2(x))
            t_a = self.time_a(x)
            t_b = self.time_b(x)
            t_interp = self.sigmoid(t_a * ts + t_b)
            if self._no_gate:
                new_hidden = ff1 + t_interp * ff2
            else:
                new_hidden = ff1 * (1.0 - t_interp) + t_interp * ff2
        return new_hidden


class Cfc(nn.Module):
    def __init__(
            self,
            in_features,
            hidden_size,
            out_feature,
            hparams,
            return_sequences=False,
            use_mixed=False,
    ):
        super(Cfc, self).__init__()
        self.in_features = in_features
        self.hidden_size = hidden_size
        self.out_feature = out_feature
        self.return_sequences = return_sequences
        self.rnn_cell = CfcCell(in_features, hidden_size, hparams)
        self.use_mixed = use_mixed
        if self.use_mixed:
            self.lstm = LSTMCell(in_features, hidden_size)
        self.fc = nn.Linear(self.hidden_size, self.out_feature)

    def forward(self, x, timespans=None, mask=None):
        device = x.device
        batch_size = x.size(0)
        seq_len = x.size(1)
        h_state = torch.zeros((batch_size, self.hidden_size), device=device)
        if self.use_mixed:
            c_state = torch.zeros((batch_size, self.hidden_size), device=device)

        output_sequence = []
        if mask is not None:
            forwarded_output = torch.zeros((batch_size, self.out_feature), device=device)

        for t in range(seq_len):
            inputs = x[:, t]
            ts = torch.ones(batch_size, device=device)

            if self.use_mixed:
                h_state, c_state = self.lstm(inputs, (h_state, c_state))
            h_state = self.rnn_cell.forward(inputs, h_state, ts)

            if self.return_sequences:
                output_sequence.append(self.fc(h_state))

        if self.return_sequences:
            readout = torch.stack(output_sequence, dim=1)
        else:
            readout = self.fc(h_state)
        return readout


class MultiHeadAttention(nn.Module):
    def __init__(self, feature_dim, num_heads=8, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads

        if feature_dim % num_heads != 0:
            self.embed_dim = ((feature_dim + num_heads - 1) // num_heads) * num_heads
            self.input_proj = nn.Linear(feature_dim, self.embed_dim)
            self.output_proj = nn.Linear(self.embed_dim, feature_dim)
        else:
            self.embed_dim = feature_dim
            self.input_proj = nn.Identity()
            self.output_proj = nn.Identity()

        self.attention = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

    def forward(self, x):
        x_proj = self.input_proj(x)
        attn_output, attn_weights = self.attention(x_proj, x_proj, x_proj)
        output = self.output_proj(attn_output)
        return output


class LiquidCfCPredictor(nn.Module):
    def __init__(self, input_dim, output_dim, seq_len, pred_len,
                 hidden_dim=64, num_heads=8, use_mixed=True):
        super(LiquidCfCPredictor, self).__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim

        self.multihead_attn = MultiHeadAttention(input_dim, num_heads)

        hparams = {
            "backbone_units": 64,
            "backbone_layers": 2,
            "backbone_activation": "lecun",
            "backbone_dr": 0.1,
            "weight_decay": 1e-4,
            "init": 0.5,
            "no_gate": False,
            "minimal": False
        }

        self.cfc = Cfc(
            in_features=input_dim,
            hidden_size=hidden_dim,
            out_feature=hidden_dim,
            hparams=hparams,
            return_sequences=True,
            use_mixed=use_mixed
        )

        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim * seq_len, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, pred_len)
        )

    def forward(self, x):
        attn_out = self.multihead_attn(x)
        cfc_out = self.cfc(attn_out)
        flattened = cfc_out.reshape(cfc_out.shape[0], -1)
        prediction = self.output_layer(flattened)
        return prediction


class CfCDataLoader:
    def __init__(self, seq_len=24, pred_len=1):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.scaler_x = MinMaxScaler(feature_range=(0, 1))
        self.scaler_y = MinMaxScaler(feature_range=(0, 1))

    def load_data(self, file_path):
        xls = pd.ExcelFile(file_path)
        df1 = pd.read_excel(xls, 'Sheet1')
        data = pd.concat([df1], ignore_index=True)

        # df2 = pd.read_excel(xls, 'Sheet2')
        # data = pd.concat([df1, df2], ignore_index=True)

        feature_columns = ['flow velocity(m/s)', 'water depth(m)', 'volumetric flux(m3/s)', 'SSC(mg/L)', 'chlorophyll a(mg/L)',
                           'rainfall(mm)', 'MP concentration(μg/m3)']
        target_column = 'MP concentration(μg/m3)'

        data[feature_columns] = data[feature_columns].fillna(method='ffill')
        return data, feature_columns, target_column

    def create_dataset(self, data, features_columns, target_column):
        X, y = [], []
        features = data[features_columns].values
        target = data[target_column].values

        features_scaled = self.scaler_x.fit_transform(features)
        target_scaled = self.scaler_y.fit_transform(target.reshape(-1, 1)).flatten()

        for i in range(len(features) - self.seq_len - self.pred_len + 1):
            X.append(features_scaled[i: i + self.seq_len])
            y.append(target_scaled[i + self.seq_len: i + self.seq_len + self.pred_len])

        return np.array(X), np.array(y)

    def split_data(self, X, y, test_size=240):
        X_train = X[:-test_size]
        y_train = y[:-test_size]
        X_test = X[-test_size:]
        y_test = y[-test_size:]

        return (torch.FloatTensor(X_train), torch.FloatTensor(y_train),
                torch.FloatTensor(X_test), torch.FloatTensor(y_test))


def train_cfc_model(model, train_loader, val_loader, epochs=150, lr=0.001):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience = 25
    counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                val_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            counter = 0
            torch.save(model.state_dict(), '../cfc_best_model.pth')
        else:
            counter += 1

        if counter >= patience:
            break

    model.load_state_dict(torch.load('../cfc_best_model.pth'))
    return train_losses, val_losses


def evaluate_and_plot(model, X_train, y_train, X_test, y_test, scaler_y):
    model.eval()
    with torch.no_grad():
        train_pred = model(X_train)
        test_pred = model(X_test)

        train_pred_orig = scaler_y.inverse_transform(train_pred.numpy())
        train_true_orig = scaler_y.inverse_transform(y_train.numpy())
        test_pred_orig = scaler_y.inverse_transform(test_pred.numpy())
        test_true_orig = scaler_y.inverse_transform(y_test.numpy())

        train_r2 = r2_score(train_true_orig.flatten(), train_pred_orig.flatten())
        train_rmse = np.sqrt(mean_squared_error(train_true_orig.flatten(), train_pred_orig.flatten()))
        train_mae = mean_absolute_error(train_true_orig.flatten(), train_pred_orig.flatten())

        test_r2 = r2_score(test_true_orig.flatten(), test_pred_orig.flatten())
        test_rmse = np.sqrt(mean_squared_error(test_true_orig.flatten(), test_pred_orig.flatten()))
        test_mae = mean_absolute_error(test_true_orig.flatten(), test_pred_orig.flatten())

        print("=== model evaluation results ===")
        print(f"training set - R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}")
        print(f"test set - R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")

def main():
    SEQ_LEN = 24
    PRED_LEN = 1
    BATCH_SIZE = 16
    EPOCHS = 150
    HIDDEN_DIM = 64
    NUM_HEADS = 7

    print("start training CfC-LTC")

    data_loader = CfCDataLoader(seq_len=SEQ_LEN, pred_len=PRED_LEN)

    try:
        data, feature_columns, target_column = data_loader.load_data(
            r'C:\Users\23565\Desktop\data\model table.xlsx'
        )
    except Exception as e:
        print(f"data loading error: {e}")
        return

    X, y = data_loader.create_dataset(data, feature_columns, target_column)

    if len(X) <= 240:
        print("the quantity is insufficient for classification")
        return

    X_train, y_train, X_test, y_test = data_loader.split_data(X, y, test_size=240)

    train_loader = DataLoader(TensorDataset(X_train, y_train),
                              batch_size=min(BATCH_SIZE, len(X_train)), shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test),
                             batch_size=min(BATCH_SIZE, len(X_test)), shuffle=False)

    input_dim = len(feature_columns)

    model = LiquidCfCPredictor(
        input_dim=input_dim,
        output_dim=PRED_LEN,
        seq_len=SEQ_LEN,
        pred_len=PRED_LEN,
        hidden_dim=HIDDEN_DIM,
        num_heads=NUM_HEADS,
        use_mixed=True
    )

    train_losses, val_losses = train_cfc_model(model, train_loader, test_loader, epochs=EPOCHS)

    evaluate_and_plot(model, X_train, y_train, X_test, y_test, data_loader.scaler_y)

    print(f"\ntrain completed！")

if __name__ == "__main__":
    main()