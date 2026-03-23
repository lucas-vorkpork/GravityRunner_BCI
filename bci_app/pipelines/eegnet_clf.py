"""
EEGNet-based classifier for MI-BCI.
Optional: requires PyTorch. If torch is not installed, make_eegnet_clf returns None.
"""
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None
    nn = None

# Epoch shape from Lucas preprocessing
NUM_CHANNELS = 8
CHUNK_SIZE = 750


if HAS_TORCH:

    class Conv2dWithConstraint(nn.Conv2d):
        def __init__(self, *args, max_norm: int = 1, **kwargs):
            self.max_norm = max_norm
            super().__init__(*args, **kwargs)

        def forward(self, x):
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
            return super().forward(x)

    class EEGNet(nn.Module):
        """EEGNet: compact CNN for EEG BCI. Input: (batch, 1, channels, time)."""
        def __init__(
            self,
            num_electrodes: int = NUM_CHANNELS,
            chunk_size: int = CHUNK_SIZE,
            F1: int = 8,
            F2: int = 16,
            D: int = 2,
            num_classes: int = 2,
            kernel_1: int = 64,
            kernel_2: int = 16,
            dropout: float = 0.25,
        ):
            super().__init__()
            self.block1 = nn.Sequential(
                nn.Conv2d(1, F1, (1, kernel_1), stride=1, padding=(0, kernel_1 // 2), bias=False),
                nn.BatchNorm2d(F1, momentum=0.01, affine=True, eps=1e-3),
                Conv2dWithConstraint(F1, F1 * D, (num_electrodes, 1), max_norm=1, groups=F1, bias=False),
                nn.BatchNorm2d(F1 * D, momentum=0.01, affine=True, eps=1e-3),
                nn.ELU(),
                nn.AvgPool2d((1, 4), stride=4),
                nn.Dropout(p=dropout),
            )
            self.block2 = nn.Sequential(
                nn.Conv2d(F1 * D, F1 * D, (1, kernel_2), stride=1, padding=(0, kernel_2 // 2), groups=F1 * D, bias=False),
                nn.Conv2d(F1 * D, F2, 1, bias=False, stride=1),
                nn.BatchNorm2d(F2, momentum=0.01, affine=True, eps=1e-3),
                nn.ELU(),
                nn.AvgPool2d((1, 8), stride=8),
                nn.Dropout(p=dropout),
            )
            with torch.no_grad():
                mock = torch.zeros(1, 1, num_electrodes, chunk_size)
                mock = self.block2(self.block1(mock))
                self._feat_dim = F2 * mock.shape[3]
            self.lin = nn.Linear(self._feat_dim, num_classes, bias=False)

        def forward(self, x):
            x = self.block1(x)
            x = self.block2(x)
            x = x.flatten(start_dim=1)
            return self.lin(x)

    class EEGNetClassifier:
        """
        Sklearn-like wrapper for EEGNet. fit(X, y), predict_proba(X).
        X shape: (n_epochs, n_channels, n_times) e.g. (n, 8, 750).
        Implements get_params/set_params for sklearn cross_val_score compatibility.
        """
        def __init__(
            self,
            num_electrodes: int = NUM_CHANNELS,
            chunk_size: int = CHUNK_SIZE,
            epochs: int = 100,
            batch_size: int = 16,
            lr: float = 0.001,
            device: str | None = None,
            random_state: int = 42,
        ):
            self.num_electrodes = num_electrodes
            self.chunk_size = chunk_size
            self.epochs = epochs
            self.batch_size = batch_size
            self.lr = lr
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.random_state = random_state
            self._model = None

        def get_params(self, deep: bool = True):
            return {
                "num_electrodes": self.num_electrodes,
                "chunk_size": self.chunk_size,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "lr": self.lr,
                "device": self.device,
                "random_state": self.random_state,
            }

        def set_params(self, **params):
            for k, v in params.items():
                if hasattr(self, k):
                    setattr(self, k, v)
            return self

        def _to_tensor(self, X: np.ndarray) -> "torch.Tensor":
            """Convert (n, C, T) -> (n, 1, C, T)."""
            X = np.asarray(X, dtype=np.float32)
            if X.ndim == 2:
                X = X[np.newaxis, ...]
            if X.ndim == 3:
                X = X[:, np.newaxis, :, :]
            return torch.tensor(X, dtype=torch.float32)

        def fit(self, X: np.ndarray, y: np.ndarray):
            X = np.asarray(X)
            y = np.asarray(y, dtype=np.int64)
            if X.shape[1] != self.num_electrodes or X.shape[2] != self.chunk_size:
                raise ValueError(f"Expected X shape (n, {self.num_electrodes}, {self.chunk_size}); got {X.shape}")
            torch.manual_seed(self.random_state)
            self._model = EEGNet(
                num_electrodes=self.num_electrodes,
                chunk_size=self.chunk_size,
                num_classes=2,
            ).to(self.device)
            opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
            dataset = torch.utils.data.TensorDataset(
                self._to_tensor(X),
                torch.tensor(y, dtype=torch.long),
            )
            g = torch.Generator()
            g.manual_seed(self.random_state)
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=self.batch_size, shuffle=True, generator=g
            )
            self._model.train()
            for _ in range(self.epochs):
                for xb, yb in loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    opt.zero_grad()
                    logits = self._model(xb)
                    loss = nn.functional.cross_entropy(logits, yb)
                    loss.backward()
                    opt.step()
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            if self._model is None:
                raise RuntimeError("Model not fitted")
            self._model.eval()
            with torch.no_grad():
                x = self._to_tensor(X).to(self.device)
                logits = self._model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            return probs

        def predict(self, X: np.ndarray) -> np.ndarray:
            """Return class labels (argmax of predict_proba) for sklearn compatibility."""
            probs = self.predict_proba(X)
            return np.argmax(probs, axis=1)


def make_eegnet_clf():
    """Return EEGNet classifier if PyTorch is available, else None."""
    if not HAS_TORCH:
        return None
    return EEGNetClassifier(epochs=80, batch_size=16, lr=0.001)
