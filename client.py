import numpy as np
import torch
from torch.utils.data import DataLoader
import flwr as fl
from dataset import SemanticSegmentationDataset


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, model, train_image, train_mask, dp_sigma: float = 0.0):
        """
        Flower NumPyClient with optional Gaussian Differential Privacy.

        Args:
            model       : the segmentation model (e.g. ResNet34-UNet).
            train_image : path to the training image patch (.png).
            train_mask  : path to the segmentation mask (.npy).
            dp_sigma    : std-dev of Gaussian noise added to each parameter
                          in get_parameters().  0.0 = no noise (baseline,
                          vulnerable to DLG attack).  Recommended: 0.1 for
                          strong protection with acceptable Dice degradation.
        """
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model     = model
        self.dp_sigma  = dp_sigma           # DP noise level (σ)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.train_loader = DataLoader(
            SemanticSegmentationDataset(train_image, train_mask), batch_size=1
        )

    # ── COMMUNICATION INTERFACE ───────────────────────────────────────────────

    def get_parameters(self, config=None):
        """
        Return model parameters to the Flower server.

        PRIVACY FIX (Section 3.4 of paper):
        Before transmitting, each parameter array is perturbed with
        i.i.d. Gaussian noise N(0, dp_sigma²).  This implements the
        Gaussian mechanism of Differential Privacy, making gradient
        inversion attacks (DLG / Geiping et al.) computationally
        infeasible at sufficient noise levels.

        With dp_sigma = 0.0  →  raw parameters (baseline, vulnerable).
        With dp_sigma = 0.1  →  DLG attack disrupted (see Fig. 1 & 2).
        With dp_sigma = 1.0  →  DLG attack fails completely.
        """
        params = [val.cpu().numpy() for _, val in self.model.state_dict().items()]
        if self.dp_sigma > 0.0:
            params = [
                p + np.random.normal(0.0, self.dp_sigma, p.shape).astype(p.dtype)
                for p in params
            ]
        return params

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict  = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    # ── TRAINING / EVALUATION ─────────────────────────────────────────────────

    def fit(self, parameters, config=None):
        self.set_parameters(parameters)
        self.model.train()
        for _ in range(100):  # one local epoch
            for img, mask in self.train_loader:
                img, mask = img.to(self.device), mask.to(self.device)
                self.optimizer.zero_grad()
                out  = self.model(img)
                loss = self.criterion(out, mask)
                loss.backward()
                self.optimizer.step()
        return self.get_parameters(), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        with torch.no_grad():
            for img, mask in self.train_loader:
                img, mask = img.to(self.device), mask.to(self.device)
                out  = self.model(img)
                loss = self.criterion(out, mask)
        return float(loss.item()), len(self.train_loader.dataset), {}