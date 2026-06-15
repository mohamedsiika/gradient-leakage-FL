import numpy as np
import torch
import flwr as fl


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, model, train_loader, dp_sigma: float = 0.0, client_id: int = -1):
        """
        Simple Flower client for PanNuke segmentation.
        
        Args:
            model: UNet segmentation model
            train_loader: DataLoader for training data
            dp_sigma: Differential privacy noise level (0.0 = no DP)
            client_id: The ID of the client for logging purposes.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.client_id = client_id
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.dp_sigma = dp_sigma
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def get_parameters(self, config=None):
        """Get model parameters (with optional DP noise)."""
        params = [val.cpu().numpy() for _, val in self.model.state_dict().items()]
        if self.dp_sigma > 0.0:
            params = [p + np.random.normal(0.0, self.dp_sigma, p.shape).astype(p.dtype) for p in params]
        return params

    def set_parameters(self, parameters):
        """Set model parameters."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config=None):
        """Train model on local data."""
        self.set_parameters(parameters)
        self.model.train()

        current_round = config.get("round", "N/A") if config else "N/A"
        num_batches = len(self.train_loader)
        
        # Train for 1 epoch
        for i, (img, mask) in enumerate(self.train_loader):
            img, mask = img.to(self.device), mask.to(self.device)
            self.optimizer.zero_grad()
            out = self.model(img)
            loss = self.criterion(out, mask)
            loss.backward()
            self.optimizer.step()

            # Log progress
            if (i + 1) % 10 == 0 or (i + 1) == num_batches:
                print(f"    [Client {self.client_id}, Round {current_round}] Batch {i+1}/{num_batches}, Loss: {loss.item():.4f}")
        
        return self.get_parameters(), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        """Evaluate model on local data."""
        self.set_parameters(parameters)
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for img, mask in self.train_loader:
                img, mask = img.to(self.device), mask.to(self.device)
                out = self.model(img)
                loss = self.criterion(out, mask)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0.0
        return avg_loss, len(self.train_loader.dataset), {}