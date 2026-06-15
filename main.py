import flwr as fl
from client import FlowerClient
from server import get_eval_fn
import torch
import segmentation_models_pytorch as smp
from dataset import PanNukeDataset
from torch.utils.data import DataLoader
import numpy as np
import os
import pickle
from pathlib import Path

# Fixed directory for PanNuke dataset
DATA_DIR = "./data/pannuke"
NUM_CLIENTS = 2
NUM_ROUNDS = 5
DP_SIGMA = 0.0  # Set to > 0.0 (e.g., 0.01 or 0.1) to enable Differential Privacy mitigation
FORCE_GPU = True  # Set to True to force GPU usage if available
CHECKPOINT_DIR = "./checkpoints"  # Directory to save checkpoints


def aggregate_models(client_params_list):
    """Average model parameters from multiple clients."""
    # Convert list of parameter lists to numpy arrays
    num_clients = len(client_params_list)
    aggregated_params = []
    
    # Get the number of parameters
    num_params = len(client_params_list[0])
    
    for param_idx in range(num_params):
        # Stack parameters from all clients and compute mean
        param_stack = np.array([client_params[param_idx] for client_params in client_params_list])
        aggregated_param = np.mean(param_stack, axis=0)
        aggregated_params.append(aggregated_param)
    
    return aggregated_params


def save_checkpoint(round_num, server_model, aggregated_params, checkpoint_dir):
    """Save training checkpoint to resume later if interrupted."""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'round': round_num,
        'model_state': server_model.state_dict(),
        'params': aggregated_params,
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_round_{round_num}.pkl")
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint, f)
    print(f"  ✓ Checkpoint saved: {checkpoint_path}")


def load_checkpoint(checkpoint_dir):
    """Load the latest checkpoint if it exists."""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    checkpoint_files = sorted(Path(checkpoint_dir).glob("checkpoint_round_*.pkl"))
    if checkpoint_files:
        latest_checkpoint = checkpoint_files[-1]
        with open(latest_checkpoint, 'rb') as f:
            checkpoint = pickle.load(f)
        print(f"  ✓ Loaded checkpoint from round {checkpoint['round']}: {latest_checkpoint}")
        return checkpoint
    return None


if __name__ == "__main__":
    device = torch.device("cuda" if (torch.cuda.is_available() and FORCE_GPU) else "cpu")
    print(f"Using device: {device}")
    if FORCE_GPU and not torch.cuda.is_available():
        print("⚠ WARNING: FORCE_GPU is True but CUDA not available. Using CPU instead.")
    
    # Load PanNuke datasets
    print(f"\nLoading PanNuke dataset from {DATA_DIR}...")
    train_dataset = PanNukeDataset(DATA_DIR, split='train')
    val_dataset = PanNukeDataset(DATA_DIR, split='validation')
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Partition training set for clients to simulate a federated environment
    # where each client has its own disjoint data
    num_train_samples = len(train_dataset)
    samples_per_client = num_train_samples // NUM_CLIENTS
    lengths = [samples_per_client] * (NUM_CLIENTS - 1)
    lengths.append(num_train_samples - sum(lengths)) # Last client gets the rest
    client_datasets = torch.utils.data.random_split(train_dataset, lengths, torch.Generator().manual_seed(42))

    # Create a list of DataLoaders, one for each client
    # Use a larger batch size and num_workers for faster training
    dataloader_args = {'batch_size': 4, 'num_workers': 2, 'pin_memory': True} if device.type == 'cuda' else {'batch_size': 4}
    client_train_loaders = [DataLoader(ds, shuffle=True, **dataloader_args) for ds in client_datasets]
    val_loader = DataLoader(val_dataset, shuffle=False, **dataloader_args)
    
    # Create a single model instance for the server-side evaluation
    server_model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=6,
        activation=None,
    ).to(device)

    # Manual FL training loop (no Ray required)
    print(f"\nStarting FL with {NUM_CLIENTS} clients for {NUM_ROUNDS} rounds...")
    
    # Try to load checkpoint to resume from previous run
    checkpoint = load_checkpoint(CHECKPOINT_DIR)
    start_round = 0
    if checkpoint:
        start_round = checkpoint['round'] + 1
        initial_params = checkpoint['params']
        server_model.load_state_dict(checkpoint['model_state'])
        print(f"\nResuming from round {start_round}...")
    else:
        initial_params = [val.cpu().numpy() for _, val in server_model.state_dict().items()]
        print(f"\nStarting fresh training from round 0...")
    
    for round_num in range(start_round, NUM_ROUNDS):
        print(f"\n--- Round {round_num + 1}/{NUM_ROUNDS} ---")
        
        # Step 1: Collect parameters from each client after local training
        client_params_list = []
        
        for cid in range(NUM_CLIENTS):
            print(f"  Client {cid + 1}/{NUM_CLIENTS} training...")
            
            # Create a fresh model for this client
            client_device = torch.device("cuda" if (torch.cuda.is_available() and FORCE_GPU) else "cpu")
            client_model = smp.Unet(
                encoder_name="resnet34",
                encoder_weights=None,
                in_channels=3,
                classes=6,
                activation=None,
            ).to(client_device)
            
            # Create client and train locally
            client = FlowerClient(client_model, client_train_loaders[cid], dp_sigma=DP_SIGMA, client_id=cid)
            
            # Get current server parameters and send to client
            updated_params, num_samples, _ = client.fit(initial_params, config={'round': round_num + 1})
            client_params_list.append(updated_params)
        
        # Step 2: Aggregate parameters from all clients
        print("  Aggregating client parameters...")
        aggregated_params = aggregate_models(client_params_list)
        initial_params = aggregated_params
        
        # Step 3: Update server model with aggregated parameters
        params_dict = zip(server_model.state_dict().keys(), aggregated_params)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        server_model.load_state_dict(state_dict, strict=True)
        
        # Step 4: Evaluate on validation set
        print("  Evaluating on validation set...")
        eval_fn = get_eval_fn(server_model, DATA_DIR)
        # The eval_fn from server.py returns (loss, {}), a 2-tuple.
        val_loss, _ = eval_fn(round_num, aggregated_params, {})
        print(f"  Validation Loss: {val_loss:.4f}")
        
        # Save checkpoint after successful round
        save_checkpoint(round_num, server_model, aggregated_params, CHECKPOINT_DIR)
    
    print("\n✓ FL training completed!")