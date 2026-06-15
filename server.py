import torch
from torch.utils.data import DataLoader
from dataset import PanNukeDataset
import segmentation_models_pytorch as smp


def get_eval_fn(model, data_dir):
    """Create evaluation function for Flower server."""
    def evaluate(server_round: int, parameters, config):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load validation data
        val_dataset = PanNukeDataset(data_dir, split='validation')

        # Use num_workers=0 on CPU to avoid multiprocessing issues, especially on Windows.
        # This also prevents the 'pin_memory' warning when no GPU is available.
        dataloader_args = {'batch_size': 4, 'shuffle': False}
        if device.type == 'cuda':
            dataloader_args.update({'num_workers': 2, 'pin_memory': True})
        val_loader = DataLoader(val_dataset, **dataloader_args)

        # Set model parameters
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)
        model.to(device)

        # Evaluate
        criterion = torch.nn.CrossEntropyLoss()
        model.eval()
        total_loss = 0.0
        
        # For Dice score calculation
        # Initialize as scalar tensors on the correct device
        total_tp = torch.tensor(0.0, device=device)
        total_fp = torch.tensor(0.0, device=device)
        total_fn = torch.tensor(0.0, device=device)
        total_tn = torch.tensor(0.0, device=device)
        
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                out = model(img)
                loss = criterion(out, mask)
                total_loss += loss.item()
                
                # Calculate stats for Dice score
                pred_mask = torch.argmax(out, dim=1)
                stats = smp.metrics.get_stats(
                    pred_mask,
                    mask,
                    mode='multiclass',
                    num_classes=out.shape[1]
                )
                # Sum the stats for the current batch and add to the total.
                # Accumulate as tensors to avoid type errors in smp.metrics.
                total_tp += stats[0].sum()
                total_fp += stats[1].sum()
                total_fn += stats[2].sum()
                total_tn += stats[3].sum()

        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        
        # Calculate overall Dice score from aggregated stats
        dice_score = smp.metrics.f1_score(total_tp, total_fp, total_fn, total_tn, reduction='micro')
        
        return avg_loss, {"dice_score": float(dice_score)}
    
    return evaluate