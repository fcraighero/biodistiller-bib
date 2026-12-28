from lightning.pytorch.callbacks import Callback
import numpy as np 
import pandas as pd

class CollectTestPredictions(Callback):
    """Callback to collect and save test predictions and true labels."""
    
    def __init__(self, fpath: str):
        """Initialize callback with output file path.
        
        Args:
            fpath: Path to save predictions CSV file.
        """
        super().__init__()
        self.fpath = fpath

    def on_test_start(self, trainer, pl_module):
        """Initialize aggregation dictionary at test start."""
        self.agg_test = dict(y_pred=[], y_true=[])
    
    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Collect predictions and labels from each test batch."""
        self.agg_test['y_pred'].append(outputs['y_pred'].cpu().numpy())
        self.agg_test['y_true'].append(outputs['y_true'].cpu().numpy())

    def on_test_end(self, trainer, pl_module):
        """Concatenate all predictions and save to CSV file."""
        y_preds = np.concatenate(self.agg_test['y_pred'])
        y_trues = np.concatenate(self.agg_test['y_true'])

        # Necessary for multi-label classification tasks
        if len(y_trues.shape) == 2:
            y_preds = np.array([''.join(map(str, row)) for row in y_preds])
            y_trues = np.array([''.join(map(str, row)) for row in y_trues])

        df = pd.DataFrame.from_dict(dict(y_pred=y_preds, y_true=y_trues))
        df.to_csv(self.fpath, index=False)