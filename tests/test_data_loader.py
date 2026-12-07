
import torch

from rf_analyzer.ml.data_loader import create_data_loaders


def test_data_loaders():
    train_loader, val_loader, test_loader, class_names = (
        create_data_loaders(batch_size=256)
    )

    assert len(train_loader.dataset) == 111999
    assert len(val_loader.dataset) == 24000
    assert len(test_loader.dataset) == 24001

    assert len(class_names) == 8

    signals, labels = next(iter(train_loader))

    assert signals.shape == (256, 2, 128)
    assert labels.shape == (256,)

    assert signals.dtype == torch.float32
    assert labels.dtype == torch.int64

    assert labels.min() >= 0
    assert labels.max() < 8
