import torch

from rf_analyzer.ml.model import RFSignalCNN


def test_model_output_shape():
    model = RFSignalCNN(num_classes=8)
    signals = torch.randn(16, 2, 128)

    outputs = model(signals)

    assert outputs.shape == (16, 8)


def test_model_output_is_finite():
    model = RFSignalCNN(num_classes=8)
    signals = torch.randn(4, 2, 128)

    outputs = model(signals)

    assert torch.isfinite(outputs).all()


def test_model_parameter_count():
    model = RFSignalCNN(num_classes=8)

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert parameters > 0