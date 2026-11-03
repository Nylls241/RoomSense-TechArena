import torch

from src.models import Model_V2


def main():
    model = Model_V2()

    # Create one fictitious sample.
    frames = torch.randn(600, 1, 3, 1024, 2)
    intervals = torch.randn(600)

    # Test a single sample.
    logits = model(frames, intervals)

    print("Single sample:")
    print("Output shape:", logits.shape)
    print("Output:", logits)

    # Create a batch of four fictitious samples.
    batch_frames = torch.randn(4, 600, 1, 3, 1024, 2)
    batch_intervals = torch.randn(4, 600)

    # Test a batch.
    batch_logits = model(batch_frames, batch_intervals)

    print("\nBatch:")
    print("Output shape:", batch_logits.shape)

    # Check the expected output dimensions.
    assert logits.shape == (5,)
    assert batch_logits.shape == (4, 5)

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()