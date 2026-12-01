import torch
from torch import nn


class Conv1DAutoencoder(nn.Module):
    def __init__(
        self,
        num_features: int,
        hidden_dims: list[int] = [16, 32],
        bottleneck_dim: int = 8,
    ):
        """
        A dynamically sized 1D Convolutional Autoencoder.

        Args:
            num_features: The number of input variables/sensors.
            hidden_dims: List of channel sizes for the encoder layers.
                         Length of list determines depth. Values determine width.
            bottleneck_dim: The size of the compressed latent space.
        """
        super().__init__()
        self.num_features = num_features
        self.hidden_dims = hidden_dims
        self.bottleneck_dim = bottleneck_dim

        # ==========================================
        # 1. BUILD DYNAMIC ENCODER
        # ==========================================
        encoder_layers = []
        in_channels = num_features

        for i, h_dim in enumerate(hidden_dims):
            # Downsample (stride=2) only for the first two layers to compress 60 -> 30 -> 15.
            # Any layers added after that will just increase depth/features without shrinking time.
            stride = 2 if i < 2 else 1

            encoder_layers.append(
                nn.Conv1d(in_channels, h_dim, kernel_size=3, stride=stride, padding=1)
            )
            encoder_layers.append(nn.ReLU())
            in_channels = h_dim

        # Add Bottleneck Layer
        encoder_layers.append(
            nn.Conv1d(in_channels, bottleneck_dim, kernel_size=1, stride=1, padding=0)
        )
        encoder_layers.append(nn.ReLU())

        self.encoder = nn.Sequential(*encoder_layers)

        # ==========================================
        # 2. BUILD DYNAMIC DECODER
        # ==========================================
        decoder_layers = []

        # Un-Bottleneck Layer
        decoder_layers.append(
            nn.Conv1d(
                bottleneck_dim, hidden_dims[-1], kernel_size=1, stride=1, padding=0
            )
        )
        decoder_layers.append(nn.ReLU())

        in_channels = hidden_dims[-1]

        # We need to reverse the hidden dimensions for the decoder.
        # Example: if hidden_dims = [16, 32, 64], reversed target dims are [32, 16, num_features]
        reversed_dims = hidden_dims[:-1][::-1] + [num_features]

        for i, out_channels in enumerate(reversed_dims):
            # The last two layers of the decoder must upsample (stride=2) to expand 15 -> 30 -> 60.
            is_upsample_layer = (len(reversed_dims) - i) <= 2

            stride = 2 if is_upsample_layer else 1
            output_padding = 1 if is_upsample_layer else 0

            decoder_layers.append(
                nn.ConvTranspose1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    output_padding=output_padding,
                )
            )

            # Add ReLU to all layers EXCEPT the final output layer
            if i < len(reversed_dims) - 1:
                decoder_layers.append(nn.ReLU())

            in_channels = out_channels

        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, C) -> (B, C, L)
        x = x.permute(0, 2, 1)

        encoded = self.encoder(x)
        decoded = self.decoder(encoded)

        # (B, C, L) -> (B, L, C)
        return decoded.permute(0, 2, 1)


class LSTMAutoencoder(nn.Module):
    def __init__(self, num_features: int, hidden_dim: int = 32, num_layers: int = 2):
        """
        A Sequence-to-Sequence LSTM Autoencoder.

        Args:
            num_features: The number of input variables/sensors.
            hidden_dim: The number of features in the LSTM hidden state.
                        (This acts as the bottleneck capacity).
            num_layers: Number of stacked LSTM layers (depth).
        """
        super().__init__()

        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_len = None  # Will be inferred dynamically during forward pass

        # ==========================================
        # ENCODER
        # ==========================================
        # Takes (Batch, Seq_Len, Features)
        self.encoder = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )

        # ==========================================
        # DECODER
        # ==========================================
        # Takes the repeated context vector (Batch, Seq_Len, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )

        # Final linear layer to map the LSTM hidden states back to sensor values
        self.output_layer = nn.Linear(hidden_dim, num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass. Expects input shape: (Batch_Size, Sequence_Length, Num_Features)
        """
        batch_size, seq_len, _ = x.size()

        # 1. ENCODE
        # _ is the sequence of hidden states.
        # (h_n, c_n) contain the final hidden and cell states for all layers.
        _, (h_n, c_n) = self.encoder(x)

        # 2. EXTRACT BOTTLENECK
        # h_n shape: (num_layers, Batch, hidden_dim)
        # We grab the hidden state from the very last layer to act as our compressed bottleneck
        context_vector = h_n[-1]  # Shape: (Batch, hidden_dim)

        # 3. PREPARE FOR DECODER
        # The decoder needs an input at every timestep. We repeat the context vector 'seq_len' times.
        # Shape becomes: (Batch, Sequence_Length, hidden_dim)
        repeated_context = context_vector.unsqueeze(1).repeat(1, seq_len, 1)

        # 4. DECODE
        # Reconstruct the hidden sequences
        decoded_seq, _ = self.decoder(repeated_context)

        # 5. MAP TO ORIGINAL FEATURES
        # Pass the decoded sequences through a linear layer to map back to sensor units
        # Shape: (Batch, Sequence_Length, num_features)
        reconstructed = self.output_layer(decoded_seq)

        return reconstructed
