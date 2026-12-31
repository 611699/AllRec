# Adapted from https://github.com/DengzhaoFang/PRISM/src/sid_tokenizer/prism
from enum import Enum
from typing import Dict, Tuple, List, Optional
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

class QuantizeMode(Enum):
    """Quantization forward pass modes"""
    STE = "ste"  # Straight-Through Estimator
    ROTATION = "rotation"  # Rotation Trick (better gradients)
    GUMBEL_SOFTMAX = "gumbel_softmax"  # Gumbel Softmax (fully differentiable)


class RQVAEQuantizer(nn.Module):
    """
    Vector quantizer for RQ-VAE with EMA or standard VQ.
    Supports both EMA updates (more stable) and standard VQ with stop-gradient.
    Uses nearest-neighbor assignment with straight-through gradients.
    """

    def __init__(
        self,
        n_embed: int,
        embed_dim: int,
        beta: float = 0.25,
        use_ema: bool = True,
        decay: float = 0.99,
        eps: float = 1e-5,
        quantize_mode: QuantizeMode = QuantizeMode.ROTATION
    ):
        super().__init__()
        self.n_embed = n_embed
        self.embed_dim = embed_dim
        self.beta = beta
        self.use_ema = use_ema
        self.decay = decay
        self.eps = eps
        self.quantize_mode = quantize_mode

        if use_ema:
            # EMA codebook (non-trainable, updated with EMA)
            embed = torch.zeros(n_embed, embed_dim)
            self.embedding = nn.Parameter(embed, requires_grad=False)
            nn.init.xavier_normal_(self.embedding.data)

            # EMA buffers
            self.register_buffer("embed_avg", embed.clone())
            self.register_buffer("cluster_size", torch.ones(n_embed))
        else:
            # Standard trainable codebook
            self.embedding = nn.Embedding(n_embed, embed_dim)
            nn.init.uniform_(self.embedding.weight.data, -1.0/n_embed, 1.0/n_embed)

        # Track initialization state for k-means initialization
        self.register_buffer('_initialized', torch.tensor(False))

    def _kmeans_init(self, z: torch.Tensor):
        """
        Initialize codebook using k-means clustering on first training batch.
        Following TIGER paper approach to prevent codebook collapse.

        Args:
            z: First batch of input embeddings (batch_size, embed_dim)
        """
        print(f"Initializing codebook with k-means clustering...")

        # Convert to numpy for sklearn k-means
        z_np = z.detach().cpu().numpy()

        # Apply k-means clustering
        kmeans = KMeans(n_clusters=self.n_embed, random_state=42, n_init=10)
        kmeans.fit(z_np)

        # Use centroids as codebook initialization
        centroids = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=z.device)

        # Initialize codebook with k-means centroids
        with torch.no_grad():
            if self.use_ema:
                self.embedding.data.copy_(centroids)
                self.embed_avg.data.copy_(centroids)
                self.cluster_size.data.fill_(1.0)
            else:
                self.embedding.weight.data.copy_(centroids)

        print(f"✓ Codebook initialized with k-means centroids")
        print(f"  Codebook range: [{centroids.min().item():.4f}, {centroids.max().item():.4f}]")
        print(f"  Input range: [{z.min().item():.4f}, {z.max().item():.4f}]")

        # Mark as initialized
        self._initialized.fill_(True)

    def forward(
        self,
        z: torch.Tensor,
        temperature: float = 0.2
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Forward pass of vector quantizer with EMA or stop-gradient.
        Applies k-means initialization on first batch.
        Uses nearest-neighbor assignment with straight-through gradients.

        Args:
            z: Input tensor of shape (batch_size, embed_dim)
            temperature: Temperature for Gumbel-Softmax (only used in GUMBEL_SOFTMAX mode)

        Returns:
            z_q: Quantized tensor (with gradient flow)
            codebook_loss: Codebook loss
            commitment_loss: Commitment loss
            encoding_indices: Quantization indices
            unused_codes: Number of unused codebook entries
        """
        # K-means initialization on first training batch
        if self.training and not self._initialized:
            self._kmeans_init(z)

        batch_size = z.shape[0]
        z_flattened = z.view(-1, self.embed_dim)

        # Get codebook weights
        if self.use_ema:
            code_embs = self.embedding
        else:
            code_embs = self.embedding.weight


        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(code_embs ** 2, dim=1) - \
            2 * torch.matmul(z_flattened, code_embs.t())

        # Find closest embedding indices
        encoding_indices = torch.argmin(d, dim=1)

        # Count unused codes
        embed_onehot = F.one_hot(encoding_indices, self.n_embed)
        embed_onehot_sum = embed_onehot.sum(0)
        unused_codes = (embed_onehot_sum == 0).sum().item()

        # Get quantized embeddings
        z_q = F.embedding(encoding_indices, code_embs).view(batch_size, self.embed_dim)

        if self.use_ema and self.training:
            # EMA update of codebook
            embed_onehot = embed_onehot.float()
            embed_sum = embed_onehot.t() @ z_flattened

            self.cluster_size.data.mul_(self.decay).add_(
                embed_onehot_sum.float(), alpha=1 - self.decay
            )
            self.embed_avg.data.mul_(self.decay).add_(
                embed_sum, alpha=1 - self.decay
            )

            # Normalize
            n = self.cluster_size.sum()
            norm_w = (
                n * (self.cluster_size + self.eps) / (n + self.n_embed * self.eps)
            )
            embed_normalized = self.embed_avg / norm_w.unsqueeze(1)
            self.embedding.data.copy_(embed_normalized)

            # Loss: only commitment loss for EMA
            codebook_loss = torch.tensor(0.0, device=z.device)
            commitment_loss = F.mse_loss(z, z_q.detach())
        else:
            # Standard VQ loss
            codebook_loss = F.mse_loss(z_q, z.detach())
            commitment_loss = F.mse_loss(z, z_q.detach())

        # Straight-through estimator
        z_q = z + (z_q - z).detach()

        return z_q, codebook_loss, commitment_loss, encoding_indices, unused_codes


class LayerClassifier(nn.Module):
    """
    Single-layer classifier for tag prediction.
    Takes concatenated codebook vectors and predicts tag category.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1
    ):
        """
        Args:
            input_dim: Dimension of input (concatenated codebook vectors)
            num_classes: Number of tag classes for this layer (including PAD)
            hidden_dim: Hidden layer dimension (default: 2 * input_dim)
            dropout: Dropout probability
        """
        super().__init__()

        if hidden_dim is None:
            hidden_dim = max(input_dim * 2, 128)

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, input_dim)

        Returns:
            logits: Class logits (batch_size, num_classes)
        """
        return self.classifier(x)


class HierarchicalClassifiers(nn.Module):
    """
    Hierarchical classifiers for multi-layer tag prediction.

    Layer 1: Predicts L2 tags from c1 (codebook dim: 32)
    Layer 2: Predicts L3 tags from [c1; c2] (codebook dim: 64)
    Layer 3: Predicts L4 tags from [c1; c2; c3] (codebook dim: 96)
    """

    def __init__(
        self,
        codebook_dim: int,
        num_classes_per_layer: List[int],  # [n_L2_tags, n_L3_tags, n_L4_tags]
        n_layers: int = 3,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1
    ):
        """
        Args:
            codebook_dim: Dimension of each codebook vector (e.g., 32)
            num_classes_per_layer: Number of classes for each layer (including PAD)
            n_layers: Number of hierarchical layers
            hidden_dim: Hidden dimension for each classifier
            dropout: Dropout probability
        """
        super().__init__()
        self.codebook_dim = codebook_dim
        self.num_classes_per_layer = num_classes_per_layer
        self.n_layers = n_layers

        # Create classifiers for each layer
        self.classifiers = nn.ModuleList()

        for layer_idx in range(n_layers):
            # Input is concatenation of all codebook vectors up to this layer
            input_dim = codebook_dim * (layer_idx + 1)
            num_classes = num_classes_per_layer[layer_idx]

            classifier = LayerClassifier(
                input_dim=input_dim,
                num_classes=num_classes,
                hidden_dim=hidden_dim,
                dropout=dropout
            )

            self.classifiers.append(classifier)

    def forward(
        self,
        quantized_codes: List[torch.Tensor]  # List of (batch_size, codebook_dim)
    ) -> List[torch.Tensor]:
        """
        Forward pass through all hierarchical classifiers.

        Args:
            quantized_codes: List of quantized codebook vectors per layer
                [c1 (B, 32), c2 (B, 32), c3 (B, 32)]

        Returns:
            predictions: List of class logits per layer
                [logits_L2 (B, n_L2), logits_L3 (B, n_L3), logits_L4 (B, n_L4)]
        """
        predictions = []

        for layer_idx in range(self.n_layers):
            # Concatenate all codebook vectors up to this layer
            concat_input = torch.cat(
                quantized_codes[:layer_idx + 1],
                dim=-1
            )  # (batch_size, codebook_dim * (layer_idx + 1))

            # Predict tag for this layer
            logits = self.classifiers[layer_idx](concat_input)
            predictions.append(logits)

        return predictions

    def predict(
        self,
        quantized_codes: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Predict tag classes with confidence scores.

        Args:
            quantized_codes: List of quantized codebook vectors per layer

        Returns:
            predicted_classes: List of predicted class indices per layer
            confidence_scores: List of confidence scores (probabilities) per layer
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(quantized_codes)

            predicted_classes = []
            confidence_scores = []

            for logits in predictions:
                probs = torch.softmax(logits, dim=-1)
                pred_class = torch.argmax(logits, dim=-1)
                confidence = probs.gather(1, pred_class.unsqueeze(1)).squeeze(1)

                predicted_classes.append(pred_class)
                confidence_scores.append(confidence)

        return predicted_classes, confidence_scores


class MultiModalEncoder(nn.Module):
    """
    Multi-modal encoder with Gated Concatenation Fusion.

    Solves two critical problems:
    1. Dominance Problem: Prevents content embedding from dominating due to dimension imbalance
    2. Noise Pollution: Dynamically filters noisy collaborative embeddings (especially for long-tail items)

    Architecture:
    1. Learn a dynamic "trust gate" (0-1) to weight collaborative signal
    2. Fuse: fused_emb = Concat(content_emb, gate * collab_emb)
    3. Encode fused_emb (768 + 64 D) -> latent_dim (32D)
    """

    def __init__(
        self,
        content_dim: int = 768,
        collab_dim: int = 64,
        latent_dim: int = 32,
        hidden_dims: Optional[List[int]] = None,
        use_gated_fusion: bool = True
    ):
        """
        Args:
            content_dim: Dimension of content embeddings (768)
            collab_dim: Dimension of collaborative embeddings (64)
            latent_dim: Dimension of latent space (32)
            hidden_dims: Hidden layer dimensions for main encoder
            use_gated_fusion: Use gated fusion (recommended) vs simple concatenation
        """
        super().__init__()

        self.content_dim = content_dim
        self.collab_dim = collab_dim
        self.latent_dim = latent_dim
        self.use_gated_fusion = use_gated_fusion

        if use_gated_fusion:
            # === Gated Concatenation Fusion Components ===

            # Gate network: learns dynamic "trust score" for collaborative signal
            # Input: original collab_emb (64D) -> Output: gate weights (64D)
            # Simplified architecture for better gradient flow
            self.gate_network = nn.Sequential(
                nn.Linear(collab_dim, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, collab_dim),
                nn.Sigmoid()  # Compress to (0, 1) range
            )

            # Fusion normalization: stabilize after concatenation
            self.fusion_norm = nn.LayerNorm(content_dim + collab_dim)

            # Main encoder input dimension is sum of dimensions
            input_dim = content_dim + collab_dim
        else:
            # Fallback: simple concatenation
            input_dim = content_dim + collab_dim

        # Default hidden dimensions
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        # Build main encoder network
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim

        # Final projection to latent space
        layers.append(nn.Linear(prev_dim, latent_dim))

        self.encoder = nn.Sequential(*layers)

    def forward(
        self,
        content_emb: torch.Tensor,
        collab_emb: torch.Tensor,
        return_weighted_collab: bool = False,
        return_gate: bool = False
    ) -> torch.Tensor:
        """
        Encode multi-modal inputs to latent space with gated fusion.

        Args:
            content_emb: Content embeddings (batch_size, 768)
            collab_emb: Collaborative embeddings (batch_size, 64)
            return_weighted_collab: If True, also return the gate-weighted collab embedding
                                   for consistent reconstruction target in DHR mode
            return_gate: If True, also return the computed gate tensor

        Returns:
            z: Latent representations (batch_size, latent_dim)
            weighted_collab_emb: (optional) Gate-weighted collab embedding (batch_size, 64)
            gate: (optional) Gate values (batch_size, 64) or None when gated fusion is disabled
        """
        gate = None
        if self.use_gated_fusion:
            # === Gated Concatenation Fusion ===

            # Step 1: Compute dynamic trust gate
            # For noisy long-tail items, gate -> 0 (ignore collab signal)
            # For high-quality popular items, gate -> 1 (trust collab signal)
            gate = self.gate_network(collab_emb)  # (B, 64), values in (0, 1)

            # Step 2: Weighted collaborative embedding (denoised)
            weighted_collab_emb = gate * collab_emb  # (B, 64)

            # Step 3: Concatenate
            fused_emb = torch.cat([content_emb, weighted_collab_emb], dim=-1)  # (B, 768+64)

            # Step 4: Normalize fused embedding
            fused_emb = self.fusion_norm(fused_emb)

            # Step 5: Encode to latent space
            z = self.encoder(fused_emb)  # (B, latent_dim)
        else:
            # Fallback: simple concatenation
            x = torch.cat([content_emb, collab_emb], dim=-1)  # (B, 832)
            z = self.encoder(x)  # (B, latent_dim)
            weighted_collab_emb = collab_emb

        if return_weighted_collab and return_gate:
            return z, weighted_collab_emb, gate
        if return_weighted_collab:
            return z, weighted_collab_emb
        if return_gate:
            return z, gate
        return z

    def get_gate_statistics(self, collab_emb: torch.Tensor) -> Dict[str, float]:
        """
        Get gate statistics for analysis.

        Args:
            collab_emb: Collaborative embeddings (batch_size, 64)

        Returns:
            stats: Dictionary with gate statistics
        """
        if not self.use_gated_fusion:
            return {}

        with torch.no_grad():
            gate = self.gate_network(collab_emb)  # (B, 768)
            mean_gate = gate.mean(dim=1)  # (B,) - average trust per item

            stats = {
                'mean': mean_gate.mean().item(),
                'std': mean_gate.std().item(),
                'min': mean_gate.min().item(),
                'max': mean_gate.max().item(),
                'median': mean_gate.median().item(),
                'q25': mean_gate.quantile(0.25).item(),
                'q75': mean_gate.quantile(0.75).item()
            }

            return stats


class MultiModalDecoder(nn.Module):
    """
    Multi-modal decoder with separate heads for content and collaborative embeddings.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        content_dim: int = 768,
        collab_dim: int = 64,
        hidden_dims: Optional[List[int]] = None,
        use_dual_decoder: bool = True
    ):
        """
        Args:
            latent_dim: Dimension of latent/quantized space (32)
            content_dim: Dimension of content embeddings (768)
            collab_dim: Dimension of collaborative embeddings (64)
            hidden_dims: Shared hidden layer dimensions
            use_dual_decoder: If True, use separate heads for content and collab.
                            If False, use single head to decode concatenated embedding.
        """
        super().__init__()

        self.latent_dim = latent_dim
        self.content_dim = content_dim
        self.collab_dim = collab_dim
        self.use_dual_decoder = use_dual_decoder

        # Default hidden dimensions
        if hidden_dims is None:
            hidden_dims = [128, 256, 512]

        # Shared decoder backbone
        shared_layers = []
        prev_dim = latent_dim

        for hidden_dim in hidden_dims:
            shared_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim

        self.shared_decoder = nn.Sequential(*shared_layers)

        if use_dual_decoder:
            # Separate heads for content and collaborative
            # DHR Design: Both heads use symmetric 2-layer structure (same depth)
            # Width differs based on output dimension (Task-specific Projection Heads)
            self.content_head = nn.Sequential(
                nn.Linear(prev_dim, content_dim * 2),
                nn.LayerNorm(content_dim * 2),
                nn.ReLU(),
                nn.Linear(content_dim * 2, content_dim)
            )

            # Collab head: same 2-layer depth as content head
            # Use 256 as intermediate dim (4x collab_dim) for sufficient expressiveness
            collab_hidden = max(256, collab_dim * 4)
            self.collab_head = nn.Sequential(
                nn.Linear(prev_dim, collab_hidden),
                nn.LayerNorm(collab_hidden),
                nn.ReLU(),
                nn.Linear(collab_hidden, collab_dim)
            )
            self.concat_head = None
        else:
            # Single head for concatenated embedding
            concat_dim = content_dim + collab_dim  # 768 + 64 = 832
            self.concat_head = nn.Sequential(
                nn.Linear(prev_dim, concat_dim * 2),
                nn.LayerNorm(concat_dim * 2),
                nn.ReLU(),
                nn.Linear(concat_dim * 2, concat_dim)
            )
            self.content_head = None
            self.collab_head = None

    def forward(
        self,
        z_q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode quantized latents to content and collaborative embeddings.

        Args:
            z_q: Quantized latents (batch_size, latent_dim)

        Returns:
            content_recon: Reconstructed content embeddings (batch_size, 768)
            collab_recon: Reconstructed collaborative embeddings (batch_size, 64)
        """
        # Shared decoding
        shared_features = self.shared_decoder(z_q)  # (B, hidden_dim)

        if self.use_dual_decoder:
            # Separate reconstruction heads
            content_recon = self.content_head(shared_features)  # (B, 768)
            collab_recon = self.collab_head(shared_features)  # (B, 64)
        else:
            # Single head for concatenated embedding
            concat_recon = self.concat_head(shared_features)  # (B, 832)
            # Split into content and collab
            content_recon = concat_recon[:, :self.content_dim]  # (B, 768)
            collab_recon = concat_recon[:, self.content_dim:]  # (B, 64)

        return content_recon, collab_recon


class PRISM(nn.Module):
    """
    Hierarchical ID VAE with multi-modal inputs and tag-guided learning.

    Architecture:
    1. Multi-modal encoder with Gated Additive Fusion:
       - Projects collab (64D) -> (768D)
       - Learns dynamic gate to filter noisy collaborative signals
       - Fuses: fused = content + gate * proj_collab
       - Encodes: fused (768D) -> z (32D)
    2. RQ-VAE: z -> z_q (hierarchical quantization)
    3. Multi-modal decoder: z_q -> (content_recon, collab_recon)
    4. Hierarchical classifiers: quantized codes -> tag predictions

    Key Innovation:
    - Gated fusion solves dimension imbalance and noise pollution
    - Automatically adapts to item popularity (long-tail vs popular)
    """

    def __init__(
        self,
        # Input/output dimensions
        content_dim: int = 768,
        collab_dim: int = 64,
        latent_dim: int = 32,
        # RQ-VAE parameters
        n_layers: int = 3,
        n_embed: int = 256,  # Default uniform size (can be overridden by n_embed_per_layer)
        n_embed_per_layer: Optional[List[int]] = None,  # Variable codebook sizes per layer
        # Encoder/decoder architecture
        encoder_hidden_dims: Optional[List[int]] = None,
        decoder_hidden_dims: Optional[List[int]] = None,
        use_gated_fusion: bool = True,  # Use gated additive fusion (recommended)
        use_dual_decoder: bool = True,  # Use dual decoder heads (recommended)
        # Classification parameters
        num_classes_per_layer: Optional[List[int]] = None,
        # Quantization parameters
        use_ema: bool = True,
        ema_decay: float = 0.99,
        beta: float = 0.25,
        quantize_mode: QuantizeMode = QuantizeMode.ROTATION,
        # Other parameters
        dropout: float = 0.1
    ):
        """
        Initialize PRISM.

        Args:
            content_dim: Content embedding dimension
            collab_dim: Collaborative embedding dimension
            latent_dim: Latent/codebook dimension
            n_layers: Number of RQ layers
            n_embed: Default codebook size per layer (used if n_embed_per_layer is None)
            n_embed_per_layer: Variable codebook sizes per layer [size_L1, size_L2, size_L3]
                              If None, uses n_embed for all layers
            encoder_hidden_dims: Hidden dimensions for encoder
            decoder_hidden_dims: Hidden dimensions for decoder
            use_gated_fusion: Use gated additive fusion for multi-modal encoding (recommended)
            use_dual_decoder: If True, use separate decoder heads for content and collab.
                            If False, use single decoder head for concatenated embedding.
            num_classes_per_layer: Number of tag classes per layer [n_L2, n_L3, n_L4]
            use_ema: Use EMA for codebook updates
            ema_decay: EMA decay rate
            beta: Commitment loss weight
            quantize_mode: Quantization mode (STE, ROTATION, GUMBEL_SOFTMAX)
            dropout: Dropout probability
        """
        super().__init__()

        self.content_dim = content_dim
        self.collab_dim = collab_dim
        self.latent_dim = latent_dim
        self.n_layers = n_layers
        self.use_dual_decoder = use_dual_decoder

        # Setup variable codebook sizes
        if n_embed_per_layer is None:
            self.n_embed_per_layer = [n_embed] * n_layers
        else:
            assert len(n_embed_per_layer) == n_layers, \
                f"n_embed_per_layer must have {n_layers} elements, got {len(n_embed_per_layer)}"
            self.n_embed_per_layer = n_embed_per_layer

        self.n_embed = n_embed  # Keep for backward compatibility
        self.beta = beta

        # Multi-modal encoder with gated fusion
        self.encoder = MultiModalEncoder(
            content_dim=content_dim,
            collab_dim=collab_dim,
            latent_dim=latent_dim,
            hidden_dims=encoder_hidden_dims,
            use_gated_fusion=use_gated_fusion
        )

        # RQ-VAE quantizers (one per layer with variable codebook sizes)
        self.quantizers = nn.ModuleList([
            RQVAEQuantizer(
                n_embed=self.n_embed_per_layer[i],
                embed_dim=latent_dim,
                beta=beta,
                use_ema=use_ema,
                decay=ema_decay,
                quantize_mode=quantize_mode
            )
            for i in range(n_layers)
        ])

        # Multi-modal decoder
        self.decoder = MultiModalDecoder(
            latent_dim=latent_dim,
            content_dim=content_dim,
            collab_dim=collab_dim,
            hidden_dims=decoder_hidden_dims,
            use_dual_decoder=use_dual_decoder
        )

        # Hierarchical classifiers (if num_classes provided)
        if num_classes_per_layer is not None:
            self.classifiers = HierarchicalClassifiers(
                codebook_dim=latent_dim,
                num_classes_per_layer=num_classes_per_layer,
                n_layers=n_layers,
                dropout=dropout
            )
        else:
            self.classifiers = None

    def encode(
        self,
        content_emb: torch.Tensor,
        collab_emb: torch.Tensor,
        return_weighted_collab: bool = False,
        return_gate: bool = False
    ):
        """Encode inputs to latent space."""
        return self.encoder(
            content_emb,
            collab_emb,
            return_weighted_collab=return_weighted_collab,
            return_gate=return_gate,
        )

    def quantize(
        self,
        z: torch.Tensor,
        temperature: float = 0.2
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor],
               torch.Tensor, List[int]]:
        """
        Hierarchical quantization with RQ-VAE.

        Args:
            z: Latent representations (batch_size, latent_dim)
            temperature: Temperature for Gumbel-Softmax

        Returns:
            z_q: Quantized latent (sum of all layers)
            quantized_codes: List of quantized codes per layer
            encoding_indices: List of codebook indices per layer
            total_loss: Combined codebook + commitment loss
            perplexities: List of perplexities per layer
        """
        residual = z
        z_q_layers = []
        quantized_codes = []
        encoding_indices = []
        total_codebook_loss = 0.0
        total_commitment_loss = 0.0
        perplexities = []

        for layer_idx, quantizer in enumerate(self.quantizers):
            # Quantize residual
            # RQVAEQuantizer returns: (z_q, codebook_loss, commitment_loss, indices, unused_codes)
            z_q_layer, codebook_loss, commitment_loss, indices, unused_codes = quantizer(
                residual,
                temperature=temperature
            )

            # Update residual for next layer
            residual = residual - z_q_layer

            z_q_layers.append(z_q_layer)
            quantized_codes.append(z_q_layer)
            encoding_indices.append(indices)
            total_codebook_loss += codebook_loss
            total_commitment_loss += commitment_loss

            # Calculate perplexity from unused codes
            # FIX 2.1.A: Use layer-specific codebook size instead of uniform size
            n_embed = self.n_embed_per_layer[layer_idx]
            used_codes = n_embed - unused_codes
            perplexity = used_codes  # Simple perplexity estimate
            perplexities.append(perplexity)

        # Sum all quantized layers
        z_q = torch.stack(z_q_layers, dim=0).sum(dim=0)

        # Combine losses
        # FIX 2.2.A: Add beta weighting to commitment loss
        total_loss = total_codebook_loss + self.beta * total_commitment_loss

        return z_q, quantized_codes, encoding_indices, total_loss, perplexities

    def decode(
        self,
        z_q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode quantized latents to multi-modal outputs."""
        return self.decoder(z_q)

    def classify(
        self,
        quantized_codes: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """Predict tags from quantized codes."""
        if self.classifiers is None:
            raise ValueError("Classifiers not initialized")
        return self.classifiers(quantized_codes)

    def forward(
        self,
        content_emb: torch.Tensor,
        collab_emb: torch.Tensor,
        temperature: float = 0.2,
        return_codes: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through PRISM.

        Args:
            content_emb: Content embeddings (batch_size, 768)
            collab_emb: Collaborative embeddings (batch_size, 64)
            temperature: Temperature for quantization
            return_codes: Whether to return quantized codes

        Returns:
            output_dict: Dictionary containing:
                - content_recon: Reconstructed content
                - collab_recon: Reconstructed collaborative (targets weighted_collab in DHR mode)
                - weighted_collab_emb: Gate-weighted collab embedding (for DHR reconstruction target)
                - z_q: Quantized latent (if return_codes=True)
                - quantized_codes: List of codes per layer (if return_codes=True)
                - encoding_indices: List of indices per layer (if return_codes=True)
                - codebook_loss: Codebook loss
                - perplexities: List of perplexities
                - predictions: Tag predictions (if classifiers available)
        """
        # Encode (get weighted_collab for DHR reconstruction target and gate for supervision)
        encode_result = self.encode(
            content_emb, collab_emb, return_weighted_collab=True, return_gate=True
        )
        z, weighted_collab_emb, gate_values = encode_result

        # Quantize
        z_q, quantized_codes, encoding_indices, codebook_loss, perplexities = \
            self.quantize(z, temperature)

        # Decode
        content_recon, collab_recon = self.decode(z_q)

        # Build output dictionary
        output_dict = {
            'content_recon': content_recon,
            'collab_recon': collab_recon,
            'weighted_collab_emb': weighted_collab_emb,  # DHR target: denoised collab
            'gate_values': gate_values,
            'codebook_loss': codebook_loss,
            'perplexities': perplexities
        }

        # Add codes if requested
        if return_codes:
            output_dict['z_q'] = z_q
            output_dict['quantized_codes'] = quantized_codes
            output_dict['encoding_indices'] = encoding_indices

        # Add tag predictions if classifiers available
        if self.classifiers is not None:
            predictions = self.classify(quantized_codes)
            output_dict['predictions'] = predictions

        return output_dict

    def get_codebooks(self) -> List[torch.Tensor]:
        """
        Get all codebook tensors for anchor loss computation.

        Returns:
            codebooks: List of codebook tensors [C1, C2, C3]
        """
        codebooks = []
        for quantizer in self.quantizers:
            if hasattr(quantizer, 'embedding'):
                if isinstance(quantizer.embedding, nn.Parameter):
                    codebooks.append(quantizer.embedding)
                elif isinstance(quantizer.embedding, nn.Embedding):
                    codebooks.append(quantizer.embedding.weight)
                else:
                    raise ValueError(f"Unknown embedding type: {type(quantizer.embedding)}")
            else:
                raise ValueError("Quantizer has no embedding attribute")
        return codebooks

    def generate_semantic_ids(
        self,
        content_emb: torch.Tensor,
        collab_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Generate semantic IDs for items.

        Args:
            content_emb: Content embeddings (batch_size, 768)
            collab_emb: Collaborative embeddings (batch_size, 64)

        Returns:
            semantic_ids: Hierarchical IDs (batch_size, n_layers)
        """
        self.eval()
        with torch.no_grad():
            z = self.encode(content_emb, collab_emb, return_weighted_collab=False)
            _, _, encoding_indices, _, _ = self.quantize(z)

            # Stack indices to form IDs
            semantic_ids = torch.stack(encoding_indices, dim=1)  # (B, n_layers)

        return semantic_ids

    def get_codebook_sizes(self) -> List[int]:
        """
        Get codebook sizes for each layer.

        Returns:
            codebook_sizes: List of codebook sizes per layer
        """
        return self.n_embed_per_layer
