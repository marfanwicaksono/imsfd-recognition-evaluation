"""
Unified model wrappers for SOTA face recognition models.

All models implement the same interface:
    - model.get_embedding(batch_tensor) -> normalized embedding tensor
    - model.name -> string identifier
    - model.input_size -> expected input size
"""

import os
from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbones import iresnet50, iresnet100
from backbones.adaface_ir import adaface_ir50, adaface_ir100


WEIGHTS_DIR = Path(__file__).parent / "weights"


class FaceModel(ABC):
    """Base interface for face recognition models."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def input_size(self) -> int:
        ...

    @abstractmethod
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized embedding from preprocessed batch.
        Args:
            x: (B, 3, H, W) tensor, normalized to [-1, 1]
        Returns:
            (B, embedding_dim) L2-normalized embeddings
        """
        ...

    @abstractmethod
    def to(self, device):
        ...

    def get_net(self) -> nn.Module:
        """Return the underlying nn.Module (for param counting, FLOPs, etc.)."""
        return self.model


class FaceNetModel(FaceModel):
    """FaceNet with InceptionResNetV1 backbone (via facenet-pytorch).
    Pretrained on VGGFace2. 512-dim embeddings. Input: 160x160.
    """

    def __init__(self, pretrained="vggface2"):
        from facenet_pytorch import InceptionResnetV1
        self.model = InceptionResnetV1(pretrained=pretrained).eval()
        self._pretrained = pretrained

    @property
    def name(self):
        return f"FaceNet ({self._pretrained})"

    @property
    def input_size(self):
        return 160

    def get_embedding(self, x):
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def to(self, device):
        self.model = self.model.to(device)
        return self


class FaceNetCasiaModel(FaceModel):
    """FaceNet pretrained on CASIA-WebFace."""

    def __init__(self):
        from facenet_pytorch import InceptionResnetV1
        self.model = InceptionResnetV1(pretrained="casia-webface").eval()

    @property
    def name(self):
        return "FaceNet (CASIA)"

    @property
    def input_size(self):
        return 160

    def get_embedding(self, x):
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def to(self, device):
        self.model = self.model.to(device)
        return self


class ArcFaceModel(FaceModel):
    """ArcFace with IResNet50 backbone.
    Pretrained on MS1MV2. 512-dim embeddings. Input: 112x112.
    """

    def __init__(self, weights_path=None):
        self.model = iresnet50(num_features=512, dropout=0.0)
        if weights_path is None:
            weights_path = WEIGHTS_DIR / "arcface_r50.pth"
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            print(f"  Loaded ArcFace weights from {weights_path}")
        else:
            raise FileNotFoundError(
                f"ArcFace weights not found at {weights_path}. "
                f"Run: python download_weights.py"
            )
        self.model.eval()

    @property
    def name(self):
        return "ArcFace (R50, MS1MV2)"

    @property
    def input_size(self):
        return 112

    def get_embedding(self, x):
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def to(self, device):
        self.model = self.model.to(device)
        return self


class ArcFaceR100Model(FaceModel):
    """ArcFace with IResNet100 backbone.
    Pretrained on MS1MV2. 512-dim embeddings. Input: 112x112.
    """

    def __init__(self, weights_path=None):
        self.model = iresnet100(num_features=512, dropout=0.0)
        if weights_path is None:
            weights_path = WEIGHTS_DIR / "arcface_r100.pth"
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            print(f"  Loaded ArcFace-R100 weights from {weights_path}")
        else:
            raise FileNotFoundError(
                f"ArcFace-R100 weights not found at {weights_path}. "
                f"Run: python download_weights.py"
            )
        self.model.eval()

    @property
    def name(self):
        return "ArcFace (R100, MS1MV2)"

    @property
    def input_size(self):
        return 112

    def get_embedding(self, x):
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def to(self, device):
        self.model = self.model.to(device)
        return self


class AdaFaceModel(FaceModel):
    """AdaFace with IResNet100 backbone.
    Quality-adaptive margin. Pretrained on WebFace4M. 512-dim. Input: 112x112.
    """

    def __init__(self, weights_path=None):
        self.model = adaface_ir100(drop_ratio=0.4)
        if weights_path is None:
            weights_path = WEIGHTS_DIR / "adaface_ir100_webface4m.pth"
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu", weights_only=False)
            if "state_dict" in state:
                state = state["state_dict"]
            # Remove 'model.' prefix and filter out head (classifier) keys
            new_state = {}
            for k, v in state.items():
                new_key = k.replace("model.", "", 1) if k.startswith("model.") else k
                if not new_key.startswith("head"):
                    new_state[new_key] = v
            self.model.load_state_dict(new_state)
            print(f"  Loaded AdaFace weights from {weights_path}")
        else:
            raise FileNotFoundError(
                f"AdaFace weights not found at {weights_path}. "
                f"Run: python download_weights.py"
            )
        self.model.eval()

    @property
    def name(self):
        return "AdaFace (R100, WebFace4M)"

    @property
    def input_size(self):
        return 112

    def get_embedding(self, x):
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def to(self, device):
        self.model = self.model.to(device)
        return self


class AdaFaceR50Model(FaceModel):
    """AdaFace with IResNet50 backbone.
    Pretrained on MS1MV2. 512-dim. Input: 112x112.
    """

    def __init__(self, weights_path=None):
        self.model = adaface_ir50(drop_ratio=0.4)
        if weights_path is None:
            weights_path = WEIGHTS_DIR / "adaface_ir50_ms1mv2.pth"
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu", weights_only=False)
            if "state_dict" in state:
                state = state["state_dict"]
            new_state = {}
            for k, v in state.items():
                new_key = k.replace("model.", "", 1) if k.startswith("model.") else k
                if not new_key.startswith("head"):
                    new_state[new_key] = v
            self.model.load_state_dict(new_state)
            print(f"  Loaded AdaFace-R50 weights from {weights_path}")
        else:
            raise FileNotFoundError(
                f"AdaFace-R50 weights not found at {weights_path}. "
                f"Run: python download_weights.py"
            )
        self.model.eval()

    @property
    def name(self):
        return "AdaFace (R50, MS1MV2)"

    @property
    def input_size(self):
        return 112

    def get_embedding(self, x):
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def to(self, device):
        self.model = self.model.to(device)
        return self


class MagFaceModel(FaceModel):
    """MagFace with IResNet100 backbone.
    Magnitude-aware angular margin. Pretrained on MS1MV2. 512-dim. Input: 112x112.
    """

    def __init__(self, weights_path=None):
        self.model = iresnet100(num_features=512, dropout=0.0)
        if weights_path is None:
            weights_path = WEIGHTS_DIR / "magface_ir100_ms1mv2.pth"
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu", weights_only=False)
            if "state_dict" in state:
                state = state["state_dict"]
            # MagFace uses 'features.module.' prefix (DataParallel wrapped)
            # Only keep backbone keys (features.module.*), skip top-level fc (classifier)
            new_state = {}
            for k, v in state.items():
                if k.startswith("features.module."):
                    new_key = k[len("features.module."):]
                    new_state[new_key] = v
                elif k.startswith("features."):
                    new_key = k[len("features."):]
                    new_state[new_key] = v
            self.model.load_state_dict(new_state)
            print(f"  Loaded MagFace weights from {weights_path}")
        else:
            raise FileNotFoundError(
                f"MagFace weights not found at {weights_path}. "
                f"Run: python download_weights.py"
            )
        self.model.eval()

    @property
    def name(self):
        return "MagFace (R100, MS1MV2)"

    @property
    def input_size(self):
        return 112

    def get_embedding(self, x):
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def to(self, device):
        self.model = self.model.to(device)
        return self


class ElasticFaceModel(FaceModel):
    """ElasticFace with IResNet100 backbone.
    Elastic margin loss (Arc variant). Pretrained on MS1MV2. 512-dim. Input: 112x112.
    """

    def __init__(self, weights_path=None):
        self.model = iresnet100(num_features=512, dropout=0.0)
        if weights_path is None:
            weights_path = WEIGHTS_DIR / "elasticface_arc_r100.pth"
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            print(f"  Loaded ElasticFace weights from {weights_path}")
        else:
            raise FileNotFoundError(
                f"ElasticFace weights not found at {weights_path}. "
                f"Run: python download_weights.py"
            )
        self.model.eval()

    @property
    def name(self):
        return "ElasticFace-Arc (R100, MS1MV2)"

    @property
    def input_size(self):
        return 112

    def get_embedding(self, x):
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def to(self, device):
        self.model = self.model.to(device)
        return self


# Registry of available models
MODEL_REGISTRY = {
    "facenet_vgg2": FaceNetModel,
    "facenet_casia": FaceNetCasiaModel,
    "arcface_r50": ArcFaceModel,
    "arcface_r100": ArcFaceR100Model,
    "adaface_r100": AdaFaceModel,
    "adaface_r50": AdaFaceR50Model,
    "magface_r100": MagFaceModel,
    "elasticface_r100": ElasticFaceModel,
}


def get_model(name: str) -> FaceModel:
    """Instantiate a model by registry key."""
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name]()


def list_available_models() -> list[str]:
    """List models whose weights are available."""
    available = []
    # FaceNet models are always available (auto-download)
    available.extend(["facenet_vgg2", "facenet_casia"])

    weight_checks = {
        "arcface_r50": WEIGHTS_DIR / "arcface_r50.pth",
        "arcface_r100": WEIGHTS_DIR / "arcface_r100.pth",
        "adaface_r100": WEIGHTS_DIR / "adaface_ir100_webface4m.pth",
        "adaface_r50": WEIGHTS_DIR / "adaface_ir50_ms1mv2.pth",
        "magface_r100": WEIGHTS_DIR / "magface_ir100_ms1mv2.pth",
        "elasticface_r100": WEIGHTS_DIR / "elasticface_arc_r100.pth",
    }
    for key, path in weight_checks.items():
        if path.exists():
            available.append(key)
    return available
