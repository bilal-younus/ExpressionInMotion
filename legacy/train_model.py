"""
RUN THIS ON YOUR OWN MACHINE (needs internet + ideally a GPU).
Not runnable in this sandbox -- no network access here to install
torch/download pretrained weights.

Pipeline:
  1. Load frame sequences per (expression, actor, cam) folder.
  2. Extract per-frame features with a pretrained CNN backbone (ResNet18,
     downloaded once via torchvision -- needs internet the first time).
  3. Feed the sequence of features into a small GRU (temporal model) that
     classifies the expression from the whole sequence, not one frame.
  4. Save the trained model -- used later to drive the explanation step.

Install first:
  pip install torch torchvision --break-system-packages

Expected folder layout (adjust ROOT_DIR to match your download):
  ROOT_DIR/
    agree_continue/cam1/*.png, cam2/*.png, ...
    clueless/cam1/*.png, ...
    confusion/...
    disagree/...
    disgust/...
    happy/...
    pleasant_surprise/...
    sad/...
    thinking_memory/...
"""
import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

import os
BASE_DIR = os.path.expanduser("~/Downloads/Douglaus")
ACTOR_DIRS = [
    os.path.join(BASE_DIR, "Emotions1"),
    os.path.join(BASE_DIR, "Emotions2"),
    os.path.join(BASE_DIR, "Emotions3"),
    os.path.join(BASE_DIR, "Emotions4"),
    os.path.join(BASE_DIR, "Emotions5"),
]  # actors WITH cam1-cam5 subfolders (small DB)

LARGE_DB_ACTOR_DIRS = [
    os.path.join(BASE_DIR, "Emotions6"),
]  # actors WITH SubsetNN subfolders, no cam subfolder (large DB, single camera)

# Large-DB expression folder name -> one of the 9 CLASSES below.
# This is an approximate grouping (fine-grained -> coarse) -- worth
# flagging as an approximation, not a perfect match, when presenting results.
LARGE_DB_MAPPING = {
    "agree_considered": "agree_continue", "agree_continue": "agree_continue",
    "agree_pure": "agree_continue", "agree_reluctant": "agree_continue",
    "confused": "confusion",
    "disagree_considered": "disagree", "disagree_pure": "disagree",
    "disagree_reluctant": "disagree",
    "disgust": "disgust",
    "happy_achievement": "happy", "happy_laughing": "happy",
    "happy_satiated": "happy", "happy_schadenfreude": "happy",
    "sad": "sad",
    "thinking_considering": "thinking_memory",
    "thinking_problemsolving": "thinking_memory",
    "i_do_not_know": "clueless", "i_do_not_understand": "clueless",
    "impressed": "pleasant_surprise",
}
CLASSES = ["agree_continue", "clueless", "confusion", "disagree",
           "disgust", "happy", "pleasant_surprise", "sad", "thinking_memory"]
SEQ_LEN = 8          # frames sampled per sequence (evenly spaced neutral->peak)
BATCH_SIZE = 4
EPOCHS = 15
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():  # Apple Silicon (M1/M2/M3/M4) GPU
    DEVICE = "mps"
else:
    DEVICE = "cpu"
print(f"Using device: {DEVICE}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def sample_sequence(frame_paths, n=SEQ_LEN):
    """Evenly sample n frames across the full sequence (keeps neutral->peak arc)."""
    frame_paths = sorted(frame_paths)
    if len(frame_paths) <= n:
        return frame_paths
    idx = [round(i * (len(frame_paths) - 1) / (n - 1)) for i in range(n)]
    return [frame_paths[i] for i in idx]


class ExpressionSequenceDataset(Dataset):
    def __init__(self, small_db_dirs=None, large_db_dirs=None):
        self.samples = []  # (list_of_frame_paths, label_idx)
        small_db_dirs = small_db_dirs or []
        large_db_dirs = large_db_dirs or []

        # small DB: root/expression/camN/*.png
        for root_dir in small_db_dirs:
            for label_idx, cls in enumerate(CLASSES):
                cls_dir = os.path.join(root_dir, cls)
                if not os.path.isdir(cls_dir):
                    continue
                for cam_dir in glob.glob(os.path.join(cls_dir, "cam*")):
                    frames = glob.glob(os.path.join(cam_dir, "*.png"))
                    if len(frames) >= 2:
                        self.samples.append((sample_sequence(frames), label_idx))

        # large DB: root/Subset NN/expression_name/*.png (single camera, no cam subfolder)
        for root_dir in large_db_dirs:
            for subset_dir in glob.glob(os.path.join(root_dir, "Subset*")):
                for expr_name in os.listdir(subset_dir):
                    expr_dir = os.path.join(subset_dir, expr_name)
                    if not os.path.isdir(expr_dir):
                        continue
                    mapped_cls = LARGE_DB_MAPPING.get(expr_name)
                    if mapped_cls is None:
                        continue  # skip expressions with no mapping to our 9 classes
                    label_idx = CLASSES.index(mapped_cls)
                    frames = glob.glob(os.path.join(expr_dir, "*.png"))
                    if len(frames) >= 2:
                        self.samples.append((sample_sequence(frames), label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        paths, label = self.samples[i]
        imgs = [transform(Image.open(p).convert("RGB")) for p in paths]
        while len(imgs) < SEQ_LEN:  # pad short sequences by repeating last frame
            imgs.append(imgs[-1])
        seq = torch.stack(imgs[:SEQ_LEN])  # (SEQ_LEN, 3, 224, 224)

        # Frame-differencing: subtract the first (neutral) frame from every
        # frame in the sequence. This strips out most identity/appearance
        # information (skin tone, face shape, lighting) and keeps mostly
        # the MOTION signal -- what actually changed as the expression
        # developed. This is the fix for the model learning "whose face is
        # this" instead of "what expression is this."
        seq = seq - seq[0:1]  # first frame becomes all zeros, rest are deltas

        return seq, label


class SequenceExpressionModel(nn.Module):
    def __init__(self, num_classes=len(CLASSES), hidden_size=128):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        backbone.fc = nn.Identity()  # output 512-dim features
        self.backbone = backbone
        for p in self.backbone.parameters():  # freeze backbone, train temporal head only
            p.requires_grad = False
        self.gru = nn.GRU(input_size=512, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):  # x: (B, T, 3, 224, 224)
        b, t, c, h, w = x.shape
        feats = self.backbone(x.view(b * t, c, h, w)).view(b, t, -1)  # (B, T, 512)
        _, hidden = self.gru(feats)  # hidden: (1, B, hidden_size)
        return self.classifier(hidden.squeeze(0))


def train():
    # Apples-to-apples test: same-dataset actor holdout (small DB only),
    # matching the earlier non-frame-diff run exactly, so we can isolate
    # whether frame-differencing alone improved generalization.
    train_dirs = ACTOR_DIRS[:-1]
    val_dirs = ACTOR_DIRS[-1:]

    train_set = ExpressionSequenceDataset(small_db_dirs=train_dirs)
    val_set = ExpressionSequenceDataset(small_db_dirs=val_dirs)
    print(f"Train: {len(train_set)} sequences from {len(train_dirs)} actor(s)")
    print(f"Val:   {len(val_set)} sequences from {len(val_dirs)} actor(s)")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    model = SequenceExpressionModel().to(DEVICE)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for seqs, labels in train_loader:
            seqs, labels = seqs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(seqs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (out.argmax(1) == labels).sum().item()
            total += labels.size(0)

        # validation pass (no gradient updates -- measures true generalization)
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for seqs, labels in val_loader:
                seqs, labels = seqs.to(DEVICE), labels.to(DEVICE)
                out = model(seqs)
                val_correct += (out.argmax(1) == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total if val_total > 0 else float("nan")

        print(f"Epoch {epoch+1}/{EPOCHS}  train_loss={total_loss/len(train_loader):.3f}  "
              f"train_acc={correct/total:.2%}  val_acc={val_acc:.2%}")

    torch.save(model.state_dict(), "expression_sequence_model.pt")
    print("Saved model to expression_sequence_model.pt")


if __name__ == "__main__":
    train()