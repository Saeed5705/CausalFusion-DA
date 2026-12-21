"""Explicit registered/native-resize protocols; target training labels stay hidden."""
import json
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

def geometry_mode_resize(mode,sizes):
    return mode=='native_resize' and len(sizes)==2 and sizes[0]!=sizes[1]

class Pairs(Dataset):
    def __init__(self, root, manifest, labeled, geometry_mode="registered"):
        self.root = Path(root).expanduser()
        raw = json.loads(Path(manifest).read_text())
        # Generated train/test registrations can reside in separate output roots.
        if isinstance(raw, dict) and raw.get('image_root'):
            self.root = Path(raw['image_root']).expanduser()
        if geometry_mode not in ('registered','native_resize'):
            raise ValueError('Unknown geometry mode')
        self.geometry_mode=geometry_mode
        coordinate=raw.get('coordinate_system') if isinstance(raw,dict) else None
        allowed=('registered_rgb',) if geometry_mode=='registered' else ('native_rgb','registered_rgb')
        if coordinate not in allowed:
            raise ValueError('Manifest coordinate_system is incompatible with the explicit geometry mode')
        self.classes = list(raw.get('classes', []))
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError('Manifest must declare a nonempty, unique ordered class list.')
        self.class_to_id = {name: i + 1 for i, name in enumerate(self.classes)}
        self.rows = raw['samples']
        if not self.rows:
            raise ValueError('Empty manifest')
        self.labeled = labeled
        self.sequence_ids={r['id']:r.get('sequence_id',r['id']) for r in self.rows}
        ids = [r['id'] for r in self.rows]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate sample IDs')
    def sequence_key(self, key):
        return self.sequence_ids[key]
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        paths = [self.root / row[k] for k in ('rgb', 'thermal')]
        images = []
        sizes = []
        for p in paths:
            with Image.open(p) as im:
                sizes.append(im.size)
                converted=im.convert('RGB')
                if len(images)==1 and geometry_mode_resize(self.geometry_mode,sizes):
                    # Dimensional compatibility only: boxes stay in native RGB coordinates.
                    converted=converted.resize(sizes[0],Image.Resampling.BILINEAR)
                images.append(pil_to_tensor(converted).float() / 255)
        if self.geometry_mode=='registered' and sizes[0] != sizes[1]:
            raise ValueError(f"{row['id']}: geometry mismatch; provide registered pairs")
        target = None
        if self.labeled:
            boxes = torch.tensor(row['boxes'], dtype=torch.float32).reshape(-1, 4)
            labels = torch.tensor(row['labels'], dtype=torch.int64)
            if len(labels) != len(boxes) or (labels < 1).any() or (labels > len(self.classes)).any():
                raise ValueError(f'labels must be foreground IDs in [1, {len(self.classes)}]')
            w, h = sizes[0]
            if len(boxes) and (not torch.isfinite(boxes).all() or
                (boxes[:, 2:] <= boxes[:, :2]).any() or (boxes < 0).any() or
                (boxes[:, [0, 2]] > w).any() or (boxes[:, [1, 3]] > h).any()):
                raise ValueError(f"{row['id']}: invalid XYXY boxes")
            target = {'boxes': boxes, 'labels': labels}
        return images[0], images[1], target, row['id']

def validate_disjoint(a, b):
    # Check resolved path overlap as well as IDs; sequence split remains author-controlled.
    pa = {str((a.root / r[k]).resolve()) for r in a.rows for k in ('rgb', 'thermal')}
    pb = {str((b.root / r[k]).resolve()) for r in b.rows for k in ('rgb', 'thermal')}
    if pa & pb:
        raise ValueError('Training/test image overlap detected')

def manifest_template():
    return {'coordinate_system': 'native_rgb', 'classes': ['person','car'], 'samples': [
        {'id': 'unique-frame-id', 'rgb': 'Vis/000001.png',
         'thermal': 'Ir/000001.png', 'boxes': [[10, 20, 50, 100]], 'labels': [1]}]}
