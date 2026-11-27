import copy
import cv2
import torch
import torch.nn as nn
import torchvision.ops as tv_ops
from ultralytics import YOLO
from rapidocr_onnxruntime import RapidOCR


# Unified Dual-Head YOLO11n with Hard Parameter Sharing
class UnifiedDualHeadYOLO11n(nn.Module):
    def __init__(self, weights="yolo11n.pt"):
        super().__init__()
        base = YOLO(weights).model
        
        # Shared Backbone + Neck (Layers 0..22)
        self.backbone_neck = base.model[:-1]
        
        # Head A: Pre-trained 80-class COCO object head (Layer 23)
        self.head_a = base.model[-1]
        self.feat_indices = self.head_a.f  # Neck feature layers [P3, P4, P5]

        # Head B: 1-class text region detection head
        self.head_b = copy.deepcopy(self.head_a)
        self.head_b.nc = 1
        self.head_b.no = self.head_b.nc + self.head_b.reg_max * 4
        for branch in self.head_b.cv3:
            in_ch = branch[-1].in_channels
            branch[-1] = nn.Conv2d(in_ch, 1, kernel_size=1)

        # Freeze Backbone, Neck, and Head A (zero catastrophic forgetting)
        for p in self.backbone_neck.parameters():
            p.requires_grad = False
        for p in self.head_a.parameters():
            p.requires_grad = False

        # Head B remains trainable for text region localization
        for p in self.head_b.parameters():
            p.requires_grad = True

    def forward(self, x):
        # Shared feature extraction runs once for the whole image
        feats = []
        for layer in self.backbone_neck:
            if layer.f != -1:
                x = feats[layer.f] if isinstance(layer.f, int) else [
                    x if j == -1 else feats[j] for j in layer.f
                ]
            x = layer(x)
            feats.append(x)

        # Multi-scale neck feature maps [P3, P4, P5]
        shared_features = [feats[idx] for idx in self.feat_indices]

        # Simultaneous forward pass for both heads
        obj_preds = self.head_a([f.clone() for f in shared_features])
        txt_preds = self.head_b([f.clone() for f in shared_features])
        return obj_preds, txt_preds


if __name__ == "__main__":
    print("=" * 65)
    print(" UNIFIED DUAL-HEAD YOLO11n: SINGLE MODEL FORWARD PASS")
    print("=" * 65)

    # Load unified model and pre-trained class names
    model = UnifiedDualHeadYOLO11n("yolo11n.pt").eval()
    class_names = YOLO("yolo11n.pt").names

    # Load and prepare input image: (1, 3, 640, 640)
    image_path = "sample.jpg"
    image = cv2.imread(image_path)
    orig_h, orig_w = image.shape[:2]
    img_resized = cv2.resize(image, (640, 640))
    input_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    # Execute single forward pass
    print("[*] Running single forward pass through Unified Model...")
    with torch.no_grad():
        obj_out, txt_out = model(input_tensor)

    # Parameter audit
    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_p = total_p - trainable_p

    print("\n[+] Parameter Breakdown (Hard Parameter Sharing):")
    print(f"    - Total Parameters    : {total_p:,}")
    print(f"    - Frozen Parameters   : {frozen_p:,} ({frozen_p/total_p*100:.1f}%) [Backbone + Head A]")
    print(f"    - Trainable Parameters: {trainable_p:,} ({trainable_p/total_p*100:.1f}%) [Head B only]")

    print("\n[+] Simultaneous Output Tensors:")
    print(f"    - Head A (Objects)     : {tuple(obj_out[0].shape)} -> [1, 84, 8400]")
    print(f"    - Head B (Text Region) : {tuple(txt_out[0].shape)} -> [1, 5, 8400]")

    # Decode Head A tensor predictions (Objects)
    pred = obj_out[0][0].transpose(0, 1)  # (8400, 84)
    raw_boxes = pred[:, :4]
    scores, cls_ids = pred[:, 4:].max(dim=1)

    # Filter by confidence threshold
    mask = scores > 0.5
    boxes, scores, cls_ids = raw_boxes[mask], scores[mask], cls_ids[mask]

    # Convert coordinates (cx, cy, w, h) -> (x1, y1, x2, y2)
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = (cx - w / 2) * (orig_w / 640.0)
    y1 = (cy - h / 2) * (orig_h / 640.0)
    x2 = (cx + w / 2) * (orig_w / 640.0)
    y2 = (cy + h / 2) * (orig_h / 640.0)
    xyxy = torch.stack([x1, y1, x2, y2], dim=1)

    # Apply Non-Maximum Suppression (NMS)
    keep = tv_ops.nms(xyxy, scores, iou_threshold=0.45)

    print("\n[+] Head A Detections (Decoded directly from tensor):")
    for idx in keep:
        cls_name = class_names[int(cls_ids[idx])]
        conf = float(scores[idx])
        box = xyxy[idx].int().tolist()
        print(f"    - Object: {cls_name:<10} (Confidence: {conf:.2f}) at {box}")
        
        # Draw blue box for Head A detections
        cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (255, 140, 0), 2)
        cv2.putText(image, f"Head A: {cls_name} {conf:.2f}", (box[0], max(20, box[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 140, 0), 2)

    # Overlay Head B target boxes (Teacher pseudo-labels for training)
    ocr = RapidOCR()
    ocr_boxes, _ = ocr.text_det(image)
    if ocr_boxes is not None:
        for box in ocr_boxes:
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            bx1, by1, bx2, by2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            
            # Draw red box for Head B target
            cv2.rectangle(image, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            cv2.putText(image, "Head B Target: text_region", (bx1, max(20, by1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    # Save output image
    output_path = "output.jpg"
    cv2.imwrite(output_path, image)

    print("\n" + "=" * 65)
    print(f"[✓] Single unified model pass verified successfully.")
    print(f"[✓] Output saved to: {output_path}")
    print("=" * 65)
