"""
Детекция объектов на изображениях листьев растений
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
from ultralytics import YOLO
import random


def read_yolo_annotations(label_path, img_width, img_height):
    """Чтение аннотаций в формате YOLO и конвертация в абсолютные координаты"""
    boxes = []
    classes = []
    
    if not label_path.exists():
        return boxes, classes
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split()
                class_id = int(parts[0])
                center_x = float(parts[1]) * img_width
                center_y = float(parts[2]) * img_height
                width = float(parts[3]) * img_width
                height = float(parts[4]) * img_height
                
                x1 = int(center_x - width / 2)
                y1 = int(center_y - height / 2)
                x2 = int(center_x + width / 2)
                y2 = int(center_y + height / 2)
                
                boxes.append([x1, y1, x2, y2])
                classes.append(class_id)
    
    return boxes, classes


def visualize_image_with_boxes(img_path, label_path, class_names):
    """Визуализация изображения с bounding boxes и метками классов"""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_height, img_width = img.shape[:2]
    
    boxes, classes = read_yolo_annotations(label_path, img_width, img_height)
    
    for box, cls in zip(boxes, classes):
        x1, y1, x2, y2 = box
        color = (255, 0, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = class_names.get(cls, f"Class {cls}")
        cv2.putText(img, label, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return img, boxes, classes


def compare_prediction_ground_truth(img_path, label_path, model, class_names):
    """Сравнение предсказаний модели с ground truth"""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_height, img_width = img.shape[:2]
    
    results = model(str(img_path))
    gt_boxes, gt_classes = read_yolo_annotations(label_path, img_width, img_height)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    img_gt = img.copy()
    for box, cls in zip(gt_boxes, gt_classes):
        x1, y1, x2, y2 = box
        cv2.rectangle(img_gt, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = class_names.get(cls, f"Class {cls}")
        cv2.putText(img_gt, label, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    axes[0].imshow(img_gt)
    axes[0].set_title(f"Ground Truth ({len(gt_boxes)} объектов)", fontsize=12)
    axes[0].axis('off')
    
    annotated_img = results[0].plot()
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    
    axes[1].imshow(annotated_img_rgb)
    axes[1].set_title(f"Предсказания модели ({len(results[0].boxes)} объектов)", fontsize=12)
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('comparison_result.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    return results


def main():
    """Основная функция для обучения и оценки модели детекции объектов"""
    
    with open('data/dataset.yaml', 'r', encoding='utf-8') as f:
        dataset_config = yaml.safe_load(f)
    
    class_names = dataset_config['names']
    print(f"\nДатасет: {dataset_config['nc']} классов")
    
    train_images = list(Path('data/images/train').glob('*.jpg'))
    val_images = list(Path('data/images/val').glob('*.jpg'))
    train_labels = list(Path('data/labels/train').glob('*.txt'))
    
    print(f"Обучающая выборка: {len(train_images)} изображений")
    print(f"Валидационная выборка: {len(val_images)} изображений")
    
    class_counts = {i: 0 for i in range(dataset_config['nc'])}
    for label_path in train_labels:
        with open(label_path, 'r') as f:
            for line in f:
                if line.strip():
                    class_id = int(line.split()[0])
                    class_counts[class_id] += 1
    
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    print("\nТоп-5 классов:")
    for class_id, count in sorted_classes[:5]:
        print(f"  {class_names[class_id]}: {count} объектов")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    sample_indices = random.sample(range(len(train_images)), 6)
    
    for idx, sample_idx in enumerate(sample_indices):
        img_path = train_images[sample_idx]
        label_path = Path('data/labels/train') / (img_path.stem + '.txt')
        img, boxes, classes = visualize_image_with_boxes(img_path, label_path, class_names)
        axes[idx].imshow(img)
        axes[idx].axis('off')
        unique_classes = list(set(classes))
        class_labels = [class_names[c] for c in unique_classes]
        title = f"{', '.join(class_labels[:2])}" + ("..." if len(class_labels) > 2 else "")
        axes[idx].set_title(title, fontsize=10)
    
    plt.tight_layout()
    plt.savefig('train_samples.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    top_15_classes = sorted_classes[:15]
    class_ids = [c[0] for c in top_15_classes]
    counts = [c[1] for c in top_15_classes]
    class_labels = [class_names[cid] for cid in class_ids]
    
    plt.figure(figsize=(14, 8))
    plt.barh(range(len(class_labels)), counts)
    plt.yticks(range(len(class_labels)), class_labels)
    plt.xlabel('Количество объектов')
    plt.title('Распределение классов (топ-15)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    dataset_config_local = dataset_config.copy()
    dataset_config_local['path'] = os.path.abspath('data')
    with open('data/dataset_local.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(dataset_config_local, f, default_flow_style=False, allow_unicode=True)
    
    model = YOLO('yolov8n.pt')
    
    print("\nНачало обучения (50 эпох, batch=16, device=cpu)")
    model.train(
        data='data/dataset_local.yaml',
        epochs=50,
        imgsz=640,
        batch=16,
        device='cpu',
        project='runs/detect',
        name='plantdoc_yolov8',
        save=True,
        plots=True,
        verbose=False
    )
    
    
    best_model_path = 'runs/detect/plantdoc_yolov8/weights/best.pt'
    if os.path.exists(best_model_path):
        model = YOLO(best_model_path)
    
    metrics = model.val(data='data/dataset_local.yaml', verbose=False)
    
    print("\nМетрики на валидационной выборке:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    
    sample_val_images = random.sample(val_images, 6)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, img_path in enumerate(sample_val_images):
        results = model(str(img_path))
        annotated_img = results[0].plot()
        annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
        axes[idx].imshow(annotated_img_rgb)
        axes[idx].axis('off')
        axes[idx].set_title(f"Обнаружено: {len(results[0].boxes)}", fontsize=10)
    
    plt.tight_layout()
    plt.savefig('predictions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    sample_img = random.choice(val_images)
    sample_label = Path('data/labels/val') / (sample_img.stem + '.txt')
    compare_prediction_ground_truth(sample_img, sample_label, model, class_names)

if __name__ == "__main__":
    main()
