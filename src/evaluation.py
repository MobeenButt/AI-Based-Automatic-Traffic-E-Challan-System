"""
Comprehensive Model Evaluation Module
Generates metrics, confusion matrices, and analysis for YOLOv8 models
"""

import os
import numpy as np
import cv2
import json
from pathlib import Path
from typing import Dict, List, Tuple
import pickle
from collections import defaultdict

from ultralytics import YOLO
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    accuracy_score, precision_recall_curve, average_precision_score,
    classification_report, roc_curve, auc
)


class ModelEvaluator:
    """Base evaluator for YOLOv8 models"""
    
    def __init__(self, model_path: str, data_yaml: str, conf_threshold: float = 0.5):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to trained model (.pt file)
            data_yaml: Path to data.yaml with dataset info
            conf_threshold: Confidence threshold for predictions
        """
        self.model = YOLO(model_path)
        self.model_path = model_path
        self.data_yaml = data_yaml
        self.conf_threshold = conf_threshold
        self.results = {
            'predictions': [],
            'ground_truth': [],
            'confidences': [],
            'class_names': [],
            'image_paths': [],
            'detection_results': []
        }
        
    def load_dataset_info(self) -> Dict:
        """Load dataset information from data.yaml"""
        import yaml
        with open(self.data_yaml, 'r') as f:
            return yaml.safe_load(f)
    
    def get_image_paths(self, data_dir: str) -> List[str]:
        """Get all image paths from a directory"""
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        images = []
        for ext in valid_extensions:
            images.extend(Path(data_dir).glob(f'*{ext}'))
            images.extend(Path(data_dir).glob(f'*{ext.upper()}'))
        return sorted([str(p) for p in images])
    
    def evaluate_on_test_set(self, test_images_dir: str, test_labels_dir: str) -> Dict:
        """
        Evaluate model on test set with ground truth labels
        
        Args:
            test_images_dir: Directory containing test images
            test_labels_dir: Directory containing YOLO format labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        image_paths = self.get_image_paths(test_images_dir)
        
        all_predictions = []
        all_ground_truth = []
        all_confidences = []
        image_metrics = []
        
        print(f"[INFO] Evaluating on {len(image_paths)} test images...")
        
        for idx, img_path in enumerate(image_paths):
            if (idx + 1) % 10 == 0:
                print(f"  Progress: {idx + 1}/{len(image_paths)}")
            
            # Run inference
            results = self.model(img_path, conf=self.conf_threshold, verbose=False)[0]
            
            # Get predictions
            img_predictions = []
            img_confidences = []
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                img_predictions.append({
                    'class': cls_id,
                    'confidence': conf,
                    'bbox': bbox.tolist()
                })
                img_confidences.append(conf)
            
            # Load ground truth
            label_file = Path(test_labels_dir) / (Path(img_path).stem + '.txt')
            img_ground_truth = []
            if label_file.exists():
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            img_ground_truth.append({
                                'class': cls_id,
                                'bbox': [float(x) for x in parts[1:5]]
                            })
            
            all_predictions.extend(img_predictions)
            all_ground_truth.extend(img_ground_truth)
            all_confidences.extend(img_confidences)
            
            self.results['image_paths'].append(img_path)
            self.results['detection_results'].append({
                'predictions': img_predictions,
                'ground_truth': img_ground_truth
            })
        
        self.results['predictions'] = all_predictions
        self.results['ground_truth'] = all_ground_truth
        self.results['confidences'] = all_confidences
        
        return self._compute_metrics()
    
    def _compute_metrics(self) -> Dict:
        """Compute evaluation metrics from results"""
        metrics = {}
        
        predictions = self.results['predictions']
        ground_truth = self.results['ground_truth']
        
        # Basic counts
        metrics['total_predictions'] = len(predictions)
        metrics['total_ground_truth'] = len(ground_truth)
        metrics['avg_confidence'] = np.mean(self.results['confidences']) if self.results['confidences'] else 0
        
        # Detection rate
        if ground_truth:
            metrics['detection_rate'] = min(len(predictions) / len(ground_truth), 1.0)
        else:
            metrics['detection_rate'] = 0
        
        # IoU-based matching and metrics
        matched_predictions, matched_ground_truth = self._match_predictions_gt(
            predictions, ground_truth
        )
        
        metrics['true_positives'] = len(matched_predictions)
        metrics['false_positives'] = len(predictions) - len(matched_predictions)
        metrics['false_negatives'] = len(ground_truth) - len(matched_ground_truth)
        
        # Calculate class-wise metrics
        metrics['class_metrics'] = self._compute_class_metrics(
            matched_predictions, matched_ground_truth
        )
        
        # Overall metrics
        tp = metrics['true_positives']
        fp = metrics['false_positives']
        fn = metrics['false_negatives']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1_score'] = f1
        metrics['accuracy'] = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
        
        # mAP calculation
        metrics['mAP'] = self._compute_mAP()
        
        return metrics
    
    def _match_predictions_gt(self, predictions: List, ground_truth: List, 
                               iou_threshold: float = 0.5) -> Tuple[List, List]:
        """Match predictions to ground truth using IoU"""
        matched_preds = []
        matched_gt = []
        used_gt = set()
        
        # Sort predictions by confidence
        sorted_preds = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
        
        for pred in sorted_preds:
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(ground_truth):
                if gt_idx in used_gt:
                    continue
                
                iou = self._compute_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold:
                matched_preds.append(pred)
                matched_gt.append(ground_truth[best_gt_idx])
                used_gt.add(best_gt_idx)
        
        return matched_preds, matched_gt
    
    @staticmethod
    def _compute_iou(bbox1: List, bbox2: List) -> float:
        """Compute IoU between two bounding boxes (normalized coordinates)"""
        try:
            # bbox format: [x1, y1, x2, y2] or [x, y, w, h]
            if len(bbox1) == 4 and len(bbox2) == 4:
                if bbox1[2] < bbox1[0] or bbox1[3] < bbox1[1]:
                    return 0
                if bbox2[2] < bbox2[0] or bbox2[3] < bbox2[1]:
                    return 0
                
                x1_inter = max(bbox1[0], bbox2[0])
                y1_inter = max(bbox1[1], bbox2[1])
                x2_inter = min(bbox1[2], bbox2[2])
                y2_inter = min(bbox1[3], bbox2[3])
                
                if x2_inter < x1_inter or y2_inter < y1_inter:
                    return 0
                
                inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
                
                bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
                bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
                
                union_area = bbox1_area + bbox2_area - inter_area
                
                if union_area == 0:
                    return 0
                
                return inter_area / union_area
        except:
            return 0
    
    def _compute_class_metrics(self, matched_preds: List, matched_gt: List) -> Dict:
        """Compute metrics per class"""
        class_metrics = defaultdict(lambda: {
            'tp': 0, 'fp': 0, 'fn': 0, 'predictions': 0
        })
        
        for pred in matched_preds:
            cls = pred['class']
            class_metrics[cls]['tp'] += 1
        
        # Count FP by class
        for pred in self.results['predictions']:
            if pred not in matched_preds:
                cls = pred['class']
                class_metrics[cls]['fp'] += 1
                class_metrics[cls]['predictions'] += 1
        
        # Count FN by class
        for gt in self.results['ground_truth']:
            if gt not in matched_gt:
                cls = gt['class']
                class_metrics[cls]['fn'] += 1
        
        # Compute metrics per class
        for cls in class_metrics:
            cm = class_metrics[cls]
            tp, fp, fn = cm['tp'], cm['fp'], cm['fn']
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            class_metrics[cls]['precision'] = precision
            class_metrics[cls]['recall'] = recall
            class_metrics[cls]['f1_score'] = f1
        
        return dict(class_metrics)
    
    def _compute_mAP(self) -> float:
        """Compute mean Average Precision"""
        try:
            # Use YOLO's built-in validation if available
            results = self.model.val(data=self.data_yaml, verbose=False)
            return float(results.results_dict.get('metrics/mAP50', 0))
        except:
            return 0.0
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix for predictions vs ground truth"""
        predictions = self.results['predictions']
        ground_truth = self.results['ground_truth']
        
        matched_preds, matched_gt = self._match_predictions_gt(predictions, ground_truth)
        
        # Create lists of true and predicted classes
        true_classes = [gt['class'] for gt in matched_gt]
        pred_classes = [pred['class'] for pred in matched_preds]
        
        # Add unmatched predictions as false positives to background class
        for pred in predictions:
            if pred not in matched_preds:
                pred_classes.append(pred['class'])
                true_classes.append(-1)  # -1 for background/false positive
        
        if not true_classes or not pred_classes:
            return np.array([[0]])
        
        return confusion_matrix(true_classes, pred_classes)
    
    def save_results(self, output_path: str):
        """Save evaluation results to file"""
        os.makedirs(output_path, exist_ok=True)
        
        # Save metrics as JSON
        metrics_file = os.path.join(output_path, 'metrics.json')
        metrics_data = {
            'model_path': self.model_path,
            'confidence_threshold': self.conf_threshold,
            'metrics': self._compute_metrics()
        }
        
        with open(metrics_file, 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        # Save results as pickle for later use
        results_file = os.path.join(output_path, 'evaluation_results.pkl')
        with open(results_file, 'wb') as f:
            pickle.dump(self.results, f)
        
        print(f"[INFO] Results saved to {output_path}")
        return metrics_file, results_file


class HelmetEvaluator(ModelEvaluator):
    """Specialized evaluator for helmet detection model"""
    pass


class PlateEvaluator(ModelEvaluator):
    """Specialized evaluator for plate detection model"""
    pass
