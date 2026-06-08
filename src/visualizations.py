"""
Comprehensive Visualization Module
Creates graphs, confusion matrices, heatmaps, and visual analyses
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import json
from pathlib import Path
import cv2

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class VisualizationGenerator:
    """Generate comprehensive visualizations for model evaluation"""
    
    def __init__(self, output_dir: str = "output/visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def plot_confusion_matrix(self, cm: np.ndarray, class_names: List[str], 
                             title: str = "Confusion Matrix", filename: str = "confusion_matrix.png"):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(10, 8))
        
        # Normalize for better visualization
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_percent, annot=cm, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Percentage'})
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_precision_recall_curve(self, precisions: List[float], recalls: List[float],
                                    ap: float = None, filename: str = "pr_curve.png"):
        """Plot precision-recall curve"""
        plt.figure(figsize=(10, 8))
        
        plt.plot(recalls, precisions, linewidth=2, label='PR Curve')
        plt.fill_between(recalls, precisions, alpha=0.2)
        
        if ap is not None:
            plt.title(f'Precision-Recall Curve (AP={ap:.3f})', fontsize=16, fontweight='bold')
        else:
            plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_confidence_distribution(self, confidences: List[float], 
                                     filename: str = "confidence_distribution.png"):
        """Plot confidence score distribution"""
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.hist(confidences, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Confidence Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Confidence Distribution', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        sorted_conf = sorted(confidences, reverse=True)
        plt.plot(sorted_conf, linewidth=2)
        plt.xlabel('Detection Index', fontsize=12)
        plt.ylabel('Confidence Score', fontsize=12)
        plt.title('Sorted Confidence Scores', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_class_distribution(self, predictions: List[Dict], ground_truth: List[Dict],
                               class_names: List[str], filename: str = "class_distribution.png"):
        """Plot class distribution heatmap"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Predicted classes
        pred_classes = [p['class'] for p in predictions]
        pred_counts = np.bincount(pred_classes, minlength=len(class_names))
        
        axes[0].barh(class_names, pred_counts, color='skyblue', edgecolor='black')
        axes[0].set_xlabel('Count', fontsize=12)
        axes[0].set_title('Predicted Class Distribution', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='x')
        
        # Ground truth classes
        gt_classes = [g['class'] for g in ground_truth]
        gt_counts = np.bincount(gt_classes, minlength=len(class_names))
        
        axes[1].barh(class_names, gt_counts, color='lightcoral', edgecolor='black')
        axes[1].set_xlabel('Count', fontsize=12)
        axes[1].set_title('Ground Truth Class Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_metrics_comparison(self, metrics: Dict, filename: str = "metrics_comparison.png"):
        """Plot bar chart comparing key metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Precision, Recall, F1
        ax = axes[0, 0]
        metric_names = ['Precision', 'Recall', 'F1-Score']
        values = [metrics.get('precision', 0), metrics.get('recall', 0), metrics.get('f1_score', 0)]
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        bars = ax.bar(metric_names, values, color=colors, edgecolor='black', alpha=0.7)
        ax.set_ylim([0, 1])
        ax.set_ylabel('Score', fontsize=11)
        ax.set_title('Core Metrics', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)
        
        # Detection Stats
        ax = axes[0, 1]
        detection_stats = ['TP', 'FP', 'FN']
        det_values = [metrics.get('true_positives', 0), metrics.get('false_positives', 0),
                     metrics.get('false_negatives', 0)]
        colors = ['#27ae60', '#e67e22', '#c0392b']
        bars = ax.bar(detection_stats, det_values, color=colors, edgecolor='black', alpha=0.7)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title('Detection Statistics', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, det_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(val)}', ha='center', va='bottom', fontsize=10)
        
        # Accuracy and Detection Rate
        ax = axes[1, 0]
        acc_metrics = ['Accuracy', 'Detection Rate', 'mAP']
        acc_values = [metrics.get('accuracy', 0), metrics.get('detection_rate', 0),
                     metrics.get('mAP', 0)]
        colors = ['#9b59b6', '#1abc9c', '#f39c12']
        bars = ax.bar(acc_metrics, acc_values, color=colors, edgecolor='black', alpha=0.7)
        ax.set_ylim([0, 1])
        ax.set_ylabel('Score', fontsize=11)
        ax.set_title('Additional Metrics', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, acc_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)
        
        # Summary text
        ax = axes[1, 1]
        ax.axis('off')
        summary_text = f"""
        PERFORMANCE SUMMARY
        ─────────────────────────
        Total Predictions: {metrics.get('total_predictions', 0)}
        Total Ground Truth: {metrics.get('total_ground_truth', 0)}
        Avg Confidence: {metrics.get('avg_confidence', 0):.3f}
        
        ─────────────────────────
        True Positives: {metrics.get('true_positives', 0)}
        False Positives: {metrics.get('false_positives', 0)}
        False Negatives: {metrics.get('false_negatives', 0)}
        
        ─────────────────────────
        Precision: {metrics.get('precision', 0):.3f}
        Recall: {metrics.get('recall', 0):.3f}
        F1-Score: {metrics.get('f1_score', 0):.3f}
        Accuracy: {metrics.get('accuracy', 0):.3f}
        mAP: {metrics.get('mAP', 0):.3f}
        """
        ax.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
               verticalalignment='center',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_class_metrics_heatmap(self, class_metrics: Dict, filename: str = "class_metrics_heatmap.png"):
        """Plot heatmap of per-class metrics"""
        if not class_metrics:
            return None
        
        classes = sorted(class_metrics.keys())
        metrics_data = []
        
        for cls in classes:
            cm = class_metrics[cls]
            metrics_data.append([
                cm.get('precision', 0),
                cm.get('recall', 0),
                cm.get('f1_score', 0),
                cm.get('tp', 0),
                cm.get('fp', 0),
                cm.get('fn', 0)
            ])
        
        metrics_array = np.array(metrics_data)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        im = ax.imshow(metrics_array.T, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(classes)))
        ax.set_yticks(np.arange(6))
        ax.set_xticklabels([f'Class {c}' for c in classes])
        ax.set_yticklabels(['Precision', 'Recall', 'F1-Score', 'TP', 'FP', 'FN'])
        
        # Rotate the tick labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        # Add text annotations
        for i in range(len(classes)):
            for j in range(6):
                val = metrics_array[i, j]
                color = "white" if val > 0.5 else "black"
                text = ax.text(i, j, f'{val:.2f}', ha="center", va="center",
                             color=color, fontsize=10, fontweight='bold')
        
        ax.set_title('Per-Class Metrics Heatmap', fontsize=14, fontweight='bold', pad=20)
        fig.colorbar(im, ax=ax, label='Value')
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_roc_curve(self, confidences: List[float], labels: List[int],
                      filename: str = "roc_curve.png"):
        """Plot ROC curve"""
        if len(set(labels)) < 2:
            return None
        
        from sklearn.metrics import roc_curve, auc
        
        fpr, tpr, _ = roc_curve(labels, confidences)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_detection_examples(self, images_dir: str, predictions: List[Dict],
                               ground_truth: List[Dict], image_paths: List[str],
                               max_images: int = 9, filename: str = "detection_examples.png"):
        """Plot detection examples with predictions and ground truth"""
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        axes = axes.flatten()
        
        for idx in range(min(max_images, len(image_paths))):
            ax = axes[idx]
            
            img_path = image_paths[idx]
            try:
                img = cv2.imread(img_path)
                if img is None:
                    ax.text(0.5, 0.5, 'Image not found', ha='center', va='center')
                    continue
                
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                
                # Get predictions and GT for this image (simplified)
                ax.set_title(f'Image {idx + 1}', fontsize=12, fontweight='bold')
                ax.axis('off')
            except Exception as e:
                ax.text(0.5, 0.5, f'Error: {str(e)[:30]}', ha='center', va='center', fontsize=9)
                ax.axis('off')
        
        # Hide unused subplots
        for idx in range(len(image_paths), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_loss_curves(self, epochs: List[int], train_loss: List[float], 
                        val_loss: List[float], filename: str = "loss_curves.png"):
        """Plot training and validation loss curves"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss curves
        axes[0].plot(epochs, train_loss, linewidth=2, label='Training Loss', marker='o', markersize=4)
        axes[0].plot(epochs, val_loss, linewidth=2, label='Validation Loss', marker='s', markersize=4)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Loss difference
        loss_diff = [abs(t - v) for t, v in zip(train_loss, val_loss)]
        axes[1].fill_between(epochs, loss_diff, alpha=0.3)
        axes[1].plot(epochs, loss_diff, linewidth=2, marker='o', markersize=4)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('|Train Loss - Val Loss|', fontsize=12)
        axes[1].set_title('Loss Difference', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_bbox_size_distribution(self, bboxes: List[List[float]], 
                                   filename: str = "bbox_size_distribution.png"):
        """Plot bounding box size distribution"""
        if not bboxes:
            return None
        
        widths = []
        heights = []
        areas = []
        
        for bbox in bboxes:
            if len(bbox) >= 4:
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                widths.append(w)
                heights.append(h)
                areas.append(w * h)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        axes[0].hist(widths, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        axes[0].set_xlabel('Width (pixels)', fontsize=11)
        axes[0].set_ylabel('Frequency', fontsize=11)
        axes[0].set_title('Bbox Width Distribution', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        axes[1].hist(heights, bins=30, edgecolor='black', alpha=0.7, color='lightcoral')
        axes[1].set_xlabel('Height (pixels)', fontsize=11)
        axes[1].set_ylabel('Frequency', fontsize=11)
        axes[1].set_title('Bbox Height Distribution', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        axes[2].hist(areas, bins=30, edgecolor='black', alpha=0.7, color='lightgreen')
        axes[2].set_xlabel('Area (pixels²)', fontsize=11)
        axes[2].set_ylabel('Frequency', fontsize=11)
        axes[2].set_title('Bbox Area Distribution', fontsize=12, fontweight='bold')
        axes[2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def generate_summary_dashboard(self, metrics: Dict, class_metrics: Dict,
                                  filename: str = "summary_dashboard.png"):
        """Generate a comprehensive summary dashboard"""
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Main metrics
        ax1 = fig.add_subplot(gs[0, :2])
        metric_names = ['Precision', 'Recall', 'F1', 'Accuracy', 'mAP']
        values = [
            metrics.get('precision', 0),
            metrics.get('recall', 0),
            metrics.get('f1_score', 0),
            metrics.get('accuracy', 0),
            metrics.get('mAP', 0)
        ]
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
        ax1.bar(metric_names, values, color=colors, edgecolor='black', alpha=0.7, width=0.6)
        ax1.set_ylim([0, 1])
        ax1.set_ylabel('Score', fontsize=11)
        ax1.set_title('Key Performance Metrics', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        for i, (name, val) in enumerate(zip(metric_names, values)):
            ax1.text(i, val + 0.02, f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
        
        # Detection stats
        ax2 = fig.add_subplot(gs[0, 2])
        stats = [metrics.get('true_positives', 0), metrics.get('false_positives', 0),
                metrics.get('false_negatives', 0)]
        labels = ['TP', 'FP', 'FN']
        colors = ['#27ae60', '#e67e22', '#c0392b']
        wedges, texts, autotexts = ax2.pie(stats, labels=labels, autopct='%1.1f%%',
                                           colors=colors, startangle=90)
        ax2.set_title('Detection Distribution', fontsize=12, fontweight='bold')
        
        # Total counts
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.axis('off')
        counts_text = f"""
        DATASET STATISTICS
        ─────────────────────
        Total Predictions: {metrics.get('total_predictions', 0)}
        Total Ground Truth: {metrics.get('total_ground_truth', 0)}
        Avg Confidence: {metrics.get('avg_confidence', 0):.3f}
        Detection Rate: {metrics.get('detection_rate', 0):.3f}
        """
        ax3.text(0.1, 0.5, counts_text, fontsize=10, family='monospace',
                verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        # Class-wise performance
        ax4 = fig.add_subplot(gs[1, 1:])
        if class_metrics:
            classes = sorted(class_metrics.keys())
            precisions = [class_metrics[c].get('precision', 0) for c in classes]
            recalls = [class_metrics[c].get('recall', 0) for c in classes]
            f1s = [class_metrics[c].get('f1_score', 0) for c in classes]
            
            x = np.arange(len(classes))
            width = 0.25
            
            ax4.bar(x - width, precisions, width, label='Precision', alpha=0.8)
            ax4.bar(x, recalls, width, label='Recall', alpha=0.8)
            ax4.bar(x + width, f1s, width, label='F1-Score', alpha=0.8)
            
            ax4.set_xlabel('Class', fontsize=11)
            ax4.set_ylabel('Score', fontsize=11)
            ax4.set_title('Per-Class Metrics', fontsize=12, fontweight='bold')
            ax4.set_xticks(x)
            ax4.set_xticklabels([f'Class {c}' for c in classes])
            ax4.legend(fontsize=9)
            ax4.grid(True, alpha=0.3, axis='y')
            ax4.set_ylim([0, 1.1])
        
        # Additional info
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis('off')
        info_text = f"""
        MODEL PERFORMANCE ANALYSIS
        ═════════════════════════════════════════════════════════════════════════════════════
        
        Precision: {metrics.get('precision', 0):.3f} → Out of {metrics.get('true_positives', 0) + metrics.get('false_positives', 0)} predictions, 
                                    {metrics.get('true_positives', 0)} were correct
        
        Recall: {metrics.get('recall', 0):.3f} → Out of {metrics.get('true_positives', 0) + metrics.get('false_negatives', 0)} ground truth objects,
                                    {metrics.get('true_positives', 0)} were detected
        
        F1-Score: {metrics.get('f1_score', 0):.3f} → Harmonic mean of Precision and Recall
        
        Accuracy: {metrics.get('accuracy', 0):.3f} → Overall correctness of predictions
        
        mAP: {metrics.get('mAP', 0):.3f} → Mean Average Precision across all classes
        """
        ax5.text(0.05, 0.5, info_text, fontsize=10, family='monospace',
                verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
        
        plt.suptitle('Model Evaluation Summary Dashboard', fontsize=16, fontweight='bold', y=0.995)
        
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
