"""
Detailed Performance Analysis Module
Computes comprehensive metrics and generates detailed analysis reports
"""

import numpy as np
import json
from typing import Dict, List, Tuple
from datetime import datetime
import statistics


class PerformanceAnalyzer:
    """Compute and analyze model performance metrics"""
    
    def __init__(self, metrics: Dict, class_metrics: Dict = None):
        self.metrics = metrics
        self.class_metrics = class_metrics or {}
        self.analysis_results = {}
        
    def compute_all_metrics(self) -> Dict:
        """Compute all performance analysis metrics"""
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'basic_metrics': self._analyze_basic_metrics(),
            'detection_quality': self._analyze_detection_quality(),
            'class_analysis': self._analyze_class_performance(),
            'statistical_analysis': self._compute_statistical_analysis(),
            'confidence_analysis': self._analyze_confidence(),
            'recommendations': self._generate_recommendations()
        }
        
        self.analysis_results = analysis
        return analysis
    
    def _analyze_basic_metrics(self) -> Dict:
        """Analyze basic metrics"""
        tp = self.metrics.get('true_positives', 0)
        fp = self.metrics.get('false_positives', 0)
        fn = self.metrics.get('false_negatives', 0)
        
        return {
            'precision': {
                'value': self.metrics.get('precision', 0),
                'interpretation': self._interpret_precision(self.metrics.get('precision', 0)),
                'formula': 'TP / (TP + FP)'
            },
            'recall': {
                'value': self.metrics.get('recall', 0),
                'interpretation': self._interpret_recall(self.metrics.get('recall', 0)),
                'formula': 'TP / (TP + FN)'
            },
            'f1_score': {
                'value': self.metrics.get('f1_score', 0),
                'interpretation': self._interpret_f1(self.metrics.get('f1_score', 0)),
                'formula': '2 * (Precision * Recall) / (Precision + Recall)'
            },
            'accuracy': {
                'value': self.metrics.get('accuracy', 0),
                'interpretation': self._interpret_accuracy(self.metrics.get('accuracy', 0)),
                'formula': 'TP / (TP + FP + FN)'
            },
            'mAP': {
                'value': self.metrics.get('mAP', 0),
                'interpretation': self._interpret_mAP(self.metrics.get('mAP', 0)),
                'formula': 'Mean Average Precision'
            }
        }
    
    def _interpret_precision(self, value: float) -> str:
        """Interpret precision score"""
        if value >= 0.95:
            return "Excellent - Very few false positives"
        elif value >= 0.85:
            return "Very Good - Few false positives"
        elif value >= 0.70:
            return "Good - Acceptable false positive rate"
        elif value >= 0.50:
            return "Fair - Moderate false positive rate"
        else:
            return "Poor - High false positive rate, needs improvement"
    
    def _interpret_recall(self, value: float) -> str:
        """Interpret recall score"""
        if value >= 0.95:
            return "Excellent - Detects almost all objects"
        elif value >= 0.85:
            return "Very Good - Detects most objects"
        elif value >= 0.70:
            return "Good - Detects majority of objects"
        elif value >= 0.50:
            return "Fair - Misses significant number of objects"
        else:
            return "Poor - Misses many objects, needs improvement"
    
    def _interpret_f1(self, value: float) -> str:
        """Interpret F1 score"""
        if value >= 0.90:
            return "Excellent - Balanced precision and recall"
        elif value >= 0.75:
            return "Very Good - Good balance"
        elif value >= 0.60:
            return "Good - Reasonable balance"
        elif value >= 0.40:
            return "Fair - Imbalanced precision/recall"
        else:
            return "Poor - Significant imbalance, needs tuning"
    
    def _interpret_accuracy(self, value: float) -> str:
        """Interpret accuracy"""
        if value >= 0.90:
            return "Excellent - High overall correctness"
        elif value >= 0.75:
            return "Very Good - Good overall performance"
        elif value >= 0.60:
            return "Good - Acceptable overall performance"
        elif value >= 0.40:
            return "Fair - Moderate performance issues"
        else:
            return "Poor - Significant performance issues"
    
    def _interpret_mAP(self, value: float) -> str:
        """Interpret mAP"""
        if value >= 0.80:
            return "Excellent - Superior object detection"
        elif value >= 0.60:
            return "Very Good - Strong object detection"
        elif value >= 0.40:
            return "Good - Reasonable object detection"
        elif value >= 0.20:
            return "Fair - Object detection needs improvement"
        else:
            return "Poor - Significant detection issues"
    
    def _analyze_detection_quality(self) -> Dict:
        """Analyze detection quality metrics"""
        tp = self.metrics.get('true_positives', 0)
        fp = self.metrics.get('false_positives', 0)
        fn = self.metrics.get('false_negatives', 0)
        total_predictions = self.metrics.get('total_predictions', 0)
        total_gt = self.metrics.get('total_ground_truth', 0)
        
        analysis = {
            'true_positives': {
                'count': tp,
                'percentage': (tp / max(total_predictions, 1)) * 100,
                'interpretation': 'Correctly detected objects'
            },
            'false_positives': {
                'count': fp,
                'percentage': (fp / max(total_predictions, 1)) * 100,
                'interpretation': 'Objects detected but not in ground truth',
                'severity': self._severity_level(fp / max(tp + fp, 1))
            },
            'false_negatives': {
                'count': fn,
                'percentage': (fn / max(total_gt, 1)) * 100,
                'interpretation': 'Ground truth objects not detected',
                'severity': self._severity_level(fn / max(tp + fn, 1))
            },
            'detection_rate': self.metrics.get('detection_rate', 0),
            'avg_confidence': self.metrics.get('avg_confidence', 0)
        }
        
        return analysis
    
    def _severity_level(self, ratio: float) -> str:
        """Determine severity level"""
        if ratio < 0.05:
            return "Very Low"
        elif ratio < 0.15:
            return "Low"
        elif ratio < 0.30:
            return "Medium"
        elif ratio < 0.50:
            return "High"
        else:
            return "Critical"
    
    def _analyze_class_performance(self) -> Dict:
        """Analyze per-class performance"""
        if not self.class_metrics:
            return {}
        
        analysis = {}
        
        for cls, metrics in self.class_metrics.items():
            analysis[f'class_{cls}'] = {
                'true_positives': metrics.get('tp', 0),
                'false_positives': metrics.get('fp', 0),
                'false_negatives': metrics.get('fn', 0),
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0),
                'f1_score': metrics.get('f1_score', 0),
                'performance_level': self._classify_performance(
                    metrics.get('f1_score', 0)
                )
            }
        
        # Find best and worst performing classes
        f1_scores = {cls: metrics.get('f1_score', 0) 
                    for cls, metrics in self.class_metrics.items()}
        
        if f1_scores:
            best_class = max(f1_scores, key=f1_scores.get)
            worst_class = min(f1_scores, key=f1_scores.get)
            
            analysis['best_performing_class'] = {
                'class': best_class,
                'f1_score': f1_scores[best_class]
            }
            analysis['worst_performing_class'] = {
                'class': worst_class,
                'f1_score': f1_scores[worst_class]
            }
        
        return analysis
    
    def _classify_performance(self, f1: float) -> str:
        """Classify performance level"""
        if f1 >= 0.85:
            return "Excellent"
        elif f1 >= 0.70:
            return "Good"
        elif f1 >= 0.50:
            return "Fair"
        else:
            return "Needs Improvement"
    
    def _compute_statistical_analysis(self) -> Dict:
        """Compute statistical analysis"""
        tp = self.metrics.get('true_positives', 0)
        fp = self.metrics.get('false_positives', 0)
        fn = self.metrics.get('false_negatives', 0)
        
        # Error rates
        fpr = fp / max(fp + tp, 1)  # False Positive Rate
        fnr = fn / max(fn + tp, 1)  # False Negative Rate
        
        return {
            'false_positive_rate': fpr,
            'false_negative_rate': fnr,
            'true_positive_rate': tp / max(tp + fn, 1),
            'true_negative_rate': 1 - fpr,
            'error_analysis': {
                'dominant_error': 'False Positives' if fpr > fnr else 'False Negatives',
                'fpr_interpretation': self._interpret_fpr(fpr),
                'fnr_interpretation': self._interpret_fnr(fnr)
            }
        }
    
    def _interpret_fpr(self, fpr: float) -> str:
        """Interpret false positive rate"""
        if fpr < 0.05:
            return "Very Low - Excellent false positive control"
        elif fpr < 0.15:
            return "Low - Good false positive control"
        elif fpr < 0.30:
            return "Moderate - Acceptable false positive rate"
        elif fpr < 0.50:
            return "High - Many false positives"
        else:
            return "Critical - Excessive false positives"
    
    def _interpret_fnr(self, fnr: float) -> str:
        """Interpret false negative rate"""
        if fnr < 0.05:
            return "Very Low - Excellent detection capability"
        elif fnr < 0.15:
            return "Low - Good detection capability"
        elif fnr < 0.30:
            return "Moderate - Acceptable detection rate"
        elif fnr < 0.50:
            return "High - Many missed detections"
        else:
            return "Critical - Excessive missed detections"
    
    def _analyze_confidence(self) -> Dict:
        """Analyze confidence distribution"""
        confidences = self.metrics.get('confidences', [])
        
        if not confidences:
            return {'status': 'No confidence data available'}
        
        confidences = np.array(confidences)
        
        return {
            'mean_confidence': float(np.mean(confidences)),
            'std_confidence': float(np.std(confidences)),
            'min_confidence': float(np.min(confidences)),
            'max_confidence': float(np.max(confidences)),
            'median_confidence': float(np.median(confidences)),
            'q25_confidence': float(np.percentile(confidences, 25)),
            'q75_confidence': float(np.percentile(confidences, 75)),
            'interpretation': self._interpret_confidence_stats(
                float(np.mean(confidences)),
                float(np.std(confidences))
            )
        }
    
    def _interpret_confidence_stats(self, mean: float, std: float) -> str:
        """Interpret confidence statistics"""
        if mean < 0.5:
            return "Low average confidence - Model is uncertain about predictions"
        elif mean < 0.7:
            return "Moderate average confidence - Room for improvement"
        elif mean < 0.85:
            return "Good average confidence - Model is reasonably confident"
        else:
            return "High average confidence - Model is very confident"
    
    def _generate_recommendations(self) -> List[Dict]:
        """Generate actionable recommendations"""
        recommendations = []
        
        precision = self.metrics.get('precision', 0)
        recall = self.metrics.get('recall', 0)
        f1 = self.metrics.get('f1_score', 0)
        tp = self.metrics.get('true_positives', 0)
        fp = self.metrics.get('false_positives', 0)
        fn = self.metrics.get('false_negatives', 0)
        
        # Precision recommendations
        if precision < 0.70:
            recommendations.append({
                'priority': 'High',
                'issue': 'Low Precision',
                'description': 'Model is making too many false positive detections',
                'actions': [
                    'Increase confidence threshold to filter weak predictions',
                    'Review and clean training data for mislabeled positives',
                    'Augment negative examples in training data',
                    'Use NMS (Non-Maximum Suppression) post-processing'
                ]
            })
        
        # Recall recommendations
        if recall < 0.70:
            recommendations.append({
                'priority': 'High',
                'issue': 'Low Recall',
                'description': 'Model is missing many true objects',
                'actions': [
                    'Lower confidence threshold to catch more objects',
                    'Increase training data, especially edge cases',
                    'Use data augmentation techniques',
                    'Fine-tune model with more epochs or different learning rate',
                    'Improve input image preprocessing'
                ]
            })
        
        # Imbalanced precision-recall
        if abs(precision - recall) > 0.2:
            if precision > recall:
                recommendations.append({
                    'priority': 'Medium',
                    'issue': 'Recall-Precision Imbalance (Precision > Recall)',
                    'description': 'Model is conservative, preferring few but accurate predictions',
                    'actions': [
                        'Lower confidence threshold to increase recall',
                        'Add more challenging examples to training data',
                        'Adjust class weights if imbalanced dataset'
                    ]
                })
            else:
                recommendations.append({
                    'priority': 'Medium',
                    'issue': 'Recall-Precision Imbalance (Recall > Precision)',
                    'description': 'Model is aggressive, making too many predictions',
                    'actions': [
                        'Increase confidence threshold to reduce false positives',
                        'Review training data for noise',
                        'Reduce model complexity if overfitting'
                    ]
                })
        
        # Overall performance
        if f1 < 0.60:
            recommendations.append({
                'priority': 'Critical',
                'issue': 'Poor Overall Performance',
                'description': 'Model performance is below acceptable threshold',
                'actions': [
                    'Conduct comprehensive data analysis',
                    'Verify dataset annotation quality',
                    'Try different model architectures',
                    'Increase training duration and data volume',
                    'Review hyperparameters (learning rate, batch size, etc.)'
                ]
            })
        elif f1 > 0.80:
            recommendations.append({
                'priority': 'Low',
                'issue': 'Excellent Performance',
                'description': 'Model is performing well',
                'actions': [
                    'Monitor performance on new data',
                    'Consider model deployment',
                    'Perform regular validation with new samples'
                ]
            })
        
        # Detection statistics
        if fp > tp * 2:
            recommendations.append({
                'priority': 'High',
                'issue': 'Excessive False Positives',
                'description': f'False positives ({fp}) exceed true positives ({tp}) by large margin',
                'actions': [
                    'Significantly increase confidence threshold',
                    'Reduce model sensitivity',
                    'Review false positive patterns'
                ]
            })
        
        if fn > tp * 2:
            recommendations.append({
                'priority': 'High',
                'issue': 'Excessive False Negatives',
                'description': f'False negatives ({fn}) exceed true positives ({tp}) by large margin',
                'actions': [
                    'Significantly lower confidence threshold',
                    'Improve model sensitivity',
                    'Review missed detection patterns'
                ]
            })
        
        return recommendations
    
    def generate_detailed_report(self) -> str:
        """Generate detailed text report"""
        report = []
        report.append("=" * 80)
        report.append("MODEL PERFORMANCE ANALYSIS REPORT")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Basic metrics
        report.append("BASIC PERFORMANCE METRICS")
        report.append("-" * 80)
        metrics = self.analysis_results.get('basic_metrics', {})
        for metric, data in metrics.items():
            report.append(f"\n{metric.upper()}")
            report.append(f"  Value: {data.get('value', 0):.4f}")
            report.append(f"  Status: {data.get('interpretation', 'N/A')}")
        
        # Detection quality
        report.append("\n\nDETECTION QUALITY ANALYSIS")
        report.append("-" * 80)
        detection = self.analysis_results.get('detection_quality', {})
        for key, value in detection.items():
            if isinstance(value, dict):
                report.append(f"\n{key.upper().replace('_', ' ')}")
                for subkey, subval in value.items():
                    report.append(f"  {subkey}: {subval}")
            else:
                report.append(f"{key.upper().replace('_', ' ')}: {value}")
        
        # Statistical analysis
        report.append("\n\nSTATISTICAL ANALYSIS")
        report.append("-" * 80)
        stats = self.analysis_results.get('statistical_analysis', {})
        for key, value in stats.items():
            if isinstance(value, dict):
                report.append(f"\n{key.upper().replace('_', ' ')}")
                for subkey, subval in value.items():
                    report.append(f"  {subkey}: {subval}")
            else:
                report.append(f"{key.upper().replace('_', ' ')}: {value:.4f}")
        
        # Recommendations
        report.append("\n\nRECOMMENDATIONS")
        report.append("-" * 80)
        recommendations = self.analysis_results.get('recommendations', [])
        for idx, rec in enumerate(recommendations, 1):
            report.append(f"\n[{rec.get('priority')}] Recommendation {idx}: {rec.get('issue')}")
            report.append(f"Description: {rec.get('description')}")
            report.append("Actions:")
            for action in rec.get('actions', []):
                report.append(f"  • {action}")
        
        report.append("\n\n" + "=" * 80)
        
        return "\n".join(report)
    
    def save_analysis(self, output_path: str):
        """Save analysis to JSON file"""
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.analysis_results, f, indent=2, default=str)
        
        # Also save text report
        report_path = output_path.replace('.json', '_report.txt')
        with open(report_path, 'w') as f:
            f.write(self.generate_detailed_report())
        
        return output_path, report_path
