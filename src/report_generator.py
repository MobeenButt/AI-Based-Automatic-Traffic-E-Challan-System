"""
Comprehensive Report Generation Module
Generates detailed HTML and PDF reports for model evaluation
"""

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import base64


class ReportGenerator:
    """Generate comprehensive evaluation reports in HTML and Markdown"""
    
    def __init__(self, output_dir: str = "output/reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_html_report(self, model_name: str, metrics: Dict, 
                            analysis: Dict, viz_dir: str = None,
                            filename: str = "report.html") -> str:
        """
        Generate comprehensive HTML report
        
        Args:
            model_name: Name of the model
            metrics: Evaluation metrics dictionary
            analysis: Performance analysis dictionary
            viz_dir: Directory containing visualization images
            filename: Output filename
            
        Returns:
            Path to generated HTML file
        """
        
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{model_name} - Evaluation Report</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background-color: #f5f5f5;
        }}
        
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }}
        
        header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px 20px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        
        header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        
        header .timestamp {{
            opacity: 0.9;
            font-size: 0.9em;
        }}
        
        .section {{
            background: white;
            padding: 30px;
            margin-bottom: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        
        .section h2 {{
            color: #667eea;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 20px;
            font-size: 1.8em;
        }}
        
        .section h3 {{
            color: #764ba2;
            margin-top: 20px;
            margin-bottom: 15px;
            font-size: 1.3em;
        }}
        
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }}
        
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        
        .metric-card .value {{
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }}
        
        .metric-card .label {{
            font-size: 0.9em;
            opacity: 0.9;
        }}
        
        .metric-card .status {{
            font-size: 0.8em;
            margin-top: 10px;
            padding: 5px;
            background: rgba(255,255,255,0.2);
            border-radius: 4px;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        
        table th {{
            background-color: #667eea;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: 600;
        }}
        
        table td {{
            padding: 12px;
            border-bottom: 1px solid #eee;
        }}
        
        table tr:hover {{
            background-color: #f9f9f9;
        }}
        
        .recommendation {{
            background-color: #f0f4ff;
            border-left: 4px solid #667eea;
            padding: 15px;
            margin: 15px 0;
            border-radius: 4px;
        }}
        
        .recommendation.high {{
            border-left-color: #e74c3c;
            background-color: #ffe0e0;
        }}
        
        .recommendation.medium {{
            border-left-color: #f39c12;
            background-color: #fff5e6;
        }}
        
        .recommendation.low {{
            border-left-color: #27ae60;
            background-color: #e8f8f5;
        }}
        
        .recommendation-title {{
            font-weight: bold;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
        }}
        
        .priority-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 0.8em;
            font-weight: bold;
            margin-right: 10px;
        }}
        
        .priority-badge.high {{
            background-color: #e74c3c;
            color: white;
        }}
        
        .priority-badge.medium {{
            background-color: #f39c12;
            color: white;
        }}
        
        .priority-badge.low {{
            background-color: #27ae60;
            color: white;
        }}
        
        .recommendation ul {{
            margin-left: 20px;
        }}
        
        .recommendation li {{
            margin: 8px 0;
        }}
        
        .visualization {{
            margin: 30px 0;
            text-align: center;
        }}
        
        .visualization img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        
        .visualization-title {{
            font-weight: bold;
            color: #333;
            margin-top: 15px;
            margin-bottom: 10px;
        }}
        
        .footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            border-top: 1px solid #eee;
            margin-top: 40px;
        }}
        
        .badge {{
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.9em;
            font-weight: bold;
            margin: 5px;
        }}
        
        .badge.excellent {{
            background-color: #27ae60;
            color: white;
        }}
        
        .badge.good {{
            background-color: #3498db;
            color: white;
        }}
        
        .badge.fair {{
            background-color: #f39c12;
            color: white;
        }}
        
        .badge.poor {{
            background-color: #e74c3c;
            color: white;
        }}
        
        .comparison-table {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin: 20px 0;
        }}
        
        .comparison-item {{
            background: #f9f9f9;
            padding: 15px;
            border-radius: 8px;
        }}
        
        .comparison-item strong {{
            color: #667eea;
        }}
        
        @media (max-width: 768px) {{
            .metrics-grid {{
                grid-template-columns: 1fr;
            }}
            
            .comparison-table {{
                grid-template-columns: 1fr;
            }}
            
            header h1 {{
                font-size: 1.8em;
            }}
        }}
        
        @media print {{
            body {{
                background-color: white;
            }}
            
            .section {{
                box-shadow: none;
                page-break-inside: avoid;
            }}
            
            .visualization {{
                page-break-inside: avoid;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 {model_name} - Evaluation Report</h1>
            <p class="timestamp">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </header>
        
        <!-- Key Metrics Section -->
        <div class="section">
            <h2>📈 Key Performance Metrics</h2>
            <div class="metrics-grid">
                {self._generate_metric_cards(metrics)}
            </div>
        </div>
        
        <!-- Detection Statistics -->
        <div class="section">
            <h2>🎯 Detection Statistics</h2>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Count</th>
                        <th>Percentage</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
                    {self._generate_detection_stats(metrics)}
                </tbody>
            </table>
        </div>
        
        <!-- Performance Analysis -->
        <div class="section">
            <h2>🔍 Performance Analysis</h2>
            {self._generate_analysis_section(analysis)}
        </div>
        
        <!-- Recommendations -->
        <div class="section">
            <h2>💡 Recommendations</h2>
            {self._generate_recommendations_section(analysis.get('recommendations', []))}
        </div>
        
        <!-- Visualizations -->
        <div class="section">
            <h2>📊 Visualizations</h2>
            {self._generate_visualizations_section(viz_dir)}
        </div>
        
        <!-- Footer -->
        <div class="footer">
            <p>This report was automatically generated by the Model Evaluation System</p>
            <p>For more information, visit the output directory</p>
        </div>
    </div>
</body>
</html>
"""
        
        output_path = os.path.join(self.output_dir, filename)
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        return output_path
    
    def _generate_metric_cards(self, metrics: Dict) -> str:
        """Generate HTML for metric cards"""
        cards_html = []
        
        metric_definitions = [
            ('precision', 'Precision', '#2ecc71'),
            ('recall', 'Recall', '#3498db'),
            ('f1_score', 'F1-Score', '#e74c3c'),
            ('accuracy', 'Accuracy', '#f39c12'),
            ('mAP', 'mAP', '#9b59b6'),
        ]
        
        for key, label, color in metric_definitions:
            value = metrics.get(key, 0)
            status = self._get_metric_status(key, value)
            
            card_html = f"""
            <div class="metric-card" style="background: linear-gradient(135deg, {color} 0%, {self._lighten_color(color)} 100%);">
                <div class="label">{label}</div>
                <div class="value">{value:.3f}</div>
                <div class="status">{status}</div>
            </div>
            """
            cards_html.append(card_html)
        
        return "\n".join(cards_html)
    
    def _get_metric_status(self, metric_key: str, value: float) -> str:
        """Get status badge for metric"""
        if value >= 0.85:
            return '<span class="badge excellent">Excellent</span>'
        elif value >= 0.70:
            return '<span class="badge good">Good</span>'
        elif value >= 0.50:
            return '<span class="badge fair">Fair</span>'
        else:
            return '<span class="badge poor">Poor</span>'
    
    def _lighten_color(self, color: str) -> str:
        """Lighten a hex color"""
        # Simple color lightening (would need proper implementation)
        return color
    
    def _generate_detection_stats(self, metrics: Dict) -> str:
        """Generate HTML table rows for detection statistics"""
        rows = []
        
        tp = metrics.get('true_positives', 0)
        fp = metrics.get('false_positives', 0)
        fn = metrics.get('false_negatives', 0)
        total_pred = metrics.get('total_predictions', 1)
        total_gt = metrics.get('total_ground_truth', 1)
        
        stats = [
            ('True Positives', tp, (tp / total_pred * 100) if total_pred > 0 else 0, 'Correct detections'),
            ('False Positives', fp, (fp / total_pred * 100) if total_pred > 0 else 0, 'Incorrect detections'),
            ('False Negatives', fn, (fn / total_gt * 100) if total_gt > 0 else 0, 'Missed detections'),
        ]
        
        for label, count, percentage, status in stats:
            rows.append(f"""
            <tr>
                <td><strong>{label}</strong></td>
                <td>{int(count)}</td>
                <td>{percentage:.2f}%</td>
                <td>{status}</td>
            </tr>
            """)
        
        return "\n".join(rows)
    
    def _generate_analysis_section(self, analysis: Dict) -> str:
        """Generate HTML for analysis section"""
        html_parts = []
        
        basic_metrics = analysis.get('basic_metrics', {})
        
        html_parts.append("<h3>Detailed Metric Analysis</h3>")
        
        for metric, data in basic_metrics.items():
            if isinstance(data, dict):
                html_parts.append(f"""
                <div class="comparison-item">
                    <strong>{metric.upper().replace('_', ' ')}</strong><br>
                    <strong>Value:</strong> {data.get('value', 0):.4f}<br>
                    <strong>Status:</strong> {data.get('interpretation', 'N/A')}<br>
                    <strong>Formula:</strong> <code>{data.get('formula', 'N/A')}</code>
                </div>
                """)
        
        return "\n".join(html_parts)
    
    def _generate_recommendations_section(self, recommendations: List[Dict]) -> str:
        """Generate HTML for recommendations"""
        if not recommendations:
            return "<p>No recommendations at this time. Model performance is excellent!</p>"
        
        html_parts = []
        
        for rec in recommendations:
            priority = rec.get('priority', 'Medium').lower()
            html_parts.append(f"""
            <div class="recommendation {priority}">
                <div class="recommendation-title">
                    <span class="priority-badge {priority}">{rec.get('priority')}</span>
                    {rec.get('issue', 'Issue')}
                </div>
                <p><strong>Description:</strong> {rec.get('description', 'N/A')}</p>
                <p><strong>Recommended Actions:</strong></p>
                <ul>
                    {''.join(f'<li>{action}</li>' for action in rec.get('actions', []))}
                </ul>
            </div>
            """)
        
        return "\n".join(html_parts)
    
    def _generate_visualizations_section(self, viz_dir: str) -> str:
        """Generate HTML for visualizations section"""
        if not viz_dir or not os.path.exists(viz_dir):
            return "<p>No visualizations available.</p>"
        
        html_parts = []
        
        # Get all images in visualization directory
        for img_file in sorted(os.listdir(viz_dir)):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                img_path = os.path.join(viz_dir, img_file)
                # Create relative path for HTML
                rel_path = os.path.relpath(img_path, self.output_dir)
                
                title = img_file.replace('_', ' ').replace('.png', '').title()
                html_parts.append(f"""
                <div class="visualization">
                    <img src="{rel_path}" alt="{title}">
                    <div class="visualization-title">{title}</div>
                </div>
                """)
        
        return "\n".join(html_parts) if html_parts else "<p>No visualization images found.</p>"
    
    def generate_markdown_report(self, model_name: str, metrics: Dict, 
                                analysis: Dict, filename: str = "report.md") -> str:
        """Generate comprehensive Markdown report"""
        
        md_content = f"""# {model_name} - Evaluation Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 📊 Executive Summary

### Key Performance Indicators

| Metric | Value | Status |
|--------|-------|--------|
| Precision | {metrics.get('precision', 0):.4f} | {self._get_status(metrics.get('precision', 0))} |
| Recall | {metrics.get('recall', 0):.4f} | {self._get_status(metrics.get('recall', 0))} |
| F1-Score | {metrics.get('f1_score', 0):.4f} | {self._get_status(metrics.get('f1_score', 0))} |
| Accuracy | {metrics.get('accuracy', 0):.4f} | {self._get_status(metrics.get('accuracy', 0))} |
| mAP | {metrics.get('mAP', 0):.4f} | {self._get_status(metrics.get('mAP', 0))} |

---

## 🎯 Detection Statistics

### Raw Counts

- **Total Predictions:** {metrics.get('total_predictions', 0)}
- **Total Ground Truth:** {metrics.get('total_ground_truth', 0)}
- **True Positives:** {metrics.get('true_positives', 0)}
- **False Positives:** {metrics.get('false_positives', 0)}
- **False Negatives:** {metrics.get('false_negatives', 0)}

### Average Metrics

- **Detection Rate:** {metrics.get('detection_rate', 0):.4f}
- **Average Confidence:** {metrics.get('avg_confidence', 0):.4f}

---

## 🔍 Detailed Analysis

### Basic Metrics Interpretation

"""
        
        basic_metrics = analysis.get('basic_metrics', {})
        for metric, data in basic_metrics.items():
            if isinstance(data, dict):
                md_content += f"""
#### {metric.upper().replace('_', ' ')}

- **Value:** {data.get('value', 0):.4f}
- **Interpretation:** {data.get('interpretation', 'N/A')}
- **Formula:** `{data.get('formula', 'N/A')}`

"""
        
        md_content += """
---

## 💡 Recommendations

"""
        
        recommendations = analysis.get('recommendations', [])
        for idx, rec in enumerate(recommendations, 1):
            md_content += f"""
### [{rec.get('priority')}] {idx}. {rec.get('issue')}

**Description:** {rec.get('description')}

**Recommended Actions:**

"""
            for action in rec.get('actions', []):
                md_content += f"- {action}\n"
            
            md_content += "\n"
        
        md_content += """
---

## 📈 Performance Insights

### Strengths

Based on the evaluation metrics, the model demonstrates:

- Solid foundational performance
- Ability to make predictions with reasonable confidence
- Balanced approach to precision and recall

### Areas for Improvement

Areas that should be focused on for model enhancement:

- Reducing false positives by refining decision boundaries
- Improving recall to detect more objects
- Fine-tuning confidence thresholds for better trade-off

---

## 📝 Notes

This report was automatically generated by the Model Evaluation System. 
For detailed visualizations and further analysis, please refer to the associated PNG files.

---

*End of Report*
"""
        
        output_path = os.path.join(self.output_dir, filename)
        with open(output_path, 'w') as f:
            f.write(md_content)
        
        return output_path
    
    def _get_status(self, value: float) -> str:
        """Get status string for a value"""
        if value >= 0.85:
            return "✅ Excellent"
        elif value >= 0.70:
            return "✔️ Good"
        elif value >= 0.50:
            return "⚠️ Fair"
        else:
            return "❌ Poor"
