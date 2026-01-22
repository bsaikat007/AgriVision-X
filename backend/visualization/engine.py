import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List

class VisualizationEngine:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def generate_all_plots(self, original_rgb: np.ndarray, indices: Dict[str, np.ndarray], stats: Dict):
        """
        Generates 20+ plots as per requirements.
        """
        plot_paths = []
        
        # 1-7: Spatial Analysis (Heatmaps)
        plot_paths.append(self.plot_heatmap(original_rgb, "Original RGB", "original_rgb.png", is_rgb=True))
        for name, data in indices.items():
            plot_paths.append(self.plot_heatmap(data, f"{name} Heatmap", f"{name.lower()}_heatmap.png"))

        # 8: Vegetation mask overlay
        plot_paths.append(self.plot_vegetation_mask(original_rgb, indices.get("GLI"), "Vegetation Mask Overlay", "veg_mask_overlay.png"))
        
        # 9: Soil vs vegetation segmentation map
        plot_paths.append(self.plot_segmentation(indices.get("GLI"), "Soil vs Vegetation Segmentation", "segmentation_map.png"))

        # 10-11: Index difference maps
        if "GLI" in indices and "VARI" in indices:
            plot_paths.append(self.plot_heatmap(indices["GLI"] - indices["VARI"], "Index Difference: GLI - VARI", "diff_gli_vari.png", cmap='RdYlGn'))
        if "ExG" in indices and "TGI" in indices:
            # Normalize for meaningful difference
            exg_norm = (indices["ExG"] - np.min(indices["ExG"])) / (np.ptp(indices["ExG"]) + 1e-6)
            tgi_norm = (indices["TGI"] - np.min(indices["TGI"])) / (np.ptp(indices["TGI"]) + 1e-6)
            plot_paths.append(self.plot_heatmap(exg_norm - tgi_norm, "Index Difference: ExG - TGI", "diff_exg_tgi.png", cmap='PRGn'))

        # 12-16: Histograms
        for name, data in indices.items():
            plot_paths.append(self.plot_histogram(data, f"Histogram of {name}", f"{name.lower()}_histogram.png"))

        # 17: Boxplot comparison
        plot_paths.append(self.plot_boxplot(indices, "Index Comparison", "indices_boxplot.png"))

        # 18-19: Scatter plots
        plot_paths.append(self.plot_scatter(indices.get("ExG"), indices.get("VARI"), "ExG vs VARI", "scatter_exg_vari.png"))
        plot_paths.append(self.plot_scatter(indices.get("GLI"), indices.get("MGRVI"), "GLI vs MGRVI", "scatter_gli_mgrvi.png"))

        # 20: Correlation matrix
        plot_paths.append(self.plot_correlation_matrix(indices, "Correlation Matrix", "correlation_matrix.png"))

        # 21: Vegetation coverage bar chart
        plot_paths.append(self.plot_coverage_bar(stats.get("coverage_percentage"), "Vegetation Coverage", "coverage_bar.png"))

        # 22: Maturity classification plot
        if "maturity_index" in stats:
            plot_paths.append(self.plot_maturity(stats["maturity_index"], "Maturity Classification", "maturity_classification.png"))

        # 23: Cumulative vegetation density curve
        if "GLI" in indices:
            plot_paths.append(self.plot_cumulative_density(indices["GLI"], "Cumulative Vegetation Density (GLI)", "cumulative_density_gli.png"))

        return plot_paths

    def plot_heatmap(self, data, title, filename, is_rgb=False, cmap='viridis'):
        plt.figure(figsize=(10, 8))
        if is_rgb:
            plt.imshow(data)
        else:
            plt.imshow(data, cmap=cmap)
            plt.colorbar(label='Index Value')
        plt.title(title)
        plt.axis('off')
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight', dpi=150)
        plt.close()
        return path

    def plot_histogram(self, data, title, filename):
        plt.figure(figsize=(10, 6))
        sns.histplot(data.flatten(), bins=50, kde=True, color='forestgreen')
        plt.title(title)
        plt.xlabel('Value')
        plt.ylabel('Frequency')
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    def plot_boxplot(self, indices: Dict[str, np.ndarray], title, filename):
        plt.figure(figsize=(12, 6))
        data_to_plot = {name: data.flatten() for name, data in indices.items()}
        # Sample for plotting if data is too large
        df = pd.DataFrame({k: np.random.choice(v, min(len(v), 10000)) for k, v in data_to_plot.items()})
        sns.boxplot(data=df)
        plt.title(title)
        plt.ylabel('Index Value')
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    def plot_scatter(self, x_data, y_data, title, filename):
        if x_data is None or y_data is None: return None
        plt.figure(figsize=(10, 8))
        # Sample for plotting
        idx = np.random.choice(len(x_data.flatten()), min(len(x_data.flatten()), 5000))
        sns.scatterplot(x=x_data.flatten()[idx], y=y_data.flatten()[idx], alpha=0.5, color='darkgreen')
        plt.title(title)
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    def plot_correlation_matrix(self, indices: Dict[str, np.ndarray], title, filename):
        plt.figure(figsize=(10, 8))
        data = {name: data.flatten() for name, data in indices.items()}
        df = pd.DataFrame({k: np.random.choice(v, min(len(v), 10000)) for k, v in data.items()})
        corr = df.corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title(title)
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    def plot_vegetation_mask(self, original_rgb, index_data, title, filename):
        mask = index_data > 0.1
        overlay = original_rgb.copy()
        overlay[mask] = overlay[mask] * 0.5 + np.array([0, 255, 0], dtype=np.uint8) * 0.5
        
        plt.figure(figsize=(10, 8))
        plt.imshow(overlay)
        plt.title(title)
        plt.axis('off')
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    def plot_segmentation(self, index_data, title, filename):
        mask = index_data > 0.1
        plt.figure(figsize=(10, 8))
        plt.imshow(mask, cmap='Greens')
        plt.title(title)
        plt.axis('off')
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    def plot_coverage_bar(self, percentage, title, filename):
        if percentage is None: return None
        plt.figure(figsize=(8, 4))
        plt.barh(['Vegetation'], [percentage], color='forestgreen')
        plt.barh(['Vegetation'], [100 - percentage], left=[percentage], color='saddlebrown')
        plt.xlim(0, 100)
        plt.xlabel('Percentage (%)')
        plt.title(f"{title}: {percentage:.1f}%")
        plt.legend(['Plant', 'Soil/Residue'], loc='lower center', bbox_to_anchor=(0.5, -0.3), ncol=2)
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    def plot_maturity(self, score, title, filename):
        plt.figure(figsize=(10, 4))
        colors = ['red', 'orange', 'yellow', 'green']
        plt.bar(['Immature', 'Developing', 'Maturing', 'Harvest Ready'], [0.25, 0.25, 0.25, 0.25], color=colors, alpha=0.3)
        plt.axvline(x=score*4 - 0.5, color='black', linestyle='--', linewidth=2)
        plt.title(f"{title} (Score: {score:.2f})")
        plt.ylabel('Confidence')
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    def plot_cumulative_density(self, data, title, filename):
        plt.figure(figsize=(10, 6))
        sns.ecdfplot(data.flatten(), color='darkgreen')
        plt.title(title)
        plt.xlabel('Index Value')
        plt.ylabel('Cumulative Probability')
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path
