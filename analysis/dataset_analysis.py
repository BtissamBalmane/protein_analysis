"""
Create visualizations and graphs from analysis results
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from colorama import Fore
from config.settings import get_config
from utils.logger import logger


class DataVisualizer:
    """Create visualizations from protein data"""
    
    def __init__(self):
        self.config = get_config()
        self.cryo_low = self.config.parameters['cryo_low']
        self.cryo_high = self.config.parameters['cryo_high']
    
    def create_all_graphs(self, csv_file):
        """Create all 10 visualization graphs"""
        if not os.path.exists(csv_file):
            logger.error("No CSV found to plot.")
            return
        
        df = pd.read_csv(csv_file)
        df["Temperature_K"] = pd.to_numeric(df["Temperature_K"], errors="coerce")
        df["Seq_Length"] = df["Sequence"].apply(lambda x: len(str(x)) if pd.notna(x) else 0)
        
        # Calculate statistics
        avg_temp = df["Temperature_K"].mean(skipna=True)
        var_temp = df["Temperature_K"].var(skipna=True)
        
        df['is_stable'] = df['Temperature_K'].apply(
            lambda t: 1 if pd.notna(t) and self.cryo_low <= t <= self.cryo_high else 0
        )
        stable_percent = df['is_stable'].mean() * 100
        unstable_percent = 100 - stable_percent
        
        stability_label = f"Stable: {stable_percent:.1f}% | Unstable: {unstable_percent:.1f}%"
        remark = f"Based on cryo range [{self.cryo_low}-{self.cryo_high} K]."
        
        logger.stats(f"Average Temperature = {avg_temp:.2f} K | Variance = {var_temp:.2f}")
        logger.success(f"System Temperature Stability: {stability_label} → {remark}")
        
        # Create all graphs
        self._create_network_graph(df, stability_label)
        self._create_scatter_plot(df, stability_label)
        self._create_histogram(df, avg_temp, stability_label)
        self._create_boxplot(df, stability_label)
        self._create_line_chart(df, stability_label)
        self._create_bar_chart(df, stability_label)
        self._create_kde_plot(df, stability_label)
        self._create_violin_plot(df, stability_label)
        self._create_heatmap(df)
        self._create_pie_chart(stable_percent, unstable_percent)
        
        logger.magenta("✅ All 10 graphs saved!")
    
    def _create_network_graph(self, df, stability_label):
        """Graph 1: Network visualization"""
        G = nx.Graph()
        for i, row in df.iterrows():
            G.add_node(row["PDB_ID"], temp=row["Temperature_K"], size=row["Seq_Length"])
        
        nodes = list(G.nodes())
        for i in range(len(nodes)):
            G.add_edge(nodes[i], nodes[(i + 1) % len(nodes)])
        
        pos = nx.spring_layout(G, seed=42)
        temps = [G.nodes[n]["temp"] if pd.notna(G.nodes[n]["temp"]) else 300 for n in G.nodes()]
        sizes = [max(80, G.nodes[n]["size"] // 10) for n in G.nodes()]
        
        plt.figure(figsize=(10, 8))
        scatter = nx.draw_networkx_nodes(G, pos, node_color=temps, node_size=sizes, cmap=plt.cm.plasma)
        nx.draw_networkx_edges(G, pos, alpha=0.2)
        plt.colorbar(scatter).set_label("Temperature (K)")
        plt.title(f"Graph 1: Network\n{stability_label}", fontsize=14, fontweight="bold")
        plt.axis("off")
        plt.savefig("graph1_network.png")
        plt.close()
    
    def _create_scatter_plot(self, df, stability_label):
        """Graph 2: Scatter plot"""
        plt.figure(figsize=(10, 7))
        plt.scatter(df["Seq_Length"], df["Temperature_K"], c=df["Temperature_K"],
                   s=df["Seq_Length"] / 2, cmap="viridis", alpha=0.8, edgecolors="k")
        plt.colorbar().set_label("Temperature (K)")
        plt.xlabel("Sequence Length")
        plt.ylabel("Temperature (K)")
        plt.title(f"Graph 2: Seq vs Temp\n{stability_label}")
        plt.savefig("graph2_scatter.png")
        plt.close()
    
    def _create_histogram(self, df, avg_temp, stability_label):
        """Graph 3: Temperature histogram"""
        plt.figure(figsize=(10, 7))
        plt.hist(df["Temperature_K"].dropna(), bins=15, color="teal", edgecolor="black")
        plt.axvline(avg_temp, color="red", linestyle="--", label=f"Avg = {avg_temp:.2f} K")
        plt.axvline(self.cryo_low, color="green", linestyle=":", label=f"Cryo Low = {self.cryo_low} K")
        plt.axvline(self.cryo_high, color="green", linestyle=":", label=f"Cryo High = {self.cryo_high} K")
        plt.legend()
        plt.xlabel("Temperature (K)")
        plt.ylabel("Frequency")
        plt.title(f"Graph 3: Temperature Distribution\n{stability_label}")
        plt.savefig("graph3_histogram.png")
        plt.close()
    
    def _create_boxplot(self, df, stability_label):
        """Graph 4: Boxplot by EC level"""
        df_box = df.dropna(subset=["Temperature_K", "EC_Level_1"])
        if not df_box.empty:
            plt.figure(figsize=(10, 7))
            df_box["EC_Level_1"] = df_box["EC_Level_1"].astype(str)
            df_box.boxplot(column="Temperature_K", by="EC_Level_1", grid=False)
            plt.suptitle("")
            plt.xlabel("EC Level 1")
            plt.ylabel("Temperature (K)")
            plt.title(f"Graph 4: Temp by EC Level\n{stability_label}")
            plt.savefig("graph4_boxplot.png")
            plt.close()
    
    def _create_line_chart(self, df, stability_label):
        """Graph 5: Line chart"""
        plt.figure(figsize=(10, 7))
        sorted_df = df.sort_values("Temperature_K")
        plt.plot(sorted_df["PDB_ID"], sorted_df["Temperature_K"], marker="o")
        plt.xticks(rotation=90)
        plt.ylabel("Temperature (K)")
        plt.title(f"Graph 5: Line Chart\n{stability_label}")
        plt.tight_layout()
        plt.savefig("graph5_line.png")
        plt.close()
    
    def _create_bar_chart(self, df, stability_label):
        """Graph 6: Bar chart"""
        df_box = df.dropna(subset=["Temperature_K", "EC_Level_1"])
        if not df_box.empty:
            plt.figure(figsize=(10, 7))
            df_box["EC_Level_1"] = df_box["EC_Level_1"].astype(str)
            df_group = df_box.groupby("EC_Level_1")["Temperature_K"].mean()
            df_group.plot(kind="bar", color="skyblue", edgecolor="black")
            plt.ylabel("Avg Temp (K)")
            plt.title(f"Graph 6: Avg Temp per EC Level\n{stability_label}")
            plt.savefig("graph6_bar.png")
            plt.close()
    
    def _create_kde_plot(self, df, stability_label):
        """Graph 7: KDE density plot"""
        plt.figure(figsize=(10, 7))
        df["Temperature_K"].dropna().plot(kind="kde", color="purple")
        plt.xlabel("Temperature (K)")
        plt.title(f"Graph 7: KDE Density\n{stability_label}")
        plt.savefig("graph7_kde.png")
        plt.close()
    
    def _create_violin_plot(self, df, stability_label):
        """Graph 8: Violin plot"""
        try:
            import seaborn as sns
            plt.figure(figsize=(10, 7))
            sns.violinplot(x=pd.cut(df["Seq_Length"], bins=4), y=df["Temperature_K"], palette="Set2")
            plt.title(f"Graph 8: Violin Plot\n{stability_label}")
            plt.savefig("graph8_violin.png")
            plt.close()
        except:
            logger.warning("seaborn not installed, skipping violin plot")
    
    def _create_heatmap(self, df):
        """Graph 9: Correlation heatmap"""
        try:
            import seaborn as sns
            plt.figure(figsize=(8, 6))
            corr = df[["Temperature_K", "Seq_Length"]].corr()
            sns.heatmap(corr, annot=True, cmap="coolwarm")
            plt.title("Graph 9: Correlation Heatmap")
            plt.savefig("graph9_heatmap.png")
            plt.close()
        except:
            logger.warning("seaborn not installed, skipping heatmap")
    
    def _create_pie_chart(self, stable_percent, unstable_percent):
        """Graph 10: Stability pie chart"""
        plt.figure(figsize=(6, 6))
        labels = [f"Stable ({stable_percent:.1f}%)", f"Unstable ({unstable_percent:.1f}%)"]
        values = [stable_percent, unstable_percent]
        colors = ["green", "red"]
        plt.pie(values, labels=labels, autopct="%1.1f%%", colors=colors)
        plt.title("Graph 10: Stability Pie Chart")
        plt.savefig("graph10_pie.png")
        plt.close()


data_visualizer = DataVisualizer()