# -*- coding: utf-8 -*-
"""
Created on Fri Feb 16 13:44:46 2024

@author: mk678
"""
import concurrent.futures
import glob
import os
import re
import tempfile
import time

import numpy as np
import pandas as pd
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import LinearSegmentedColormap, Normalize

from Bio import SeqIO
from itertools import combinations
from pymol import cmd
from scipy.stats import ttest_ind_from_stats

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from PyQt5 import QtCore, QtGui
from PyQt5.QtCore import QModelIndex, Qt, QUrl
from PyQt5.QtGui import QColor, QIcon, QImage, QPixmap
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QPushButton, QVBoxLayout, QWidget,
    QListView, QListWidget, QListWidgetItem, QLabel, QHBoxLayout, QSizePolicy,
    QTabWidget, QAction, QMenu, QAbstractItemView, QGridLayout, QSplitter,
    QFrame, QStackedWidget, QLineEdit, QCheckBox, QColorDialog, QComboBox,
    QMessageBox, QProgressDialog
)

def sanitize_filename(s):
    """Replace spaces and forbidden characters with underscores"""
    s = str(s)
    s = s.strip()
    s = re.sub(r'[\\/*?:"<>|]', '_', s)  # forbidden on Windows
    s = re.sub(r'\s+', '_', s)          # replace spaces with underscores
    return s



def read_fasta(file_name):
    # Read the sequence from the FASTA file
    with open(file_name) as fp:
        sequence = str(next(SeqIO.parse(fp, "fasta")).seq)

    # Create a list of amino acid positions
    amino_acids = list(range(1, len(sequence) + 1))

    # Create a DataFrame for the sequence
    df = pd.DataFrame({'sequence': list(sequence)})

    # Initialize DataFrames for delta, delta_p_val, and delta_fil
    data = {'seq': list(sequence), 'AminoAcid': amino_acids}
    delta = pd.DataFrame(data)
    delta_p_val = pd.DataFrame(data)
    delta_fil = pd.DataFrame(data)
    weights = pd.DataFrame(data) 
    
    # Adjust indices to start from 1 instead of 0
    delta.index += 1
    delta_p_val.index += 1
    delta_fil.index += 1
    weights.index += 1
    # Optionally, print for debugging (can be removed in production)
    # print(delta)

    return df, delta, delta_fil, delta_p_val, weights

from scipy.stats import t

import numpy as np
import pandas as pd
from scipy.stats import t


def calculate_gst_for_pair(self, state1, state2, rounded_CI_input=None):
    """
    Calculate Global Significance Threshold (GST) for a pair of states,
    taking into account per-peptide replicate counts from cluster data (self.df).
    """
    alpha = float(self.alpha_input.currentText())

    if rounded_CI_input is not None:
        return rounded_CI_input

    # Ensure cluster data exists
    if not hasattr(self, 'df') or self.df is None:
        raise ValueError("Cluster data (self.df) not loaded. Please load cluster CSV file first.")

    cluster_data = self.df.copy()

    # Extract replicate number from the File column in cluster data
    if "File" in cluster_data.columns:
        cluster_data["Replicate"] = cluster_data["File"].str.extract(r'_(\d+)$')[0]
    else:
        raise ValueError("Cluster data must contain a 'File' column to extract replicate information.")

    # Keep only relevant columns for mapping
    cluster_subset = cluster_data[["Start", "End", "State", "Replicate"]].drop_duplicates()
    cluster_subset["Start-End"] = cluster_subset["Start"].astype(str) + "-" + cluster_subset["End"].astype(str)

    # Load main HDX data
    State_data = pd.read_csv(self.filepathInput, header=0)
    State_data["Start-End"] = State_data["Start"].astype(str) + "-" + State_data["End"].astype(str)

    # Merge replicate info from cluster data
    merged = pd.merge(
        State_data,
        cluster_subset[["Start-End", "State", "Replicate"]],
        on=["Start-End", "State"],
        how="left"
    )

    # Helper function: calculate per-peptide replicate stats
    def per_peptide_stats(df):
        grouped = (
            df.groupby("Start-End")
              .agg(
                  n_rep=("Replicate", lambda x: x.nunique() if x.notna().any() else 0),
                  sd=("Uptake SD", "mean")
              )
              .dropna()
        )
        grouped = grouped[grouped["n_rep"] >= 2]
        return grouped

    # Extract state-specific data
    s1 = per_peptide_stats(merged[merged["State"] == state1])
    s2 = per_peptide_stats(merged[merged["State"] == state2])

    if s1.empty or s2.empty:
        raise ValueError(f"No peptides with ≥2 replicates found for one or both states ({state1}, {state2}).")

    # --- GST CALCULATION ---
    pooled_num = np.sum((s1["sd"]**2) * (s1["n_rep"] - 1)) + np.sum((s2["sd"]**2) * (s2["n_rep"] - 1))
    pooled_denom = np.sum(s1["n_rep"] - 1) + np.sum(s2["n_rep"] - 1)
    sd_pool = np.sqrt(pooled_num / pooled_denom)

    na = np.nanmean(s1["n_rep"])
    nb = np.nanmean(s2["n_rep"])

    SEM = np.sqrt(sd_pool**2 / na + sd_pool**2 / nb)
    df = int(na + nb - 2)

    t_value = t.ppf(1 - alpha / 2, df)
    CI_result = t_value * SEM
    rounded_CI_result = round(CI_result, 2)

    return rounded_CI_result




# def calculate_gst_for_pair(self, state1, state2, rounded_CI_input=None):
#     """
#     Calculate Global Significance Threshold for a pair of states.
#     Replicates (na, nb) are dynamically counted from the loaded cluster data (self.df).
#     """
#     alpha = float(self.alpha_input.currentText())

#     if rounded_CI_input is not None:
#         return rounded_CI_input

#     # Ensure cluster data is loaded and available as self.df
#     if not hasattr(self, 'df') or self.df is None:
#         raise ValueError("Cluster data (self.df) not loaded. Please load cluster CSV file first.")

#     cluster_data = self.df.copy()

#     # Extract replicate number from 'File' column (assumes last _XX is replicate number)
#     cluster_data['Replicate'] = cluster_data['File'].str.extract(r'_(\d+)$')

#     # Count unique replicates for each state
#     replicates_per_state = cluster_data.groupby('State')['Replicate'].nunique()

#     try:
#         na = replicates_per_state[state1]
#         nb = replicates_per_state[state2]
#     except KeyError as e:
#         raise ValueError(f"State {e} not found in cluster data.")
#     if na < 2 or nb < 2:
#         raise ValueError(f"Not enough replicates for GST calculation: {state1} has {na}, {state2} has {nb}")

#     # Load main data for GST calculation
#     State_data = pd.read_csv(self.filepathInput, header=0)
#     State_data["Start-End"] = State_data["Start"].astype(str) + "-" + State_data["End"].astype(str)

#     # Extract data for each state
#     State_1_data = State_data.loc[State_data['State'] == state1]
#     State_2_data = State_data.loc[State_data['State'] == state2]

#     # Degrees of freedom per peptide = replicates - 1
#     df_per_pep_1 = na - 1
#     df_per_pep_2 = nb - 1

#     # Get Uptake SD arrays
#     sd_state1 = State_1_data['Uptake SD'].values
#     sd_state2 = State_2_data['Uptake SD'].values
#     sd_state1 = State_1_data['Uptake SD'].dropna().values
#     sd_state2 = State_2_data['Uptake SD'].dropna().values

#     # Total degrees of freedom = sum over all peptides in both states
#     total_df = df_per_pep_1 * len(sd_state1) + df_per_pep_2 * len(sd_state2)

#     # Pooled variance numerator = sum of (variance * degrees of freedom) over all peptides
#     pooled_var_numerator = np.sum((sd_state1 ** 2) * df_per_pep_1) + np.sum((sd_state2 ** 2) * df_per_pep_2)

#     # Pooled standard deviation
#     sd_pool = np.sqrt(pooled_var_numerator / total_df)

#     # Standard Error of Mean for difference between means
#     SEM = np.sqrt(sd_pool**2 / na + sd_pool**2 / nb)

#     # Degrees of freedom for the t-distribution
#     df = na + nb - 2

#     # t-value for two-tailed alpha level
#     t_value = t.ppf(1 - alpha / 2, df)

#     # Confidence Interval (CI)
#     CI_result = t_value * SEM
#     rounded_CI_result = round(CI_result, 2)

#     return rounded_CI_result




def handle_gst_calculation(self):
    
    ###      This function handles the Global significance threashold calculation     ###
    
             ## Calculates for a pair of states in ##
             ## Displays the results in the main window ##
    
    # Get selected states from the list
    selected_states = [item.text() for item in self.states_list_right.selectedItems()]

    # Validate states

    # Get the rounded CI input value
    rounded_CI_input = float(self.rounded_ci_input.text()) if self.rounded_ci_input.text() else None

    # Perform GST calculation for each pair of states
    self.gst_results = {}

    for i in range(len(selected_states) - 1):
        for j in range(i + 1, len(selected_states)):
            state1 = selected_states[i]
            state2 = selected_states[j]
            if rounded_CI_input is not None:
                rounded_CI_result = rounded_CI_input
            else:
                rounded_CI_result = calculate_gst_for_pair(self, state1, state2)

            self.gst_results[(state1, state2)] = rounded_CI_result

    formatted_results = '\n'.join(
        [f"{state1} vs {state2}: {result}" for (state1, state2), result in self.gst_results.items()]
    )
    self.gst_output_label.setText(f"GST output:\n{formatted_results}")



def plot_per_peptide(main_window, matplotlib_folder, plotly_folder, State_1, State_2, b, pep, delta_S1_S2, delta_S1_S2_GST_filtered, p_values, buffer, min_value, max_value, rounded_CI_result, plot_type):
    
    ### Only plotting parameters for the matplotlib and plotly difference plots ###
    
    
   
    filtered_p_values = ['*' if val == '*' else '' for val in p_values]
    # Handle different types of b and convert to appropriate string
    try:
        b_float = float(b)
        if int(b_float) == 1000000:
            b_str = "Summary"
        else:
           # Use exact string formatting for float values
           b_str = f"{b_float:.3f}".rstrip('0').rstrip('.')
  # Convert to integer and then to string
    except ValueError:
        b_str = str(b)
    
    if plot_type == "bar":
       # -------- Bar Plot (Matplotlib) --------
       
        bar_enabled = main_window.peptide_bar_radio.isChecked()
        
        woods__enabled = main_window.peptide_woods_radio.isChecked()
    
        # Matplotlib Plot
        plt.figure(figsize=(70, 20))
        plt.rc('font', size=32)
        plt.rc('lines', linewidth=1)
        
        # Normalize the data to a range between -1 and 1
        # Normalize using passed global min and max
        symmetric_limit = max(abs(min_value), abs(max_value))
        norm = plt.Normalize(vmin=-symmetric_limit, vmax=symmetric_limit)


        normalized_values = norm(delta_S1_S2_GST_filtered)
        # Use the colormap and normalization
        #norm = Normalize(vmin=min_value, vmax=max_value)
        colors_pl = cm.RdBu_r(norm(delta_S1_S2_GST_filtered))
        
        # Plot delta_S1_S2 in grey
        p1 = plt.bar(range(len(pep)), delta_S1_S2, width=0.85, edgecolor='darkslategrey', align='edge', color='lightgrey', alpha=0.3)
    
        # Plot delta_S1_S2_GST_filtered with gradient color
        p2 = plt.bar(range(len(pep)), delta_S1_S2_GST_filtered, width=0.85, edgecolor='darkslategrey', align='edge', color=colors_pl, alpha=0.9)
    
        frequency = 3
        plt.xticks(ticks=range(len(pep))[::frequency], labels=pep[::frequency], rotation=90, fontsize=30)
    
        plt.bar_label(p2, labels=filtered_p_values, label_type='edge', padding=0.5, fontsize=35, color='mediumvioletred')
        
       
        # Plot the text at the first value of pep
        plt.text(1, max_value - buffer * 0.8, State_1)
        plt.text(1, min_value + buffer * 0.2, State_2)

         
        plt.margins(x=0.01, tight=True)
        plt.axhline(0, color='grey', alpha=0.7)
    
        plt.axhline(rounded_CI_result, color='mediumvioletred', alpha=0.7)
        plt.axhline(-rounded_CI_result, color='mediumvioletred', alpha=0.7)
        plt.ylim(min_value, max_value)
        plt.xlabel('Peptide', fontdict=None, labelpad=15, loc=None, fontsize=38)
        plt.ylabel('Difference (Da) ', fontdict=None, labelpad=15, loc=None, fontsize=38)
        # Use LaTeX formatting to make "Time" bold and set the title
        plt.title(r"$\bf{Time}$ :" + " " + b_str, y=1.05)
        # Save Matplotlib plot inside the Matplotlib folder within the state folder
        matplotlib_filename = sanitize_filename(f'matplotlib_{State_1}_{State_2}_{b_str}.tiff')
        plt.savefig(os.path.join(matplotlib_folder, matplotlib_filename), bbox_inches='tight')
        plt.close()
        
        
        # Use a diverging colormap (e.g., RdBu) to map the normalized values to colors
        colors = plt.cm.RdBu_r(normalized_values)
        # Convert the RGBA colors to HEX format
        hex_colors = ['#%02x%02x%02x' % (int(c[0]*255), int(c[1]*255), int(c[2]*255)) for c in colors]
        # Plotly Plot
        fig = go.Figure()
        fig.add_trace(go.Bar(x=pep, y=delta_S1_S2, name='delta_S1_S2',
                             marker=dict(color='lightgrey', opacity=0.3, line=dict(color='lightgrey', width=2))))
        fig.add_trace(go.Bar(x=pep, y=delta_S1_S2_GST_filtered, name='delta_S1_S2_GST_filtered',
                             marker=dict(color=hex_colors, line=dict(color='grey', width=0.5))))
        
        
        # Add horizontal lines at rounded_CI_result and -rounded_CI_result
        fig.add_hline(y=-rounded_CI_result, line=dict(color="rgba(186, 85, 211, 0.2)", width=1))
        fig.add_hline(y=rounded_CI_result, line=dict(color="rgba(186, 85, 211, 0.2)", width=1))
        fig.add_hrect(y0=-rounded_CI_result, y1=rounded_CI_result, line_width=0, fillcolor="lightgrey", opacity=0.1)
    
        
        fig.update_xaxes(tickmode='auto', tickangle=180)
      
        for i, label in enumerate(filtered_p_values):
            if not pd.isna(delta_S1_S2_GST_filtered.iloc[i]):
                fig.add_annotation(
                    x=pep.iloc[i],
                    y=delta_S1_S2_GST_filtered.iloc[i],
                    text=str(label),
                    showarrow=False,
                    font=dict(size=14),
                )
        fig.add_annotation(
            x=len(pep)/2,
            y=max_value - buffer / 2,
            text=State_1,
            showarrow=False,
            font=dict(color='black', size=12)
        )
        
        fig.add_annotation(
            x=len(pep)/2,
            y=min_value + buffer / 2,
            text=State_2,
            showarrow=False,
            font=dict(color='black', size=12)
        )
        fig.update_layout(
            xaxis=dict(
                tickangle=-90,
                showline=True,
                showgrid=False,
                showticklabels=True,
                linecolor='black',
                linewidth=2,
                mirror=True,
                tickfont=dict(size=12, color='black'),  # Adjust font size and color for x-axis tick labels
                title=dict(text='Peptide', font=dict(size=12, color='black')),  # Adjust font size and color for x-axis title
            ),
            yaxis=dict(
                range=[min_value, max_value],
                showline=True,
                showgrid=True,
                showticklabels=True,
                linecolor='black',
                linewidth=2,
                mirror=True,
                gridcolor='whitesmoke',
                zeroline=True,
                zerolinecolor='black',
                tickfont=dict(size=10, color='black'),  # Adjust font size and color for y-axis tick labels
                title=dict(text='Difference (Da)', font=dict(size=12, color='black')),  # Adjust font size and color for y-axis title
            ),
            plot_bgcolor='white',
            paper_bgcolor='white',
            annotations=[],
            margin=dict(l=1, r=1, b=1, t=20),
            shapes=[],
            title=dict(
                text="<b>Time</b> :" + " " + b_str,
                font=dict(size=12, color='black'),  # Adjust font size and color for the title
            ),
            barmode='overlay',
            legend=dict(
                x=0,
                y=-1,
                traceorder='normal',
                orientation='h',
                font=dict(family='sans-serif', size=12, color='black'),
                bgcolor='white',
                bordercolor='black',
                borderwidth=2
            ),
            showlegend=False,
        )
    
    
        
        # Save Plotly plot inside the Plotly folder within the state folder
        plotly_filename = sanitize_filename(f'plotly_{State_1}_{State_2}_{b_str}.html')
        plotly_filepath = os.path.join(plotly_folder, plotly_filename)
        fig.write_html(plotly_filepath)
        
        return fig, plotly_filepath

    elif plot_type == "woods":
        # y = Difference (uptake diff)
        # x = Protein sequence start–end positions
        # Matplotlib Woods Plot (like Plotly woods plot above)

        plt.figure(figsize=(70, 20))
        plt.rc('font', size=32)
        plt.rc('lines', linewidth=1)
        
        # Normalization for RdBu colormap
        # Use the same symmetric global normalization as bar plots
        symmetric_limit = max(abs(min_value), abs(max_value))
        norm = plt.Normalize(vmin=-symmetric_limit, vmax=symmetric_limit)
        custom_cmap = LinearSegmentedColormap.from_list("custom_cmap", ["blue", "white", "red"])
        
        # Separate significant and non-significant
        sig_segments = []
        nonsig_segments = []
        
        for i, p in enumerate(pep):
            start_str, end_str = str(p).split("-")
            start = int(start_str)
            end = int(end_str)
            diff = delta_S1_S2_GST_filtered.iloc[i]
            star = filtered_p_values[i]
        
            if star == '*':  # significant
                sig_segments.append((start, end, diff))
            else:
                nonsig_segments.append((start, end, diff))
        
        bar_thickness = 0.2  # control how thick bars are vertically
        
        # Plot non-significant first (grey)
        for start, end, diff in nonsig_segments:
            plt.barh(
                y=diff,
                width=end - start,
                left=start,
                height=bar_thickness,
                color='lightgrey',
                edgecolor='black',
                alpha=0.5
            )
        
        # Plot significant bars
        for start, end, diff in sig_segments:
            color = custom_cmap(norm(diff))
            plt.barh(
                y=diff,
                width=end - start,
                left=start,
                height=bar_thickness,
                color=color,
                edgecolor='black',
                alpha=0.8
            )

        # Plot the text at the first value of pep
        y_range = max_value - min_value
        top_y = max_value - 0.05 * y_range
        bottom_y = min_value + 0.05 * y_range
        
        plt.text(1, top_y, State_1)
        plt.text(1, bottom_y, State_2)

         
        # Add horizontal lines: CI and 0
        plt.axhline(0, color='black', linestyle='-', linewidth=2)
        plt.axhline(rounded_CI_result, color='grey', linestyle='--', linewidth=2, alpha=0.7)
        plt.axhline(-rounded_CI_result, color='grey', linestyle='--', linewidth=2, alpha=0.7)
        plt.fill_betweenx(
            y=[-rounded_CI_result, rounded_CI_result], 
            x1=0, x2=pep.apply(lambda x: int(x.split('-')[1])).max(), 
            color='lightgrey', alpha=0.2
        )
        
        plt.xlabel("Protein Sequence Position", fontsize=38)
        plt.ylabel("Difference (Da)", fontsize=38)
        plt.title(r"$\bf{Time}$ :" + " " + b_str, y=1.05, fontsize=40)
        
        plt.xlim(0, pep.apply(lambda x: int(x.split('-')[1])).max())
        plt.ylim(min_value, max_value)
        
        plt.margins(x=0.01, tight=True)
        plt.tight_layout()
        
        # Save Matplotlib woods plot
        matplotlib_woods_filename = sanitize_filename(f'matplotlib_woods_{State_1}_{State_2}_{b_str}.tiff')
        plt.savefig(os.path.join(matplotlib_folder, matplotlib_woods_filename), bbox_inches='tight')
        plt.close()
            
        
        
    
        # Normalization for RdBu colormap
        max_abs_x = max(abs(delta_S1_S2_GST_filtered.min()), abs(delta_S1_S2_GST_filtered.max()))
        # Use the same symmetric global normalization as bar plots
        symmetric_limit = max(abs(min_value), abs(max_value))
        norm = plt.Normalize(vmin=-symmetric_limit, vmax=symmetric_limit)
        custom_cmap = LinearSegmentedColormap.from_list("custom_cmap", ["blue", "white", "red"])

        # Parse starts and ends, and group by significance
        pep_starts_sig, pep_ends_sig, diffs_sig, widths_sig = [], [], [], []
        pep_starts_nonsig, pep_ends_nonsig, diffs_nonsig, widths_nonsig = [], [], [], []
    
        for i, p in enumerate(pep):
            start_str, end_str = str(p).split("-")
            start = int(start_str)
            end = int(end_str)
            diff = delta_S1_S2_GST_filtered.iloc[i]
            star = filtered_p_values[i]
            width = end - start
    
            if star == '*':  # significant
                pep_starts_sig.append(start)
                pep_ends_sig.append(end)
                diffs_sig.append(diff)
                widths_sig.append(width)
            else:  # not significant
                pep_starts_nonsig.append(start)
                pep_ends_nonsig.append(end)
                diffs_nonsig.append(diff)
                widths_nonsig.append(width)
    
        # Colors for significant bars from cmap
        colors_sig = []
        for diff in diffs_sig:
            rgba = custom_cmap(norm(diff))
            colors_sig.append(f"rgb({int(rgba[0]*255)},{int(rgba[1]*255)},{int(rgba[2]*255)})")
    
        # Grey color for non-significant bars
        colors_nonsig = ["rgb(230,230,230)"] * len(diffs_nonsig)
    
        fig = go.Figure()
        offset = 0.02
        # Add significant bars trace
        fig.add_trace(go.Bar(
            x=widths_sig,
            y=[y + offset for y in diffs_sig],
            base=pep_starts_sig,
            orientation='h',
            marker=dict(color=colors_sig, line=dict(color='black', width=0.5)),
            width=0.07,
            opacity=0.7,
            name='Significant',
            customdata=[[s, e] for s, e in zip(pep_starts_sig, pep_ends_sig)],
            hovertemplate="<b>Segment:</b> %{customdata[0]}-%{customdata[1]}<br><b>Difference:</b> %{y:.3f}<extra></extra>"
        ))
    
        # Add non-significant bars trace
        fig.add_trace(go.Bar(
            x=widths_nonsig,
            y=[y - offset for y in diffs_nonsig],
            base=pep_starts_nonsig,
            orientation='h',
            marker=dict(color=colors_nonsig, line=dict(color='black', width=0.5)),
            width=0.07,
            opacity=0.7,
            name='Not significant',
            customdata=[[s, e] for s, e in zip(pep_starts_nonsig, pep_ends_nonsig)],
            hovertemplate="<b>Segment:</b> %{customdata[0]}-%{customdata[1]}<br><b>Difference:</b> %{y:.3f}<extra></extra>"
        ))
    
        # Add insignificant grey zone ±CI
        fig.add_hrect(
            y0=-rounded_CI_result, y1=rounded_CI_result,
            fillcolor="lightgrey", opacity=0.2, line_width=0
        )
    
        # Add dashed CI lines
        fig.add_hline(y=rounded_CI_result, line_dash='dash', line_color='grey', opacity=0.7)
        fig.add_hline(y=-rounded_CI_result, line_dash='dash', line_color='grey', opacity=0.7)
        fig.add_hline(y=0, line_color='black', opacity=0.7)
        
        y_range = 2 * max_abs_x  # Because axis spans from -max_abs_x to +max_abs_x
        top_y = max_abs_x - 0.05 * y_range
        bottom_y = -max_abs_x + 0.05 * y_range
        
        fig.add_annotation(
            x=2,
            y=top_y,
            text=State_1,
            showarrow=False,
            font=dict(color='black', size=12)
        )
        
        fig.add_annotation(
            x=2,
            y=bottom_y,
            text=State_2,
            showarrow=False,
            font=dict(color='black', size=12)
        )

        
        
        fig.update_layout(
            margin=dict(l=1, r=1, b=1, t=20),
            title=dict(text=f"<b>Time</b> : {b_str}", font=dict(size=12, color='black')),
            xaxis=dict(
                showline=True,
                showgrid=False,
                showticklabels=True,
                linecolor='black',
                linewidth=2,
                mirror=True,
                range=[0, max(pep_ends_sig + pep_ends_nonsig) + 5],
                tickfont=dict(size=12, color='black'),
                title=dict(text='Protein Sequence Position', font=dict(size=14, color='black')),
            ),
            yaxis=dict(
                title=dict(text='Difference (Da)', font=dict(size=14, color='black')),
                showline=True,
                linecolor='black',
                linewidth=2,
                mirror=True,
                range=[-symmetric_limit, symmetric_limit]
            ),
            plot_bgcolor='white',
            paper_bgcolor='white',
            legend=dict(
                orientation='h',
        x=0.5,  # near right edge inside plot
        y=1.02,  # near top inside plot
        xanchor='center',
        yanchor='bottom',
        bgcolor='rgba(255,255,255,0.7)',  # semi-transparent background
        bordercolor='black',
        borderwidth=1,
        font=dict(size=11, color='black')
    ),
    showlegend=True,
        )
    
        plotly_filename = sanitize_filename(f'woods_plotly_{State_1}_{State_2}_{b_str}.html')
        plotly_filepath = os.path.join(plotly_folder, plotly_filename)
        fig.write_html(plotly_filepath)
    
        return fig, plotly_filepath





    
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}")



def calculate_per_peptide(main_window, selected_states, rounded_CI_results,new_df, plot_type, progress_callback=None):
    
    
    
    
    # Deterine the alpha level frm the main window #
    alpha = float(main_window.alpha_input.currentText())

    # Create a folder for Difference inside outputFolder
    difference_folder = os.path.join(main_window.outputFolder, "Difference_between_states_per_peptide")
    os.makedirs(difference_folder, exist_ok=True)

    # Read state data from CSV
    main_window.State_data = pd.read_csv(main_window.filepathInput, header=0)
    main_window.State_data["Start-End"] = main_window.State_data["Start"].astype(str) + "-" + main_window.State_data[
        "End"].astype(str)

    main_window.diff_plots = []
    main_window.vol_plots=[]
    main_window.state_plots_dict = {}
    state_plots_dict = {}

   
    # Generate all pairs of selected states
    state_combinations = list(combinations(selected_states, 2))

    # Convert tuples to strings
    state_combinations_str = [f"{combination[0]} - {combination[1]}" for combination in state_combinations]
    print("State combinations:", state_combinations_str)  # Add print statement here
    # Add items to state_combinations_list
    # Inside calculate_per_peptide:
    main_window.state_combinations_list_peptide.clear()
    main_window.state_combinations_list_peptide.addItems(state_combinations_str)

    print("State combinations added to list:", state_combinations_str)  # Add print statement here
    
    
    # Prepare progress dialog
    total_steps = len(state_combinations)

    progress_dialog = QProgressDialog(main_window)
    progress_dialog.setWindowTitle("")
    progress_dialog.setLabelText("Starting calculation…")
    progress_dialog.setCancelButtonText("Abort")
    progress_dialog.setMinimum(0)
    progress_dialog.setMaximum(100)

    progress_dialog.setWindowModality(Qt.WindowModal)


    progress_dialog.show()
    QApplication.processEvents()

    start_time = time.time()
    
    for i, (State_1, State_2) in enumerate(state_combinations, 0):
        if progress_dialog.wasCanceled():
            print("Plotting cancelled by user.")
            break

        # elapsed = time.time() - start_time
        # progress_dialog.setLabelText(f"Processing state: {State_1} vs {State_2}… (Elapsed: {elapsed:.1f} sec)")
        # progress_dialog.setValue(i)
        # QApplication.processEvents()
        
        elapsed = time.time() - start_time
        base_progress = (i / total_steps) * 100  # base percentage for this state
        progress_dialog.setLabelText(
            f"Processing state: {State_1} vs {State_2}… (Elapsed: {elapsed:.1f} sec)"
        )
        progress_dialog.setValue(int(base_progress))
        QApplication.processEvents()
      
    
    
    
    
        rounded_CI_result = rounded_CI_results.get((State_1, State_2), None)
        if rounded_CI_result is None:
            show_warning(f"CI result not found for {State_1} and {State_2}")
            
        
        
        subset_df = new_df[new_df['State'].isin([State_1, State_2])]
        
        state_folder = os.path.join(difference_folder, f"{State_1}_{State_2}")
        os.makedirs(state_folder, exist_ok=True)
        # Create folders for Matplotlib and Plotly plots inside the state folder
        matplotlib_folder = os.path.join(state_folder, "Matplotlib_Plots")
        os.makedirs(matplotlib_folder, exist_ok=True)
        plotly_folder = os.path.join(state_folder, "Plotly_Plots")
        os.makedirs(plotly_folder, exist_ok=True)
        

        # Initialize list to hold plots for this state combination
        state_plots = []
        skip_peptides = main_window.get_peptides_to_skip()  # e.g. returns [] or None if no peptides to skip
        
        if skip_peptides:
            filtered_state_data = remove_skipped_peptides(main_window.State_data, skip_peptides)
            subset_df =  remove_skipped_peptides(subset_df, skip_peptides)

            print(f"Peptides to skip: {skip_peptides}")
            print(f"Total peptides after filtering: {len(filtered_state_data)}")
        else:
            filtered_state_data = main_window.State_data  # no filtering, use original
            print("No peptides to skip, no filtering applied")

        
        # Then proceed with filtered_state_data as before
        State_1_data = filtered_state_data.loc[filtered_state_data['State'] == State_1]
        # ... and so on
        # Extract data for State_1
        #State_1_data = main_window.State_data.loc[main_window.State_data['State'] == State_1]
        Uptake_State_1 = State_1_data[['Sequence', 'Start-End', 'Start', 'End', 'Exposure', 'Uptake', 'Uptake SD']]

        # Extract data for State_2
        State_2_data = filtered_state_data.loc[filtered_state_data['State'] == State_2]

        #State_2_data = main_window.State_data.loc[main_window.State_data['State'] == State_2]
        Uptake_State_2 = State_2_data[['Sequence', 'Start', 'End', 'Exposure', 'Uptake', 'Uptake SD']]
        Uptake_State_2 = Uptake_State_2.rename(
            columns={'Uptake': 'Uptake_State_2', 'Uptake SD': 'UptakeSD_State_2'}
        )

        # Merge data for both states
        Diff_data_per_pep = Uptake_State_1.merge(Uptake_State_2)

        # Calculate the difference between Uptake values for State_1 and State_2
        Diff_data_per_pep['D_s1_s2'] = Diff_data_per_pep['Uptake'] - Diff_data_per_pep['Uptake_State_2']

        # Add a new column indicating whether 'delta_S1_S2' is within the range (+GST, -GST)
        Diff_data_per_pep['D_s1_s2_GST'] = np.where((Diff_data_per_pep['D_s1_s2'] > rounded_CI_result) |
                                                     (Diff_data_per_pep['D_s1_s2'] < -rounded_CI_result),
                                                     Diff_data_per_pep['D_s1_s2'], np.nan)

        # Calculate p-values using t-test
        p_value_delta_S1_S2 = []
        for ind in Diff_data_per_pep.index:
            a = Diff_data_per_pep['Uptake'][ind]
            b = Diff_data_per_pep['Uptake_State_2'][ind]
            a_SD = Diff_data_per_pep['Uptake SD'][ind]
            b_SD = Diff_data_per_pep['UptakeSD_State_2'][ind]
            n1 = 3
            n2 = 3
            res = ttest_ind_from_stats(a, a_SD, n1, b, b_SD, n2)

            p_value_delta_S1_S2.append(res[1])

        # Add p-values to the DataFrame
        Diff_data_per_pep['p_val_D_s1_s2'] = p_value_delta_S1_S2

        # Create a new column 'delta_S1_S2_GST_filtered' with NaN values
        Diff_data_per_pep['D_s1_s2_GST_fil'] = np.nan

        # Only keep values in 'delta_S1_S2_GST_filtered' where p-value is smaller than alpha
        Diff_data_per_pep.loc[(Diff_data_per_pep['p_val_D_s1_s2'] < alpha),
                              'D_s1_s2_GST_fil'] = Diff_data_per_pep['D_s1_s2_GST']

        # Filter p-values based on the significance level (alpha) and data in 'delta_S1_S2_GST_filtered'
        Diff_data_per_pep['p_val_GST_D_s1_s2'] = np.where(
            (Diff_data_per_pep['p_val_D_s1_s2'] < alpha) &
            ~Diff_data_per_pep['D_s1_s2_GST_fil'].isnull(),
            p_value_delta_S1_S2,
            '')
        Diff_data_per_pep['p_val_GST_D_s1_s2'] = np.where(
            (Diff_data_per_pep['p_val_D_s1_s2'] < alpha) & ~Diff_data_per_pep['D_s1_s2_GST_fil'].isnull(),
            '*', ' ')

        Diff_data_per_pep['Significance'] = (
            (Diff_data_per_pep['p_val_D_s1_s2'] < alpha) &
            ((Diff_data_per_pep['D_s1_s2'] > rounded_CI_result) |
             (Diff_data_per_pep['D_s1_s2'] < -rounded_CI_result))
        )

        ##### ADDING THE SUM OF uPTAKE DIFFERENCE AT THE END AS TIME POINT 1000000 #####

        # Calculate the sums for the specified columns for each peptide
        sum_per_peptide = Diff_data_per_pep.groupby('Sequence')[['Uptake', 'Uptake_State_2', 'Uptake SD', 'UptakeSD_State_2', 'D_s1_s2', 'D_s1_s2_GST', 'D_s1_s2_GST_fil', 'Significance']].sum()
        
        
       

        
        # Create a list to store the final DataFrame rows
        final_rows = []
        
        # Iterate over each peptide sequence
        for peptide, group in Diff_data_per_pep.groupby('Sequence', sort=False):
            # Add the original group rows to the final list
            final_rows.append(group)
            
            # Calculate the sum for the current peptide
            sums = sum_per_peptide.loc[peptide]
            # Check if there is something in the last column for the specific sequence
            last_column_value = '*' if any(str(x).strip() == '*' for x in group['p_val_GST_D_s1_s2']) else ''
            
            # Define significance for the sum row (based on D_s1_s2 only)
            sum_significance = (abs(sums['D_s1_s2']) > rounded_CI_result)
            # Check if there is something in the last column for the specific sequence

            #last_column_value = '*' if '*' in group.iloc[:, -1].values else ''
    
            # Create the sum row
            sum_row_values = [
            peptide, 
            group['Start-End'].iloc[0], 
            group['Start'].iloc[0], 
            group['End'].iloc[0], 
            '1000000', 
            sums['Uptake'], sums['Uptake SD'], 
            sums['Uptake_State_2'], sums['UptakeSD_State_2'], 
            sums['D_s1_s2'], sums['D_s1_s2_GST'], '', 
              # here
            sums['D_s1_s2_GST_fil'], last_column_value, sum_significance  
        ]





            sum_row = pd.DataFrame([sum_row_values], columns=Diff_data_per_pep.columns)
        
            # Append the sum row to the final list
            final_rows.append(sum_row)
        
        # Concatenate all the DataFrames in the final list
        Diff_data_per_pep = pd.concat(final_rows, ignore_index=True)
        # Keep only '*' and remove everything else from the 'p_val_GST_D_s1_s2' column
        Diff_data_per_pep['p_val_GST_D_s1_s2'] = Diff_data_per_pep['p_val_GST_D_s1_s2'].apply(lambda x: '*' if x == '*' else '-')
        
        
    
        # Define a dictionary mapping old column names to new column names
        new_column_names = {
            'D_s1_s2': 'Difference',
            'D_s1_s2_GST': 'Diff_filtered_by_GST','p_val_D_s1_s2': 'p_value', 
            'D_s1_s2_GST_fil': 'Diff_hybrid_filtered',' p_val_GST_D_s1_s2': 'p_value*'}
        
        # Rename columns in Diff_data_per_pep inplace or assign to a new variable
        Diff_data_per_peptide = Diff_data_per_pep.rename(columns=new_column_names)
        
        # Then save to CSV
        output_filename = f'Diff_data_per_peptide{State_1}_{State_2}.csv'
        Diff_data_per_peptide.to_csv(os.path.join(state_folder, output_filename), header=True, index=False)

        
        
        if progress_callback:
            progress_callback(i / total_steps * 100)
        
        
        ###plotting per peptide ####
        # Load Diff_data_per_pep for the current state combination
        
        Diff_data = Diff_data_per_pep
        
        # Get unique exposure times
        Diff_data['Exposure'] = pd.to_numeric(Diff_data['Exposure'], errors='coerce')


        uniqueTime = sorted(Diff_data['Exposure'].dropna().unique())
        timepoint_counter = 0
        
        
        # Global color normalization range including NaNs dropped
        global_min = np.nanmin(Diff_data['D_s1_s2_GST'])
        global_max = np.nanmax(Diff_data['D_s1_s2_GST'])
        
        # Optional: Add buffer for better visualization
        buffer = 1.0
        global_min -= buffer
        global_max += buffer

        
        for t, e in enumerate(uniqueTime):
            pep = Diff_data.loc[Diff_data['Exposure'] == e, 'Start-End']
            delta_S1_S2 = Diff_data.loc[Diff_data['Exposure'] == e, 'D_s1_s2']
            delta_S1_S2_GST_filtered = Diff_data.loc[Diff_data['Exposure'] == e, 'D_s1_s2_GST']
            p_values = Diff_data.loc[Diff_data['Exposure'] == e, 'p_val_GST_D_s1_s2']
            
                       
            # Skip plotting when t is 0
            if e == 0:
                continue

            # Calculate dynamic y-axis limits
            min_value = min(np.nanmin(delta_S1_S2), np.nanmin(delta_S1_S2))
            max_value = max(np.nanmax(delta_S1_S2), np.nanmax(delta_S1_S2))
            # Calculate dynamic y-axis limits

            # Add a buffer for better visualization
            buffer = 1.0
            min_value -= buffer
            max_value += buffer

            # Call the plot_per_peptide function
            fig, plotly_filepath = plot_per_peptide(main_window, matplotlib_folder, plotly_folder, State_1, State_2, str((e)), pep,
                                                     delta_S1_S2, delta_S1_S2_GST_filtered, p_values, buffer, global_min,
                                                     global_max, rounded_CI_result, plot_type)
            
            
            #(main_window, matplotlib_folder, plotly_folder, State_1, State_2, b, pep, delta_S1_S2, delta_S1_S2_GST_filtered, p_values, buffer, min_value, max_value, rounded_CI_result, plot_type)
            # Append the plot to the list
            state_plots.append(fig)
            
            # Save Plotly plot inside the Plotly folder within the state folder
            plotly_filename = f'plotly_{State_1}_{State_2}_{e}.html'
            plotly_filepath = os.path.join(plotly_folder, plotly_filename)
            #fig.write_html(os.path.join(plotly_folder, plotly_filename))
            main_window.diff_plots.append(fig)

            # elapsed = time.time() - start_time
            
            # sub_progress = (i + (t + 1) / len(uniqueTime)) / total_steps * 100
            
            # progress_dialog.setLabelText(
            #     f"Plotting time point {t+1}/{len(uniqueTime)} for {State_1} vs {State_2}… ({sub_progress:.0f}%, Elapsed: {elapsed:.1f} sec)"
            # )
            # progress_dialog.setValue(int(sub_progress))
            
            # QApplication.processEvents()
            
            # if progress_dialog.wasCanceled():
            #     break
        # fractional progress within current state
            sub_progress = ((i + (t + 1) / len(uniqueTime)) / total_steps) * 100
        
            elapsed = time.time() - start_time
            progress_dialog.setLabelText(
                f"Plotting time point {t+1}/{len(uniqueTime)} for {State_1} vs {State_2}… ({sub_progress:.0f}%, Elapsed: {elapsed:.1f} sec)"
            )
            progress_dialog.setValue(int(sub_progress))
            QApplication.processEvents()
        
            if progress_dialog.wasCanceled():
                break
                
        # Update UI first
        elapsed = time.time() - start_time
        progress = ((i + 0.9) / total_steps) * 100
        progress_dialog.setLabelText(
            f"Plotting Volcano… ({progress:.0f}%, Elapsed: {elapsed:.1f} sec)"
        )
        progress_dialog.setValue(int(progress))
        QApplication.processEvents()
        
        # Then run volcano plotting
        volcano_fig = create_volcano_plot_pyqt(
            Diff_data, rounded_CI_result, alpha, plotly_folder, plotly_filepath
        )
        
        # Update UI before histogram
        elapsed = time.time() - start_time
        progress = ((i + 1.0) / total_steps) * 100
        progress_dialog.setLabelText(
            f"Plotting Histogram… ({progress:.0f}%, Elapsed: {elapsed:.1f} sec)"
        )
        progress_dialog.setValue(int(progress))
        QApplication.processEvents()
        
        # Then run histogram plotting
        histogram_fig = plot_sd_histogram_plotly(subset_df, plotly_folder, s=5, n_bootstrap=10)
        
        if progress_dialog.wasCanceled():
            break

        
        
        # Store figures if needed
        # Append these summary plots to the state_plots list
        state_plots.append(volcano_fig)
        state_plots.append(histogram_fig)
        
        # Store the complete list of plots for this state combination in the dict
        main_window.state_plots_dict[f"{State_1} - {State_2}"] = state_plots

        
        state_plots = main_window.state_plots_dict.get(f"{State_1} - {State_2}")
        if state_plots:
            # For example, first few are individual peptide plots
            peptide_figs = state_plots[:-2]
            volcano_fig = state_plots[-2]
            histogram_fig = state_plots[-1]
        
            # Then you can display volcano_fig and histogram_fig in your widgets

       

        # Update progress
        elapsed = time.time() - start_time
        elapsed_formatted = time.strftime("%H:%M:%S", time.gmtime(elapsed))
        progress_dialog.setLabelText(
            f"Processing state {i + 1} of {total_steps}... Elapsed: {elapsed_formatted}"
        )
        #progress_dialog.setValue(i + 1)
        QApplication.processEvents()

        if progress_dialog.wasCanceled():
            break

    progress_dialog.setValue(100)
    progress_dialog.close()




def plot_sd_histogram_plotly(data, plotly_folder, s=5, n_bootstrap=10):
    """
    Plot error distribution of uptake differences using bootstrapping,
    separately for each state, with hover showing state, sequence, and exposure.
    """
    filtered_df = data[(data['Exposure'] > 0) & (data['Uptake'].notna())].copy()

    bootstrap_records = []

    state_colors = ['lightgreen', 'lightblue']  # expand if you have more than 2 states
    states = filtered_df['State'].unique()

    for idx, state in enumerate(states):
        color = state_colors[idx % len(state_colors)]
        state_df = filtered_df[filtered_df['State'] == state]
        grouped = state_df.groupby(['Sequence', 'Exposure'])
        print(f"Processing state: {state}")
        for (sequence, exposure), group in grouped:
            uptake_vals = group['Uptake'].values
            if len(uptake_vals) < 2:
                continue
            
            # pick start and end (assumes all rows in this group have same start/end)
            start = group['Start'].iloc[0]
            end = group['End'].iloc[0]
                    
            # Pairwise signed differences
            diffs = []
            for i in range(len(uptake_vals)):
                for j in range(len(uptake_vals)):
                    if i != j:
                        diffs.append(uptake_vals[i] - uptake_vals[j])

            if not diffs:
                continue

            sampled_diffs = np.random.choice(diffs, size=s, replace=True)

            for _ in range(n_bootstrap):
                sample = np.random.choice(sampled_diffs, size=s, replace=True)
                mean = np.mean(sample)
                bootstrap_records.append({
                    'state': state,
                    'start': start,
                    'end': end,
                    'exposure': exposure,
                    'bootstrap_mean': mean,
                    'color': color
                })

    if not bootstrap_records:
        raise ValueError("No bootstrap data generated; check input data.")

    bootstrap_df = pd.DataFrame(bootstrap_records)

    # Calculate 95% confidence interval on all data combined
    all_means = bootstrap_df['bootstrap_mean'].values
    ci_lower = np.percentile(all_means, 2.5)
    ci_upper = np.percentile(all_means, 97.5)

    # Create Plotly figure
    fig = go.Figure()

    for state, color in zip(states, state_colors):
        df_state = bootstrap_df[bootstrap_df['state'] == state]
        fig.add_trace(go.Histogram(
            x=df_state['bootstrap_mean'],
            nbinsx=100,
            name=f'{state}',
            marker=dict(color=color, line=dict(color='black', width=1)),
            opacity=0.7,
            customdata=np.stack([df_state['state'], df_state['start'], df_state['end'],df_state['exposure']], axis=-1),
            hovertemplate=(
            "State: %{customdata[0]}<br>"
            "Start: %{customdata[1]}<br>"
            "End: %{customdata[2]}<br>"
            "Exposure: %{customdata[3]}<br>"
            "Bootstrap Mean: %{x:.2f}<extra></extra>"
            )

        ))

    # Add red shaded regions outside confidence interval
    fig.add_vrect(
        x0=min(all_means), x1=ci_lower,
        fillcolor="red", opacity=0.09,
        layer="below", line_width=0,
        annotation_text=f"< {ci_lower:.2f} ↓",
        annotation_position="top left"
    )

    fig.add_vrect(
        x0=ci_upper, x1=max(all_means),
        fillcolor="red", opacity=0.09,
        layer="below", line_width=0,
        annotation_text=f"> {ci_upper:.2f} ↑",
        annotation_position="top right"
    )

    # Layout
    fig.update_layout(
        title=dict(text="Error Distribution of Δ", font=dict(size=12), x=0.0, xanchor='left'),
        xaxis_title="Difference Between Replicates (Da)",
        yaxis_title="Frequency",
        template="simple_white",
        font=dict(size=12, color='black'),
        margin=dict(l=1, r=1, b=1, t=20),
        bargap=0.2,
        barmode='overlay',
        xaxis=dict(showgrid=True, gridcolor='lightgrey', showline=True,
                   linecolor='black', linewidth=2, mirror=True,
                   title_font=dict(size=12), tickfont=dict(size=10)),
        yaxis=dict(showgrid=True, gridcolor='lightgrey', showline=True,
                   linecolor='black', linewidth=2, mirror=True,
                   title_standoff=15, title_font=dict(size=12), tickfont=dict(size=10)),
        plot_bgcolor='white',
        paper_bgcolor='white',
        width=450,
        height=350, legend=dict(
            orientation='v',
    x=0.85,  # near right edge inside plot
    y=0.7,  # near top inside plot
    xanchor='center',
    yanchor='bottom',
    bgcolor='rgba(255,255,255,0.7)',  # semi-transparent background
    bordercolor='black',
    borderwidth=1,
    font=dict(size=9, color='black')
),
showlegend=True,
    )


    # Ensure folder exists
    os.makedirs(plotly_folder, exist_ok=True)

    # Save the plot
    histogram_filename = "histogram_plot.html"
    histogram_path = os.path.join(plotly_folder, histogram_filename)
    fig.write_html(histogram_path)
    return fig

  

def create_volcano_plot_pyqt(Diff_data, gst, alpha, plotly_folder, plotly_filepath):
    """
    Generate a polished volcano plot using Plotly and save as an HTML file for PyQt compatibility.

    Parameters:
        Diff_data (DataFrame): Must contain columns 'D_s1_s2', 'p_val_D_s1_s2', 'Significance', and optionally 'Start-End'.
        gst (float): Global significance threshold (x-axis cutoff).
        alpha (float): P-value cutoff for significance (y-axis threshold).
        plotly_folder (str): Folder path to save HTML.
        plotly_filepath (str): Full HTML save path.
    """
    # Convert to numeric, forcing invalid values to NaN
    Diff_data['p_val_D_s1_s2'] = pd.to_numeric(Diff_data['p_val_D_s1_s2'], errors='coerce')

    # Ensure p-values are not 0 to avoid log10(0)
    Diff_data['p_val_D_s1_s2'] = Diff_data['p_val_D_s1_s2'].replace(0, 1e-100)
    Diff_data['p_val_D_s1_s2'] = Diff_data['p_val_D_s1_s2'].astype(float)

    # Define ranges
    x_data = Diff_data['D_s1_s2']
    y_data = -np.log10(Diff_data['p_val_D_s1_s2'])
    
    # compute finite min/max
    x_min, x_max = np.nanmin(x_data), np.nanmax(x_data)
    y_min, y_max = 0, np.nanmax(y_data)
    
    # symmetric x range, padded 10%
    x_abs_max = max(abs(x_min), abs(x_max))
    x_range = [-x_abs_max * 1.1, x_abs_max * 1.1]
    
    # y range padded 10%, minimum height 3 (optional)
    y_range_max = max(3, y_max * 1.1)
    y_range = [0, y_range_max]

    # Color normalization and custom colormap (blue-white-red)
    norm = Normalize(vmin=-x_max, vmax=x_max)
    custom_cmap = LinearSegmentedColormap.from_list("custom_cmap", ["blue", "white", "red"])

    # Assign marker colors based on significance
    marker_colors = [
        '#%02x%02x%02x' % tuple(int(c * 255) for c in custom_cmap(norm(row['D_s1_s2']))[:3])
        if row['Significance'] else '#E5E5E5'
        for _, row in Diff_data.iterrows()
    ]

    # Create Plotly figure
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=Diff_data['D_s1_s2'],
        y=-np.log10(Diff_data['p_val_D_s1_s2']),
        mode='markers',
        marker=dict(color=marker_colors, size=10, line=dict(color='black', width=0.5)),
        opacity=0.9,
        text=Diff_data.get('Start-End', None)
    ))

    # Add horizontal and vertical threshold lines
    fig.add_shape(
        type='line',
        x0=gst, x1=gst,
        y0=0, y1=y_range[1],
        line=dict(color='black', dash='dash', width=0.5)
    )
    fig.add_shape(
        type='line',
        x0=-gst, x1=-gst,
        y0=0, y1=y_range[1],
        line=dict(color='black', dash='dash', width=0.5)
    )
    fig.add_shape(
        type='rect',
        x0=x_range[0], x1=-gst,
        y0=-np.log10(alpha), y1=y_range[1],
        fillcolor='rgba(173, 216, 230, 0.2)',
        line=dict(width=0)
    )
    fig.add_shape(
        type='rect',
        x0=gst, x1=x_range[1],
        y0=-np.log10(alpha), y1=y_range[1],
        fillcolor='rgba(255, 182, 193, 0.2)',
        line=dict(width=0)
    )


    # Final layout tweaks
    fig.update_layout(
        title=dict(text="Volcano Plot", font=dict(size=12)),
        xaxis_title="ΔD (Da)",
        yaxis_title="-log10(p-value)",
        xaxis=dict(showgrid=True, gridcolor='lightgrey', showline=True,
                   linecolor='black', linewidth=1, mirror=True,title_font=dict(size=12), tickfont=dict(size=10)),
        yaxis=dict(showgrid=True, gridcolor='lightgrey', showline=True,
                   linecolor='black', linewidth=1, mirror=True, title_standoff=15, title_font=dict(size=12), tickfont=dict(size=10)),
        margin=dict(l=1, r=1, b=1, t=20),
        font=dict(size=12, color='black'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        width=450,
        height=350,
    )

    fig.update_xaxes(range=x_range, showline=True,
                     linecolor='black', linewidth=2, mirror=True)
    
    fig.update_yaxes(range=y_range, showline=True,
                     linecolor='black', linewidth=2, mirror=True)


  


    plotly_filename = f'volcano.html'
    plotly_filepath = os.path.join(plotly_folder, plotly_filename)
    fig.write_html(plotly_filepath)
    return fig


def process_data(diff_data, state_folder, df, delta, delta_fil, delta_p_val, weights, main_window, State_1, State_2, rounded_CI_result, matplotlib_folder, plotly_folder, state_plots, plot_type):
    # Extract unique exposure times
    unique_time = diff_data['Exposure'].unique()
    # Convert the 'Exposure' column to floats
    diff_data['Exposure'] = diff_data['Exposure'].astype(float)
    
    # Extract and sort unique Exposure values
    unique_time = sorted(diff_data['Exposure'].unique())
    
    all_data = []
    plot_data_list = []


    # Iterate over each exposure time
    for t, e in enumerate(unique_time):
        # Skip plotting when exposure time is 0
        if e == 0:
            continue
        
        # Filter data for the current exposure time and select required columns
        diff_d_per_time = diff_data.loc[diff_data['Exposure'] == e, ['Start-End', 'Sequence', 'Start', 'End', 'D_s1_s2', 'D_s1_s2_GST_fil', 'p_val_GST_D_s1_s2_num']]

        # Rename columns for clarity
        diff_d_per_time.columns = ['Start-End', 'Sequence', 'Start', 'End', 'delta_S1_S2', 'delta_S1_S2_fil', 'p_values']

          
        # Reorder columns
        diff_d_per_time = diff_d_per_time.reindex(['Sequence', 'Start-End', 'Start', 'End', 'delta_S1_S2', 'delta_S1_S2_fil', 'p_values'], axis=1)
        diff_d_per_time = diff_d_per_time.reset_index(drop=True)
        

        # Reorder columns
        diff_d_per_time = diff_d_per_time.reindex(['Sequence','Start-End', 'Start', 'End', 'delta_S1_S2', 'delta_S1_S2_fil','p_values'], axis=1)
        diff_d_per_time = diff_d_per_time.reset_index(drop=True)
        # Initialize column names
        A = 'delta_S1_S2'
        B = 'p_values'
        C = 'delta_S1_S2_fil'
        
        # Extract start and end positions
        Start = diff_d_per_time['Start']
        End = diff_d_per_time['End']
        
        
        # Initialize dicts before loop
        new_delta_cols = {}
        new_delta_fil_cols = {}
        new_delta_p_val_cols = {}
        new_weights_cols = {}
        
        for j in range(len(diff_d_per_time['Start'])):
            n1 = diff_d_per_time.iloc[j, 2]
            n2 = diff_d_per_time.iloc[j, 3]
            
            length = list(range(n1 + 1, n2 + 1))
            sequence = diff_d_per_time.loc[j, 'Sequence']
            P = sequence.count('P')
            n_P = len(sequence) - P - 1
            
            a = diff_d_per_time.loc[j, A] / n_P
            b = diff_d_per_time.loc[j, B]
            c = diff_d_per_time.loc[j, C] / n_P
            
            s_delta = pd.Series(index=delta.index, dtype=float)
            s_delta_fil = pd.Series(index=delta_fil.index, dtype=float)
            s_delta_p_val = pd.Series(index=delta_p_val.index, dtype=float)
            s_weights = pd.Series(index=weights.index, dtype=float)
            
            valid_length = [pos for pos in length if pos in s_delta.index]
            if valid_length:
                s_delta.loc[valid_length] = a
                s_delta_fil.loc[valid_length] = c
                s_delta_p_val.loc[valid_length] = b
                s_weights.loc[valid_length] = n_P

            
            new_delta_cols[str(j)] = s_delta
            new_delta_fil_cols[str(j)] = s_delta_fil
            new_delta_p_val_cols[str(j)] = s_delta_p_val
            new_weights_cols[str(j)] = s_weights
        
        # END of peptide loop — Now concatenate once
        delta = pd.concat([delta, pd.DataFrame(new_delta_cols)], axis=1)
        delta_fil = pd.concat([delta_fil, pd.DataFrame(new_delta_fil_cols)], axis=1)
        delta_p_val = pd.concat([delta_p_val, pd.DataFrame(new_delta_p_val_cols)], axis=1)
        weights = pd.concat([weights, pd.DataFrame(new_weights_cols)], axis=1)
        
        # Convert DataFrames for further processing
        delta_time = pd.DataFrame(delta)
        delta_fil = pd.DataFrame(delta_fil)
        delta_p_val = pd.DataFrame(delta_p_val)
        weights = pd.DataFrame(weights)
        
        # Convert to numeric (skipping first two columns)
        delta_time_v2 = delta_time.iloc[:, 2:].apply(pd.to_numeric, errors='coerce')
        delta_fil_v2 = delta_fil.iloc[:, 2:].apply(pd.to_numeric, errors='coerce')
        delta_p_val_v2 = delta_p_val.iloc[:, 2:].apply(pd.to_numeric, errors='coerce')
        weights_v2 = weights.iloc[:, 2:].apply(pd.to_numeric, errors='coerce')

            
            # # Replace NaN values with 0
            # delta_time_v2 = delta_time_v2.fillna(0)
            # delta_fil_v2 = delta_fil_v2.fillna(0)
            # delta_p_val_v2 = delta_p_val.fillna(0)
            # weights = weights.fillna(0)
          
           
            # Calculate weighted averages
            
                   
            
        # Sum all columns
        weights_sum = weights_v2.sum(axis=1).replace(0, np.nan)
        
                  
        weighted_average = delta_time_v2 * weights_v2
        weighted_average_fil = delta_fil_v2 * weights_v2
        weighted_average_P = delta_p_val_v2 * weights_v2
            
        # Calculate Flattened_data, Flattened_fil, and Weights
        delta_time_v2['Flattened_data'] = (weighted_average.sum(axis=1)) / (weights_sum)
        delta_fil_v2['Flattened_fil'] = (weighted_average_fil.sum(axis=1)) / (weights_sum)
        delta_p_val_v2['Flattened_p_values'] = (weighted_average_P.sum(axis=1)) / (weights_sum)
        
       
        # Create a new DataFrame with calculated values
        data = pd.DataFrame(zip(delta_time_v2['Flattened_data'], delta_fil_v2['Flattened_fil'], delta_p_val_v2['Flattened_p_values']),
                            columns=['Flattened_data', 'Flattened_fil', 'Flattened_p_values' ])
        
       
        data.index += 1

        # Add additional columns
        data['AminoAcid'] = delta['AminoAcid']
        data['seq'] = delta['seq']
        # Reorder columns to place 'AminoAcid' and 'seq' first
        columns_order = ['AminoAcid', 'seq'] + [col for col in data.columns if col not in ['AminoAcid', 'seq']]
        data = data[columns_order]
        
        # Replace NaN values in certain columns
        data.loc[data.seq == 'P', 'Flattened_data'] = np.nan
        data.loc[data.seq == 'P', 'Flattened_p_values'] = np.nan
        data.loc[data.seq == 'P', 'Flattened_fil'] = np.nan
        
        # Filter Flattened_p_values
        data['Flattened_p_values_filter'] = data['Flattened_p_values']
        l = data['Flattened_p_values_filter']._get_numeric_data()
        l[l > 0.05] = np.nan
        l[l == 0] = np.nan
        l[l < 0.05] = 0
        
        data[['Flattened_p_values_filter']] = data[['Flattened_p_values_filter']].fillna(' ')
        data[['Flattened_p_values_filter']] = data[['Flattened_p_values_filter']].replace(0, '*')
        


        
        data2 = data.rename(columns={col: f"{col}_{e}" for col in data.columns[2:]})
        data2 = data2.set_index(['AminoAcid', 'seq'])

        # Save DataFrame to CSV file
        #data2.to_csv(os.path.join(state_folder,'Flat_diff_corr_' + str(e) + '.csv'), index=True, header=True)
        


       

        # # Plot and save data
        #plot_and_save(main_window, data, e, rounded_CI_result, matplotlib_folder, plotly_folder, State_1, State_2, state_plots,plot_type)
      
      # Append to the list
      # Collect data for later plotting
        plot_data_list.append((data.copy(), e))
        all_data.append(data2)           
    # Combine all timepoints into one DataFrame
    combined_df = pd.concat(all_data, axis=1)
    output_filename = f'Diff_data_per_aa_{State_1}_{State_2}.csv'
    
   
    # Concatenate all timepoints to find global min and max
    all_flat_data = pd.concat([d[['Flattened_data']] for d, _ in plot_data_list])
    vmin = all_flat_data['Flattened_data'].min()
    vmax = all_flat_data['Flattened_data'].max()
    for data, e in plot_data_list:
        plot_and_save(main_window, data, e, rounded_CI_result, matplotlib_folder, plotly_folder,
                  State_1, State_2, state_plots, plot_type, vmin=vmin, vmax=vmax)

    
    
    # Save to CSV if you want
    combined_df.to_csv(os.path.join(state_folder,output_filename), index=True)
    
   
    
        # Prepare heatmap data
    heatmap_df = combined_df.filter(like='Flattened_fil_').reset_index()
    heatmap_df.set_index(['AminoAcid', 'seq'], inplace=True)
    
    # Rename columns to just timepoints for clarity
    heatmap_df.columns = [col.replace('Flattened_fil_', '') for col in heatmap_df.columns]
    
    # Optional: sort rows by sequence position if desired
    heatmap_df = heatmap_df.sort_index()
    if plot_type == "heatmap":
        plot_heatmaps_and_save_all(main_window,heatmap_df, matplotlib_folder, plotly_folder, State_1, State_2, state_plots)

    return all_data


def plot_heatmaps_and_save_all(main_window, heatmap_df, matplotlib_folder, plotly_folder, State_1, State_2, state_plots):
   

    heatmap_enabled = main_window.heatmap_radio.isChecked()
    print(f"Heatmap enabled? {heatmap_enabled}")

    print(f"Heatmap DataFrame shape: {heatmap_df.shape}")
    print(f"Columns (timepoints): {list(heatmap_df.columns)}")

    # Rows = timepoints, Columns = peptides/amino acids
    # Extract amino acids for x-axis
    amino_acids = heatmap_df.index.get_level_values('AminoAcid').tolist()

    z = []
    for timepoint in heatmap_df.columns:
        delta_vals = heatmap_df[timepoint]

        # Handle NaNs
        delta_vals_filled = delta_vals.fillna(0)

        # Per-column max absolute value
        max_abs = delta_vals_filled.abs().max()

        # Avoid division by zero
        if max_abs != 0:
            normalized = delta_vals_filled / max_abs
        else:
            normalized = delta_vals_filled * 0  # all zero

        z.append(normalized.tolist())

    # Make into a numpy array
    z_arr = np.array(z)

    # Calculate global min and max for color scale over all data
    min_value = np.nanmin(z_arr) - 0.05
    max_value = np.nanmax(z_arr) + 0.05
    print(f"Global zmin: {min_value}, zmax: {max_value}")

    # y-axis labels are timepoints
    #y_labels = [f"{float(tp):.1f}" for tp in heatmap_df.columns]
    y_labels = []
    for tp in heatmap_df.columns:
        tp_float = float(tp)
        if int(tp_float) == 1000000:
            y_labels.append("Summary")
        else:
            y_labels.append(f"{tp_float:.3f}".rstrip('0').rstrip('.'))

    # zmin, zmax, zmid for colorscale
    zmin = -1
    zmax = 1
    zmid = 0

    # Plotly Heatmap
    custom_rd_bu_r = [
        [0.0, '#4575b4'],   # blue 
        [0.5, '#ffffff'],   # white
        [1.0,'#d73027']    # red   # blue at max
    ]

    fig_heatmap = go.Figure(data=go.Heatmap(
        z=z_arr,
        x=amino_acids,
        y=y_labels,
        colorscale=custom_rd_bu_r,
        zmin=zmin,
        zmax=zmax,
        zmid=zmid,
        colorbar=dict(
            title=dict(
                text="Δ(Da)",
                font=dict(size=12, color='black')
            ),
            tickfont=dict(size=10, color='black'),
            thickness=10
        )
    ))

    fig_heatmap.update_layout(
        xaxis=dict(
            tickangle=-30,
            showline=True,
            showgrid=False,
            linecolor='black',
            linewidth=2,
            mirror=True,
            tickfont=dict(size=12, color='black'),
            title=dict(text='Amino acid', font=dict(size=14, color='black')),
        ),
        yaxis=dict(
            showline=True,
            showgrid=False,
            showticklabels=True,
            linecolor='black',
            linewidth=2,
            mirror=True,
            tickfont=dict(size=12, color='black'),
            title=dict(text='Timepoints', font=dict(size=14, color='black')),
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=10, r=1, b=20, t=40),
        title=dict(
            text=f"<b>{State_1} vs {State_2} Heatmap</b>",
            font=dict(size=14, color='black')
        )
    )

    # Save Plotly
    plotly_filename = f'heatmap_{State_1}_{State_2}_all_timepoints.html'
    plotly_filepath = os.path.join(plotly_folder, plotly_filename)
    print(f"Saving combined heatmap HTML to: {plotly_filepath}")

    try:
        fig_heatmap.write_html(plotly_filepath)
        print(f"Saved successfully: {plotly_filepath}")
    except Exception as e:
        print(f"Error saving file {plotly_filepath}: {e}")

    # Append the combined heatmap figure to the state_plots list
    state_plots.append(fig_heatmap)

 

   
    custom_cmap = mcolors.LinearSegmentedColormap.from_list('custom_RdBu_r', [
         (0.0, '#4575b4'),   # blue 
         (0.5, '#ffffff'),   # white
         (1.0,'#d73027')    # red
     ])




    fig, ax = plt.subplots(figsize=(30, 8))

    cax = ax.imshow(z_arr, aspect='auto', cmap=custom_cmap, vmin=zmin, vmax=zmax)

    
    # Set x-axis ticks at regular intervals
    xtick_positions = np.arange(0, len(amino_acids), 50)  # 10, 50, 100, 150, ...
    xtick_labels = [amino_acids[i] for i in xtick_positions]  # -1 because Python is 0-indexed

    
    
    
    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(xtick_labels, rotation=0, fontsize=16)

    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=16)

    ax.set_xlabel("Amino acid", fontsize=18)
    ax.set_ylabel("Timepoints", fontsize=18)

    cbar = fig.colorbar(cax, orientation='vertical')
    cbar.set_label("Δ(Da)",rotation=0, labelpad=20, fontsize=16)
    cbar.ax.tick_params(labelsize=16)

    plt.title(f"{State_1} vs {State_2} Heatmap", fontsize=18)
    plt.tight_layout()

    matplotlib_filename = f'heatmap_{State_1}_{State_2}_all_timepoints.tiff'
    matplotlib_filepath = os.path.join(matplotlib_folder, matplotlib_filename)

    try:
        plt.savefig(matplotlib_filepath, dpi=300)
        print(f"Matplotlib heatmap saved successfully: {matplotlib_filepath}")
    except Exception as e:
        print(f"Error saving Matplotlib heatmap: {e}")

    plt.close()


                
        
def plot_and_save(main_window, data,   e, rounded_CI_result, matplotlib_folder, plotly_folder, State_1, State_2, state_plots, plot_type, vmin=None, vmax=None):
   
    
    ### Only plotting parameters for the matplotlib and plotly difference plots ###

    
    pep = data['AminoAcid']
    delta_S1_S2 = data['Flattened_data']
    delta_S1_S2_GST_filtered = data['Flattened_fil']
    p_values = data['Flattened_p_values_filter']
    # Exclude 'nan' values when calculating min and max
   
    filtered_p_values = ['*' if val == '*' else '' for val in p_values]
    
    
    
    # Calculate dynamic y-axis limits
    # min_value = min(np.nanmin(delta_S1_S2_GST_filtered), np.nanmin(delta_S1_S2_GST_filtered))
    # max_value = max(np.nanmax(delta_S1_S2_GST_filtered), np.nanmax(delta_S1_S2_GST_filtered))
    min_value = vmin
    max_value = vmax
    # Calculate symmetric limits for normalization
    symmetric_limit = max(abs(vmin), abs(vmax))
    norm = plt.Normalize(vmin=-symmetric_limit, vmax=symmetric_limit)
    normalized_values = norm(delta_S1_S2_GST_filtered) 
    
    # Use the colormap and normalization
    colors_pl = cm.RdBu_r(normalized_values)
    
    # Add a buffer for better visualization
    buffer = 0.05
    min_value -= buffer
    max_value += buffer
    
    
    # Prepare normalized data for heatmap
    norm_heatmap = plt.Normalize(vmin=-0.2, vmax=0.2)
    normalized_values = norm_heatmap(delta_S1_S2_GST_filtered)
    heatmap_data = pd.DataFrame({
        'AminoAcid': pep,
        'Normalized_Diff': normalized_values
    })
    
    
    # === BAR PLOT ===
    if plot_type == "bar":
        # Check which plots are enabled
        bar_enabled = main_window.bar_radio.isChecked()

        heatmap_enabled = main_window.heatmap_radio.isChecked()
        
        
        
        # Matplotlib Plot
        plt.figure(figsize=(100, 30))
        plt.rc('font', size=32)
        plt.rc('lines', linewidth=1)
        b = str(int(e))
           
        
           
        # Plot delta_S1_S2 in grey
        p1 = plt.bar(range(len(pep)), delta_S1_S2, width=0.55, edgecolor='lightgrey', align='edge', color='lightgrey', alpha=0.2)
           
        # Plot delta_S1_S2_GST_filtered with gradient color
        p2 = plt.bar(range(len(pep)), delta_S1_S2_GST_filtered, width=0.55, edgecolor=colors_pl, align='edge', color=colors_pl, alpha=1)
           
        frequency = 20
           
        plt.xticks(ticks=range(len(pep))[::frequency], labels=pep[::frequency], rotation=0, fontsize=30)
           
        plt.bar_label(p2, labels=p_values, label_type='edge', padding=0.5, fontsize=15, color='mediumvioletred')
        b = str(e)  # keep decimals, e.g. 0.5, 1, 5, etc.

        # Handle different types of b and convert to appropriate string
        try:
            b_float = float(b)
            if int(b_float) == 1000000:
                b_str = "Summary"
            else:
               # Use exact string formatting for float values
               b_str = f"{b_float:.3f}".rstrip('0').rstrip('.')
      # Convert to integer and then to string
        except ValueError:
            b_str = str(b)

        
        
        
        plt.text(len(pep)/10, (max_value-buffer/5), State_1)
        plt.text(len(pep)/10, (min_value+buffer/5), State_2)
        plt.margins(x=0.01, tight=True)
        plt.axhline(0, color='grey', alpha=0.7)
        #plt.axhline(rounded_CI_result/10, color='mediumvioletred', alpha=0.7)
        #plt.axhline(-rounded_CI_result/10, color='mediumvioletred', alpha=0.7)
        plt.xlim(0, max(pep))
        plt.ylim(min_value-buffer/5, max_value+buffer/5)
        plt.xlabel('Amino acid', fontdict=None, labelpad=20, loc=None, fontsize=40)
        plt.ylabel('Difference (Da) ', fontdict=None, labelpad=20, loc=None, fontsize=40)
        plt.title(r"$\bf{Time}$ :" + " " + b_str, y=1.05)
           
        # Save Matplotlib plot inside the Matplotlib folder within the state folder
        matplotlib_filename = f'matplotlib_{State_1}_{State_2}_{b_str}.tiff'
        plt.savefig(os.path.join(matplotlib_folder, matplotlib_filename), bbox_inches='tight')
        plt.close()
        
        # Normalize the data to a range between -1 and 1
        #norm = plt.Normalize(vmin=-0.2, vmax=0.2)
        #normalized_values = norm(delta_S1_S2_GST_filtered)
        
        # Use a diverging colormap (e.g., RdBu) to map the normalized values to colors
        colors = plt.cm.RdBu_r(normalized_values)
        
        # Convert the RGBA colors to HEX format
        hex_colors = ['#%02x%02x%02x' % (int(c[0]*255), int(c[1]*255), int(c[2]*255)) for c in colors_pl]
    
    
    
         
        # Plotly Plot
        fig = go.Figure()
        fig.add_trace(go.Bar(x=pep, y=delta_S1_S2, name='delta_S1_S2',
                             marker=dict(color='lightgrey', opacity=0.3, line=dict(color='lightgrey', width=0.1)),))
        
        fig.add_trace(go.Bar(x=pep, y=delta_S1_S2_GST_filtered, name='delta_S1_S2_GST_filtered',
                             marker=dict(color=hex_colors, opacity=0.9, line=dict(color='grey', width=0.1)), ))
        fig.update_xaxes(tickmode='auto', tickangle=90)
    
       #frequency = 20
        #fig.update_xaxes(tickmode='array', tickvals=list(range(len(pep))[::frequency]), ticktext=list(pep[::frequency]), tickangle=90)
        
        for i, label in enumerate(p_values):
            if not pd.isna(delta_S1_S2_GST_filtered.iloc[i]):
                fig.add_annotation(
                    x=pep.iloc[i],
                    y=delta_S1_S2_GST_filtered.iloc[i],
                    text=str(label),
                    showarrow=False,
                    font=dict(size=9),
                )
        fig.add_annotation(
            x=len(pep)/2,
            y=max_value-buffer/5,
            text=State_1,
            showarrow=False,
            font=dict(color='black',size=12),
        )
        
        fig.add_annotation(
            x=len(pep)/2,
            y=min_value+buffer/5,
            text=State_2,
            showarrow=False,
            font=dict(color='black',size=12),
        )
        fig.update_layout(
            xaxis=dict(
                tickangle=-30,
                showline=True,
                showgrid=False,
                showticklabels=True,
                linecolor='black',
                linewidth=2,
                mirror=True,
                tickfont=dict(size=12, color='black'),  # Adjust font size and color for x-axis tick labels
                title=dict(text='Amino acid', font=dict(size=12, color='black')),  # Adjust font size and color for x-axis title
            ),
            yaxis=dict(
                range=[min_value-buffer/5, max_value+buffer/5],
                showline=True,
                showgrid=True,
                showticklabels=True,
                linecolor='black',
                linewidth=2,
                mirror=True,
                gridcolor='whitesmoke',
                zeroline=True,
                zerolinecolor='black',
                tickfont=dict(size=12, color='black'),  # Adjust font size and color for y-axis tick labels
                title=dict(text='Difference (Da)', font=dict(size=12, color='black')),  # Adjust font size and color for y-axis title
            ),
            plot_bgcolor='white',
            paper_bgcolor='white',
            annotations=[],
            margin=dict(l=1, r=1, b=1, t=20),
            shapes=[],
            title=dict(
                text="<b>Time</b> :" + " " + b_str,
                font=dict(size=12, color='black'),  # Adjust font size and color for the title
            ),
            barmode='overlay',
            legend=dict(
                x=0,
                y=-1,
                traceorder='normal',
                orientation='h',
                font=dict(family='sans-serif', size=12, color='black'),
                bgcolor='white',
                bordercolor='black',
                borderwidth=2
            ),
            showlegend=False,
        )
    
        # # Save Plotly plot inside the Plotly folder within the state folder
        plotly_filename = f'plotly_{State_1}_{State_2}_{b_str}.html'
        plotly_filepath = os.path.join(plotly_folder, plotly_filename)
        main_window.diff_plots.append(plotly_filepath)
        
        fig.write_html(os.path.join(plotly_folder, plotly_filename))
                          
        # # Add the difference plots to the QListWidget
        # main_window.add_difference_plot_to_list(plotly_filepath)
        
        ### to not save the plots
        main_window.diff_plots.append(fig)
    
        state_plots.append(fig)
    
    if plot_type == "heatmap":
    
        # Handle different types of e and convert to int for e_int
        try:
            e_float = float(e)
            if int(e_float) == 1000000:
                e_int = "Summary"
            else:
                # Keep it as int if it's a whole number, otherwise keep original e_int
                e_int = int(e_float)
        except ValueError:
            e_int = e  # fallback in case e isn't numeric

    
        # Define custom color scale
        custom_bu_rd = [
            [0.0, '#4575b4'],   # blue 
            [0.5, '#ffffff'],   # white
            [1.0,'#d73027']    # red
        ]
    
        # Normalization
        max_abs = np.max(np.abs(delta_S1_S2_GST_filtered))
        if max_abs != 0:
            heatmap_norm = delta_S1_S2_GST_filtered / max_abs
        else:
            heatmap_norm = np.zeros_like(delta_S1_S2_GST_filtered)
    
        # Clip to [-1, 1] just in case
        heatmap_norm = np.clip(heatmap_norm, -1, 1)
    
        # Prepare DataFrame
        heatmap_df = pd.DataFrame({
            "AminoAcid": pep,
            "Difference": heatmap_norm
        })
    
    
        norm_info = pd.DataFrame({
    "State_1": [State_1],
    "State_2": [State_2],
    "Time": [e],
    "max_abs": [max_abs],
    "vmin": [-max_abs],
    "vmax": [max_abs]
})
        norm_file = os.path.join(matplotlib_folder, "normalization_values.csv")

        if os.path.exists(norm_file):
            norm_info.to_csv(norm_file, mode='a', header=False, index=False)
        else:
            norm_info.to_csv(norm_file, index=False)
    
        # Plotly heatmap
        z = [heatmap_df["Difference"].to_list()]  # single row
    
        fig_heatmap = go.Figure(data=go.Heatmap(
             z=z,
             x=heatmap_df["AminoAcid"],
             y=[f"{State_1} vs {State_2}"],  # one row
             colorscale=custom_bu_rd,
             zmin=-1,
             zmax=1,
             zmid=0,
             colorbar=dict(
                 title=dict(text="Δ(Da)", font=dict(size=12, color='black')),
                 tickfont=dict(size=8, color='black'),
                 thickness=10
             )
        ))
    
        fig_heatmap.update_layout(
            xaxis=dict(
                tickangle=-30,
                showline=True,
                showgrid=False,
                linecolor='black',
                linewidth=2,
                mirror=True,
                tickfont=dict(size=12, color='black'),
                title=dict(text='Amino acid', font=dict(size=12, color='black')),
            ),
            yaxis=dict(
                showline=True,
                showgrid=False,
                showticklabels=False,
                linecolor='black',
                linewidth=2,
                mirror=True
            ),
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(l=10, r=1, b=1, t=20),
            title=dict(
                text=f"<b>Time</b> : {e_int}",
                font=dict(size=12, color='black')
            )
        )
    
        # Save Plotly heatmap
        heatmap_filename = f'heatmap_{State_1}_{State_2}_{e_int}.html'
        heatmap_filepath = os.path.join(plotly_folder, heatmap_filename)
        fig_heatmap.write_html(heatmap_filepath)
    
        main_window.diff_plots.append(heatmap_filepath)
        state_plots.append(fig_heatmap)
    
        # Matplotlib heatmap
        # Create the same colormap
        custom_cmap = mcolors.LinearSegmentedColormap.from_list('custom_RdBu_r', [
            (0.0, '#4575b4'),   # blue 
            (0.5, '#ffffff'),   # white
            (1.0,'#d73027')     # red
        ])
    
        fig, ax = plt.subplots(figsize=(30, 8))
    
        cax = ax.imshow(
            [heatmap_norm],  # one row
            aspect='auto',
            cmap=custom_cmap,
            vmin=-1,
            vmax=1
        )
       
        
        # Set x-axis ticks at regular intervals
        xtick_positions = np.arange(10, len(pep), 50)  # 10, 50, 100, 150, ...
        xtick_labels = [pep[i] for i in xtick_positions]  # -1 because Python is 0-indexed
        
        ax.set_xticks(xtick_positions)
        ax.set_xticklabels(xtick_labels, rotation=0, fontsize=16)
        
        # X-axis label
        ax.set_xlabel('Amino Acid', fontsize=18)
        # skip = 100  # adjust
        # ax.set_xticks(np.arange(0, len(pep), skip))
        # ax.set_xticklabels(pep[::skip], rotation=90, fontsize=16)
        ax.set_yticks([])
    
        cbar = fig.colorbar(cax, orientation='vertical')
        cbar.set_label('Δ(Da)', rotation = 0, labelpad = 20, fontsize=16)
        cbar.ax.tick_params(labelsize=16)
    
        plt.title(f'Heatmap {State_1} vs {State_2} Time: {e_int}', fontsize=16)
        plt.tight_layout()
    
        plt.savefig(os.path.join(matplotlib_folder, f'heatmap_{State_1}_{State_2}_{e_int}.tiff'))
        plt.close()

        




def calculate_per_amino_acid(main_window, selected_states, rounded_CI_results, plot_type, progress_callback=None):
    fasta_file_path = main_window.filepath_fasta
    
    # Assuming you have access to the file paths and other necessary variables
    alpha = float(main_window.alpha_input.currentText())  # Example value, replace with your actual value

    # Create a folder for Difference inside outputFolder
    difference_folder = os.path.join(main_window.outputFolder, "Difference_between_states_per_aa")
    os.makedirs(difference_folder, exist_ok=True)

    # Read state data from CSV
    main_window.State_data = pd.read_csv(main_window.filepathInput, header=0)
    main_window.State_data["Start-End"] = main_window.State_data["Start"].astype(str) + "-" + main_window.State_data["End"].astype(str)

    main_window.diff_plots = []
    main_window.state_plots_dict_aa = {}
    state_plots_dict = {}
    
    
    # Generate all pairs of selected states
    state_combinations = list(combinations(selected_states, 2))
    # Convert tuples to strings
    state_combinations_str = [f"{combination[0]} - {combination[1]}" for combination in state_combinations]
    print("State combinations:", state_combinations_str)  # Add print statement here
    # Add items to state_combinations_list
    # Inside calculate_per_amino_acid:
    main_window.state_combinations_list_aa.clear()
    main_window.state_combinations_list_aa.addItems(state_combinations_str)

    print("State combinations added to list:", state_combinations_str)  # Add print statement here
    # Prepare progress dialog
    total_steps = len(state_combinations)

    progress_dialog = QProgressDialog(main_window)
    progress_dialog.setWindowTitle("")
    progress_dialog.setLabelText("Starting calculation…")
    progress_dialog.setCancelButtonText("Abort")
    progress_dialog.setMinimum(0)
    progress_dialog.setMaximum(total_steps)
    progress_dialog.setWindowModality(Qt.WindowModal)


    progress_dialog.show()
    QApplication.processEvents()

    start_time = time.time()

    for i, (State_1, State_2) in enumerate(state_combinations, 0):
        if progress_dialog.wasCanceled():
            show_warning("Plotting cancelled by user.")
            break

        elapsed = time.time() - start_time
        progress_dialog.setLabelText(f"Processing state: {State_1} vs {State_2}… (Elapsed: {elapsed:.1f} sec)")
        progress_dialog.setValue(i)
        QApplication.processEvents()
    
 
            
        rounded_CI_result = rounded_CI_results.get((State_1, State_2), None)
        if rounded_CI_result is None:
            show_warning(f"CI result not found for {State_1} and {State_2}")
            continue
        print(f"Rounded CI result for {State_1} and {State_2}: {rounded_CI_result}")
        
        state_folder = os.path.join(difference_folder, f"{State_1}_{State_2}")
        os.makedirs(state_folder, exist_ok=True)
        # Create folders for Matplotlib and Plotly plots inside the state folder
        matplotlib_folder = os.path.join(state_folder, "Matplotlib_Plots")
        os.makedirs(matplotlib_folder, exist_ok=True)

        plotly_folder = os.path.join(state_folder, "Plotly_Plots")
        os.makedirs(plotly_folder, exist_ok=True)
        
        # Initialize list to hold plots for this state combination
        state_plots = []
        
        
        # Before filtering
        print(f"Total peptides before filtering: {len(main_window.State_data)}")
        
        skip_peptides = main_window.get_peptides_to_skip()  # e.g. returns [] or None if no peptides to skip
        
        if skip_peptides:
            filtered_state_data = remove_skipped_peptides(main_window.State_data, skip_peptides)
            print(f"Peptides to skip: {skip_peptides}")
            print(f"Total peptides after filtering: {len(filtered_state_data)}")
        else:
            filtered_state_data = main_window.State_data  # no filtering, use original
            print("No peptides to skip, no filtering applied")

        
        # Then proceed with filtered_state_data as before
        State_1_data = filtered_state_data.loc[filtered_state_data['State'] == State_1]
        # ... and so on

        # # Extract data for State_1
        # State_1_data = main_window.State_data.loc[main_window.State_data['State'] == State_1]
        Uptake_State_1 = State_1_data[['Sequence', 'Start-End', 'Start', 'End', 'Exposure', 'Uptake', 'Uptake SD']]

        # Extract data for State_2
        # State_2_data = main_window.State_data.loc[main_window.State_data['State'] == State_2]
        State_2_data = filtered_state_data.loc[filtered_state_data['State'] == State_2]

        Uptake_State_2 = State_2_data[['Sequence', 'Start', 'End', 'Exposure', 'Uptake', 'Uptake SD']]
        Uptake_State_2.rename(columns={'Uptake': 'Uptake_State_2', 'Uptake SD': 'UptakeSD_State_2'}, inplace=True)

        # Merge data for both states
        Diff_data_per_pep = Uptake_State_1.merge(Uptake_State_2)

        # Calculate the difference between Uptake values for State_1 and State_2
        delta_S1_S2 = Diff_data_per_pep['Uptake'] - Diff_data_per_pep['Uptake_State_2']
        Diff_data_per_pep['D_s1_s2'] = delta_S1_S2

        # Add a new column indicating whether 'delta_S1_S2' is within the range (+GST, -GST)
        Diff_data_per_pep['D_s1_s2_GST'] = np.where((Diff_data_per_pep['D_s1_s2'] > rounded_CI_result) | (Diff_data_per_pep['D_s1_s2'] < -rounded_CI_result), Diff_data_per_pep['D_s1_s2'], np.nan)

        # Calculate p-values using t-test
        p_value_delta_S1_S2 = []
        for ind in Diff_data_per_pep.index:
            a = Diff_data_per_pep['Uptake'][ind]
            b = Diff_data_per_pep['Uptake_State_2'][ind]
            a_SD = Diff_data_per_pep['Uptake SD'][ind]
            b_SD = Diff_data_per_pep['UptakeSD_State_2'][ind]
            n1 = 3
            n2 = 3
            res = ttest_ind_from_stats(b, b_SD, n2, a, a_SD, n1)
            p_value_delta_S1_S2.append(res[1])

        # Add p-values to the DataFrame
        Diff_data_per_pep['p_val_D_s1_s2'] = p_value_delta_S1_S2

        # Create a new column 'delta_S1_S2_GST_filtered' with NaN values
        Diff_data_per_pep['D_s1_s2_GST_fil'] = np.nan

        # Only keep values in 'delta_S1_S2_GST_filtered' where p-value is smaller than alpha
        Diff_data_per_pep.loc[(Diff_data_per_pep['p_val_D_s1_s2'] < alpha), 'D_s1_s2_GST_fil'] = Diff_data_per_pep['D_s1_s2_GST']
        
        
        # Add a new column filtered also by p value
        Diff_data_per_pep['p_val_GST_D_s1_s2_num'] = np.where(
            (Diff_data_per_pep['p_val_D_s1_s2'] < alpha) & ~Diff_data_per_pep['D_s1_s2_GST_fil'].isnull(),
            Diff_data_per_pep['p_val_D_s1_s2'],
            ''
        )
        Diff_data_per_pep['p_val_GST_D_s1_s2'] = np.where(
            (Diff_data_per_pep['p_val_D_s1_s2'] < alpha) & ~Diff_data_per_pep['D_s1_s2_GST_fil'].isnull(),
            '*',
            ''
        )

        
       
        ##### ADDING THE SUM OF uPTAKE DIFFERENCE AT THE END AS TIME POINT 1000000 #####

        # Calculate the sums for the specified columns for each peptide
        sum_per_peptide = Diff_data_per_pep.groupby('Sequence')[['Uptake', 'Uptake_State_2', 'Uptake SD', 'UptakeSD_State_2', 'D_s1_s2', 'D_s1_s2_GST', 'D_s1_s2_GST_fil']].sum()
        
        
        
       

        
        # Create a list to store the final DataFrame rows
        final_rows = []
        
        # Function to get the first non-empty value from a series or return a default value
        def get_first_non_empty_value(series, default=''):
            non_empty_values = series[series != '']
            return non_empty_values.iloc[0] if not non_empty_values.empty else default

        # Iterate over each peptide sequence
        for peptide, group in Diff_data_per_pep.groupby('Sequence', sort=False):
            # Add the original group rows to the final list
            final_rows.append(group)
            
            # Calculate the sum for the current peptide
            sums = sum_per_peptide.loc[peptide]
            # Check if there is something in the last column for the specific sequence
            last_column_value = '*' if '*' in group.iloc[:, -1].values else ''
            second_to_last_value = get_first_non_empty_value(group.iloc[:, -2])

            # Create the sum row
            sum_row_values = [
                peptide, 
                group['Start-End'].iloc[0], 
                group['Start'].iloc[0], 
                group['End'].iloc[0], 
                '1000000', 
                sums['Uptake'], sums['Uptake SD'], 
                sums['Uptake_State_2'], sums['UptakeSD_State_2'], 
                sums['D_s1_s2'], sums['D_s1_s2_GST'], '', 
                sums['D_s1_s2_GST_fil'], second_to_last_value, last_column_value  
            ]
            
            sum_row = pd.DataFrame([sum_row_values], columns=Diff_data_per_pep.columns)
        
            # Append the sum row to the final list
            final_rows.append(sum_row)
        
        
        # Concatenate all the DataFrames in the final list
        Diff_data_per_pep = pd.concat(final_rows, ignore_index=True)
        # Keep only '*' and remove everything else from the 'p_val_GST_D_s1_s2' column
        Diff_data_per_pep['p_val_GST_D_s1_s2'] = Diff_data_per_pep['p_val_GST_D_s1_s2'].apply(lambda x: '*' if x == '*' else '')
        
                
        # # Save the processed data to CSV inside the difference folder
        # output_filename = f'Diff_data_per_pep_{State_1}_{State_2}.csv'
        # Diff_data_per_pep.to_csv(os.path.join(state_folder, output_filename), header=True, index=False)
        
        



        df, delta, delta_fil, delta_p_val, weights = read_fasta(fasta_file_path)

        process_data(Diff_data_per_pep, state_folder, df, delta, delta_fil, delta_p_val, weights, main_window, State_1, State_2, rounded_CI_result, matplotlib_folder, plotly_folder, state_plots,plot_type)
        
        
        main_window.state_plots_dict_aa[f"{State_1} - {State_2}"] = state_plots
        
        
        
        if progress_callback:
            progress_callback(i / total_steps * 100)
    progress_dialog.setValue(total_steps)
    progress_dialog.close()   

def process_uptake_weighted_stats(df):
    MASS_OF_CHARGE_CARRIER = 1.007825  # Da
    new_data = []

    for state in df['State'].unique():
       # print(f"Processing State: {state}")
        state_df = df[df['State'] == state]

        for sequence in state_df['Sequence'].unique():
            #print(f"  Processing Sequence: {sequence}")
            peptide_df = state_df[state_df['Sequence'] == sequence]

            m_und_by_charge = {}
            exposure0_df = peptide_df[peptide_df['Exposure'] == 0]

            if exposure0_df.empty:
                #print(f"    No exposure 0 for {sequence}, skipping")
                continue

            for z in exposure0_df['z'].unique():
                z_df = exposure0_df[exposure0_df['z'] == z]
                m_und = z * z_df['Center'].mean() - MASS_OF_CHARGE_CARRIER * (z - 1)
                m_und_by_charge[z] = m_und
                #print(f"      M_UND for z={z}: {m_und:.4f}")

            for file_id in peptide_df['File'].unique():
                file_df = peptide_df[peptide_df['File'] == file_id]
                exposure = file_df['Exposure'].iloc[0]

                uptake_vals = []
                weights = []

                for z in file_df['z'].unique():
                    if z not in m_und_by_charge:
                        continue
                    z_df = file_df[file_df['z'] == z]
                    masses = z * z_df['Center'] - MASS_OF_CHARGE_CARRIER * (z - 1)
                    uptake = masses - m_und_by_charge[z]
                    uptake_vals.extend(uptake)
                    weights.extend(z_df['Inten'])

                if weights:
                    uptake_series = pd.Series(uptake_vals)
                    weight_series = pd.Series(weights)
                    weighted_mean = (uptake_series * weight_series).sum() / weight_series.sum()
                    weighted_var = ((weight_series * ((uptake_series - weighted_mean) ** 2)).sum()) / weight_series.sum()
                    weighted_sd = weighted_var ** 0.5
                else:
                    weighted_mean = None
                    weighted_sd = None

                new_data.append({
                    'Protein': file_df['Protein'].iloc[0],
                    'Start': file_df['Start'].iloc[0],
                    'End': file_df['End'].iloc[0],
                    'Sequence': sequence,
                    'Modification': file_df['Modification'].iloc[0],
                    'Fragment': file_df['Fragment'].iloc[0],
                    'MaxUptake': file_df['MaxUptake'].iloc[0],
                    'MHP': file_df['MHP'].iloc[0],
                    'State': state,
                    'Exposure': exposure,
                    'File': file_id,
                    'Uptake': weighted_mean,
                    'Uptake SD': weighted_sd,
                    'RT': '',
                    'RT SD': ''
                })

    new_df = pd.DataFrame(new_data)
    return new_df
     

def calculate_button_clicked(main_window):
    
#Define the calculate_button_clicked method to handle the button click event for calculation of te per peptide or #
    #per amino acid difference#

        
    # Check the state of the toggle buttons
    per_peptide_checked = main_window.per_peptide_checkbox.isChecked()
    per_amino_acid_checked = main_window.per_amino_acid_checkbox.isChecked()

    # Perform calculations based on the state of toggle buttons
    if per_peptide_checked:
        
        if main_window.peptide_bar_radio.isChecked():
            plot_type = "bar"
        elif main_window.peptide_woods_radio.isChecked():
            plot_type = "woods"
        else:
            plot_type = "bar"  # fallback
            
        selected_states = [item.text() for item in main_window.states_list_right.selectedItems()]

        rounded_CI_results = main_window.gst_results
        if not rounded_CI_results:
            show_warning("GST results are not available. Please calculate GST first.")
            return
        # Run the weighted uptake processing
        new_df = process_uptake_weighted_stats(main_window.df)
    
        # Perform calculations for "Per Peptide" mode
        print("Calculating Per Peptide...")
        calculate_per_peptide(main_window, selected_states, rounded_CI_results, new_df, plot_type)
        
    elif per_amino_acid_checked:
            # Determine Bar or Heatmap
        if main_window.bar_radio.isChecked():
            plot_type = "bar"
        elif main_window.heatmap_radio.isChecked():
            plot_type = "heatmap"
        else:
            plot_type = "bar"  # fallback
        selected_states = [item.text() for item in main_window.states_list_right.selectedItems()]
        rounded_CI_results = main_window.gst_results
        if not rounded_CI_results:
            show_warning("GST results are not available. Please calculate GST first.")
            return
       
        # Perform calculations for "Per Amino Acid" mode
        print("Calculating Per Amino Acid...")
        calculate_per_amino_acid(main_window, selected_states, rounded_CI_results,plot_type, progress_callback=None)
        
    else:
        # Handle the case when neither toggle button is checked
        show_warning("Please select either 'Per Peptide' or 'Per Amino Acid'")


def remove_skipped_peptides(df, skip_list=None):
    if not skip_list:  # If skip_list is empty or None, just return original df
        return df

    # Ensure the boolean mask has the same index as df
    mask = pd.Series(True, index=df.index)

    for start, end in skip_list:
        mask &= ~((df['Start'] == start) & (df['End'] == end))

    return df[mask]




### Pymol plotting of differences per state ###

def choose_colors_diff(main_window):
    

    main_window.diff_colors = {}


    for diff in range(1, 3 + 1):
        color = QColorDialog.getColor(initial=QColor(main_window.diff_colors.get(diff, 'white')))
        if color.isValid():
            main_window.diff_colors[diff] = color.name()
            
def hex_to_rgb(hex_color):
    """Converts hexadecimal color code to RGB tuple."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def convert_colors_to_palette(colors):
    """
    Converts list of hexadecimal color codes to PyMOL palette string.
    Assigns each color a letter from 'a' onwards.
    """
    color_palette = {}
    palette = []
    for color in colors:
        letter = chr(97 + len(color_palette))  # Assign letters starting from 'a'
        color_palette[letter] = color
        palette.append(letter)
    return " ".join(palette), color_palette
            
def import_pdb_button_diff(main_window):
    # Implement the logic to open a file dialog and import a PDB file
    file_dialog = QFileDialog(main_window)
    file_dialog.setNameFilter("PDB Files (*.pdb)")
    file_dialog.setViewMode(QFileDialog.List)
    file_dialog.setAcceptMode(QFileDialog.AcceptOpen)
    if file_dialog.exec_():
        selected_files = file_dialog.selectedFiles()
        if selected_files:
            main_window.pdb_file_path_diff = selected_files[0]


def generate_legend(min_value, max_value, min_color, max_color, output_path):
    """
    Generate a horizontal legend image with min and max values
    and a gradient between their corresponding colors.
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import numpy as np

    fig, ax = plt.subplots(figsize=(5, 0.6))
    fig.subplots_adjust(bottom=0.3, top=0.8)

    # Convert hex to RGB normalized (0–1)
    min_rgb = tuple(c / 255 for c in hex_to_rgb(min_color))
    max_rgb = tuple(c / 255 for c in hex_to_rgb(max_color))

    # Define a custom colormap
    cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", [min_rgb, max_rgb])
    norm = mcolors.Normalize(vmin=min_value, vmax=max_value)

    # Create a colorbar
    cb = plt.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=ax, orientation='horizontal'
    )

    cb.set_label(
        'Δ (Da)',
        fontsize=9, color='black', labelpad=5
    )

    # Use min and max ticks only
    cb.set_ticks([min_value, max_value])
    cb.set_ticklabels([
        f"{min_value:.2f} (Min)",
        f"{max_value:.2f} (Max)"
    ])

    # Set tick label colors to match ends
    tick_labels = cb.ax.get_xticklabels()
    tick_labels[0].set_color(min_color)
    tick_labels[-1].set_color(max_color)

    for tick_label in tick_labels:
        tick_label.set_fontsize(8)

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Legend saved as: {output_path}")


def export_to_pymol_aa_diff(main_window, folder_path):
    """
    Export per-amino acid difference data from combined_df to a PyMOL script (.pml),
    one object per timepoint, with exact coloring and view settings, in grid mode.
    """
  # --- Guard checks for PDB file ---
    if not getattr(main_window, "pdb_file_path_diff", None):
        show_warning("No PDB file selected. Please load a PDB file before exporting.")
        return False
    elif not os.path.isfile(main_window.pdb_file_path_diff):
        show_warning(f"PDB file not found:\n{main_window.pdb_file_path_diff}")
        return False

    # --- Guard checks for colors ---
    if not hasattr(main_window, "diff_colors") or not main_window.diff_colors:
        show_warning("No color scheme defined. Please set the colors before exporting.")
        return False
    if len(main_window.diff_colors) < 3:  # if you expect min/mid/max keys
        show_warning("Incomplete color scheme. Please provide all required colors.")
        return False


    # Find the CSV file
    csv_files = glob.glob(os.path.join(folder_path, 'Diff_data_per_aa_*.csv'))
    if not csv_files:
        print(f"[ERROR] No CSV file found in {folder_path}")
        return
    combined_df = pd.read_csv(csv_files[0])

    # Find timepoints
    timepoints = sorted([float(re.match(r"Flattened_fil_(\d+\.?\d*)", c).group(1))
                         for c in combined_df.columns if re.match(r"Flattened_fil_(\d+\.?\d*)", c)])

    # Collect values for scaling
    values = []
    for tp in timepoints:
        col_data = combined_df[f'Flattened_fil_{tp}'].dropna()
        col_data = col_data[col_data != 0]
        values.extend(col_data.tolist())
    if not values:
        print("[ERROR] No valid data found in any timepoint.")
        return
    global_max_abs = max(abs(min(values)), abs(max(values)))
  
        
    print("Number of values:", len(values))
    print("Min value:", min(values))
    print("Max value:", max(values))
    
    global_max_abs = max(abs(min(values)), abs(max(values)))
    
    print("Global max abs:", global_max_abs)
    
    global_min, global_max = -global_max_abs, global_max_abs
    
    
    norm_summary = pd.DataFrame([{
    "n_values": len(values),
    "min_value": min(values),
    "max_value": max(values),
    "global_max_abs": global_max_abs,
    "global_min": global_min,
    "global_max": global_max
}])
    out_file = os.path.join(folder_path, "pymol_normalization_summary.csv")

    norm_summary.to_csv(out_file, index=False)
    print(f"[INFO] Normalization summary saved: {out_file}")
    
    # Convert colors
    
    colors = list(main_window.diff_colors.values())
    palette, color_map = convert_colors_to_palette(colors)
    print(palette)
    def hex_to_rgb(hex_color):
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    # Start writing the PML script
    pml_lines = []

    # Load each timepoint as a separate object
    for tp in timepoints:
        csv_filename = f"Diff_{tp}"
        PyClusters = combined_df[['AminoAcid', f'Flattened_fil_{tp}']].copy()
        PyClusters.columns = ['AminoAcid', 'Flattened_fil']

        valid_data = PyClusters.dropna(subset=['Flattened_fil'])
        valid_data = valid_data.loc[valid_data['Flattened_fil'] != 0]
        empty_data = PyClusters[PyClusters['Flattened_fil'].isna() | (PyClusters['Flattened_fil'] == 0)]

        # Load PDB
        pdb_file = main_window.pdb_file_path_diff
        # ✅ Guard checks before doing anything
        
        pdb_name = os.path.splitext(os.path.basename(pdb_file))[0]
        pml_lines.append(f"load {pdb_file}, {csv_filename}")
        pml_lines.append(f"alter {csv_filename}, b=0")
        pml_lines.append(f"color white, {csv_filename}")
        pml_lines.append("cartoon_transparency 0.75")
        pml_lines.append("ray_opaque_background 0")

        # Set colors
        for letter, color in color_map.items():
            r, g, b = [c/255 for c in hex_to_rgb(color)]
            pml_lines.append(f"set_color {letter}, [{r}, {g}, {b}]")

        # Apply valid values
        for _, row in valid_data.iterrows():
            resi = int(row['AminoAcid'])
            val = row['Flattened_fil']
            pml_lines.append(f"alter {csv_filename} and resi {resi}, b={val}")

        # Spectrum coloring
        palette_str = ' '.join(color_map.keys())
        pml_lines.append(f"spectrum b, {palette_str}, {csv_filename}, minimum={global_min}, maximum={global_max}, byres=1")

        # Grey missing/zero residues
        for _, row in empty_data.iterrows():
            resi = int(row['AminoAcid'])
            pml_lines.append(f"color grey, {csv_filename} and resi {resi}")

    # Apply PyMOL global settings
    pml_lines.extend([
        "set transparency_mode, 3",
        "set ray_trace_mode, 0",
        "set volume_layers, 1000",
        "set solvent_radius, 2.5",
        "set depth_cue, 1",
        "set fog_start, 0.4",
        "set cartoon_fancy_helices, 1",
        "set cartoon_transparency, 0",
        "set ambient, 0.35",
        "set direct, 0.5",
        "set reflect, 0.3",
        "set spec_power, 1250",
        "set spec_reflect, 50",
        "set ambient_occlusion_mode, 1",
        "set ambient_occlusion_scale, 15",
        "set ambient_occlusion_smooth, 5",
        "set grid_mode, 1",
        "zoom all"
    ])

    # Save PML script
    pml_file = os.path.join(folder_path, "Diff_per_aa.pml")
    with open(pml_file, 'w') as f:
        f.write('\n'.join(pml_lines))

    print(f"[INFO] PyMOL script saved as {pml_file}")

    # ---- Generate legend ----
    legend_output_path = os.path.join(folder_path, 'legend.png')
    generate_legend(
        min_value=-1,
        max_value=1,
        min_color=main_window.diff_colors[1],
        max_color=main_window.diff_colors[3],
        output_path=legend_output_path
    )






def show_warning(message: str, log: bool = True):
    """
    Show a warning message to the user in a QMessageBox, and optionally log it.
    """
    
    msg_box = QMessageBox()
    msg_box.setIcon(QMessageBox.Warning)
    msg_box.setWindowTitle("Error")
    msg_box.setText(message)
    msg_box.exec_()




