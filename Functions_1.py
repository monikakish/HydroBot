"""
Created on Fri Feb 16 13:44:46 2024

@author: mk678
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import Normalize
import matplotlib.cm as cm

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.cluster import KMeans
from scipy.stats import ttest_ind_from_stats
from itertools import combinations
from Bio import SeqIO

from PyQt5 import QtCore, QtGui
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QColor, QImage, QPixmap, QIcon
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QPushButton,
    QVBoxLayout, QWidget, QListView, QListWidget, QListWidgetItem, QLabel,
    QHBoxLayout, QSizePolicy, QTabWidget, QAction, QMenu, QAbstractItemView,
    QGridLayout, QSplitter, QFrame, QStackedWidget, QLineEdit, QCheckBox,
    QColorDialog, QComboBox, QMessageBox, QProgressDialog
)

from PyQt5.QtWidgets import QMessageBox

def show_warning(message: str, log: bool = True):
    """
    Show a warning message to the user in a QMessageBox, and optionally log it.
    """
    
    msg_box = QMessageBox()
    msg_box.setIcon(QMessageBox.Warning)
    msg_box.setWindowTitle("Error")
    msg_box.setText(message)
    msg_box.exec_()


def generate_scatter_plots(main_window):
    """
    Generate scatter plots based on selected data in the main window.
    Faster version with grouping and DPI reduction.
    """


    # Check file and output folder
    if not main_window.filepathInput:
        show_warning("No CSV file selected.")
        return
    if not main_window.outputFolder or not os.path.isdir(main_window.outputFolder):
        show_warning("No valid output folder selected.")
        return

    # Create output folders if they don’t exist
    plotly_folder = os.path.join(main_window.outputFolder, "Uptake_plots_plotly")
    os.makedirs(plotly_folder, exist_ok=True)

    matplotlib_folder = os.path.join(main_window.outputFolder, "Uptake_plots_matplotlib")
    os.makedirs(matplotlib_folder, exist_ok=True)

    # Reset generated plots list
    main_window.generated_plots = []

    # Get user selections
    selected_states = [item.text() for item in main_window.states_list.selectedItems()]
    selected_unit = main_window.time_unit_combo.currentText()
    skip_input_text = main_window.peptide_skip_input.text()
    skip_list = parse_skip_input(skip_input_text)
    
    # Check if any states were selected
    if not selected_states:
        show_warning("No states were selected. Please select at least one state to proceed.")
        return

    # Filter and clean data once
    State_data_filtered = remove_skipped_peptides(main_window.State_data.copy(), skip_list)
    State_data_filtered = State_data_filtered.dropna(subset=['Uptake', 'MaxUptake'])

    main_window.peptides_list.clear()
    unique_peptides = (
        State_data_filtered
        .drop_duplicates(subset=['Sequence'])[['Sequence', 'Start', 'End', 'Start-End']]
        .sort_values(by=['Start', 'End', 'Sequence'])
    )

    for _, row in unique_peptides.iterrows():
        item_text = f"{row['Start-End']} - {row['Sequence']}"
        main_window.peptides_list.addItem(item_text)

    # Pre-group by peptide
    grouped_by_peptide = State_data_filtered.groupby('Sequence')

    # Prepare progress dialog
    total_peptides = main_window.peptides_list.count()
    progress_dialog = QProgressDialog(main_window)
    progress_dialog.setWindowTitle("")
    progress_dialog.setLabelText("Preparing to generate plots...")
    progress_dialog.setCancelButtonText("Abort")
    progress_dialog.setMinimum(0)
    progress_dialog.setMaximum(total_peptides)
    progress_dialog.setWindowModality(Qt.WindowModal)
    progress_dialog.setAutoClose(True)
    progress_dialog.setAutoReset(True)
    


    progress_dialog.show()
    QApplication.processEvents()

    # Start timer
    start_time = time.time()

    # Loop through peptides
    for index in range(total_peptides):
        if progress_dialog.wasCanceled():
            show_warning("Plotting cancelled by user.")
            break

        selected_item = main_window.peptides_list.item(index)
        if not selected_item:
            continue

        formatted_text = selected_item.text()
        try:
            start_end, peptide_name = formatted_text.split(' - ', 1)
        except ValueError:
            continue

        selected_data = State_data_filtered[
            (State_data_filtered['Sequence'] == peptide_name) &
            (State_data_filtered['Start-End'] == start_end) &
            (State_data_filtered['State'].isin(selected_states))
        ]

        if selected_data.empty:
            continue

        unique_states = selected_data['State'].unique()

        # Plotly Plot
        fig = px.scatter()
        for state in unique_states:
            state_data = selected_data[selected_data['State'] == state]
            x, y = state_data['Exposure'], (state_data['Uptake'] / state_data['MaxUptake'].unique()) * 100
            SD = (state_data['Uptake SD'] / state_data['MaxUptake'].unique()) * 100

            scatter_trace = go.Scatter(x=x, y=y, mode='markers', marker=dict(size=8, line=dict(color='grey', width=1)),
                                       name=f"{state}",
                                       line=dict(color=main_window.state_colors[state], width=1),
                                       error_y=dict(type='data', array=SD, visible=True))
            line_trace = go.Scatter(x=x, y=y, mode='lines', name='', line=dict(color='grey', width=1),
                                    showlegend=False)

            fig.add_trace(scatter_trace)
            fig.add_trace(line_trace)

        fig.update_layout(
            title=f"{state_data['Start-End'].values[0]} - {peptide_name}",
            showlegend=True,
            legend=dict(x=0, y=1.05, font=dict(size=9, family='Arial', color='black'), orientation="h"),
            plot_bgcolor='white',
            margin=dict(l=3, r=3, t=20, b=3),
            xaxis=dict(showline=True, linewidth=2, linecolor='black'),
            yaxis=dict(showline=True, linewidth=2, linecolor='black'),
            font=dict(family='Arial', size=10, color='black'),
            legend_bgcolor='rgba(0,0,0,0)'
        )

        fig.update_xaxes(type='log', title=f"Time ({selected_unit})", showline=True, mirror=True, linewidth=2, linecolor='black',
                         tickfont=dict(size=12, family='Arial',color='black'), dtick=1)

        fig.update_yaxes(title="Uptake (%)", showline=True, linewidth=2, mirror=True, linecolor='black',
                         tickfont=dict(size=12, family='Arial',color='black'), range=[0, 100])

        output_filename_plotly = os.path.join(plotly_folder,
                                              f"{state_data['Start-End'].values[0]}_{peptide_name}_RAW_UPTAKE_plotly.html")
        fig.write_html(output_filename_plotly)
        main_window.generated_plots.append(fig)

        # Matplotlib Plot
        plt.figure(figsize=(6, 4))
        for state in unique_states:
            state_data = selected_data[selected_data['State'] == state]
            x = state_data['Exposure']
            y = (state_data['Uptake'] / state_data['MaxUptake'].unique()) * 100
            SD = (state_data['Uptake SD'] / state_data['MaxUptake'].unique()) * 100

            plt.scatter(x, y, s=30, c=main_window.state_colors[state], alpha=0.9, edgecolors='dimgrey', linewidth=0.35,
                        label=f"{state}")
            plt.errorbar(x, y, yerr=SD, c='dimgrey', linewidth=0.3, alpha=0.9)

        plt.ylim(0, 100)
        plt.semilogx()
        plt.xlabel(f"Time ({selected_unit})", fontsize=12)
        plt.ylabel("Uptake (%)", fontsize=12)
        plt.tick_params(axis='both', which='major', labelsize=12)
        plt.title(f"{start_end} - {peptide_name}", fontsize=14)
        plt.legend(loc='upper left', fontsize=7)
        plt.tight_layout()

        output_filename_matplotlib = os.path.join(matplotlib_folder,
                                                  f"{start_end}_{peptide_name}_RAW_UPTAKE.png")
        plt.savefig(output_filename_matplotlib, dpi=300)
        plt.close()

        # Update progress
        elapsed = time.time() - start_time
        elapsed_formatted = time.strftime("%H:%M:%S", time.gmtime(elapsed))
        progress_dialog.setLabelText(
            f"Processing peptide {index + 1} of {total_peptides}... Elapsed: {elapsed_formatted}"
        )
        progress_dialog.setValue(index + 1)
        QApplication.processEvents()

        
    progress_dialog.setValue(total_peptides)


def parse_skip_input(input_text):
    """
    Parse the peptide skip input (e.g., "9-38;111-114") into a list of (start, end) tuples.
    """
    if not input_text.strip():
        return []
    try:
        return [tuple(map(int, pair.split('-'))) for pair in input_text.split(';') if '-' in pair]
    except ValueError:
        show_warning("Invalid format in skip input. Use format like '9-38;111-114'")
        return []
    
def remove_skipped_peptides(df, skip_list=None):
    if not skip_list:  # If skip_list is empty or None, just return original df
        return df
    mask = pd.Series([True] * len(df))
    for start, end in skip_list:
        mask &= ~((df['Start'] == start) & (df['End'] == end))
    return df[mask]


def load_peptides_list(main_window):
    """
    Load peptide list from CSV file into the main window - state data file.
    """
    if not main_window.filepathInput:
        return

    # Load CSV
    main_window.State_data = pd.read_csv(main_window.filepathInput, header=0)

    # Compute Start-End
    main_window.State_data['Start-End'] = (
        main_window.State_data['Start'].astype(str) + '-' +
        main_window.State_data['End'].astype(str)
    )

    # Build unique peptide list with correct Start-End per Sequence
    unique_peptides = (
        main_window.State_data
        .drop_duplicates(subset=['Sequence'])[['Sequence', 'Start', 'End', 'Start-End']]
        .sort_values(by=['Start', 'End', 'Sequence'])
    )

    formatted_peptides = [
        f"{row['Start-End']} - {row['Sequence']}"
        for _, row in unique_peptides.iterrows()
    ]

    main_window.peptides_list.clear()
    main_window.peptides_list.addItems(formatted_peptides)


def load_states_list(main_window):
    """
    Load states list from CSV file into the main window.
    """
    if main_window.filepathInput:
        colormap = ['cyan', 'orange', 'green', 'pink', 'red', 'blue']

        main_window.State_data = pd.read_csv(main_window.filepathInput, header=0)
        main_window.State_data['Start-End'] = main_window.State_data['Start'].astype(str) + '-' + main_window.State_data['End'].astype(str)

        uniqueState_SD = main_window.State_data['State'].unique()

        main_window.states_list.clear()
        main_window.states_list.addItems(uniqueState_SD)

        main_window.state_colors = {state: colormap[i % len(colormap)] for i, state in enumerate(uniqueState_SD)}

        main_window.states_list_right.clear()
        main_window.states_list_right.addItems(uniqueState_SD)
        main_window.states_list_clus.clear()
        main_window.states_list_clus.addItems(uniqueState_SD)

def choose_colors(main_window):
    """
    Choose colors for selected states in the main window.
    """
    for item in main_window.states_list.selectedItems():
        state = item.text()
        color = QColorDialog.getColor(initial=QColor(main_window.state_colors[state]))
        if color.isValid():
            main_window.state_colors[state] = color.name()

def update_selected_peptide_plot(main_window, current_row):
    """
    Update selected peptide plot in the main window.
    """
    if current_row >= 0 and current_row < len(main_window.generated_plots):
        selected_plot = main_window.generated_plots[current_row]
        ###use for saved
        #main_window.plot_view_widget_left.update_saved_selected_plot(selected_plot) 
        ### use for not saved
        main_window.plot_view_widget_left.update_selected_plot(selected_plot)

def load_csv_file(main_window):
    """
    Load CSV file into the main window.
    """
    options = QFileDialog.Options()
    options |= QFileDialog.ReadOnly

    file_path, _ = QFileDialog.getOpenFileName(main_window, "Select CSV File", "", "CSV Files (*.csv);;All Files (*)", options=options)
    if file_path:
        main_window.filepathInput = file_path
        load_peptides_list(main_window)
        load_states_list(main_window)


def load_cluster_csv_file(main_window):
    options = QFileDialog.Options()
    options |= QFileDialog.ReadOnly

    file_path, _ = QFileDialog.getOpenFileName(main_window, "Select CSV File", "", "CSV Files (*.csv);;All Files (*)", options=options)
    
    print(f"Selected file path: {file_path!r}")
    print(f"Exists? {os.path.exists(file_path)}")
    print(f"Is file? {os.path.isfile(file_path)}")

    
    if file_path:
        df = pd.read_csv(file_path)
        main_window.df = df  # Store df in main_window for later use
        return file_path, df
    else:
        main_window.df = None  # or clear it if needed
        return None, None


def load_fasta_file(main_window):
    """
    Load FASTA file into the main window.
    """
    options = QFileDialog.Options()
    options |= QFileDialog.ReadOnly

    file_name, _ = QFileDialog.getOpenFileName(main_window, "Select FASTA File", "", "FASTA Files (*.fasta);;All Files (*)", options=options)

    if file_name:
        with open(file_name, "r") as fasta_file:
            main_window.sequence = ''
            for record in SeqIO.parse(fasta_file, "fasta"):
                main_window.sequence = str(record.seq)

            main_window.amino_acids = list(range(1, len(main_window.sequence) + 1))
            main_window.filepath_fasta = file_name
            ### this is for the clustering needs to be moved
            main_window.Norm_noneq_Apo_GLyPa = pd.DataFrame({'seq': list(main_window.sequence), 'AminoAcid': main_window.amino_acids})
            main_window.Norm_noneq_Eq_GLyPa = pd.DataFrame({'seq': list(main_window.sequence), 'AminoAcid': main_window.amino_acids})


        return file_name, main_window.sequence, main_window.amino_acids
    else:
        return None, None, None

def set_output_folder(main_window):
    """
    Set the output folder in the main window.
    """
    output_folder = QFileDialog.getExistingDirectory(main_window, "Select Output Folder")
    if output_folder:
        main_window.outputFolder = output_folder




