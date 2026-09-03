
#https://pubs.acs.org/doi/10.1021/jasms.5c00005

#######    ENVIRONTMENT USED ######
#### for this app conda install python=3.10####
####conda install -c conda-forge -c schrodinger pymol-bundle
### Step 1: Open Anaconda Prompt and run everything below in one go

# # Create new environment with Python 3.11
# conda create -n hdx_app_env python=3.11 -y

# # Activate the environment
# conda activate hdx_app_env

# # Install core scientific packages
# conda install numpy scipy pandas scikit-learn matplotlib -y

# # Install PyQt5 and the WebEngine module via pip
# pip install PyQt5 PyQtWebEngine


####
# !where python
# C:\Users\mk678\AppData\Local\pymol\python.exe
# C:\Users\mk678\AppData\Local\Microsoft\WindowsApps\python.exE ########



### packaging go to folder cd.........
#### pyinstaller --onefile --noconsole --icon=robot.ico --add-data "robot.ico;." HydroBot.py
##### ACITVATE IN ANACONDA AND THEN RESTART KERNEL IN SPYDER #####
import sys
import os



# Standard Library Imports
import os
import subprocess
import sys
from itertools import combinations
import time
# Third-Party Library Imports
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import plot
from plotly.subplots import make_subplots
from scipy.cluster import hierarchy
from scipy.stats import ttest_ind_from_stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
from Bio import SeqIO
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QProgressDialog
# PyQt5 Imports
from PyQt5.QtCore import Qt, QSize, QUrl, QModelIndex, pyqtSignal
from PyQt5.QtGui import (
    QColor, QFont, QIcon, QImage, QLinearGradient, QPainter, QPalette, QPixmap, QBrush
)
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QScrollArea

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QSplitter, QFrame, QStackedWidget, QTabWidget, QMenu, QAction, QListView,
    QListWidget, QLineEdit, QPushButton, QLabel, QCheckBox, QMessageBox,
    QFileDialog, QSlider, QAbstractItemView, QRadioButton, QButtonGroup,
    QSizePolicy, QColorDialog
)
from PyQt5.QtWebEngineWidgets import QWebEngineView, QWebEngineSettings
from PyQt5.QtWidgets import QProgressDialog
from PyQt5.QtCore import Qt

# Custom Module Imports
from Functions_1 import *
from Functions_2_v2 import *
from Functions_3_per_time_v2 import *

from PyQt5.QtWidgets import QPushButton
from PyQt5.QtCore import Qt


from scipy.cluster.hierarchy import linkage, fcluster
import plotly.figure_factory as ff

from PyQt5.QtWidgets import QProgressDialog
from PyQt5.QtCore import Qt


import sys, os
from PyQt5.QtGui import QIcon

import sys, os

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def create_info_button(tooltip_text: str, diameter: int = 24) -> QPushButton:
    button = QPushButton("i")
    button.setToolTip(tooltip_text)
    button.setFixedSize(diameter, diameter)
    button.setCursor(Qt.WhatsThisCursor)
    button.setStyleSheet(f"""
        QPushButton {{
            background-color: #5AA9E6;   /* lighter blue */
            color: white;
            font-weight: bold;
            font-size: {int(diameter * 0.6)}px;
            border-radius: {diameter // 2}px;
            border: none;
        }}
        QPushButton:hover {{
            background-color: #3D8EC9;   /* slightly darker but still light */
        }}
    """)
    return button





def add_color_selector(left_layout, choose_colors_callback):
    # Bold title
    title_label = QLabel("Choose colors")
    title_label.setStyleSheet("""
        QLabel {
            font-weight: bold;
            font-size: 8pt;
            padding-bottom: 4px;
        }
    """)
    left_layout.addWidget(title_label)

    # Fancy gradient bar button
    color_button = QPushButton("")
    color_button.setFixedSize(180, 15)
    color_button.clicked.connect(choose_colors_callback)

    gradient = (
        'qlineargradient(x1:0, y1:0, x2:1, y2:0, '
        'stop:0 white, stop:0.2 rgba(75,0,130,255), stop:0.4 rgba(0,0,255,255), '
        'stop:0.6 rgba(0,255,0,255), stop:0.8 rgba(255,255,0,255), stop:1 rgba(255,0,0,255))'
    )

    color_button.setStyleSheet(
        f"""
        QPushButton {{
            border: 1px solid white;
            border-radius: 5px;
            background: {gradient};
        }}
        QPushButton:hover {{
            border: 1px solid grey;
            background: {gradient};
            box-shadow: 0 0 5px rgba(0, 0, 0, 0.3);
        }}
        """
    )

    left_layout.addWidget(color_button)
    return color_button


def make_section_label(text):
    label = QLabel(text)
    label.setStyleSheet("""
        QLabel {
            font-weight: bold;
            font-size: 10pt;
            margin-top: 8px;
            margin-bottom: 4px;
        }
    """)
    return label



class ScatterPlotApp(QMainWindow):
    # Define a default colormap
    colormap = ['cyan', 'orange', 'green', 'pink', 'red']

  

    def __init__(self):
        super(ScatterPlotApp, self).__init__()
        self.title = "HydroBot"
        self.filepathInput = None  # Path to input file
        self.outputFolder = None    # Path to output file
        
        self.state_mapping_inputs = {}  # Holds QLineEdit per state
        self.current_cluster_state = None  # or some default state string

        self.clusters_html_paths = {}
        self.hierarchical_html_paths = {}
        self.kmeans_cluster_plots = {
            "Clusters per peptide": [],
            "Clusters per amino acid": []
        }
        self.hierarchical_cluster_plots = {
            "Clusters per peptide": [],
            "Clusters per amino acid": []
        }


        self.cluster_colors = {}
        self.selected_state_combinations = []
        self.gst_results = None
        self.initUI()
        
        
    def initUI(self):
        """Initialize the main user interface."""
    
        self.setWindowTitle(self.title)
        #self.setGeometry(8, 45, 700, 300)
        self.resize(1900, 1000)                 # initial size
        self.setMinimumSize(800, 600)   
        self.setStyleSheet("background-color: white;")
    
        # Create tab widget
        self.tab_widget = QTabWidget(self)
    
        # Initialize tabs
        self.tab_data = QWidget()
        self.tab_settings = QWidget()
        self.tab_trajectory = QWidget()
        self.tab_file_conversion = QWidget()
    
        # Add tabs to QTabWidget
        self.tab_widget.addTab(self.tab_data, "HDX and Difference Data analysis")
        self.tab_widget.addTab(self.tab_settings, "HDX data Clustering")
        self.tab_widget.addTab(self.tab_trajectory, "Peptide Trajectory")
        self.tab_widget.addTab(self.tab_file_conversion, "File Conversion")
    
        # Create a layout for the main window
        main_layout = QHBoxLayout()
        main_layout.addWidget(self.tab_widget)
    
        # Initialize individual tab layouts
        self.Data_analysis_tab()
        self.Clustering_tab()
        self.Trajectory_tab() 
        self.File_conversion_tab()
        # Set central widget and layout
        self.setCentralWidget(QWidget(self))
        self.centralWidget().setLayout(main_layout)

        
                 

    def Data_analysis_tab(self):
        
        """Setup widgets for the Data Analysis tab."""
    
        # === Left Panel ===
        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_layout = QVBoxLayout(left_widget)
        left_widget.setMaximumWidth(200)

        # Load peptides/states helper functions
        load_peptides_list(self)
        load_states_list(self)
        
                
        # Layout for "Input:" label + info button
        input_layout = QHBoxLayout()
        input_layout.setSpacing(8)
        
        # Main label
        input_label = QLabel("Input:")
        input_layout.addWidget(input_label, alignment=Qt.AlignVCenter)
        
        # Info button with custom tooltip
        input_info_button = create_info_button(
            "Please upload the Cluster and State data exported from DynamX,\n"
            "the FASTA file containing the protein sequence, and specify an\n"
            "output folder where the processed data and plots will be saved.\n\n"
            "If you are using the file conversion tool, upload the converted\n"
            "Cluster and State files instead.",
            diameter=15
        )

        input_layout.addWidget(input_info_button, alignment=Qt.AlignVCenter)
        
        # Add to main layout
        left_layout.addLayout(input_layout)


        # Input file selectors
        self.select_file_button = QPushButton("Select cluster CSV File")
        self.select_file_button.clicked.connect(lambda: load_cluster_csv_file(self))
        left_layout.addWidget(self.select_file_button)

        self.select_state_file_button = QPushButton("Select state CSV File")
        self.select_state_file_button.clicked.connect(lambda: load_csv_file(self))
        left_layout.addWidget(self.select_state_file_button)

        self.select_fasta_file_button = QPushButton("Select FASTA File")
        self.select_fasta_file_button.clicked.connect(lambda: load_fasta_file(self))
        left_layout.addWidget(self.select_fasta_file_button)

        self.select_output_folder_button = QPushButton("Select Output Folder")
        self.select_output_folder_button.clicked.connect(lambda: set_output_folder(self))
        left_layout.addWidget(self.select_output_folder_button)
    
        
        left_layout.addWidget(make_section_label("Generate uptake plots:"))
    
    
        # Time unit selector
        time_unit_label = QLabel("Select Time Unit:")
        left_layout.addWidget(time_unit_label)
        self.time_unit_combo = QComboBox()
        self.time_unit_combo.addItems(["ms", "s", "min"])
        self.time_unit_combo.setCurrentIndex(0)
        left_layout.addWidget(self.time_unit_combo)
    
        # Layout for "Select States:" label + info button
        select_states_layout = QHBoxLayout()
        select_states_layout.setSpacing(8)
        
        # Label
        states_label = QLabel("Select States:")
        select_states_layout.addWidget(states_label, alignment=Qt.AlignVCenter)
        
        # Info button with tooltip
        states_info_button = create_info_button(
            "Select the experimental states to be included in uptake plot generation\n"
            "by clicking on each desired state. Multiple selections are supported.\n\n"
            "To customize plot colors, choose them below in the same order the states\n"
            "were selected.",
            diameter=15
        )

        select_states_layout.addWidget(states_info_button, alignment=Qt.AlignVCenter)
        
        # Add the label+button layout to the main layout
        left_layout.addLayout(select_states_layout)
        
        # Add the states list below it
        self.states_list = QListWidget()
        self.states_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.states_list.setMaximumHeight(90)
        left_layout.addWidget(self.states_list)

        
        # Optional color selector for plots
        self.choose_color_button = add_color_selector(left_layout, lambda: choose_colors(self))
        
        
        # Generate plots button
        self.plot_button = QPushButton("Generate Uptake Plots")
        self.plot_button.clicked.connect(lambda: generate_scatter_plots(self))
        left_layout.addWidget(self.plot_button)
    
        # Layout for "Select peptides:" label + info button
        peptides_layout = QHBoxLayout()
        peptides_layout.setSpacing(8)
        
        # Label
        peptides_label = QLabel("Select peptides:")
        peptides_layout.addWidget(peptides_label, alignment=Qt.AlignVCenter)
        
        # Info button with refined tooltip
        peptides_info_button = create_info_button(
            "Select one or more peptides to view by clicking on each item.\n"
            "To select multiple peptides, hold the Ctrl key while clicking.",
            diameter=15
        )
        peptides_layout.addWidget(peptides_info_button, alignment=Qt.AlignVCenter)
        
        # Add the layout to the main layout
        left_layout.addLayout(peptides_layout)
        
        # Peptides list widget
        self.peptides_list = QListWidget()
        self.peptides_list.setMaximumHeight(600)
        left_layout.addWidget(self.peptides_list)
        
        # Connect signal for updating the plot
        self.peptides_list.currentRowChanged.connect(
            lambda current_row: update_selected_peptide_plot(self, current_row)
        )

                     
        # # Restart button
        # self.restart_button = QPushButton("Restart Data Input", self)
        # self.restart_button.clicked.connect(self.restart_data_input)
        # left_layout.addWidget(self.restart_button)
        
        
    
        # --- Right panel ---
        
        right_widget = QWidget()
        right_layout = QVBoxLayout()
        right_widget.setLayout(right_layout)
        right_widget.setMaximumWidth(200)
    
    
        # Layout for "Significance Testing" label + info button
        significance_layout = QHBoxLayout()
        significance_layout.setSpacing(8)
        
        # Section label
        significance_label = make_section_label("Significance Testing")
        significance_layout.addWidget(significance_label, alignment=Qt.AlignVCenter)
        
        # Info button
        significance_info_button = create_info_button(
            "Calculates a global significance threshold (GST) for hybrid significance testing.\n"
            "Please select your desired confidence level: 99%, 95%, or 90%, corresponding to\n"
            "alpha levels of 0.01, 0.05, or 0.10, respectively.\n\n"
            "If you have pre-calculated GST values from other software tools,\n"
            "use the input dialog to provide them and click the import button.",
            diameter=15
        )
        significance_layout.addWidget(significance_info_button, alignment=Qt.AlignVCenter)
        
        # Add to the right layout
        right_layout.addLayout(significance_layout)


                
        
        # Alpha significance selector
        alpha_label = QLabel("Significance level (α):")
        right_layout.addWidget(alpha_label)
        self.alpha_input = QComboBox()
        self.alpha_input.addItems(["0.1", "0.05", "0.01"])        
        right_layout.addWidget(self.alpha_input)   
        
        
        
        # Layout for label + info button
        states_layout = QHBoxLayout()
        states_layout.setSpacing(8)
        
        # Main label
        states_label = QLabel("Select States:")
        states_layout.addWidget(states_label, alignment=Qt.AlignVCenter)
        
        # Reusable info button
        info_button = create_info_button(
            "Choose at least two states to compare.\n"
            "The uptake difference will be calculated as: State 1 minus State 2.\n"
            "Multiple selections are allowed!", diameter=15
        )
        
        states_layout.addWidget(info_button, alignment=Qt.AlignVCenter)
        
        # Add to main layout
        right_layout.addLayout(states_layout)


        
        
        self.states_list_right = QListWidget()
        self.states_list_right.setSelectionMode(QAbstractItemView.MultiSelection)
        self.states_list_right.setMaximumHeight(100)
        right_layout.addWidget(self.states_list_right)
    
        # GST button, rounded CI input, and GST output label
        self.gst_button = QPushButton("Global Significance Threshold", self)
        self.gst_button.clicked.connect(lambda: handle_gst_calculation(self))
        rounded_ci_input = QLabel("Global Significance Threshold input:")
        right_layout.addWidget(rounded_ci_input)

        self.rounded_ci_input = QLineEdit(self)
        right_layout.addWidget(self.rounded_ci_input)
        self.gst_output_label = QLabel("Global Significance Threshold Output:")
        right_layout.addWidget(self.gst_output_label)
        right_layout.addWidget(self.gst_button)
        
        
        right_layout.addWidget(make_section_label(""))

        
        right_layout.addWidget(make_section_label("Calculate Δ between states:"))

      
        
        # Peptides to skip input
        # Layout for "Peptides to remove:" label + info button
        peptide_skip_layout = QHBoxLayout()
        peptide_skip_layout.setSpacing(8)
        
        # Label
        self.peptide_skip_label = QLabel("Peptides to remove:")
        peptide_skip_layout.addWidget(self.peptide_skip_label, alignment=Qt.AlignVCenter)
        
        # Info button
        peptide_skip_info_button = create_info_button(
            "Specify peptides to exclude from differential analysis.\n"
            "It is recommended to first perform the comparison and review\n"
            "the volcano plot to identify potential outliers before removal.",
            diameter=15
        )
        peptide_skip_layout.addWidget(peptide_skip_info_button, alignment=Qt.AlignVCenter)
        
        # Add layout to right panel
        right_layout.addLayout(peptide_skip_layout)
        
        # Peptide skip input
        self.peptide_skip_input = QLineEdit()
        self.peptide_skip_input.setPlaceholderText("e.g., 9-38;111-114")
        right_layout.addWidget(self.peptide_skip_input)

        # Per-peptide and per-AA checkboxes
        
            ## Per peptide ##
        self.per_peptide_checkbox = QCheckBox("Time point Δ Per Peptide", self)        
        right_layout.addWidget(self.per_peptide_checkbox)
        
        # Bar / Woods choice for per peptide
        bar_woods_layout = QHBoxLayout()
        self.peptide_bar_radio = QRadioButton("Bar")
        self.peptide_woods_radio = QRadioButton("Woods")
        self.peptide_bar_radio.setChecked(True)  # default
        bar_woods_layout.addWidget(self.peptide_bar_radio)
        bar_woods_layout.addWidget(self.peptide_woods_radio)
        right_layout.addLayout(bar_woods_layout)
        
              
        # State Combinations label and list
        state_combinations_label = QLabel("State Combinations per peptide:")
        right_layout.addWidget(state_combinations_label)
        self.state_combinations_list_peptide = QListWidget()
        right_layout.addWidget(self.state_combinations_list_peptide)
        self.state_combinations_list_peptide.itemClicked.connect(self.handle_state_combination_click)
        
        # Per-peptide and per-AA checkboxes
        
            ## Per aa ##
        self.per_amino_acid_checkbox = QCheckBox("Time point Δ Per Residue", self)
        right_layout.addWidget(self.per_amino_acid_checkbox)
        
        # Bar / Heatmap choice
        bar_heatmap_layout = QHBoxLayout()
        self.bar_radio = QRadioButton("Bar")
        self.heatmap_radio = QRadioButton("Heatmap")
        self.bar_radio.setChecked(True)  # default
        
        self.bar_heatmap_group = QButtonGroup(self)
        self.bar_heatmap_group.addButton(self.bar_radio)
        self.bar_heatmap_group.addButton(self.heatmap_radio)
        
        bar_heatmap_layout.addWidget(self.bar_radio)
        bar_heatmap_layout.addWidget(self.heatmap_radio)
        
        right_layout.addLayout(bar_heatmap_layout)

        #State Combinations label and list
        state_combinations_label = QLabel("State Combinations per residue:")
        right_layout.addWidget(state_combinations_label)
        self.state_combinations_list_aa = QListWidget()
        right_layout.addWidget(self.state_combinations_list_aa)
        self.state_combinations_list_aa.itemClicked.connect(self.handle_state_combination_click)
        
       
        # Calculate differences button
        self.calculate_button = QPushButton("Calculate differences", self)
        self.calculate_button.clicked.connect(lambda: calculate_button_clicked(self))
        
        right_layout.addWidget(self.calculate_button)
        
        right_layout.addWidget(make_section_label(""))


            ### Plot differences on pdb ####
        # Layout for label + info button
        plot_pdb_layout = QHBoxLayout()
        plot_pdb_layout.setSpacing(8)
        
        # Label
        plot_pdb_label = make_section_label("Plot differences on pdb:")
        plot_pdb_layout.addWidget(plot_pdb_label, alignment=Qt.AlignVCenter)
        
        # Info button
        plot_pdb_info_button = create_info_button(
            "Visualize uptake differences mapped onto a PDB structure.\n"
            "For best results, use a PDB containing a single chain of the analyzed protein.\n"
            "To generate plots:\n"
            "- Select the desired state combination in the 'Per Amino Acid' section. \n"
            "- Import the appropriate PDB file.\n"
            "- Choose a color scheme (e.g., Blue-White-Red) to represent differences."
            "- Open Pymol type run and drag drop the .pml file - press enter.",
            diameter=15
        )
        plot_pdb_layout.addWidget(plot_pdb_info_button, alignment=Qt.AlignVCenter)
        
        # Add layout to right panel
        right_layout.addLayout(plot_pdb_layout)


                
        self.choose_color_diff = add_color_selector(right_layout, lambda: choose_colors_diff(self))

    
        # Import PDB button
        self.import_pdb_button_diff = QPushButton("Import PDB")
        self.import_pdb_button_diff.clicked.connect(lambda: import_pdb_button_diff(self))
        right_layout.addWidget(self.import_pdb_button_diff)
    
        # Export difference button
        self.export_difference_button = QPushButton("Export Difference on pdb")
        self.export_difference_button.clicked.connect(self.connect_export_difference_button)
        right_layout.addWidget(self.export_difference_button)
    

              
        
        
        # === Main Layout ===
        main_layout = QGridLayout()
        self.tab_data.setLayout(main_layout)
        
        # Add left widget in column 0, rows 0–1 (spans two rows vertically)
        main_layout.addWidget(left_widget, 0, 0, 2, 1)
        
        # Add right widget in column 2, row 0 (top-right controls)
        main_layout.addWidget(right_widget, 0, 2)
        
        # Initialize mode and active combination
        self.current_mode = None  # "per_peptide" or "per_aa"
        self.current_combination = None
        
        # === Slider below right widget (column 2, row 1) ===
        slider_layout = QVBoxLayout()
        self.slider1 = QSlider(Qt.Horizontal)
        self.slider1.setMinimum(0)
        self.slider1.setMaximum(0)
        self.slider1.setEnabled(False)
        self.slider1_label = QLabel("0")
        
        # Connect slider value change signal
        self.slider1.valueChanged.connect(self.handle_slider_change)
        
        slider_layout.addWidget(self.slider1_label)   # ADD THIS
        
        # Assemble slider layout
        slider_layout.addWidget(self.slider1)
        slider_widget = QWidget()
        slider_widget.setLayout(slider_layout)
        main_layout.addWidget(slider_widget, 1, 2)

    
        
        
        # === Left column: 3 stacked plots (column 1, rows 0–1) ===
        self.plot_view_widget_left = PlotViewWidget(num_plots=3, plot_width=350, plot_height=250)
        self.plot_view_widget_left.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.addWidget(self.plot_view_widget_left, 0, 1, 2, 1)
        
        
        # === Right-side plots: top + bottom stacked vertically (column 3, rows 0–1) ===
        
        # Top long plot
        self.plot_view_widget_right = PlotViewWidget(num_plots=1, plot_width=1000, plot_height=420)
        self.plot_1 = self.plot_view_widget_right.get_plot(0)
        self.plot_view_widget_right.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        
        # Bottom: create two separate PlotViewWidgets each with a single plot
        self.plot_view_widget_volcano = PlotViewWidget(num_plots=1, plot_width=500, plot_height=370)
        self.plot_view_widget_histogram = PlotViewWidget(num_plots=1, plot_width=500, plot_height=370)
        
        # If you still need direct access to their web_views:
        self.volcano_plot_widget = self.plot_view_widget_volcano.web_views[0]
        self.histogram_plot_widget = self.plot_view_widget_histogram.web_views[0]
        
        # Put them side by side in a horizontal layout
        bottom_right_layout = QHBoxLayout()
        bottom_right_layout.addWidget(self.plot_view_widget_volcano)
        bottom_right_layout.addWidget(self.plot_view_widget_histogram)
        
        bottom_right_widget = QWidget()
        bottom_right_widget.setLayout(bottom_right_layout)
        
        # Stack top and bottom right plots vertically
        right_plots_layout = QVBoxLayout()
        right_plots_layout.addWidget(self.plot_view_widget_right)
        right_plots_layout.addWidget(slider_widget)
        right_plots_layout.addWidget(bottom_right_widget)
        
        right_plots_widget = QWidget()
        right_plots_widget.setLayout(right_plots_layout)
        right_plots_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # Add combined right plots widget to column 3, rows 0–1
        main_layout.addWidget(right_plots_widget, 0, 3, 2, 1)


        
        # === Set stretch factors for resizing behavior ===
        main_layout.setColumnStretch(0, 0)  # left_widget: fixed width (max ~200)
        main_layout.setColumnStretch(1, 1)  # left plots: expand
        main_layout.setColumnStretch(2, 0)  # right_widget: fixed width (max ~200)
        main_layout.setColumnStretch(3, 1)  # right plots: expand
        
        # Make both rows share height evenly
        main_layout.setRowStretch(0, 1)
        main_layout.setRowStretch(1, 1)



    def connect_export_difference_button(self):
        """
        Handler for the 'Export Difference' button.
    
        - If 'Per Amino Acid' is selected, exports the amino acid difference
          for the currently selected state combination.
        - If nothing or the wrong option is selected, shows an appropriate warning.
        """
        if self.per_amino_acid_checkbox.isChecked():
            # Access the currently selected state combination in the list
            current_item = self.state_combinations_list_aa.currentItem()
            if current_item:
                # Extract state names from the selected item text
                states = current_item.text().split(' - ')
                state_1 = states[0]
                state_2 = states[1]
                # Construct the output folder path for this state combination
                folder_name = f"{state_1}_{state_2}"
                folder_path = os.path.join(
                    self.outputFolder,
                    "Difference_between_states_per_aa",
                    folder_name
                )
                # Call export function for amino acid difference
                export_to_pymol_aa_diff(self, folder_path)
            else:
                # No state combination selected
                show_warning("No state combination selected.")
        else:
            # User did not select 'Per Amino Acid'
            show_warning("Please select 'Per Amino Acid' to export the difference.")
        
    
    def handle_state_combination_click(self, item):
        # Guard clause: no item selected
        if not item:
            show_warning("No item selected.")
            return
    
        # Identify which list triggered the event
        sender = self.sender()
    
        # Determine mode and base folder name based on sender
        if sender == self.state_combinations_list_peptide:
            mode = "per_peptide"
            folder_base = "Difference_between_states_per_peptide"
        elif sender == self.state_combinations_list_aa:
            mode = "per_aa"
            folder_base = "Difference_between_states_per_aa"
        else:
            show_warning("Unknown source of state combination click")
            return
    
        # Get the selected combination text
        combination = item.text()
    
        # Update current selection state
        self.current_combination = combination
        self.current_mode = mode
    
        # Toggle combination in the selected list (add if not present, remove if present)
        if combination in self.selected_state_combinations:
            self.selected_state_combinations.remove(combination)
        else:
            self.selected_state_combinations.append(combination)
    
        # Update slider maximum and reset slider to zero
        self.update_slider1_maximum()
        self.slider1.setValue(0)
    
        # Immediately update plots to reflect new selection and slider value
        self.handle_slider_change(0)
    
        # Extract state names for folder path construction, handle possible errors
        try:
            state_1, state_2 = combination.split(' - ')
        except Exception as e:
            show_warning(f"Error splitting combination '{combination}': {e}")
            return
    
        # Construct folder path for CSV files related to this combination
        folder_name = f"{state_1}_{state_2}"
        folder_path = os.path.join(self.outputFolder, folder_base, folder_name)
    
        # Check if folder exists and print CSV files if found
        if os.path.exists(folder_path):
            files = glob.glob(os.path.join(folder_path, '*.csv'))
            # Uncomment below to debug CSV files found
            # print(f"CSV files: {files if files else 'No CSV files found.'}")
        else:
            show_warning(f"Folder does not exist: {folder_path}")
    
        slider_value = self.slider1.value()
    
        # Handle plot updates based on mode
        if mode == "per_peptide":
            # Update main plot and volcano/histogram for per-peptide mode
            self.update_selected_plots(
                slider_value=slider_value,
                plot=self.plot_1,
                active_combination=self.current_combination
            )
    
            state_plots = self.state_plots_dict.get(combination)
            if state_plots and len(state_plots) >= 2:
                volcano_fig = state_plots[-2]
                histogram_fig = state_plots[-1]
                self.plot_view_widget_volcano.clear_plots()
                self.plot_view_widget_volcano.add_plot(volcano_fig)
        
                self.plot_view_widget_histogram.clear_plots()
                self.plot_view_widget_histogram.add_plot(histogram_fig)
            else:
                self.plot_view_widget_volcano.clear_plots()
                self.plot_view_widget_histogram.clear_plots()
    
        elif mode == "per_aa":
            # Show per-AA plot based on slider value
            plots = self.state_plots_dict_aa.get(combination, [])
            if 0 <= slider_value < len(plots):
                plot = plots[slider_value]
                self.plot_view_widget_right.clear_plots()
                self.plot_view_widget_right.add_plot(plot)
            else:
                self.plot_view_widget_right.clear_plots()
    
            # Also show per-peptide volcano + histogram for this combination
            # Also show per-peptide volcano + histogram for this combination
            state_plots_dict = getattr(self, "state_plots_dict", None)
            if state_plots_dict:
                state_plots = state_plots_dict.get(combination, [])
                if len(state_plots) >= 2:
                    volcano_fig = state_plots[-2]
                    histogram_fig = state_plots[-1]
                    self.plot_view_widget_volcano.clear_plots()
                    self.plot_view_widget_volcano.add_plot(volcano_fig)
            
                    self.plot_view_widget_histogram.clear_plots()
                    self.plot_view_widget_histogram.add_plot(histogram_fig)
                else:
                    self.plot_view_widget_volcano.clear_plots()
                    self.plot_view_widget_histogram.clear_plots()
            else:
                # If state_plots_dict doesn’t exist, just clear volcano/histogram panels
                self.plot_view_widget_volcano.clear_plots()
                self.plot_view_widget_histogram.clear_plots()

    
    
    def update_slider1_maximum(self):
        if not self.selected_state_combinations:
            show_warning("Select state combination")
            self.slider1.setMaximum(0)
            self.slider1.setEnabled(False)
            return
    
        max_len = 0
        if self.current_mode == "per_peptide":
            for comb in self.selected_state_combinations:
                plots = self.state_plots_dict.get(comb, [])
                l = len(plots) - 2 if len(plots) > 2 else len(plots)
                if l > max_len:
                    max_len = l
        elif self.current_mode == "per_aa":
            for comb in self.selected_state_combinations:
                l = len(self.state_plots_dict_aa.get(comb, []))
                if l > max_len:
                    max_len = l
        else:
            print(f"Unknown current_mode: {self.current_mode}")
    
        max_slider_val = max_len - 1 if max_len > 0 else 0
        self.slider1.setMaximum(max_slider_val)
        self.slider1.setEnabled(max_slider_val > 0)
    
    
    def update_selected_plots_for_slider1(self):
        slider1_value = self.slider1.value()
        self.update_selected_plots(slider_value=slider1_value, plot=self.plot_1, active_combination=self.current_combination)

    
    
    def handle_slider_change(self, value):
        self.slider1_label.setText(f"Index: {value}")
    
        if not self.current_combination or not self.current_mode:
            show_warning("No current combination or mode set; skipping update")
            return
    
    
        if self.current_mode == "per_peptide":
            self.update_selected_plots(slider_value=value, plot=self.plot_1, active_combination=self.current_combination)

    
        elif self.current_mode == "per_aa":
            plots = self.state_plots_dict_aa.get(self.current_combination, [])
            if 0 <= value < len(plots):
                self.plot_view_widget_right.clear_plots()
                self.plot_view_widget_right.add_plot(plots[value])
            else:
                self.plot_view_widget_right.clear_plots()
    
    
    def update_selected_plots(self, slider_value=None, plot=None, active_combination=None):
        self.plot_view_widget_right.clear_plots()
    
        # Use the active_combination passed, or fallback to first selected combination
        if active_combination is None:
            if self.selected_state_combinations:
                active_combination = self.selected_state_combinations[0]
            else:
                show_warning("No active combination available.")
                return
    
    
        if active_combination in self.state_plots_dict:
            plots = self.state_plots_dict.get(active_combination, [])
        elif active_combination in self.state_plots_dict_aa:
            plots = self.state_plots_dict_aa.get(active_combination, [])
        else:
            plots = []
            show_warning("No plots found for combination")
    
        if 0 <= slider_value < len(plots):
            plot = plots[slider_value]
            self.plot_view_widget_right.add_plot(plot)
        else:
            show_warning(f"Slider value {slider_value} out of range for plots")

    def handle_selection(self):
        # Get the selected items from the list
        selected_states = [item.text() for item in self.states_list_clus.selectedItems()]
        if not selected_states:
            show_warning("No states selected!")
        else:
            print("Selected states before renaming:", selected_states)
        
    def get_peptides_to_skip(main_window):
        text = main_window.peptide_skip_input.text().strip()  # get text on demand
        if not text:
            return []
        try:
            skip_peptides = [
                tuple(map(int, pair.split('-')))
                for pair in text.split(';') if '-' in pair
            ]
        except Exception as e:
            show_warning(f"Failed to parse peptides to skip: {e}")
            return []
        return skip_peptides
   
    from PyQt5.QtWidgets import QApplication
    
    from PyQt5.QtWidgets import QApplication
    
    def connect_export_button(self):
        


        
        
        progress = QProgressDialog("Exporting data to PyMOL...", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setWindowTitle("Please wait")
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.show()
        
     
        QApplication.processEvents()  # make sure dialog appears
        
        try:
            if self.Per_peptide_checkbox.isChecked():
                progress.setValue(20)
                QApplication.processEvents()
                
                # Simulate a step before export (or split export_to_pymol_peptide if possible)
                # e.g. some preparation step here
                progress.setValue(40)
                QApplication.processEvents()
                
                export_to_pymol_peptide(self)
                
                progress.setValue(80)
                QApplication.processEvents()
                
                # Finalizing step (if any)
                progress.setValue(100)
                QApplication.processEvents()
                
            elif self.Per_amino_acid_checkbox.isChecked():
                progress.setValue(20)
                QApplication.processEvents()
                
                # Simulate a step before export
                progress.setValue(40)
                QApplication.processEvents()
                
                export_to_pymol_aa(self)
                
                progress.setValue(80)
                QApplication.processEvents()
                
                # Finalizing step
                progress.setValue(100)
                QApplication.processEvents()
                
            else:
                progress.close()
                show_warning("Please select either 'Per Peptide' or 'Per Amino Acid'.")
                return
                
        finally:
            progress.close()

   
    def Clustering_tab(self):
  # Create a layout for the clustering tab
        clustering_layout = QHBoxLayout()

        # Left Widget for States Selection
        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_widget.setLayout(left_layout)
        left_widget.setMaximumWidth(200)

        
        left_layout.addWidget(make_section_label(""))

        # Layout for label + info button
        # Title label for Number of clusters analysis
        clusters_analysis_label = make_section_label("Number of clusters analysis:")
        
        # Horizontal layout to hold title on left and info button below aligned right
        clusters_layout = QVBoxLayout()
        
        # Add the title on top, aligned left
        clusters_layout.addWidget(clusters_analysis_label, alignment=Qt.AlignLeft)
        
        # Create a horizontal layout for the info button aligned right
        info_button_layout = QHBoxLayout()
        info_button_layout.addStretch()  # pushes button to the right
        
        clusters_analysis_info_button = create_info_button(
            "Elbow and silhouette analyses to determine the optimal number of clusters.\n"
            "Select states in the order: apo, eq, and noneq (or state1, state2, and state3).\n"
            "The x-axis represents the difference between state3 and state1,\n"
            "and the y-axis represents the difference between state3 and state2.\n"
            "Analysis can be performed either per peptide or averaged per amino acid.",
            diameter=15
        )
        info_button_layout.addWidget(clusters_analysis_info_button, alignment=Qt.AlignRight)
        
        # Add the info button layout below the title
        clusters_layout.addLayout(info_button_layout)
        
        # Finally add the whole vertical layout to left_layout
        left_layout.addLayout(clusters_layout)


        
        
        self.states_list_clus = QListWidget()
        self.states_list_clus.setSelectionMode(QAbstractItemView.MultiSelection)  # Allow multi-selection
        self.states_list_clus.setMaximumHeight(100)
        left_layout.addWidget(self.states_list_clus)
        
        # Add some items to the list (for example purposes)
        self.states_list_clus.addItems(['state_1', 'state_2', 'state_3', 'state_4', 'state_5'])
        
        # Connect the selection change signal to a method
        self.states_list_clus.itemSelectionChanged.connect(self.handle_selection)

        
        # Peptides to skip input
        # Layout for label + info button
        peptide_remove_layout = QHBoxLayout()
        peptide_remove_layout.setSpacing(8)
        
        # Label
        peptide_remove_label = QLabel("Peptides to remove:")
        peptide_remove_layout.addWidget(peptide_remove_label, alignment=Qt.AlignVCenter)
        
        # Info button
        peptide_remove_info_button = create_info_button(
            "Specify peptides to exclude from clustering analysis.\n"
            "It is recommended to first perform clustering and review the results.\n"
            "Note: The number of clusters analysis must be completed prior to peptide removal.",
            diameter=15
        )
        peptide_remove_layout.addWidget(peptide_remove_info_button, alignment=Qt.AlignVCenter)
        
        # Add layout to left panel
        left_layout.addLayout(peptide_remove_layout)
        
        # Input field for peptides to remove
        self.peptide_remove_input = QLineEdit()
        self.peptide_remove_input.setPlaceholderText("e.g., 9-38;111-114")
        left_layout.addWidget(self.peptide_remove_input)


        left_layout.addWidget(make_section_label(""))


        self.Per_peptide_checkbox = QCheckBox("Per Peptide")
        self.Per_amino_acid_checkbox = QCheckBox("Per Residue")
        left_layout.addWidget(self.Per_peptide_checkbox)
        left_layout.addWidget(self.Per_amino_acid_checkbox)
        
       

        clusters_analysis_button = QPushButton("Clusters Analysis")
        clusters_analysis_button.clicked.connect(self.perform_clusters_analysis)
        left_layout.addWidget(clusters_analysis_button)
        
        left_layout.addWidget(make_section_label(""))

        left_layout.addWidget(make_section_label(""))
        
        
      # Create a horizontal layout for the "Clustering" section header and info button
        clustering_header_layout = QHBoxLayout()
        
        # Clustering label (styled similarly to make_section_label)
        clustering_label = make_section_label("Clustering")
        clustering_header_layout.addWidget(clustering_label, alignment=Qt.AlignVCenter)
        
        # Info button with your professional tooltip text
        clustering_info_button = create_info_button(
            "After evaluating the elbow and silhouette plots, please select the optimal number of clusters.\n"
            "Next, choose colors corresponding to the number of clusters specified; you will be prompted accordingly.\n"
            "If plotting a single cluster, assign the other clusters the color white based on the prompt and cluster numbering.\n"
            "Clustering will be performed using k-means or hierarchical methods for each time point, with results aggregated.",
            diameter=15
        )
        clustering_header_layout.addWidget(clustering_info_button, alignment=Qt.AlignVCenter)
        
        # Add the combined horizontal layout to the main left_layout
        left_layout.addLayout(clustering_header_layout)


        clustering_instructions = QLabel("Enter the number of clusters:")
        left_layout.addWidget(clustering_instructions)

        self.num_clusters_input = QLineEdit()
        left_layout.addWidget(self.num_clusters_input)
        
        left_layout.addWidget(make_section_label(""))
        
        self.choose_color_button_clucters = add_color_selector(
                    left_layout,
                    lambda: choose_colors_clusters(self)
                    )

        
        
        left_layout.addWidget(make_section_label(""))
        self.hierarchical_checkbox = QCheckBox("Hierarchical Clustering")
        self.kmeans_checkbox = QCheckBox("K-Means Clustering")
        left_layout.addWidget(self.hierarchical_checkbox)
        left_layout.addWidget(self.kmeans_checkbox)
        
        cluster_button = QPushButton("Cluster Data")
        cluster_button.clicked.connect(self.cluster_data)
        left_layout.addWidget(cluster_button)
        
        left_layout.addWidget(make_section_label(""))
        
       

        
        self.cluster_states_list = QListWidget()
        self.cluster_states_list.setSelectionMode(QListWidget.SingleSelection)
        left_layout.addWidget(make_section_label("Cluster States"))
        left_layout.addWidget(self.cluster_states_list)
        self.cluster_states_list.itemClicked.connect(self.handle_cluster_state_click)
        
        self.populate_cluster_states()  # << call it here!




        left_layout.addWidget(make_section_label(""))
        left_layout.addWidget(make_section_label(""))

        # Layout for "Plot clusters on pdb" section title + info button
        plot_clusters_layout = QHBoxLayout()
        
        # Section label
        plot_clusters_label = make_section_label("Plot clusters on pdb")
        plot_clusters_layout.addWidget(plot_clusters_label, alignment=Qt.AlignVCenter)
        
        # Info button with your professional message
        plot_clusters_info_button = create_info_button(
            "Analysis can be performed per amino acid or per peptide, depending on the selected options.\n"
            "The colors chosen for the clusters plot will be applied when visualizing data on the PDB structure.\n"
            "Please import the PDB file and select one or more time points for export.\n"
            "Regions with missing coverage will be indicated in grey.",
            diameter=15
        )

        plot_clusters_layout.addWidget(plot_clusters_info_button, alignment=Qt.AlignVCenter)
        
        # Add the combined layout to the left layout
        left_layout.addLayout(plot_clusters_layout)


        

        # --- Slider for cluster timepoints ---
        self.slider_clusters = QSlider(Qt.Horizontal)
        self.slider_clusters.setMinimum(0)
        self.slider_clusters.setTickPosition(QSlider.TicksBelow)
        self.slider_clusters.setTickInterval(1)
        self.slider_clusters.setSingleStep(1)
        self.slider_clusters.setPageStep(1)
        self.slider_clusters.setStyleSheet("padding: 10px;")
        # After setting up clusters_html_paths and UI:
       

        self.slider_clusters.valueChanged.connect(self.update_clusters_plot)
        
  
        
        slider_cluster_layout = QVBoxLayout()
        #slider_cluster_layout.addWidget(slider_cluster_label)
        slider_cluster_layout.addWidget(self.slider_clusters)
        
     
                
        clustering_layout.addWidget(left_widget)
        
        # Create a button for importing PDB file
        self.import_pdb_button = QPushButton("Import PDB")
        self.import_pdb_button.clicked.connect(lambda: import_pdb(self))
        left_layout.addWidget(self.import_pdb_button)
        
        # Timepoint selection label
        self.timepoint_list = QListWidget()
        self.timepoint_list.setSelectionMode(QListWidget.MultiSelection)  # Allow multiple selections
        left_layout.addWidget(QLabel("Select timepoints for PyMOL export:"))
        left_layout.addWidget(self.timepoint_list)

        
        
        
        # Create a button for exporting to PDB
        self.export_pdb_button = QPushButton("Export to PDB")

        # Connect the export button to the export_to_pymol_analysis function
        self.export_pdb_button.clicked.connect(self.connect_export_button)
        left_layout.addWidget(self.export_pdb_button)     
        # Connect the button to the export_to_pymol_analysis function
        
        left_layout.setSpacing(1)
        left_layout.addStretch()            



        
        plots_tab_widget = QTabWidget()

        analysis_tab = QWidget()
        clusters_tab = QWidget()
        
        analysis_tab_layout = QVBoxLayout()
        clusters_tab_layout = QVBoxLayout()
        
        analysis_tab.setLayout(analysis_tab_layout)
        clusters_tab.setLayout(clusters_tab_layout)
        
        plots_tab_widget.addTab(analysis_tab, "Analysis - number of clusters")
        plots_tab_widget.addTab(clusters_tab, "Clustering analysis per time point")
        
        clustering_layout.addWidget(plots_tab_widget)
        
        self.tab_settings.setLayout(clustering_layout)
        
        # Create instances of PlotViewWidget and CustomPlotViewWidget
        self.analysis_widget_left = CustomPlotViewWidget(num_plots=2, plot_width=550, plot_height=850)
        self.analysis_widget_right = CustomPlotViewWidget(num_plots=1, plot_width=1020, plot_height=850)
        
        # Create a layout for the left and right widgets
        analysis_widgets_layout = QHBoxLayout()
        analysis_widgets_layout.addWidget(self.analysis_widget_left)
        analysis_widgets_layout.addWidget(self.analysis_widget_right)
        
        # Add the layout to the analysis tab
        analysis_tab_layout.addLayout(analysis_widgets_layout)
        
        ###Clusters widgets
        self.Clusters_widget_left = CustomPlotViewWidget(num_plots=1, plot_width=950, plot_height=750)
        self.clusters_widget_right = CustomPlotViewWidget(num_plots=1, plot_width=650, plot_height=550)
        
        

        
       # Add the slider layout to the clusters tab layout
        clusters_tab_layout.addLayout(slider_cluster_layout)
        self.slider_clusters.setValue(1)

        QTimer.singleShot(100, self.update_clusters_plot)  # delay a bit so UI is ready

        self.update_clusters_plot()
        
        # Create a layout for the left and right widgets
        clusters_widgets_layout = QHBoxLayout()
        clusters_widgets_layout.addWidget(self.Clusters_widget_left)
        clusters_widgets_layout.addWidget(self.clusters_widget_right)
        
     
        
        # Add the clusters widget to the clusters tab
        clusters_tab_layout.addLayout(clusters_widgets_layout)

    def populate_cluster_states(self):
        self.cluster_states_list.clear()
        

        # Add the cluster states you want users to choose from:
        self.cluster_states_list.addItem("Clusters per peptide")
#
        self.cluster_states_list.addItem("Clusters per residue")

        # Add more if needed
        self.cluster_states_list.setCurrentRow(0)
    
        
    def load_timepoints_for_state(self, state):
        print(f"[load_timepoints_for_state] Loading timepoints for state: {state}")
    
        if state == "Clusters per peptide":
            csv_file = os.path.join(self.outputFolder, "Clusters_per_peptide", 'Clusters_per_peptide_all_timepoints.csv')
        elif state == "Clusters per residue":
            csv_file = os.path.join(self.outputFolder, "Clusters_per_aa", 'Clusters_per_aa_all_timepoints.csv')
        else:
            csv_file = None
    
        print(f"[load_timepoints_for_state] Looking for CSV: {csv_file}")
    
        if csv_file and os.path.exists(csv_file):
            print(f"[load_timepoints_for_state] ✅ Found CSV for {state}")
            df = pd.read_csv(csv_file)
            cluster_cols = [col for col in df.columns if col.startswith("Clusters_")]
            print(f"[load_timepoints_for_state] Cluster columns found: {cluster_cols}")
    
            self.timepoint_list.clear()
            for col in cluster_cols:
                time_label = col.replace("Clusters_", "")
                # Special case: replace 1000000 with "Summary"
                if time_label == "1000000":
                    time_label = "Summary"
                print(f"[load_timepoints_for_state] Adding timepoint: {time_label}")
                item = QListWidgetItem(time_label)
                item.setSelected(True)
                self.timepoint_list.addItem(item)
        else:
            print(f"[load_timepoints_for_state] ❌ CSV file not found for state: {state}")
            self.timepoint_list.clear()
            self.slider_clusters.setMaximum(0)
    
    
    def handle_cluster_state_click(self, item):
        selected_state = item.text()
        print(f"\n[handle_cluster_state_click] ===> Selected cluster state: {selected_state}")
    
        self.current_cluster_state = selected_state
    
        # Load timepoints
        self.load_timepoints_for_state(selected_state)
    
        # Assign current figures
        if selected_state == "Clusters per peptide":
            self.kmeans_figs_current = getattr(self, 'kmeans_figs_peptide', [])
            self.hierarchical_figs_current = getattr(self, 'hierarchical_figs_peptide', [])
        elif selected_state == "Clusters per residue":
            self.kmeans_figs_current = getattr(self, 'kmeans_figs_aa', [])
            self.hierarchical_figs_current = getattr(self, 'hierarchical_figs_aa', [])
        else:
            self.kmeans_figs_current = []
            self.hierarchical_figs_current = []
    
        print(f"[handle_cluster_state_click] K-means figs available: {len(self.kmeans_figs_current)}")
        print(f"[handle_cluster_state_click] Hierarchical figs available: {len(self.hierarchical_figs_current)}")
    
        max_len = max(len(self.kmeans_figs_current), len(self.hierarchical_figs_current))
        print(f"[handle_cluster_state_click] Setting slider max to: {max_len - 1 if max_len > 0 else 0}")
        self.slider_clusters.setMaximum(max_len - 1 if max_len > 0 else 0)
        self.slider_clusters.setValue(0)
    
        self.update_clusters_plot()
    
    
    def update_clusters_plot(self):
        idx = self.slider_clusters.value()
        print(f"\n[update_clusters_plot] Updating plot for slider index: {idx}")
        print(f"[update_clusters_plot] Current cluster state: {self.current_cluster_state}")
    
        if self.current_cluster_state == "Clusters per peptide":
            kmeans_figs = getattr(self, 'kmeans_figs_peptide', [])
            hierarchical_htmls = getattr(self, 'hierarchical_figs_peptide', [])
        elif self.current_cluster_state == "Clusters per residue":
            kmeans_figs = getattr(self, 'kmeans_figs_aa', [])
            hierarchical_htmls = getattr(self, 'hierarchical_figs_aa', [])
        else:
            kmeans_figs = []
            hierarchical_htmls = []
    
        print(f"[update_clusters_plot] 🔹 K-means figs count: {len(kmeans_figs)}")
        print(f"[update_clusters_plot] 🔹 Hierarchical figs count: {len(hierarchical_htmls)}")
    
        # Left panel: K-means
        if kmeans_figs:
            idx_kmeans = max(0, min(idx, len(kmeans_figs) - 1))
            print(f"[update_clusters_plot] Displaying K-means fig #{idx_kmeans}")
            html_str = kmeans_figs[idx_kmeans].to_html(full_html=False, include_plotlyjs='cdn')
            self.Clusters_widget_left.set_html_content(0, html_str, is_file=False)
        else:
            print(f"[update_clusters_plot] No K-means figs to display")
            self.Clusters_widget_left.clear()
    
        # Right panel: Hierarchical
        if hierarchical_htmls:
            idx_hier = max(0, min(idx, len(hierarchical_htmls) - 1))
            print(f"[update_clusters_plot] Displaying Hierarchical fig #{idx_hier}")
            fig = hierarchical_htmls[idx_hier]
            html_str = fig.to_html(full_html=False, include_plotlyjs='cdn')
            self.clusters_widget_right.set_html_content(0, html_str, is_file=False)
        else:
            print(f"[update_clusters_plot] No Hierarchical figs to display")
            self.clusters_widget_right.clear()
    
        
    
       
     
    def get_peptides_to_remove(self):
        text = self.peptide_remove_input.text()
        if text.strip():
            # Expecting something like "15-24;30-38"
            return [s.strip() for s in text.split(';') if s.strip()]
        else:
            return []  
      


    def Trajectory_tab(self):
        """Setup widgets for the Peptide/Amino Acid Trajectory tab."""
    
        # === Left Panel ===
        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_widget.setLayout(left_layout)
        left_widget.setMaximumWidth(220)
        left_widget.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    
        left_layout.addWidget(make_section_label(""))
        left_layout.addWidget(make_section_label("Selection"))
    
        instructions = QLabel(
            "Select a peptide (Start-End)"
            "to visualize its trajectory across HDX timepoints."
        )
        instructions.setWordWrap(True)
        left_layout.addWidget(instructions)
    
        left_layout.addWidget(QLabel("Per Peptide (Start-End):"))
        self.peptide_input = QLineEdit()
        self.peptide_input.setPlaceholderText("e.g., 15-36, 40-50, 70-80")
        left_layout.addWidget(self.peptide_input)
        

        self.load_traj_button = QPushButton("Load Trajectory")
        self.load_traj_button.clicked.connect(lambda: self.plot_trajectory_for_peptide_or_aa())
        left_layout.addWidget(self.load_traj_button)
    
        left_layout.addStretch()  # Push everything to the top
    
        # === Center Plot Area ===
        #self.center_plot_widget = CustomPlotViewWidget(num_plots=1, plot_width=1600, plot_height=930)
        
        self.center_plot_container = QWidget()
        self.center_plot_layout = QHBoxLayout(self.center_plot_container)
        
        # Create two instances of your CustomPlotViewWidget (or equivalent Plotly display widgets)
        self.plot_timepoints_widget = CustomPlotViewWidget(num_plots=1, plot_width=500, plot_height=850)
        self.plot_summary_widget = CustomPlotViewWidget(num_plots=1, plot_width=900, plot_height=850)
        
        self.center_plot_layout.addWidget(self.plot_timepoints_widget)
        self.center_plot_layout.addWidget(self.plot_summary_widget)
        
        # === Layout Assembly ===&
        main_layout = QGridLayout()
        self.tab_trajectory.setLayout(main_layout)
    
        main_layout.addWidget(left_widget, 0, 0, alignment=Qt.AlignTop)
        main_layout.addWidget(self.center_plot_container, 0, 1)
    
        # Resize behavior
        main_layout.setColumnStretch(0, 0)  # Left input stays fixed
        main_layout.setColumnStretch(1, 1)  # Plot expands
        main_layout.setRowStretch(0, 1)
    
    def plot_trajectory_for_peptide_or_aa(self):
        peptide_id = self.peptide_input.text().strip()
        selected_states = [item.text() for item in self.states_list_clus.selectedItems()]

        print(f"Peptide input: {peptide_id}")
    
        if peptide_id:
            if not hasattr(self, 'clusters_per_pep_path') or not os.path.isfile(self.clusters_per_pep_path):
                QMessageBox.warning(self, "Data Missing", "Clusters_per_pep.csv not found. Please run analysis first.")
                return
    
            peptide_ids = [p.strip() for p in peptide_id.split(',') if p.strip()]
    
            try:
                fig_timepoints, fig_summary = plot_peptide_trajectory(self,peptide_ids, selected_states)
    
                self.plot_timepoints_widget.add_plot_plotly(0, fig_timepoints, name_suffix="timepoints")
                self.plot_summary_widget.add_plot_plotly(0, fig_summary, name_suffix="summary")

    
            except Exception as e:
                QMessageBox.critical(self, "Plot Error", f"Failed to plot trajectory:\n{str(e)}")
        else:
            QMessageBox.information(self, "Input Required", "Please enter a peptide ID (e.g. 15-36 or 15-36,42-61).")


    from PyQt5.QtWidgets import QTextEdit
    from PyQt5.QtWidgets import QScrollArea

    def File_conversion_tab(self):
        from PyQt5.QtWidgets import QTableWidget, QTableWidgetItem, QLineEdit, QLabel, QFormLayout, QGroupBox

        """Setup widgets for the File Conversion tab (right panel only)."""
        
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_widget.setMaximumWidth(500)
    
        # Layout for mapping title + info button
        mapping_layout = QHBoxLayout()
        mapping_label = QLabel("<b>Map columns for DynamX</b>")
        mapping_layout.addWidget(mapping_label, alignment=Qt.AlignVCenter)
    
        mapping_info_button = create_info_button(
            "Please load your peptide data file and map its columns to DynamX columns.\n\n"
            "Required columns:\n"
            "- Sequence, Start, End, z, Protein, State, Exposure, File, RT, Inten, Center\n\n"
            "Optional columns:\n"
            "- Fragment and Modification\n\n"
            "MaxUptake and MHP can be auto-calculated from sequence.\n"
            "Use the dropdown to select '** Calculate from Sequence **' if needed.",
            diameter=15
        )
        mapping_layout.addWidget(mapping_info_button, alignment=Qt.AlignVCenter)
    
        right_layout.addLayout(mapping_layout)
    
        # Scroll area in case many columns
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
    
        scroll_content = QWidget()
        scroll_layout = QGridLayout(scroll_content)
    
        scroll_area.setMinimumHeight(600)
        right_widget.setMinimumHeight(600)
    
        self.dynamx_columns = [
            "Protein", "Start", "End", "Sequence", "Modification",
            "Fragment", "MaxUptake", "z", "MHP", "State", "Exposure",
            "File", "RT", "Inten", "Center"
        ]
    
        self.file_columns = []
    
        scroll_layout.addWidget(QLabel("<b>DynamX Columns</b>"), 0, 0)
        scroll_layout.addWidget(QLabel("<b>Select File Column</b>"), 0, 1)
    
        self.column_mapping_dropdowns = {}
    
        for i, dyn_col in enumerate(self.dynamx_columns, start=1):
            label = QLabel(dyn_col)
            dropdown = QComboBox()
            dropdown.addItem("-- Select Column --")
    
            if dyn_col in ("MaxUptake", "MHP"):
                dropdown.addItem("** Calculate from Sequence **")
    
            scroll_layout.addWidget(label, i, 0)
            scroll_layout.addWidget(dropdown, i, 1)
    
            self.column_mapping_dropdowns[dyn_col] = dropdown
    
        scroll_content.setLayout(scroll_layout)
        scroll_area.setWidget(scroll_content)
    
        right_layout.addWidget(scroll_area)
        right_layout.addStretch(1)
    
        self.load_button = QPushButton("Load File")
        self.load_button.clicked.connect(self.load_file)
        right_layout.addWidget(self.load_button)
    
        self.export_button = QPushButton("Export Mapped File")
        self.export_button.clicked.connect(self.export_mapped_file)
        right_layout.addWidget(self.export_button)
    
        self.calculate_state_data_button = QPushButton("Calculate State Data from Cluster File")
        self.calculate_state_data_button.clicked.connect(self.calculate_state_data_from_cluster)
        right_layout.addWidget(self.calculate_state_data_button)
    
        self.state_calc_status_label = QLabel("")
        right_layout.addWidget(self.state_calc_status_label)
        
    
        # === Main layout for the tab ===
        tab_layout = QHBoxLayout()
        tab_layout.addWidget(right_widget, stretch=1)
        self.tab_file_conversion.setLayout(tab_layout)

    
    
    def calculate_state_data_from_cluster(self):
        from PyQt5.QtWidgets import QFileDialog
        import pandas as pd
    
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Cluster CSV File", "", "CSV Files (*.csv)")
        if not file_path:
            return
    
        try:
            df = pd.read_csv(file_path)
            MASS_OF_CHARGE_CARRIER = 1.007825
            new_data = []
    
            for state in df['State'].unique():
                state_df = df[df['State'] == state]
    
                for sequence in state_df['Sequence'].unique():
                    sequence_df = state_df[state_df['Sequence'] == sequence]
                    exposure_zero_df = sequence_df[sequence_df['Exposure'] == 0]
                    if exposure_zero_df.empty:
                        continue
    
                    m_und_by_charge = {}
                    for z in exposure_zero_df['z'].unique():
                        z_df = exposure_zero_df[exposure_zero_df['z'] == z]
                        m_und = z * z_df['Center'].mean() - MASS_OF_CHARGE_CARRIER * (z - 1)
                        m_und_by_charge[z] = m_und
    
                    for exposure in sequence_df['Exposure'].unique():
                        if exposure == 0:
                            continue
    
                        uptake_values = []
                        intensity_weights = []
    
                        for z in sequence_df['z'].unique():
                            z_df = sequence_df[(sequence_df['z'] == z) & (sequence_df['Exposure'] == exposure)]
                            if z_df.empty or z not in m_und_by_charge:
                                continue
    
                            m_und = m_und_by_charge[z]
                            masses = z * z_df['Center'] - MASS_OF_CHARGE_CARRIER * (z - 1)
                            uptake = masses - m_und
                            uptake_values.extend(uptake)
                            intensity_weights.extend(z_df['Inten'])
    
                        if intensity_weights:
                            uptake_values = pd.Series(uptake_values)
                            intensity_weights = pd.Series(intensity_weights)
    
                            weighted_mean = (uptake_values * intensity_weights).sum() / intensity_weights.sum()
                            weighted_variance = ((intensity_weights * ((uptake_values - weighted_mean) ** 2)).sum()) / intensity_weights.sum()
                            weighted_std_dev = weighted_variance ** 0.5
                        else:
                            weighted_mean = None
                            weighted_std_dev = None
    
                        row = {
                            'Protein': sequence_df['Protein'].iloc[0],
                            'Start': sequence_df['Start'].iloc[0],
                            'End': sequence_df['End'].iloc[0],
                            'Sequence': sequence,
                            'Modification': sequence_df['Modification'].iloc[0],
                            'Fragment': sequence_df['Fragment'].iloc[0],
                            'MaxUptake': sequence_df['MaxUptake'].iloc[0],
                            'MHP': sequence_df['MHP'].iloc[0],
                            'State': state,
                            'Exposure': exposure,
                            'Uptake': weighted_mean,
                            'Uptake SD': weighted_std_dev,
                            'RT': '',
                            'RT SD': ''
                        }
                        new_data.append(row)
    
            new_df = pd.DataFrame(new_data)
            output_file = file_path.replace(".csv", "_uptake_corrected.csv")
            new_df.to_csv(output_file, index=False)
    
            self.state_calc_status_label.setText(f"Saved: {output_file}")
        except Exception as e:
            self.state_calc_status_label.setText(f"Error: {str(e)}")

    
    
    def export_mapped_file(self):
        rename_dict = {}  # DynamX col → file col or special flag
        selected_cols = []
    
        for dyn_col, combo in self.column_mapping_dropdowns.items():
            sel = combo.currentText()
            if sel == "-- Select Column --":
                continue
            if sel in selected_cols and sel != "** Calculate from Sequence **":
                QMessageBox.warning(self, "Error", f"Column '{sel}' is mapped multiple times. Please select unique columns.")
                return
            selected_cols.append(sel)
            rename_dict[dyn_col] = sel
    
        if not hasattr(self, "loaded_df"):
            QMessageBox.warning(self, "Error", "No file loaded.")
            return
    
        df = self.loaded_df.copy()
    
        # --- Handle special columns ---
        
        # --- Remove trailing 's' from exposure time column if mapped ---
        exposure_dyn_col = "Exposure"  # or whatever your exposure time column is named
        if exposure_dyn_col in rename_dict:
            exposure_file_col = rename_dict[exposure_dyn_col]
            if exposure_file_col in df.columns:
                # Remove trailing 's' (e.g. "300s" → "300")
                df[exposure_file_col] = df[exposure_file_col].astype(str).str.rstrip('s')
        # MaxUptake: calculate if requested
        if rename_dict.get("MaxUptake") == "** Calculate from Sequence **":
            seq_col = rename_dict.get("Sequence")
            if not seq_col or seq_col not in df.columns:
                QMessageBox.warning(self, "Error", "To calculate MaxUptake, please map a valid Sequence column.")
                return
            df["MaxUptake"] = df[seq_col].apply(lambda s: max(len(str(s)) - 1 - str(s).upper().count("P"), 0))
            calculated_max_uptake = True
        else:
            calculated_max_uptake = False
    
        # MHP: calculate if requested
        if rename_dict.get("MHP") == "** Calculate from Sequence **":
            seq_col = rename_dict.get("Sequence")
            z_col = rename_dict.get("z")  # This is the column name you selected for Charge
            # Debugging line - optional
            print("Mapped Sequence:", seq_col)
            print("Mapped Charge:", z_col)
            print("Available columns in df:", df.columns)
        
            if not seq_col or seq_col not in df.columns:
                QMessageBox.warning(self, "Error", f"To calculate MHP, please map a valid Sequence column. Got: {seq_col}")
                return
        
            if not z_col or z_col not in df.columns:
                QMessageBox.warning(self, "Error", f"To calculate MHP, please map a valid Charge column. Got: {z_col}")
                return
        
            aa_masses = {
                "A": 71.03711, "C": 103.00919, "D": 115.02694, "E": 129.04259,
                "F": 147.06841, "G": 57.02146, "H": 137.05891, "I": 113.08406,
                "K": 128.09496, "L": 113.08406, "M": 131.04049, "N": 114.04293,
                "P": 97.05276, "Q": 128.05858, "R": 156.10111, "S": 87.03203,
                "T": 101.04768, "V": 99.06841, "W": 186.07931, "Y": 163.06333
            }
        
            def calculate_mhp(row):
                sequence = str(row[seq_col]).upper()
                try:
                    z = int(row[z_col]) if not pd.isna(row[z_col]) else 1
                except Exception:
                    z = 1
                mw = sum(aa_masses.get(aa, 0) for aa in sequence) + 1.008 + 15.999 + 1.008  # NH2 + COOH
                return round((mw + z * 1.008) / z, 5)
        
            df["MHP"] = df.apply(calculate_mhp, axis=1)


    
        # Rename columns (excluding calculated ones)
        # Rename columns (excluding calculated ones)
        for dyn_col, file_col in rename_dict.items():
            if file_col != "** Calculate from Sequence **" and file_col in df.columns:
                if dyn_col == "MaxUptake" and calculated_max_uptake:
                    continue  # Skip, already calculated
                if dyn_col == "MHP" and "MHP" in df.columns:  # Already calculated above
                    continue
                df.rename(columns={file_col: dyn_col}, inplace=True)

        # Fill missing DynamX columns with blanks
        for col in self.dynamx_columns:
            if col not in df.columns:
                df[col] = ""
    
        # Reorder and export
        df = df[self.dynamx_columns]
    
        save_path, _ = QFileDialog.getSaveFileName(self, "Save converted file", "", "CSV Files (*.csv)")
        if save_path:
            df.to_csv(save_path, index=False)
            QMessageBox.information(self, "Success", f"File saved to:\n{save_path}")




    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select HDExaminer file", "", "CSV Files (*.csv);;All Files (*)")
        if not path:
            return
        import pandas as pd
        df = pd.read_csv(path)
        self.loaded_df = df
        self.file_columns = list(df.columns)
    
        # Update dropdowns with new file columns
        # Update dropdowns with new file columns
        for dyn_col, combo in self.column_mapping_dropdowns.items():
            combo.clear()
            combo.addItem("-- Select Column --")
        
            if dyn_col == "MaxUptake"  or dyn_col == "MHP":
                combo.addItem("** Calculate from Sequence **")  # Special option
            
            combo.addItems(self.file_columns)


    def on_load_file_clicked(self):
        load_hdexaminer_file(self)  # Pass main window self


    


    
    
    # def restart_data_input(self):
    #     # === Data Analysis Tab Reset ===
    #     self.filepathInput = None
    #     self.cluster_colors = {}
    #     self.selected_state_combinations = []
    
    #     self.states_list.clear()
    #     self.peptides_list.clear()
    #     self.states_list_right.clear()
    #     self.state_combinations_list_peptide.clear()
    #     self.state_combinations_list_aa.clear()
    
    #     self.per_peptide_checkbox.setChecked(False)
    #     self.per_amino_acid_checkbox.setChecked(False)
    #     self.peptide_bar_radio.setChecked(True)
    #     self.peptide_woods_radio.setChecked(False)
    #     self.bar_radio.setChecked(True)
    #     self.heatmap_radio.setChecked(False)
    
    #     self.rounded_ci_input.clear()
    #     self.peptide_skip_input.clear()
    
    #     self.slider1.setValue(0)
    #     self.slider1_label.setText("0")
    
    #     self.current_mode = None
    #     self.current_combination = None
    
    #     self.plot_view_widget_right.clear_plots()
    #     self.plot_view_widget_left.clear_plots()
    #     self.plot_view_widget_volcano.clear_all()
    #     self.plot_view_widget_histogram.clear_all()
    
    #     if hasattr(self, 'choose_color_button'):
    #         self.choose_color_button.setStyleSheet("")
    #     if hasattr(self, 'choose_color_diff'):
    #         self.choose_color_diff.setStyleSheet("")
    
    #     self.states_list_clus.clear()
    #     self.Per_peptide_checkbox.setChecked(False)
    #     self.Per_amino_acid_checkbox.setChecked(False)
    #     self.num_clusters_input.clear()
    #     self.hierarchical_checkbox.setChecked(False)
    #     self.kmeans_checkbox.setChecked(False)
    
    #     if hasattr(self, 'column_mapping_dropdowns'):
    #         for dropdown in self.column_mapping_dropdowns.values():
    #             dropdown.setCurrentIndex(0)
    
    #     if hasattr(self, 'state_rename_inputs'):
    #         for line_edit in self.state_rename_inputs.values():
    #             line_edit.clear()
    #         self.state_rename_inputs = {}
    
    #     if hasattr(self, 'exposure_rename_inputs'):
    #         for line_edit in self.exposure_rename_inputs.values():
    #             line_edit.clear()
    #         self.exposure_rename_inputs = {}
    
    #     if hasattr(self, 'state_calc_status_label'):
    #         self.state_calc_status_label.setText("")
    
    #     # === Trajectory Tab Reset ===
    #     if hasattr(self, 'peptide_input'):
    #         self.peptide_input.clear()
    #     if hasattr(self, 'plot_timepoints_widget'):
    #         self.plot_timepoints_widget.clear_plots()
    #     if hasattr(self, 'plot_summary_widget'):
    #         self.plot_summary_widget.clear_plots()
    #     if hasattr(self, 'trajectory_data'):
    #         self.trajectory_data = None
    
    #     # === Clustering Tab Reset ===
    #     if hasattr(self, 'states_list_clus'):
    #         self.states_list_clus.clear()
    #     if hasattr(self, 'peptide_remove_input'):
    #         self.peptide_remove_input.clear()
    #     if hasattr(self, 'Per_peptide_checkbox'):
    #         self.Per_peptide_checkbox.setChecked(False)
    #     if hasattr(self, 'Per_amino_acid_checkbox'):
    #         self.Per_amino_acid_checkbox.setChecked(False)
    #     if hasattr(self, 'num_clusters_input'):
    #         self.num_clusters_input.clear()
    #     if hasattr(self, 'hierarchical_checkbox'):
    #         self.hierarchical_checkbox.setChecked(False)
    #     if hasattr(self, 'kmeans_checkbox'):
    #         self.kmeans_checkbox.setChecked(False)
    #     if hasattr(self, 'choose_color_button_clucters'):
    #         self.choose_color_button_clucters.setStyleSheet("")
    #     if hasattr(self, 'slider_clusters'):
    #         self.slider_clusters.setValue(0)
    #     if hasattr(self, 'Clusters_widget_left'):
    #         self.Clusters_widget_left.clear_plots()
    #     if hasattr(self, 'clusters_widget_right'):
    #         self.clusters_widget_right.clear_plots()
    #     if hasattr(self, 'cluster_states_list'):
    #         self.cluster_states_list.clear()
    #     if hasattr(self, 'timepoint_list'):
    #         self.timepoint_list.clear()
    
    #     # === File Conversion Tab Reset ===
    #     if hasattr(self, 'column_mapping_dropdowns'):
    #         for dropdown in self.column_mapping_dropdowns.values():
    #             dropdown.setCurrentIndex(0)
    #     if hasattr(self, 'load_button'):
    #         self.load_button.setEnabled(True)
    #     if hasattr(self, 'export_button'):
    #         self.export_button.setEnabled(True)
    #     if hasattr(self, 'calculate_state_data_button'):
    #         self.calculate_state_data_button.setEnabled(True)
    #     if hasattr(self, 'state_calc_status_label'):
    #         self.state_calc_status_label.setText("")
    
    
    
         
           


 
    
    
       
    def perform_clusters_analysis(self):
        # Define steps count: you can customize this depending on your actual steps
        total_steps = 6
        step_counter = 0
    
        # Create progress dialog
        progress_dialog = QProgressDialog("Starting clustering analysis...", "Abort", 0, total_steps, self)
        progress_dialog.setWindowTitle("")
        progress_dialog.setWindowModality(Qt.WindowModal)
        progress_dialog.setAutoClose(True)
        progress_dialog.setAutoReset(True)
        progress_dialog.show()
        QApplication.processEvents()
    
        start_time = time.time()
    
        def update_progress(step_desc):
            nonlocal step_counter
            if progress_dialog.wasCanceled():
                raise Exception("Process aborted by user")
            step_counter += 1
            elapsed = time.time() - start_time
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            progress_dialog.setLabelText(f"{step_desc}... Elapsed: {elapsed_str}")
            progress_dialog.setValue(step_counter)
            QApplication.processEvents()
    
        try:
            if self.Per_peptide_checkbox.isChecked():
                selected_states = [item.text() for item in self.states_list_clus.selectedItems()]
                update_progress("Processing clusters per peptide")
    
                Clusters_per_pep_folder = os.path.join(self.outputFolder, "Clusters_per_peptide")
                os.makedirs(Clusters_per_pep_folder, exist_ok=True)
    
                Clusters = process_clusters_data_per_pep(self, selected_states, Clusters_per_pep_folder)
                update_progress("Generating elbow plot (per peptide)")
    
                elbow_plot_file = generate_elbow_plots(Clusters, Clusters_per_pep_folder)
                self.analysis_widget_left.set_html_content(0, elbow_plot_file)
                update_progress("Performing silhouette analysis (per peptide)")
    
                fig, silhouette_avg, range_n_clusters, mat_Sil_file, random_state, max_clusters = plot_s_analysis(
                    Clusters, Clusters_per_pep_folder,
                    max_clusters=9, random_state=10)
                self.analysis_widget_right.add_plot_plotly(index=0, figure=fig)
                update_progress("Generating silhouette plot (per peptide)")
    
                ClusterData = Clusters[['Norm_noneq_Apo', 'Norm_noneq_Eq']]
                plotly_Sil_file = plot_silhouette(ClusterData, range_n_clusters, silhouette_avg,
                                                 Clusters_per_pep_folder, random_state)
                self.analysis_widget_left.set_html_content(1, plotly_Sil_file)
                update_progress("Completed peptide cluster analysis")
    
            if self.Per_amino_acid_checkbox.isChecked():
                selected_states = [item.text() for item in self.states_list_clus.selectedItems()]
                update_progress("Processing clusters per amino acid")
    
                Clusters_per_aa_folder = os.path.join(self.outputFolder, "Clusters_per_aa")
                os.makedirs(Clusters_per_aa_folder, exist_ok=True)
    
                Clusters = process_clusters_data_per_aa(self, selected_states, Clusters_per_aa_folder)
                update_progress("Generating elbow plot (per amino acid)")
    
                elbow_plot_file = generate_elbow_plots(Clusters, Clusters_per_aa_folder)
                self.analysis_widget_left.set_html_content(0, elbow_plot_file)
                update_progress("Performing silhouette analysis (per amino acid)")
    
                fig, silhouette_avg, range_n_clusters, mat_Sil_file, random_state, max_clusters = plot_s_analysis(
                    Clusters, Clusters_per_aa_folder,
                    max_clusters=9, random_state=10)
                self.analysis_widget_right.add_plot_plotly(index=0, figure=fig)
                update_progress("Generating silhouette plot (per amino acid)")
    
                ClusterData = Clusters[['Norm_noneq_Apo', 'Norm_noneq_Eq']]
                plotly_Sil_file = plot_silhouette(ClusterData, range_n_clusters, silhouette_avg,
                                                 Clusters_per_aa_folder, random_state)
                self.analysis_widget_left.set_html_content(1, plotly_Sil_file)
                update_progress("Completed amino acid cluster analysis")
    
        except Exception as e:
            show_warning(str(e))
        finally:
            progress_dialog.setValue(total_steps)
                
                            
      
    def cluster_data(self):
        progress = QProgressDialog("Clustering in progress...", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setWindowTitle("Please wait")
        progress.setMinimumDuration(0)
        progress.setValue(0)
    
        try:
            print("\n[cluster_data] Starting clustering process...")
    
            # Ensure all attributes exist
            self.clusters_html_paths = getattr(self, "clusters_html_paths", [])
            self.hierarchical_html_paths = getattr(self, "hierarchical_html_paths", [])
            self.state_plots = getattr(self, "state_plots", {})
    
            self.clusters_html_paths_aa = getattr(self, "clusters_html_paths_aa", [])
            #self.hierarchical_html_paths_aa = getattr(self, "hierarchical_html_paths_aa", [])
            self.kmeans_figs_aa = getattr(self, "kmeans_figs_aa", [])
            self.hierarchical_figs_aa = getattr(self, "hierarchical_figs_aa", [])
    
            per_peptide_checked = self.Per_peptide_checkbox.isChecked()
            per_amino_acid_checked = self.Per_amino_acid_checkbox.isChecked()
    
            print(f"[cluster_data] per_peptide_checked: {per_peptide_checked}, per_amino_acid_checked: {per_amino_acid_checked}")
    
            colors = np.array([
                [0.996, 0.792, 0.808],  # pastel pink
                [0.698, 0.875, 0.690],  # pastel green
                [0.686, 0.851, 0.898],  # pastel blue
                [0.992, 0.847, 0.682],  # pastel peach
                [0.839, 0.741, 0.886],  # pastel purple
                [0.992, 0.929, 0.733],  # pastel yellow
                [0.792, 0.898, 0.843],  # pastel teal
                [0.949, 0.800, 0.851],  # pastel rose
                [0.804, 0.847, 0.953],  # pastel periwinkle
            ])
    
            display_mode = None  # which mode to show after computing
    
            # ----------------- PER PEPTIDE -----------------
            if per_peptide_checked:
                selected_states = [item.text() for item in self.states_list_clus.selectedItems()]

                print("[cluster_data] Running PER PEPTIDE clustering...")
                progress.setValue(10); QApplication.processEvents()
    
                # K-means
                if self.kmeans_checkbox.isChecked():
                    print("[cluster_data] -> K-means per peptide selected")
                    progress.setValue(20); QApplication.processEvents()
    
                    folder = os.path.join(self.outputFolder, "Clusters_per_peptide")
                    os.makedirs(folder, exist_ok=True)
    
                    num_clusters = int(self.num_clusters_input.text())
                    print(f"[cluster_data] Number of clusters (peptide): {num_clusters}")
    
                    chosen_colors = [
                        self.cluster_colors.get(cluster, colors[i % len(colors)])
                        for i, cluster in enumerate(range(1, num_clusters + 1))
                    ]
    
                    progress.setValue(40); QApplication.processEvents()
    
                    all_timepoints_df, state_figs = kmeans_and_plot_per_peptide(self, num_clusters, folder, chosen_colors, selected_states)
                    self.kmeans_figs_peptide = state_figs or []
                    self.clusters_html_paths = []
    
                    print(f"[cluster_data] K-means figs (per peptide) count: {len(self.kmeans_figs_peptide)}")
    
                    for i, fig in enumerate(self.kmeans_figs_peptide):
                        time_val = int(all_timepoints_df[i]['Time'].iloc[0])
                        html_path = os.path.join(folder, f'Clusters_per_pep_t{time_val}.html')
                        fig.write_html(html_path)
                        self.clusters_html_paths.append(html_path)
    
                    self.clusters_timepoints = [int(df['Time'].iloc[0]) for df in all_timepoints_df] if all_timepoints_df else []
                    print(f"[cluster_data] HTML paths per peptide: {self.clusters_html_paths}")
    
                    progress.setValue(60); QApplication.processEvents()
    
                # Hierarchical
                if self.hierarchical_checkbox.isChecked():
                    print("[cluster_data] -> Hierarchical per peptide selected")
                    progress.setValue(70); QApplication.processEvents()
    
                    folder = os.path.join(self.outputFolder, "Clusters_per_peptide")
                    os.makedirs(folder, exist_ok=True)
    
                    num_clusters = int(self.num_clusters_input.text())
                    self.hierarchical_figs_peptide = hierarchical_clustering(self, num_clusters, folder) or []
                    print(f"[cluster_data] Hierarchical figs (per peptide) count: {len(self.hierarchical_figs_peptide)}")
    
                    progress.setValue(80); QApplication.processEvents()
    
                # candidate to display (may be overwritten by AA)
                display_mode = "Clusters per peptide"
    
            # ----------------- PER AMINO ACID -----------------
            if per_amino_acid_checked:
                
                selected_states = [item.text() for item in self.states_list_clus.selectedItems()]

                print("[cluster_data] Running PER AMINO ACID clustering...")
                progress.setValue(10); QApplication.processEvents()
            
                # K-means
                if self.kmeans_checkbox.isChecked():
                    print("[cluster_data] -> K-means per amino acid selected")
                    progress.setValue(20); QApplication.processEvents()
            
                    folder = os.path.join(self.outputFolder, "Clusters_per_aa")
                    os.makedirs(folder, exist_ok=True)
            
                    num_clusters = int(self.num_clusters_input.text())
                    print(f"[cluster_data] Number of clusters (AA): {num_clusters}")
            
                    chosen_colors = [
                        self.cluster_colors.get(cluster, colors[i % len(colors)])
                        for i, cluster in enumerate(range(1, num_clusters + 1))
                    ]
            
                    progress.setValue(40); QApplication.processEvents()
            
                    all_timepoints_df_aa, state_figs_aa = kmeans_and_plot_per_aa(self, num_clusters, folder, chosen_colors, selected_states)
                    self.kmeans_figs_aa = state_figs_aa or []
                    self.clusters_html_paths_aa = []
            
                    for i, fig in enumerate(self.kmeans_figs_aa):
                        time_val = int(all_timepoints_df_aa[i]['Time'].iloc[0])
                        html_path = os.path.join(folder, f'Clusters_per_aa_t{time_val}.html')
                        fig.write_html(html_path)
                        self.clusters_html_paths_aa.append(html_path)
            
                    self.clusters_timepoints_aa = [int(df['Time'].iloc[0]) for df in all_timepoints_df_aa]
                    print(f"[cluster_data] K-means figs (per AA) count: {len(self.kmeans_figs_aa)}")

    
                    progress.setValue(60); QApplication.processEvents()
    
                # Hierarchical
             
                if self.hierarchical_checkbox.isChecked():
                    num_clusters = int(self.num_clusters_input.text())

                    print("[cluster_data] -> Hierarchical per amino acid selected")
                    progress.setValue(70); QApplication.processEvents()
    
                    folder = os.path.join(self.outputFolder, "Clusters_per_aa")
                    os.makedirs(folder, exist_ok=True)
    
                    self.hierarchical_figs_aa = hierarchical_clustering_aa(self, num_clusters, folder) or []
                                                                        
                    print(f"[cluster_data] Hierarchical figs (per amino acid) count: {len(self.hierarchical_figs_aa)}")
    
                    progress.setValue(80); QApplication.processEvents()
                    
                    
                
                        # AA takes display priority
                display_mode = "Clusters per amino acid"
            
            # ----------------- DISPLAY / SLIDER SETUP -----------------
            if display_mode:
                self.current_cluster_state = display_mode
                if display_mode == "Clusters per peptide":
                    kmeans_figs = getattr(self, "kmeans_figs_peptide", [])
                    hierarchical_figs = getattr(self, "hierarchical_figs_peptide", [])
                else:  # "Clusters per amino acid"
                    kmeans_figs = getattr(self, "kmeans_figs_aa", [])
                    hierarchical_figs = getattr(self, "hierarchical_figs_aa", [])
    
                max_len = max(len(kmeans_figs), len(hierarchical_figs))
                print(f"[cluster_data] Display priority -> showing: {display_mode}")
                print(f"[cluster_data] Counts -> KMeans: {len(kmeans_figs)}, Hierarchical: {len(hierarchical_figs)}, Slider max: {max_len}")
    
                self.slider_clusters.setMaximum(max_len - 1 if max_len > 0 else 0)
                self.slider_clusters.setValue(0)
    
                print("[cluster_data] Calling update_clusters_plot()...")
                self.update_clusters_plot()
            else:
                print("[cluster_data] No mode selected; nothing to display.")
    
            progress.setValue(100); QApplication.processEvents()
    
        except Exception as e:
            print(f"[cluster_data] ERROR during clustering: {e}")
    
        finally:
            progress.close()
            print("[cluster_data] Clustering process finished.\n")


     
class PlotViewWidget(QWidget):
    def __init__(self, num_plots=3, plot_width=300, plot_height=300):
        super(PlotViewWidget, self).__init__()
        self.layout = QVBoxLayout()
        
        # Create the frame that will hold the plots — acts as a container/background
        self.plot_frame = QFrame()
        self.plot_frame.setFrameShape(QFrame.Box)
        self.plot_frame.setFrameShadow(QFrame.Sunken)
        self.plot_frame.setStyleSheet("""
    background-color: #f9f9f9;
    border: 2px solid #a0a0a0;
    border-radius: 8px;
    padding: 5px;
""")

        
        # Layout inside the frame to hold plots vertically
        frame_layout = QVBoxLayout(self.plot_frame)
        frame_layout.setContentsMargins(2, 2, 2, 2)  # padding inside the frame
        frame_layout.setSpacing(2)

        

        self.web_views = [QWebEngineView() for _ in range(num_plots)]
        for web_view in self.web_views:
            web_view.setFixedSize(plot_width, plot_height)

            # Set the font for the QWebEngineView
            font = QFont("Arial", 9)  # Set the font family and size based on your preference
            web_view.setFont(font)

            html_content = """
                <html>
                <head>
                    <!-- Include any necessary CSS or JS libraries for your plots -->
                </head>
                <body>
                    <!-- Include the code to generate or display your plots here -->
                    <div>
                        <!-- Plot content goes here -->
                    </div>
                </body>
                </html>
            """
            web_view.setHtml(html_content)
            frame_layout.addWidget(web_view)


        self.layout.addWidget(self.plot_frame)

        

            
        
        spacing = 0
        self.layout.setSpacing(spacing)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(self.layout)
        self.selected_plots = []

    def add_plot(self, plot):
        # Add a plot to the list of selected plots
        self.selected_plots.append(plot)
        # Update the display with the new plot
        self.update_display()

    def clear_plots(self):
        # Clear the list of selected plots
        self.selected_plots = []
        # Update the display to clear all plots
        for web_view in self.web_views:
            web_view.setUrl(QUrl('about:blank'))
            
            
    def clear_all(self):
        for web_view in self.web_views:
            web_view.setHtml("<html><body></body></html>")

    def update_selected_plot(self, selected_plot, is_file_path=False):
        modifiers = QApplication.keyboardModifiers()
    
        if modifiers == Qt.ControlModifier:
            if selected_plot not in self.selected_plots:
                self.selected_plots.append(selected_plot)
        else:
            self.selected_plots = [selected_plot]
    
        for i, web_view in enumerate(self.web_views):
            if i < len(self.selected_plots):
                if not is_file_path:
                    # Convert Plotly figure to HTML using plotly.io.to_html
                    html_content = pio.to_html(self.selected_plots[i], full_html=False, include_plotlyjs='cdn')
                    web_view.setHtml(html_content)
                else:
                    # Handle other cases if needed
                    web_view.setUrl(QUrl('about:blank'))
            else:
                web_view.setUrl(QUrl('about:blank'))


    def update_saved_selected_plot(self, selected_plot):
        ##### if you want to display saved plotly/bokeh plots #####
        modifiers = QApplication.keyboardModifiers()

        if modifiers == Qt.ControlModifier:
            if selected_plot not in self.selected_plots:
                self.selected_plots.append(selected_plot)
        else:
            self.selected_plots = [selected_plot]

        for i, web_view in enumerate(self.web_views):
            if i < len(self.selected_plots):
                file_extension = os.path.splitext(self.selected_plots[i])[-1].lower()

                if file_extension == '.html':
                    web_view.setUrl(QUrl.fromLocalFile(self.selected_plots[i]))
                elif file_extension == '.json':
                    # Load Plotly JSON data and generate HTML
                    plot_data = go.Figure(go.Scatter())  # Replace with your actual Plotly figure data
                    plot_html = plot(plot_data, include_plotlyjs=False, output_type='div')
                    web_view.setHtml(plot_html)
                else:
                    web_view.setUrl(QUrl('about:blank'))
            else:
                # Clear the HTML widget if there are no selected plots
                web_view.setUrl(QUrl('about:blank'))

    def update_plot_by_index(self, index, plot):
        # Update the plot at the specified index
        if 0 <= index < len(self.web_views):
            web_view = self.web_views[index]
            html_content = pio.to_html(plot, full_html=False, include_plotlyjs='cdn')
            web_view.setHtml(html_content)
   
    def update_display(self):
        for i, web_view in enumerate(self.web_views):
            if i < len(self.selected_plots):
                # Update the display with the new plot
                html_content = pio.to_html(self.selected_plots[i], full_html=False, include_plotlyjs='cdn')
                web_view.setHtml(html_content)
            else:
                # Clear the HTML widget if there are no selected plots
                web_view.setUrl(QUrl('about:blank'))
    def get_plot(self, index):
           # Get the plot at the specified index
           if 0 <= index < len(self.selected_plots):
               return self.selected_plots[index]
           else:
               return None
    def plot_trajectory(self, traces, title=""):
        import plotly.graph_objs as go
        fig = go.Figure()
    
        for trace in traces:
            fig.add_trace(go.Scatter(
                x=trace['x'],
                y=trace['y'],
                mode='lines+markers',
                name=trace['name']
            ))
    
        fig.update_layout(
            title=title,
            xaxis_title="HDX Time (s)",
            yaxis_title="Normalized Uptake",
            template="plotly_white"
        )
    
        self.show_plot(fig)

                     
class CustomPlotViewWidget(QWidget):
    def __init__(self, num_plots, plot_width, plot_height):
        super().__init__()
        # Create the frame that will hold the plots — acts as a container/background
        self.plot_frame = QFrame()
        self.plot_frame.setFrameShape(QFrame.Box)
        self.plot_frame.setFrameShadow(QFrame.Sunken)
        self.plot_frame.setStyleSheet("""
            background-color: #f9f9f9;
            border: 2px solid #a0a0a0;
            border-radius: 8px;
            padding: 5px;
        """)

        # Layout inside the frame to hold plots vertically
        frame_layout = QVBoxLayout(self.plot_frame)
        frame_layout.setContentsMargins(2, 2, 2, 2)  # padding inside the frame
        frame_layout.setSpacing(2)

        self.webviews = [QWebEngineView() for _ in range(num_plots)]
        #layout = QVBoxLayout()

        for webview in self.webviews:
            frame_layout.addWidget(webview)
        
        # Outer layout of this widget contains just the frame
        outer_layout = QVBoxLayout()
        outer_layout.addWidget(self.plot_frame)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self.setLayout(outer_layout)
        self.setFixedSize(plot_width, plot_height)

        
        #self.setLayout(layout)
        self.setFixedSize(plot_width, plot_height)
        
        self.plot_paths = []
        
        
    def set_html_string(self, index, html_string):
        if 0 <= index < len(self.webviews):
            self.webviews[index].setHtml(html_string)
            

    def set_html_content(self, index, content, is_file=True):
         if 0 <= index < len(self.webviews):
             if is_file:
                 normalized_path = os.path.normpath(content)
                 url = QUrl.fromLocalFile(normalized_path)
                 self.webviews[index].setUrl(url)
             else:
                 self.webviews[index].setHtml(content)



    def add_plot_plotly(self, index, figure, name_suffix=""):
        """Save the Plotly figure and display it in the webview at index."""
        if 0 <= index < len(self.webviews):
            base_name = f'temp_plot_{name_suffix or index}.html'
            temp_plot_path = os.path.join(os.path.dirname(__file__), base_name)
            figure.write_html(temp_plot_path)
            self.webviews[index].load(QUrl.fromLocalFile(temp_plot_path))

    
            # # Load the HTML into the webview
            # self.set_html_content(index, temp_plot_path)
    def add_plot(self, index, figure):
         # Ensure the index is within the range of available plots
         if 0 <= index < len(self.webviews):
             # Save the Matplotlib plot to a temporary file
             temp_plot_path = os.path.join(os.path.dirname(__file__), f'temp_plot_{index}.png')
             figure.savefig(temp_plot_path, bbox_inches='tight')
             
             # Set the HTML content to display the saved plot
             self.set_html_content(index, temp_plot_path)
    def clear(self):
        for webview in self.webviews:
            webview.setHtml("")



class ProgressHelper:
    def __init__(self, parent, total, title="Generating...", cancel_text="Abort"):
        self.dialog = QProgressDialog(parent)
        self.dialog.setWindowTitle("")
        self.dialog.setLabelText("Preparing...")
        self.dialog.setCancelButtonText(cancel_text)
        self.dialog.setMinimum(0)
        self.dialog.setMaximum(total)
        self.dialog.setWindowModality(Qt.WindowModal)
        self.dialog.setAutoClose(True)
        self.dialog.setAutoReset(True)
        self.dialog.resize(400, 100)
        self.dialog.setStyleSheet("""
            QProgressDialog {
                background-color: #f0f0f0;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                font-size: 13px;
                color: #333333;
            }
            QFrame {
                background-color: #f0f0f0;
            }
            QLabel {
                color: #333333;
                background: transparent;
            }
            QProgressBar {
                border: 1px solid #bbb;
                border-radius: 5px;
                background: white;
                height: 20px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #2196f3;
                width: 20px;
            }
            QPushButton {
                background-color: #f44336;
                color: white;
                border-radius: 6px;
                padding: 5px 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e53935;
            }
        """)
        self.dialog.show()
        self.start_time = time.time()

    def update(self, index, total, message="Processing"):
        elapsed = time.time() - self.start_time
        elapsed_formatted = time.strftime("%H:%M:%S", time.gmtime(elapsed))
        self.dialog.setLabelText(f"{message} {index} of {total}... Elapsed: {elapsed_formatted}")
        self.dialog.setValue(index)

    def was_canceled(self):
        return self.dialog.wasCanceled()

    def close(self):
        self.dialog.setValue(self.dialog.maximum())

if __name__ == "__main__":
    
    app = QApplication(sys.argv)
    
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(resource_path("robot.ico")))

   
    app.setStyleSheet("""
        * {
            color: #333333;  /* dark grey text */
        }
    """)
    window = ScatterPlotApp()
    window.show()
    sys.exit(app.exec_())





