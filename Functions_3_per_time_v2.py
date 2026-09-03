# Standard library
import os
import sys
import re
import csv
import glob
import traceback



# Scientific / data analysis
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment

# Plotting
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff

# Machine learning / clustering
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

# PyQt5
from PyQt5.QtGui import QColor, QImage, QPixmap, QIcon
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QPushButton,
    QVBoxLayout, QWidget, QListView, QListWidget, QListWidgetItem, QLabel,
    QHBoxLayout, QSizePolicy, QTabWidget, QAction, QMenu, QAbstractItemView,
    QGridLayout, QSplitter, QFrame, QStackedWidget, QLineEdit, QCheckBox, QColorDialog
)
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import QMessageBox




def remove_skipped_peptides(df, skip_list=None):
    if not skip_list:  # If skip_list is empty or None, just return original df
        return df
    mask = pd.Series([True] * len(df))
    for start, end in skip_list:
        mask &= ~((df['Start'] == start) & (df['End'] == end))
    return df[mask]


def get_peptides_to_remove(self):
    text = self.peptide_remove_input.text()
    if text.strip():
        # Expecting something like "15-24;30-38"
        return [s.strip() for s in text.split(';') if s.strip()]
    else:
        return []

def process_clusters_data_per_pep(self, selected_states, Clusters_per_pep_folder):

    unique_peptides = self.State_data['Sequence'].unique()
    time_points = sorted(self.State_data['Exposure'].unique())

    PeptideList = self.State_data.drop_duplicates('Sequence', keep='first')
    Clusters = pd.DataFrame(PeptideList, columns=['Sequence', 'Start', 'End', 'MaxUptake'])
    Clusters["StartEnd"] = PeptideList["Start"].astype(str) + "-" + PeptideList["End"].astype(str)

    # --- 1. Manual removal ---
    manual_remove_list = self.get_peptides_to_remove()  # list of "start-end" strings
    if manual_remove_list:
        before_count = len(Clusters)
        Clusters = Clusters[~Clusters["StartEnd"].isin(manual_remove_list)]
        after_count = len(Clusters)
        print(f"Manually removed {before_count - after_count} peptides based on input: {manual_remove_list}")
    else:
        print("No manual peptides to remove.")

    # Now process only peptides that remain after manual removal
    peptides_in_clusters = set(Clusters['Sequence'])

    # For each state, get its available time points
    time_points_per_state = [
        set(self.State_data.loc[self.State_data['State'] == state, 'Exposure'].unique())
        for state in selected_states
    ]

    # Compute intersection of time points across all selected states
    common_time_points = sorted(set.intersection(*time_points_per_state))

    print(f"Using common time points across all states: {common_time_points}")

    SumUptake = []
    TimeUptake = []
    peptides_to_remove = []  # Peptides to remove due to missing data during processing

    # --- 2. Process peptides ---
    for pep in unique_peptides:
        # Skip peptides removed manually
        if pep not in peptides_in_clusters:
            continue

        SumY = []
        TimeY = []
        remove_peptide_due_to_missing = False

        for state in selected_states:
            max_uptake_series = self.State_data.loc[
                (self.State_data['Sequence'] == pep) & (self.State_data['State'] == state), 'MaxUptake'
            ]
            if max_uptake_series.empty:
                remove_peptide_due_to_missing = True
                break
            max_uptake = max_uptake_series.iloc[0]

            uptake_norm_time = []

            for t in common_time_points:
                df_sub = self.State_data[
                    (self.State_data['Sequence'] == pep) &
                    (self.State_data['State'] == state) &
                    (self.State_data['Exposure'] == t)
                ]

                if df_sub.empty:
                    remove_peptide_due_to_missing = True
                    break  # no point continuing for this state

                uptake = df_sub['Uptake'].values[0]
                # norm_uptake = uptake / max_uptake  # commented out as in your original code
                norm_uptake = uptake 

                uptake_norm_time.append(norm_uptake)

            if remove_peptide_due_to_missing:
                break

            sum_uptake_state = sum(uptake_norm_time) / len(common_time_points)
            SumY.append(sum_uptake_state)
            TimeY.extend(uptake_norm_time)

        if remove_peptide_due_to_missing:
            peptides_to_remove.append(pep)
        else:
            if len(SumY) == len(selected_states):
                SumUptake.append(SumY)
                TimeUptake.append(TimeY)
            else:
                print(f"Length mismatch for peptide '{pep}': Expected {len(selected_states)} but got {len(SumY)}.")

    # --- 3. Remove peptides with missing data ---
    before_missing_removal = len(Clusters)
    Clusters = Clusters[~Clusters['Sequence'].isin(peptides_to_remove)]
    after_missing_removal = len(Clusters)
    print(f"Removed {before_missing_removal - after_missing_removal} peptides due to missing data during processing.")

    # --- 4. Add calculated columns here (SumUptake, TimeUptake, etc.) ---
    # Map selected states to column names for SumUptake
    sum_columns = {state: f'Sum uptake {state}' for state in selected_states}

    if len(SumUptake) == len(Clusters):
        for i, state in enumerate(selected_states):
            col_name = sum_columns[state]
            Clusters[col_name] = [uptake[i] for uptake in SumUptake]
    else:
        print(f"Warning: SumUptake length {len(SumUptake)} does not match Clusters length {len(Clusters)}")

    # Add normalized per-time-point columns
    timepoint_columns = []
    for state in selected_states:
        for t in common_time_points:
            timepoint_columns.append(f'Norm {state} t{t}')

    uptake_df = pd.DataFrame(TimeUptake, columns=timepoint_columns)
    Clusters = pd.concat([Clusters.reset_index(drop=True), uptake_df], axis=1)

    # Additional calculations for noneq_Apo and noneq_Eq if 3 states present
    if len(selected_states) >= 3:
        apo_state, eq_state, non_eq_state = selected_states[:3]
        apo_sum_col = sum_columns[apo_state]
        eq_sum_col = sum_columns[eq_state]
        noneq_sum_col = sum_columns[non_eq_state]

        if all(col in Clusters.columns for col in [apo_sum_col, eq_sum_col, noneq_sum_col]):
            Clusters['noneq_Apo'] = Clusters[noneq_sum_col] - Clusters[apo_sum_col]
            Clusters['noneq_Eq'] = Clusters[noneq_sum_col] - Clusters[eq_sum_col]

            Clusters['Norm_noneq_Apo'] = Clusters['noneq_Apo'] / Clusters['noneq_Apo'].abs().max()
            Clusters['Norm_noneq_Eq'] = Clusters['noneq_Eq'] / Clusters['noneq_Eq'].abs().max()

            # Store normalized summary using fake timepoint 1000000 for easy retrieval later
            Clusters['Norm_noneq_Apo_t1000000'] = Clusters['Norm_noneq_Apo']
            Clusters['Norm_noneq_Eq_t1000000'] = Clusters['Norm_noneq_Eq']

        for t in common_time_points:
            col_apo = f'Norm {apo_state} t{t}'
            col_eq = f'Norm {eq_state} t{t}'
            col_noneq = f'Norm {non_eq_state} t{t}'

            if all(c in Clusters.columns for c in [col_apo, col_eq, col_noneq]):
                Clusters[f'noneq_Apo_t{t}'] = Clusters[col_noneq] - Clusters[col_apo]
                Clusters[f'noneq_Eq_t{t}'] = Clusters[col_noneq] - Clusters[col_eq]

        for t in common_time_points:
            diff_apo_col = f'noneq_Apo_t{t}'
            diff_eq_col = f'noneq_Eq_t{t}'

            if diff_apo_col in Clusters.columns:
                max_val = Clusters[diff_apo_col].abs().max()
                if max_val != 0:
                    Clusters[f'Norm_noneq_Apo_t{t}'] = Clusters[diff_apo_col] / max_val

            if diff_eq_col in Clusters.columns:
                max_val = Clusters[diff_eq_col].abs().max()
                if max_val != 0:
                    Clusters[f'Norm_noneq_Eq_t{t}'] = Clusters[diff_eq_col] / max_val

    # --- 5. Save final Clusters CSV ---
    Clusters.to_csv(os.path.join(Clusters_per_pep_folder, 'Clusters_per_pep.csv'), index=False)
    self.clusters_per_pep_path = os.path.join(Clusters_per_pep_folder, 'Clusters_per_pep.csv')

    return Clusters




def generate_elbow_plots(Clusters, output_folder, max_clusters=20, random_state=101):
    OMP_NUM_THREADS=3

    wcss = []
    ClusterData = Clusters[['Norm_noneq_Apo', 'Norm_noneq_Eq']].dropna()

    # Perform clustering
    for i in range(1, max_clusters + 1):
        kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=1000, n_init=10, random_state=random_state)
        kmeans.fit(ClusterData)
        wcss.append(kmeans.inertia_)

   
    # Plotly elbow plot
    fig = go.Figure()

    # Line
    fig.add_trace(go.Scatter(
        x=list(range(1, max_clusters + 1)),
        y=wcss,
        mode='lines',
        name='WCSS',
        line=dict(color='black', width=2)
    ))

    # Points
    fig.add_trace(go.Scatter(
        x=list(range(1, max_clusters + 1)),
        y=wcss,
        mode='markers',
        name='WCSS Points',
        marker=dict(color='cadetblue', size=8, line=dict(color='black', width=0.5)),
        opacity=0.9
    ))

    # Final layout with consistent style
    fig.update_layout(
        title=dict(text="The elbow method for optimal k", font=dict(size=12)),
        xaxis_title="Number of clusters",
        yaxis_title="WCSS",
        xaxis=dict(
            showgrid=True, gridcolor='lightgrey', showline=True,
            linecolor='black', linewidth=1, mirror=True,
            title_font=dict(size=12), tickfont=dict(size=10)
        ),
        yaxis=dict(
            showgrid=True, gridcolor='lightgrey', showline=True,
            linecolor='black', linewidth=1, mirror=True,
            title_standoff=15, title_font=dict(size=12), tickfont=dict(size=10)
        ),
        margin=dict(l=1, r=1, b=1, t=20),
        font=dict(size=12, color='black'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        width=450,
        height=390,
        showlegend=False
    )

    fig.update_xaxes(showline=True, linecolor='black', linewidth=2, mirror=True)
    fig.update_yaxes(showline=True, linecolor='black', linewidth=2, mirror=True)

    plotly_html_file = os.path.join(output_folder, '_elbow_plotly.html')
    fig.write_html(plotly_html_file)

    return plotly_html_file



def plot_s_analysis(Clusters, Clusters_per_pep_folder, max_clusters=9, random_state=10):
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, silhouette_samples
    import os
    OMP_NUM_THREADS=3
    ClusterData = Clusters[['Norm_noneq_Apo', 'Norm_noneq_Eq']].dropna()
    range_n_clusters = list(range(3, max_clusters + 1))
    Silhouette_avg = []

    # Create Plotly subplots: 2 columns, len(range_n_clusters) rows
    fig = make_subplots(
        rows=len(range_n_clusters),
        cols=2,
        subplot_titles=[
            f"n_clusters={n}: silhouette plot" if i % 2 == 0 else f"n_clusters={n}: clustered data"
            for n in range_n_clusters for i in range(2)
        ],
        horizontal_spacing=0.09,
        vertical_spacing=0.03
            )
    for annotation in fig['layout']['annotations']:
        annotation['font'] = dict(size=10)

    for idx, n_clusters in enumerate(range_n_clusters):
        row = idx + 1

        clusterer = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        cluster_labels = clusterer.fit_predict(ClusterData)

        silhouette_avg = silhouette_score(ClusterData, cluster_labels)
        Silhouette_avg.append(silhouette_avg)

        sample_silhouette_values = silhouette_samples(ClusterData, cluster_labels)

        # Silhouette bar plot
        y_vals = []
        sil_vals = []
        colors = []
        y_lower = 10
        cmap = px.colors.sequential.Cividis

        for j in range(n_clusters):
            ith_vals = sample_silhouette_values[cluster_labels == j]
            ith_vals.sort()
            size_cluster_i = ith_vals.shape[0]
            y_upper = y_lower + size_cluster_i

            y_vals.extend(list(range(y_lower, y_upper)))
            sil_vals.extend(ith_vals)
            colors.extend([cmap[int(j / n_clusters * (len(cmap)-1))]] * size_cluster_i)

            y_lower = y_upper + 10

        sil_trace = go.Bar(
            x=sil_vals,
            y=y_vals,
            orientation='h',
            marker=dict(color=colors),
            showlegend=False,
        )
        avg_line = go.Scatter(
            x=[silhouette_avg, silhouette_avg],
            y=[0, y_lower],
            mode='lines',
            line=dict(color='black', dash='dash'),
            showlegend=False
        )

        fig.add_trace(sil_trace, row=row, col=1)
        fig.add_trace(avg_line, row=row, col=1)

        # Cluster scatter plot
        cluster_colors = [
            cmap[int(lbl / n_clusters * (len(cmap)-1))] for lbl in cluster_labels
        ]

        scatter_points = go.Scatter(
            x=ClusterData.iloc[:, 0],
            y=ClusterData.iloc[:, 1],
            mode='markers',
            marker=dict(color=cluster_colors, size=10, line=dict(color='black', width=0.5)),
            showlegend=False
        )

        scatter_centers = go.Scatter(
            x=clusterer.cluster_centers_[:, 0],
            y=clusterer.cluster_centers_[:, 1],
            mode='markers+text',
            marker=dict(color='white', size=14, line=dict(color='black', width=1)),
            text=[str(j) for j in range(n_clusters)],
            textposition='middle center',
            showlegend=False
        )

        fig.add_trace(scatter_points, row=row, col=2)
        fig.add_trace(scatter_centers, row=row, col=2)

    # Layout styling
    fig.update_layout(
        height=400 * len(range_n_clusters),
        width=950,
        title=dict(
            text="Silhouette analysis for KMeans clustering on sample data",
            font=dict(size=10),
            x=0.5
        ),
        font=dict(size=10, color='black'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=20, r=20, t=40, b=20)
    )

    for i in range(1, len(range_n_clusters) + 1):
        fig.update_xaxes(title_text="Silhouette coefficient", row=i, col=1,
                         linecolor='black', mirror=True, showgrid=True, gridcolor='lightgrey')
        fig.update_yaxes(title_text="Samples", row=i, col=1,
                         linecolor='black', mirror=True, showgrid=True, gridcolor='lightgrey')
        fig.update_xaxes(title_text="Feature 1", row=i, col=2,
                         linecolor='black', mirror=True, showgrid=True, gridcolor='lightgrey')
        fig.update_yaxes(title_text="Feature 2", row=i, col=2,
                         linecolor='black', mirror=True, showgrid=True, gridcolor='lightgrey')

    plotly_Sil_file = os.path.join(Clusters_per_pep_folder, 'Silhouette_analysis_plotly.html')
    fig.write_html(plotly_Sil_file)

    return fig, Silhouette_avg, range_n_clusters, plotly_Sil_file, random_state, max_clusters



def plot_silhouette(ClusterData, range_n_clusters, silhouette_avg_list, Clusters_per_pep_folder, random_state):
    OMP_NUM_THREADS=3
    # Plotly Silhouette plot
    fig = go.Figure()

    # Add connecting line for all points
    fig.add_trace(go.Scatter(
        x=range_n_clusters,
        y=silhouette_avg_list,
        mode='lines+markers',
        line=dict(color='black', width=2),
        marker=dict(color='cadetblue', size=8, line=dict(color='black', width=0.5)),
        name='Silhouette score'
    ))

    # Style the layout
    fig.update_layout(
        title=dict(text='The Silhouette method for optimal k', font=dict(size=12)),
        xaxis_title='Number of clusters',
        yaxis_title='Average Silhouette score',
        xaxis=dict(
            showgrid=True, gridcolor='lightgrey', showline=True,
            linecolor='black', linewidth=2, mirror=True,
            title_font=dict(size=12), tickfont=dict(size=10)
        ),
        yaxis=dict(
            showgrid=True, gridcolor='lightgrey', showline=True,
            linecolor='black', linewidth=2, mirror=True,
            title_font=dict(size=12), tickfont=dict(size=10)
        ),
        margin=dict(l=1, r=1, b=1, t=20),
        font=dict(size=12, color='black'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        width=450,
        height=390,
        showlegend=False,
    )

    plotly_Sil_file = os.path.join(Clusters_per_pep_folder, 'Sil_plotly.html')
    fig.write_html(plotly_Sil_file)

    return plotly_Sil_file



def kmeans_and_plot_per_peptide(self, num_clusters_input, Clusters_per_pep_folder, colors, selected_states):

    try:
        import os
        os.environ["OMP_NUM_THREADS"] = "1"  # Must be set before sklearn import
       
    except Exception as e:
        with open("error_log.txt", "w") as f:
            f.write(traceback.format_exc())
        raise
    
    state_x, state_y = selected_states[0], selected_states[1]

    
    
    input_file = os.path.join(self.outputFolder, "Clusters_per_peptide", 'Clusters_per_pep.csv')
    clusters_df = pd.read_csv(input_file)

    timepoint_cols = sorted([
        col for col in clusters_df.columns
        if re.match(r'Norm_noneq_Apo_t\d+\.?\d*', col)
    ])
    eq_cols = [col.replace("Apo", "Eq") for col in timepoint_cols]
    timepoints = [float(re.search(r't(\d+\.?\d*)', col).group(1)) for col in timepoint_cols]
    sorted_pairs = sorted(zip(timepoints, timepoint_cols, eq_cols), key=lambda x: x[0])

    all_timepoints_df = []
    prev_centers = None
    state_plots = []
    for t, col_apo, col_eq in sorted_pairs:
        df_tp = clusters_df[[col_apo, col_eq]].copy()
        df_tp = df_tp.rename(columns={col_apo: "Norm_noneq_Apo", col_eq: "Norm_noneq_Eq"})

        clustering_data = df_tp[["Norm_noneq_Apo", "Norm_noneq_Eq"]].copy()
        kmeans = KMeans(n_clusters=num_clusters_input, random_state=10)
        clusters = kmeans.fit_predict(clustering_data)
        current_centers = kmeans.cluster_centers_

        
        if prev_centers is None:
            aligned_labels = clusters
            cluster_color_map = {i: i for i in range(num_clusters_input)}
            prev_centers = current_centers.copy()
        else:
            cost_matrix = np.linalg.norm(prev_centers[:, np.newaxis] - current_centers[np.newaxis, :], axis=2)
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
            cluster_color_map = {col_ind[i]: row_ind[i] for i in range(len(row_ind))}
            aligned_labels = np.array([cluster_color_map[label] for label in clusters])
        
            # Reorder current_centers to match previous time point cluster indices
            aligned_centers = np.zeros_like(current_centers)
            for new_idx, old_idx in cluster_color_map.items():
                aligned_centers[old_idx] = current_centers[new_idx]
            prev_centers = aligned_centers.copy()
        
        
               

        df_tp['cluster'] = aligned_labels
        df_tp['cen_x'] = df_tp['cluster'].map({i: prev_centers[i][0] for i in range(num_clusters_input)})
        df_tp['cen_y'] = df_tp['cluster'].map({i: prev_centers[i][1] for i in range(num_clusters_input)})

        df_tp['Clusters_names'] = df_tp['cluster'].astype(str)

        if 'Start' in clusters_df.columns and 'End' in clusters_df.columns:
            df_tp['Start'] = clusters_df['Start']
            df_tp['End'] = clusters_df['End']
            df_tp['StartEnd'] = df_tp['Start'].astype(str) + '-' + df_tp['End'].astype(str)
        else:
            df_tp['StartEnd'] = df_tp.index.astype(str)

        if 'MaxUptake' in clusters_df.columns:
            df_tp['MaxUptake'] = clusters_df['MaxUptake']

        df_tp['Time'] = t
        all_timepoints_df.append(df_tp.copy())

        # ---------- Matplotlib Plot ----------
        # ---------- Styled Matplotlib Plot ----------
        plt.figure(figsize=(15, 15))
        plt.rc('font', size=30)
        plt.rc('lines', linewidth=2)
        
        labels = df_tp['cluster'].astype(int)
        labels_array = labels.to_numpy()
        colors_array = np.asarray(colors)
        
        # Scatter all clusters in one call
        plt.scatter(df_tp['Norm_noneq_Apo'], df_tp['Norm_noneq_Eq'],
                    c=colors_array[labels_array], edgecolors='grey',
                    s=450, alpha=0.35)
        
        # Draw subtle grey lines to cluster centroids
        for idx, row in df_tp.iterrows():
            plt.plot([row['Norm_noneq_Apo'], row['cen_x']],
                     [row['Norm_noneq_Eq'], row['cen_y']],
                     c='grey', alpha=0.1, linewidth=1)
        
        # Recalculate true centroids from aligned labels
        current_centers = np.array([
            df_tp[df_tp['cluster'] == i][['Norm_noneq_Apo', 'Norm_noneq_Eq']].mean().values
            for i in range(num_clusters_input)
        ])
        # Map timepoint label
        label_time = "summary" if int(t) == 1000000 else str(int(t))
        # Annotate cluster centers at actual means
        for i in range(num_clusters_input):
            x, y = current_centers[i]
            plt.annotate(str(i), xy=(x, y), family='sans-serif',
                         bbox=dict(boxstyle="circle", pad=0.01, facecolor='white', alpha=0.5),
                         horizontalalignment='center', verticalalignment='center',
                         size=35, weight='bold', color='slategrey')

        
        # Axis lines and limits
        plt.axhline(0, color='grey', alpha=0.07)
        plt.axvline(0, color='grey', alpha=0.07)
        plt.xlim(-1.1, 1.1)
        plt.ylim(-1.1, 1.1)
        
        # Labels and title
        plt.xlabel(f'Difference from  {state_x}', fontsize=28)
        plt.ylabel(f'Difference from  {state_y}', fontsize=28)
        plt.title(f"K-means Clustering (t = {label_time})", fontsize=28)
        
        # Save figure
        out_img = os.path.join(self.outputFolder, "Clusters_per_peptide", f'Kmeans_t{label_time}.png')
        plt.savefig(out_img, bbox_inches='tight')
        plt.close()


        label_time = f"{int(t)} " if t != 1000000 else "summary"

        fig = px.scatter(df_tp,
                         x="Norm_noneq_Apo",
                         y="Norm_noneq_Eq",
                         color="Clusters_names",
                         text="StartEnd",
                         size_max=18,
                         range_x=[-1.2, 1.2],
                         range_y=[-1.2, 1.2],
                         opacity=0.5,
                         width=800,
                         height=700,
                         color_discrete_map={str(i): colors[i % len(colors)] for i in range(num_clusters_input)},
                         labels={"Clusters_names": "Clusters"})

        fig.update_traces(marker_size=20,
                          marker_line_color='grey',
                          marker_line_width=0.7,
                          textfont_size=9)

        def improve_text_position(x):
            positions = ['top left', 'bottom center', 'top right', 'middle left', 'top center', 'bottom left',
                         'middle center', 'bottom right', 'middle right']
            return [positions[i % len(positions)] for i in range(len(x))]

        fig.update_traces(textposition=improve_text_position(df_tp['Norm_noneq_Apo']))

        fig.update_layout(
            xaxis_title=f'Difference from {state_x} ({label_time})',
            yaxis_title=f'Difference from {state_y} ({label_time})',
            font=dict(size=12, color='black'),
            plot_bgcolor="white",
            title=dict(
                text=f"<b>k-means Clustering of Peptides</b> – {label_time}",
                font=dict(size=12),
                x=0.0,
                xanchor='left'
            ),
            margin=dict(l=1, r=1, t=20, b=1),
            legend_title_text='Cluster'
        )

        fig.update_xaxes(showline=True, linewidth=2, linecolor='black', mirror=True,
                         gridcolor='rgba(128,128,128,0.1)', zeroline=True, zerolinecolor='rgba(128,128,128,0.1)')
        fig.update_yaxes(showline=True, linewidth=2, linecolor='black', mirror=True,
                         gridcolor='rgba(128,128,128,0.1)', zeroline=True, zerolinecolor='rgba(128,128,128,0.1)')

        html_out = os.path.join(self.outputFolder, "Clusters_per_peptide", f'Clusters_per_pep_t{int(t)}.html')
        fig.write_html(html_out)
        state_plots.append(fig)
        
        
        # Store the path or content in the dict
        self.kmeans_cluster_plots["Clusters per peptide"].append(fig)

    
    print("✅ All per-timepoint plots saved.")

    cluster_matrix = pd.DataFrame()
    
    for df_tp in all_timepoints_df:
        t = int(df_tp['Time'].iloc[0])
        
        # Cluster column
        col_cluster = f'Clusters_{t}'
        cluster_matrix[col_cluster] = df_tp['cluster'].values
        
        # X/Y coordinate columns
        col_x = f'Norm_{state_x}_{t}'
        col_y = f'Norm_{state_y}_{t}'
        cluster_matrix[col_x] = df_tp['Norm_noneq_Apo'].values
        cluster_matrix[col_y] = df_tp['Norm_noneq_Eq'].values
    
    # Add identifiers and metadata
    cluster_matrix['StartEnd'] = all_timepoints_df[0]['StartEnd'].values
    if 'Start' in all_timepoints_df[0].columns and 'End' in all_timepoints_df[0].columns:
        cluster_matrix['Start'] = all_timepoints_df[0]['Start'].values
        cluster_matrix['End'] = all_timepoints_df[0]['End'].values
    
    if 'MaxUptake' in all_timepoints_df[0].columns:
        cluster_matrix['MaxUptake'] = all_timepoints_df[0]['MaxUptake'].values
    
    # Reorder columns: metadata first, then clusters/x/y
    cols = (
        ['StartEnd'] +
        (['Start', 'End'] if 'Start' in cluster_matrix.columns else []) +
        (['MaxUptake'] if 'MaxUptake' in cluster_matrix.columns else []) +
        [col for col in cluster_matrix.columns if col.startswith('Clusters_')] +
        [col for col in cluster_matrix.columns if col.startswith('Norm_')]
    )
    cluster_matrix = cluster_matrix[cols]
    
    # Save to CSV
    cluster_summary_path = os.path.join(
        self.outputFolder, "Clusters_per_peptide", 'Clusters_per_peptide_all_timepoints.csv'
    )
    cluster_matrix.to_csv(cluster_summary_path, index=False)
    print(f"✅ Clustering summary across timepoints with coordinates saved: {cluster_summary_path}")

    #self.populate_timepoints()
    
    self.clusters_timepoints = [int(t) for t, _, _ in sorted_pairs]
    self.clusters_html_paths = [
        os.path.join(self.outputFolder, "Clusters_per_peptide", f'Clusters_per_pep_t{int(t)}.html')
        for t in self.clusters_timepoints
    ]
       
    self.slider_clusters.setMaximum(len(self.clusters_html_paths) - 1)
    self.slider_clusters.setValue(0)
    return all_timepoints_df, state_plots
    if self.clusters_html_paths:
        with open(self.clusters_html_paths[0], 'r') as f:
            html_content = f.read()
        # Return whatever your caller expects — maybe html_content here, or both dataframes and plots as tuple
        return all_timepoints_df, state_plots, html_content
    else:
        return all_timepoints_df, state_plots, "<p>No cluster plots generated</p>"


def hierarchical_clustering(self, num_clusters_input, Clusters_per_pep_folder):
    

    # Load data
    clusters_df = pd.read_csv(
        os.path.join(self.outputFolder, "Clusters_per_peptide", 'Clusters_per_pep.csv')
    )

    # Identify per-timepoint columns
    timepoint_cols = sorted([
        col for col in clusters_df.columns
        if re.match(r'Norm_noneq_Apo_t\d+\.?\d*', col)
    ])
    eq_cols = [col.replace("Apo", "Eq") for col in timepoint_cols]
    timepoints = [float(re.search(r't(\d+\.?\d*)', col).group(1)) for col in timepoint_cols]
    sorted_pairs = sorted(zip(timepoints, timepoint_cols, eq_cols), key=lambda x: x[0])

    # Store paths for GUI
    self.hierarchical_figs_peptide = []
    self.hierarchical_timepoints = []
    #self.hierarchical_html_paths = []
    #self.hierarchical_cluster_plots = {"Clusters per peptide": []}

    state_plots = []
    for t, col_apo, col_eq in sorted_pairs:
        df_tp = clusters_df[[col_apo, col_eq]].copy()
        df_tp = df_tp.rename(columns={col_apo: "Norm_noneq_Apo", col_eq: "Norm_noneq_Eq"})
        df_tp = df_tp.dropna()

        if df_tp.empty:
            continue

        # Optional: kmeans to generate clusters (similar to AA function)
        ClusterData = df_tp[["Norm_noneq_Apo", "Norm_noneq_Eq"]].copy()
        kmeans = KMeans(n_clusters=num_clusters_input, random_state=0)
        ClusterData['cluster1'] = kmeans.fit_predict(ClusterData)

        x_all = ClusterData[['Norm_noneq_Apo', 'Norm_noneq_Eq']].to_numpy()

        # Hierarchical clustering on all points
        linkage_all = linkage(x_all, method='ward', metric='euclidean')
        hierarchical_labels = fcluster(linkage_all, t=num_clusters_input, criterion='maxclust')

        # Pick one medoid per hierarchical cluster
        truncated_rep_indices = []
        truncated_cluster_counts = {}

        for hcid in np.unique(hierarchical_labels):
            cluster_members_idx = np.where(hierarchical_labels == hcid)[0]
            cluster_points = x_all[cluster_members_idx]
            truncated_cluster_counts[hcid] = cluster_points.shape[0]

            centroid = cluster_points.mean(axis=0)
            distances = np.linalg.norm(cluster_points - centroid, axis=1)
            medoid_idx_within = cluster_members_idx[np.argmin(distances)]
            truncated_rep_indices.append(medoid_idx_within)

        # Data points of medoids after truncation
        x_truncated_final = x_all[truncated_rep_indices]

        # Linkage on truncated representatives for dendrogram plotting
        linkage_final = linkage(x_truncated_final, method='ward', metric='euclidean')

        # Labels for truncated clusters with counts
        labels_truncated = [
            f"Cluster {hcid} ({truncated_cluster_counts[hcid]})"
            for hcid in np.unique(hierarchical_labels)
        ]

        # Create dendrogram on truncated medoids
        fig = ff.create_dendrogram(
            x_truncated_final,
            orientation='bottom',
            labels=labels_truncated,
            linkagefun=lambda _: linkage_final
        )

        for trace in fig.data:
            trace.line.width = 5

        label_time = f"{int(t)} " if t != 1000000 else "summary"
        fig.update_layout(
            title=dict(
                text=f"Hierarchical Clustering of Peptides – {label_time}",
                font=dict(size=12),
                x=0.0,
                xanchor='left'
            ),
            width=550,
            height=500,
            margin=dict(l=1, r=1, b=1, t=20),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='black'),
            xaxis=dict(
                title='Cluster',
                showgrid=True, gridcolor='lightgrey', showline=True,
                linecolor='black', linewidth=2, mirror=True,
                title_font=dict(size=12), tickfont=dict(size=10)
            ),
            yaxis=dict(
                title='Distance',
                showgrid=True, gridcolor='lightgrey', showline=True,
                linecolor='black', linewidth=2, mirror=True,
                title_standoff=15, title_font=dict(size=12), tickfont=dict(size=10)
            ),
        )

        # Save HTML file
        hierarchical_plot_html = os.path.join(self.outputFolder, "Clusters_per_peptide", f'Hierarchical_t{int(t)}.html')
        fig.write_html(hierarchical_plot_html)
        state_plots.append(fig)
        self.hierarchical_timepoints.append(int(t))
        #self.hierarchical_html_paths.append(hierarchical_plot_html)
       # self.hierarchical_cluster_plots["Clusters per peptide"].append(hierarchical_plot_html)
    self.hierarchical_figs_peptide = state_plots
    # Initialize slider if in GUI
    if hasattr(self, 'slider_hierarchical'):
        self.slider_hierarchical.setMaximum(len(self.hierarchical_figs_peptide) - 1)
        self.slider_hierarchical.setValue(0)

    return state_plots



def process_clusters_data_per_aa(self, selected_states, Clusters_per_aa_folder):
   


    unique_peptides = self.State_data['Sequence'].unique()
    time_points = sorted(self.State_data['Exposure'].unique())

    PeptideList = self.State_data.drop_duplicates('Sequence', keep='first')
    Clusters = pd.DataFrame(PeptideList, columns=['Sequence', 'Start', 'End', 'MaxUptake'])
    Clusters["StartEnd"] = PeptideList["Start"].astype(str) + "-" + PeptideList["End"].astype(str)

    # --- 1. Manual removal ---
    manual_remove_list = self.get_peptides_to_remove()  # list of "start-end" strings
    if manual_remove_list:
        before_count = len(Clusters)
        Clusters = Clusters[~Clusters["StartEnd"].isin(manual_remove_list)]
        after_count = len(Clusters)
        print(f"Manually removed {before_count - after_count} peptides based on input: {manual_remove_list}")
    else:
        print("No manual peptides to remove.")

    # Now process only peptides that remain after manual removal
    peptides_in_clusters = set(Clusters['Sequence'])

    # For each state, get its available time points
    time_points_per_state = [
        set(self.State_data.loc[self.State_data['State'] == state, 'Exposure'].unique())
        for state in selected_states
    ]

    # Compute intersection of time points across all selected states
    common_time_points = sorted(set.intersection(*time_points_per_state))

    print(f"Using common time points across all states: {common_time_points}")

    SumUptake = []
    TimeUptake = []
    peptides_to_remove = []  # Peptides to remove due to missing data during processing

    # --- 2. Process peptides ---
    for pep in unique_peptides:
        # Skip peptides removed manually
        if pep not in peptides_in_clusters:
            continue

        SumY = []
        TimeY = []
        remove_peptide_due_to_missing = False

        for state in selected_states:
            max_uptake_series = self.State_data.loc[
                (self.State_data['Sequence'] == pep) & (self.State_data['State'] == state), 'MaxUptake'
            ]
            if max_uptake_series.empty:
                remove_peptide_due_to_missing = True
                break
            max_uptake = max_uptake_series.iloc[0]

            uptake_norm_time = []

            for t in common_time_points:
                df_sub = self.State_data[
                    (self.State_data['Sequence'] == pep) &
                    (self.State_data['State'] == state) &
                    (self.State_data['Exposure'] == t)
                ]

                if df_sub.empty:
                    remove_peptide_due_to_missing = True
                    break  # no point continuing for this state

                uptake = df_sub['Uptake'].values[0]
                # norm_uptake = uptake / max_uptake  # commented out as in your original code
                norm_uptake = uptake 

                uptake_norm_time.append(norm_uptake)

            if remove_peptide_due_to_missing:
                break

            sum_uptake_state = sum(uptake_norm_time) / len(common_time_points)
            SumY.append(sum_uptake_state)
            TimeY.extend(uptake_norm_time)

        if remove_peptide_due_to_missing:
            peptides_to_remove.append(pep)
        else:
            if len(SumY) == len(selected_states):
                SumUptake.append(SumY)
                TimeUptake.append(TimeY)
            else:
                print(f"Length mismatch for peptide '{pep}': Expected {len(selected_states)} but got {len(SumY)}.")

    # --- 3. Remove peptides with missing data ---
    before_missing_removal = len(Clusters)
    Clusters = Clusters[~Clusters['Sequence'].isin(peptides_to_remove)]
    after_missing_removal = len(Clusters)
    print(f"Removed {before_missing_removal - after_missing_removal} peptides due to missing data during processing.")

    # --- 4. Add calculated columns here (SumUptake, TimeUptake, etc.) ---
    # Map selected states to column names for SumUptake
    sum_columns = {state: f'Sum uptake {state}' for state in selected_states}

    if len(SumUptake) == len(Clusters):
        for i, state in enumerate(selected_states):
            col_name = sum_columns[state]
            Clusters[col_name] = [uptake[i] for uptake in SumUptake]
    else:
        print(f"Warning: SumUptake length {len(SumUptake)} does not match Clusters length {len(Clusters)}")

    # Add normalized per-time-point columns
    timepoint_columns = []
    for state in selected_states:
        for t in common_time_points:
            timepoint_columns.append(f'Norm {state} t{t}')

    uptake_df = pd.DataFrame(TimeUptake, columns=timepoint_columns)
    Clusters = pd.concat([Clusters.reset_index(drop=True), uptake_df], axis=1)

    # Additional calculations for noneq_Apo and noneq_Eq if 3 states present
    if len(selected_states) >= 3:
        apo_state, eq_state, non_eq_state = selected_states[:3]
        apo_sum_col = sum_columns[apo_state]
        eq_sum_col = sum_columns[eq_state]
        noneq_sum_col = sum_columns[non_eq_state]

        if all(col in Clusters.columns for col in [apo_sum_col, eq_sum_col, noneq_sum_col]):
            Clusters['noneq_Apo'] = Clusters[noneq_sum_col] - Clusters[apo_sum_col]
            Clusters['noneq_Eq'] = Clusters[noneq_sum_col] - Clusters[eq_sum_col]

            Clusters['Norm_noneq_Apo'] = Clusters['noneq_Apo'] / Clusters['noneq_Apo'].abs().max()
            Clusters['Norm_noneq_Eq'] = Clusters['noneq_Eq'] / Clusters['noneq_Eq'].abs().max()

            # Store normalized summary using fake timepoint 1000000 for easy retrieval later
            Clusters['Norm_noneq_Apo_t1000000'] = Clusters['Norm_noneq_Apo']
            Clusters['Norm_noneq_Eq_t1000000'] = Clusters['Norm_noneq_Eq']

        for t in common_time_points:
            col_apo = f'Norm {apo_state} t{t}'
            col_eq = f'Norm {eq_state} t{t}'
            col_noneq = f'Norm {non_eq_state} t{t}'

            if all(c in Clusters.columns for c in [col_apo, col_eq, col_noneq]):
                Clusters[f'noneq_Apo_t{t}'] = Clusters[col_noneq] - Clusters[col_apo]
                Clusters[f'noneq_Eq_t{t}'] = Clusters[col_noneq] - Clusters[col_eq]

        for t in common_time_points:
            diff_apo_col = f'noneq_Apo_t{t}'
            diff_eq_col = f'noneq_Eq_t{t}'

            if diff_apo_col in Clusters.columns:
                max_val = Clusters[diff_apo_col].abs().max()
                if max_val != 0:
                    Clusters[f'Norm_noneq_Apo_t{t}'] = Clusters[diff_apo_col] / max_val

            if diff_eq_col in Clusters.columns:
                max_val = Clusters[diff_eq_col].abs().max()
                if max_val != 0:
                    Clusters[f'Norm_noneq_Eq_t{t}'] = Clusters[diff_eq_col] / max_val

    # --- 5. Flattening & averaging per amino acid ---

    Clusters_flat = Clusters.copy().reset_index(drop=True)
    import re
    # Step 1: Get all Norm_noneq_*_t{t} columns
    timepoint_cols = [col for col in Clusters_flat.columns if re.match(r'Norm_noneq_(Apo|Eq)_t\d+', col)]
    
    # Step 2: Set up base DataFrame for output
    df_out = pd.DataFrame({
        'Position': range(1, len(self.sequence) + 1),
        'AminoAcid': list(self.amino_acids)
    })
    
    # Step 3: Loop through each timepoint column and flatten it per AA
    for col in timepoint_cols:
        print(f"Processing column: {col}")
    
        # Temporary holders
        Norm_df = pd.DataFrame({'seq': list(self.sequence), 'AminoAcid': self.amino_acids})
        weights = pd.DataFrame({'seq': list(self.sequence), 'AminoAcid': self.amino_acids})
        Norm_df.index += 1
        weights.index += 1
    
        for j in range(len(Clusters_flat)):
            n1 = int(Clusters_flat.loc[j, 'Start'])
            n2 = int(Clusters_flat.loc[j, 'End'])
            seq = Clusters_flat.loc[j, 'Sequence']
            value = Clusters_flat.loc[j, col]
    
            P_count = seq.count('P')
            n_P = len(seq) - P_count - 1
            if n_P <= 0 or pd.isna(value):
                continue
    
            a = value / n_P
            pos_range = list(range(n1 + 1, n2 + 1))
    
            Norm_df.loc[pos_range, str(j)] = a
            weights.loc[pos_range, str(j)] = n_P
    
        Norm_df_2 = Norm_df.iloc[:, 2:].apply(pd.to_numeric, errors='coerce')
        weights_v2 = weights.iloc[:, 2:].apply(pd.to_numeric, errors='coerce')
        weights_sum = weights_v2.sum(axis=1).replace(0, np.nan)
    
        avg = Norm_df_2.multiply(weights_v2).sum(axis=1).div(weights_sum)
    
        # Add this averaged column to the final output
        df_out[col] = avg
        
        
    # Rename Norm_noneq_Apo_t1000000 and Norm_noneq_Eq_t1000000 to standard names for GUI compatibility
    if 'Norm_noneq_Apo_t1000000' in df_out.columns:
        df_out['Norm_noneq_Apo'] = df_out['Norm_noneq_Apo_t1000000']
    if 'Norm_noneq_Eq_t1000000' in df_out.columns:
        df_out['Norm_noneq_Eq'] = df_out['Norm_noneq_Eq_t1000000']

    # --- Normalize each per-timepoint column to its own max ---
    for col in df_out.columns:
        if col.startswith('Norm_noneq_') and col != 'Norm_noneq_Apo' and col != 'Norm_noneq_Eq':
            max_val = df_out[col].abs().max()
            if pd.notna(max_val) and max_val != 0:
                df_out[col] = df_out[col] / max_val
    
    # Also normalize the summary columns if present
    for summary_col in ['Norm_noneq_Apo', 'Norm_noneq_Eq']:
        if summary_col in df_out.columns:
            max_val = df_out[summary_col].abs().max()
            if pd.notna(max_val) and max_val != 0:
                df_out[summary_col] = df_out[summary_col] / max_val


        # Save all flattened per-AA values with timepoint columns
    flattened_file = os.path.join(Clusters_per_aa_folder, 'Clusters_per_aa.csv')
    df_out.to_csv(flattened_file, index=False)
    return df_out
    print(f"Flattened clusters with all timepoints saved to {flattened_file}")
    
    
    
    

def kmeans_and_plot_per_aa(self, num_clusters_input, Clusters_per_aa_folder, colors, selected_states):
  
    state_x, state_y = selected_states[0], selected_states[1]

    os.makedirs(os.path.join(self.outputFolder, "Clusters_per_aa"), exist_ok=True)

    # Read CSV robustly
    input_file = os.path.join(self.outputFolder, "Clusters_per_aa", 'Clusters_per_aa.csv')
    try:
        clusters_df = pd.read_csv(input_file, encoding='utf-8')
    except UnicodeDecodeError:
        clusters_df = pd.read_csv(input_file, encoding='latin1')

    # Drop rows with NaNs in measurement columns
    clusters_df = clusters_df.dropna(subset=[col for col in clusters_df.columns if 'Clusters_' not in col])

    # Select Apo columns and corresponding Eq columns
    timepoint_cols = sorted([col for col in clusters_df.columns if re.match(r'Norm_noneq_Apo_t\d+\.?\d*', col)])
    eq_cols = [col.replace("Apo", "Eq") for col in timepoint_cols]
    timepoints = [float(re.search(r't(\d+\.?\d*)', col).group(1)) for col in timepoint_cols]
    sorted_pairs = sorted(zip(timepoints, timepoint_cols, eq_cols), key=lambda x: x[0])
    
    
    
    if "Clusters per AA" not in self.kmeans_cluster_plots:
        self.kmeans_cluster_plots["Clusters per AA"] = []

    all_timepoints_df = []
    prev_centers = None
    state_plots = []

    for t, col_apo, col_eq in sorted_pairs:
        df_tp = clusters_df[[col_apo, col_eq]].copy()
        df_tp.rename(columns={col_apo: "Norm_noneq_Apo", col_eq: "Norm_noneq_Eq"}, inplace=True)

        # Run KMeans
        clustering_data = df_tp[["Norm_noneq_Apo", "Norm_noneq_Eq"]]
        kmeans = KMeans(n_clusters=num_clusters_input, random_state=10)
        clusters = kmeans.fit_predict(clustering_data)
        current_centers = kmeans.cluster_centers_

        # Align clusters with previous timepoint
        if prev_centers is None:
            aligned_labels = clusters
            cluster_color_map = {i: i for i in range(num_clusters_input)}
            prev_centers = current_centers.copy()
        else:
            cost_matrix = np.linalg.norm(prev_centers[:, np.newaxis] - current_centers[np.newaxis, :], axis=2)
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            cluster_color_map = {col_ind[i]: row_ind[i] for i in range(len(row_ind))}
            aligned_labels = np.array([cluster_color_map[label] for label in clusters])

            # Reorder centers
            aligned_centers = np.zeros_like(current_centers)
            for new_idx, old_idx in cluster_color_map.items():
                aligned_centers[old_idx] = current_centers[new_idx]
            prev_centers = aligned_centers.copy()

        # Add cluster info
        df_tp['cluster'] = aligned_labels
        df_tp['cen_x'] = df_tp['cluster'].map({i: prev_centers[i][0] for i in range(num_clusters_input)})
        df_tp['cen_y'] = df_tp['cluster'].map({i: prev_centers[i][1] for i in range(num_clusters_input)})
        df_tp['Clusters_names'] = df_tp['cluster'].astype(str)
        df_tp['Position'] = clusters_df['Position']
        df_tp['AminoAcid'] = clusters_df['AminoAcid']
        df_tp['Label'] = df_tp['AminoAcid'].astype(str) + ' (' + df_tp['Position'].astype(str) + ')'
        df_tp['Time'] = t
        all_timepoints_df.append(df_tp.copy())
        
        
        # Map timepoint label
        if int(t) == 1000000:
            label_time = "Summary"
        else:
            label_time = str(int(t))
        
        # ---------- Matplotlib plot ----------
        plt.figure(figsize=(15, 15))
        plt.rc('font', size=30)
        plt.rc('lines', linewidth=2)
        plt.scatter(df_tp['Norm_noneq_Apo'], df_tp['Norm_noneq_Eq'],
                    c=np.asarray(colors)[df_tp['cluster'].to_numpy()],
                    edgecolors='grey', s=450, alpha=0.35)

        for idx, row in df_tp.iterrows():
            plt.plot([row['Norm_noneq_Apo'], row['cen_x']],
                     [row['Norm_noneq_Eq'], row['cen_y']],
                     c='grey', alpha=0.1, linewidth=1)

        # Annotate cluster centers
        centers = np.array([df_tp[df_tp['cluster'] == i][['Norm_noneq_Apo', 'Norm_noneq_Eq']].mean().values
                            for i in range(num_clusters_input)])
        for i, (x, y) in enumerate(centers):
            plt.annotate(str(i), xy=(x, y),
                         bbox=dict(boxstyle="circle", pad=0.01, facecolor='white', alpha=0.5),
                         ha='center', va='center', size=35, weight='bold', color='slategrey')

        plt.axhline(0, color='grey', alpha=0.07)
        plt.axvline(0, color='grey', alpha=0.07)
        plt.xlim(-1.1, 1.1)
        plt.ylim(-1.1, 1.1)
        plt.xlabel(f'Difference from  {state_x}', fontsize=28)
        plt.ylabel(f'Difference from  {state_y}', fontsize=28)
        plt.title(f"K-means Clustering per amino acid (t = {label_time})", fontsize=28)
        plt.savefig(os.path.join(self.outputFolder, "Clusters_per_aa", f'Kmeans_t{label_time}.png'),
            bbox_inches='tight')
        plt.close()

        # ---------- Plotly Interactive ----------
        label_time = f"{int(t)} " if t != 1000000 else "summary"
        fig = px.scatter(df_tp,
                         x="Norm_noneq_Apo",
                         y="Norm_noneq_Eq",
                         color="Clusters_names",
                         text="AminoAcid",
                         size_max=18,
                         range_x=[-1.2, 1.2],
                         range_y=[-1.2, 1.2],
                         opacity=0.5,
                         width=800,
                         height=700,
                         color_discrete_map={str(i): colors[i % len(colors)] for i in range(num_clusters_input)},
                         labels={"Clusters_names": "Clusters"})

        fig.update_traces(marker_size=20, marker_line_color='grey', marker_line_width=0.7, textfont_size=9)
        positions = ['top left', 'bottom center', 'top right', 'middle left', 'top center', 'bottom left',
                     'middle center', 'bottom right', 'middle right']
        fig.update_traces(textposition=[positions[i % len(positions)] for i in range(len(df_tp))])

        fig.update_layout(
            xaxis_title=f'Difference from {state_x} ({label_time})',
            yaxis_title=f'Difference from {state_y} ({label_time})',
            font=dict(size=12, color='black'),
            plot_bgcolor="white",
            title=dict(text=f"<b>k-means Clustering per amino acid</b> – {label_time}", font=dict(size=12), x=0.0, xanchor='left'),
            margin=dict(l=1, r=1, t=20, b=1),
            legend_title_text='Cluster'
        )
        fig.update_xaxes(showline=True, linewidth=2, linecolor='black', mirror=True,
                         gridcolor='rgba(128,128,128,0.1)', zeroline=True, zerolinecolor='rgba(128,128,128,0.1)')
        fig.update_yaxes(showline=True, linewidth=2, linecolor='black', mirror=True,
                         gridcolor='rgba(128,128,128,0.1)', zeroline=True, zerolinecolor='rgba(128,128,128,0.1)')

        html_out = os.path.join(self.outputFolder, "Clusters_per_aa", f'Clusters_per_aa_t{int(t)}.html')
        fig.write_html(html_out)
        state_plots.append(fig)
        self.kmeans_cluster_plots["Clusters per AA"].append(fig)
        # After loop ends
    combined_df = pd.concat(all_timepoints_df, ignore_index=True)

    # Pivot to create a cluster matrix: rows = Position (AA), cols = timepoints, values = cluster ID
    # === Build cluster matrix manually ===
    # === Build cluster matrix manually ===
    cluster_matrix = pd.DataFrame()
    
    for df_tp in all_timepoints_df:
        t = int(df_tp['Time'].iloc[0])
        
        # Cluster column
        col_cluster = f'Clusters_{t}'
        cluster_matrix[col_cluster] = df_tp['cluster'].values
        
        # X/Y coordinate columns
        col_x = f'Norm_{state_x}_{t}'
        col_y = f'Norm_{state_y}_{t}'
        cluster_matrix[col_x] = df_tp['Norm_noneq_Apo'].values
        cluster_matrix[col_y] = df_tp['Norm_noneq_Eq'].values
    
    # Add identifiers
    cluster_matrix['Position'] = all_timepoints_df[0]['Position'].values
    cluster_matrix['AminoAcid'] = all_timepoints_df[0]['AminoAcid'].values
    
    # If MaxUptake exists, include it
    cols = (
        ['Position', 'AminoAcid'] +
        (['MaxUptake'] if 'MaxUptake' in cluster_matrix.columns else []) +
        [col for col in cluster_matrix.columns if col.startswith('Clusters_')] +
        [col for col in cluster_matrix.columns if col.startswith('Norm_')]
    )
    cluster_matrix = cluster_matrix[cols]
    
    # Save
    matrix_out = os.path.join(self.outputFolder, "Clusters_per_aa", "Clusters_per_aa_all_timepoints.csv")
    cluster_matrix.to_csv(matrix_out, index=False)
    print(f"✅ Clustering per-AA summary with coordinates saved: {matrix_out}")


  
    return all_timepoints_df, state_plots

   
def hierarchical_clustering_aa(self, num_clusters_input, Clusters_per_aa_folder):
   

    try:
        # Read per-amino-acid CSV
        clusters_csv_path = os.path.join(self.outputFolder, "Clusters_per_aa", 'Clusters_per_aa.csv')
        print(f"[debug] Reading per-AA CSV: {clusters_csv_path}")
        try:
            clusters_df = pd.read_csv(clusters_csv_path, encoding='utf-8')
        except UnicodeDecodeError as e:
            print(f"[debug] UTF-8 failed, trying latin1: {e}")
            clusters_df = pd.read_csv(clusters_csv_path, encoding='latin1')
        print(f"[debug] Per-AA CSV shape: {clusters_df.shape}")

        # Detect per-timepoint columns
        timepoint_cols = sorted([
            col for col in clusters_df.columns
            if re.match(r'Norm_noneq_Apo_t\d+\.?\d*', col)
        ])
        eq_cols = [col.replace("Apo", "Eq") for col in timepoint_cols]
        timepoints = [float(re.search(r't(\d+\.?\d*)', col).group(1)) for col in timepoint_cols]
        sorted_pairs = sorted(zip(timepoints, timepoint_cols, eq_cols), key=lambda x: x[0])

        self.hierarchical_timepoints = []
        self.hierarchical_figs_aa = []
        state_plots = []

        # Read cluster matrix once (all timepoints)
        cluster_matrix_path = os.path.join(self.outputFolder, "Clusters_per_aa", 'Clusters_per_aa_all_timepoints.csv')
        print(f"[debug] Reading cluster matrix CSV: {cluster_matrix_path}")
        try:
            cluster_matrix = pd.read_csv(cluster_matrix_path, encoding='utf-8')
        except UnicodeDecodeError as e:
            print(f"[debug] UTF-8 failed, trying latin1: {e}")
            cluster_matrix = pd.read_csv(cluster_matrix_path, encoding='latin1')
        print(f"[debug] Cluster matrix shape: {cluster_matrix.shape}")

        for t, col_apo, col_eq in sorted_pairs:
            df_tp = clusters_df[[col_apo, col_eq]].copy()
            df_tp = df_tp.rename(columns={col_apo: "Norm_noneq_Apo", col_eq: "Norm_noneq_Eq"}).dropna()

            if df_tp.empty:
                continue

            label_time = f"{int(t)}" if t != 1000000 else "summary"

            kmeans_col = f'Clusters_{int(t)}'
            if kmeans_col not in cluster_matrix.columns:
                continue

            df_tp['kmeans_cluster'] = cluster_matrix[kmeans_col].astype(int)
            df_tp = df_tp.dropna(subset=['kmeans_cluster'])

            x_all = df_tp[['Norm_noneq_Apo', 'Norm_noneq_Eq']].to_numpy()

            # Hierarchical clustering (Ward)
            linkage_all = linkage(x_all, method='ward', metric='euclidean')
            hierarchical_labels = fcluster(linkage_all, t=num_clusters_input, criterion='maxclust')

            # Pick one medoid per cluster
            truncated_rep_indices = []
            truncated_cluster_counts = {}
            for hcid in np.unique(hierarchical_labels):
                cluster_idx = np.where(hierarchical_labels == hcid)[0]
                cluster_points = x_all[cluster_idx]
                truncated_cluster_counts[hcid] = cluster_points.shape[0]
                centroid = cluster_points.mean(axis=0)
                medoid_idx = cluster_idx[np.argmin(np.linalg.norm(cluster_points - centroid, axis=1))]
                truncated_rep_indices.append(medoid_idx)

            x_truncated_final = x_all[truncated_rep_indices]
            linkage_final = linkage(x_truncated_final, method='ward', metric='euclidean')

            labels_truncated = [
                f"Cluster {hcid} ({truncated_cluster_counts[hcid]})"
                for hcid in np.unique(hierarchical_labels)
            ]

            fig = ff.create_dendrogram(
                x_truncated_final,
                orientation='bottom',
                labels=labels_truncated,
                linkagefun=lambda _: linkage_final
            )

            for trace in fig.data:
                trace.line.width = 5

            fig.update_layout(
                title=dict(
                    text=f"Hierarchical Clustering of amino acids – {label_time}",
                    font=dict(size=12),
                    x=0.0,
                    xanchor='left'
                ),
                width=550,
                height=500,
                margin=dict(l=1, r=1, b=1, t=20),
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(size=12, color='black'),
                xaxis=dict(
                    title='Cluster',
                    showgrid=True, gridcolor='lightgrey', showline=True,
                    linecolor='black', linewidth=2, mirror=True,
                    title_font=dict(size=12), tickfont=dict(size=10)
                ),
                yaxis=dict(
                    title='Distance',
                    showgrid=True, gridcolor='lightgrey', showline=True,
                    linecolor='black', linewidth=2, mirror=True,
                    title_standoff=15, title_font=dict(size=12), tickfont=dict(size=10)
                ),
            )

            state_plots.append(fig)
            self.hierarchical_timepoints.append(int(t))
            # inside your for loop, just after creating fig:
            save_base = f"hierarchical_clustering_aa_{label_time}"
            save_path_html = os.path.join(Clusters_per_aa_folder, save_base + ".html")
            save_path_png = os.path.join(Clusters_per_aa_folder, save_base + ".png")
            
            # Save interactive HTML
            fig.write_html(save_path_html)
            print(f"[INFO] Hierarchical clustering saved as HTML: {save_path_html}")

            
        self.hierarchical_figs_aa = state_plots

        # Update slider if present
        if hasattr(self, 'slider_hierarchical'):
            self.slider_hierarchical.setMaximum(len(self.hierarchical_figs_aa) - 1)
            self.slider_hierarchical.setValue(0)

        return state_plots

    except Exception:
        error_msg = "".join(traceback.format_exception(*sys.exc_info()))
        log_path = os.path.join(os.getcwd(), "error_log.txt")
        with open(log_path, "w") as f:
            f.write(error_msg)
        raise




def choose_colors_clusters(main_window):
    """
    Choose colors for a specified number of clusters in the main window.
    """
    num_clusters_input_text = main_window.num_clusters_input.text()

    try:
        num_clusters_input = int(num_clusters_input_text)
    except ValueError:
        print("Please enter a valid number for the clusters.")
        return

    main_window.cluster_colors = {}


    for cluster in range(1, num_clusters_input + 1):
        color = QColorDialog.getColor(initial=QColor(main_window.cluster_colors.get(cluster, 'white')))
        if color.isValid():
            main_window.cluster_colors[cluster] = color.name()
                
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
  
 
def import_pdb(main_window):
    # Implement the logic to open a file dialog and import a PDB file
    file_dialog = QFileDialog(main_window)
    file_dialog.setNameFilter("PDB Files (*.pdb)")
    file_dialog.setViewMode(QFileDialog.List)
    file_dialog.setAcceptMode(QFileDialog.AcceptOpen)
    if file_dialog.exec_():
        selected_files = file_dialog.selectedFiles()
        if selected_files:
            main_window.pdb_file_path = selected_files[0]






def export_to_pymol_aa(main_window, folder_path=None):
    """
    Export per-amino-acid cluster data to separate PyMOL scripts (.pml) 
    for each selected timepoint, with exact coloring and view settings.
    """
    import os, pandas as pd

    # Use provided folder_path or default output folder
    folder_path = folder_path or os.path.join(main_window.outputFolder, "Clusters_per_aa")
    os.makedirs(folder_path, exist_ok=True)
    csv_file = os.path.join(folder_path, 'Clusters_per_aa_all_timepoints.csv')

    if not os.path.exists(csv_file):
        print(f"[ERROR] CSV file not found: {csv_file}")
        return
    aa_df = pd.read_csv(csv_file)

    # Colors
    colors = list(main_window.cluster_colors.values())
    palette, color_map = convert_colors_to_palette(colors)

    # Selected timepoints
    selected_items = main_window.timepoint_list.selectedItems()
    selected_timepoints = [item.text() for item in selected_items]

    # Min/max for spectrum
    minimum = 0
    maximum = int(main_window.num_clusters_input.text()) - 1

    def hex_to_rgb(hex_color):
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    # Load PDB
    pdb_file = getattr(main_window, 'pdb_file_path', None)
    if not pdb_file:
        QMessageBox.warning(main_window, "PDB Missing", 
                        "No PDB file has been uploaded. Please select a PDB file before exporting to PyMOL.")
        return
    pdb_name = os.path.splitext(os.path.basename(pdb_file))[0]

    # Define colors once globally
    color_def_lines = []
    for letter, color in color_map.items():
        r, g, b = [c / 255 for c in hex_to_rgb(color)]
        color_def_lines.append(f"set_color {letter}, [{r}, {g}, {b}]")
    # Grey missing
    color_def_lines.append("set_color grey_missing, [0.6, 0.6, 0.6]")

    # Process each timepoint
    for time_label in selected_timepoints:
        cluster_col = f"Clusters_{time_label}"
        # Map Summary back to the numeric timepoint
        col_label = "1000000" if time_label == "Summary" else time_label
        cluster_col = f"Clusters_{col_label}"
        if cluster_col not in aa_df.columns:
            print(f"[WARNING] Column '{cluster_col}' not found in CSV")
            continue

        csv_time = aa_df[['Position', cluster_col]].dropna()
        empty_positions = set(range(1, int(aa_df['Position'].max()) + 1)) - set(csv_time['Position'].astype(int))

        obj_name = f"Clusters_{time_label}"
        pml_lines = []

        # Load PDB and set initial display
        pml_lines.append(f"load {pdb_file}, {obj_name}")
        pml_lines.append(f"alter {obj_name}, b=0")
        pml_lines.append(f"color white, {obj_name}")
        pml_lines.append("cartoon_transparency 0.75")
        pml_lines.append("ray_opaque_background 0")

        # Add color definitions
        pml_lines.extend(color_def_lines)

        # Apply cluster values
        for _, row in csv_time.iterrows():
            resi = int(row['Position'])
            cluster_id = int(row[cluster_col])
            pml_lines.append(f"alter {obj_name} and resi {resi}, b={cluster_id}")

        # Spectrum
        palette_str = ' '.join(color_map.keys())
        pml_lines.append(f"spectrum b, {palette_str}, {obj_name}, minimum={minimum}, maximum={maximum}, byres=1")

        # Grey missing residues
        for resi in empty_positions:
            pml_lines.append(f"color grey_missing, {obj_name} and resi {resi}")

        # Global PyMOL settings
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
            "zoom all"
        ])

        # Save PML script per timepoint
        pml_file = os.path.join(folder_path, f"Clusters_aa_{time_label}.pml")
        with open(pml_file, 'w') as f:
            f.write('\n'.join(pml_lines))
        print(f"[INFO] PyMOL script saved for time {time_label}: {pml_file}")


def export_to_pymol_peptide(main_window):
    

    csv_file = os.path.join(main_window.outputFolder, "Clusters_per_peptide", 'Clusters_per_peptide_all_timepoints.csv')

    # Extract colors from main_window.cluster_colors dictionary
    colors = list(main_window.cluster_colors.values())

    # Convert hexadecimal color codes to PyMOL palette and color map
    palette, color_map = convert_colors_to_palette(colors)

    minimum = 0
    maximum = int(main_window.num_clusters_input.text()) - 1

    # Read the input CSV file containing clusters data
    Pep_clusters = pd.read_csv(csv_file)

    selected_items = main_window.timepoint_list.selectedItems()
    selected_timepoints = [item.text() for item in selected_items]

    for time_label in selected_timepoints:
        cluster_col = f"Clusters_{time_label}"
        # Map Summary back to the numeric timepoint
        col_label = "1000000" if time_label == "Summary" else time_label
        cluster_col = f"Clusters_{col_label}"
        # Copy relevant columns and sort
        timepoint_df = Pep_clusters[['Start', 'End', 'MaxUptake', cluster_col]].copy()
        timepoint_df = timepoint_df.sort_values('MaxUptake', ascending=False)

        # Start building PML script
        pml_lines = []

        # Set cluster colors
        for letter, color in color_map.items():
            r, g, b = [component / 255 for component in hex_to_rgb(color)]
            pml_lines.append(f"set_color {letter}, [{r}, {g}, {b}]")

        # Load PDB
        if hasattr(main_window, 'pdb_file_path'):
            pdb_name = os.path.basename(main_window.pdb_file_path)
            pdb = os.path.splitext(pdb_name)[0]
            pml_lines.append(f"load {main_window.pdb_file_path}, {pdb}")
        else:
            QMessageBox.warning(main_window, "PDB Missing", 
                                "No PDB file has been uploaded. Please select a PDB file before exporting to PyMOL.")
            return
            

        # Initial coloring and settings
        pml_lines.append(f"color white, {pdb}")
        pml_lines.append("set cartoon_transparency, 0.75")
        pml_lines.append("set ray_opaque_background, 0")

        # Apply cluster B-factors
        for i in range(len(timepoint_df)):
            start = int(timepoint_df.iloc[i, 0])
            end = int(timepoint_df.iloc[i, 1])
            cluster_value = timepoint_df.iloc[i, 3]
            selection = f"{pdb} and resi {start}-{end}"
            pml_lines.append(f"alter {selection}, b={cluster_value}")

        # Apply spectrum coloring
        pml_lines.append(f"spectrum b, {palette}, {pdb}, minimum={minimum}, maximum={maximum}, byres=1")

        # Missing coverage in grey
        pml_lines.append("set_color grey_missing, [0.6, 0.6, 0.6]")

        # Collect all covered residues
        covered_residues = set()
        for _, row in timepoint_df.iterrows():
            covered_residues.update(range(int(row['Start']), int(row['End']) + 1))

        # Determine uncovered residues
        max_residue = int(Pep_clusters['End'].max())
        uncovered_residues = set(range(1, max_residue + 1)) - covered_residues

        # Apply grey color to missing residues
        for resi in uncovered_residues:
            pml_lines.append(f"alter {pdb} and resi {resi}, b=-1")
        pml_lines.append(f"color grey_missing, {pdb} and b=-1")

        # Optional PyMOL settings
        settings = [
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
            "set ambient_occlusion_smooth, 5"
        ]
        pml_lines.extend(settings)

        # Save PML
        pml_file = os.path.join(main_window.outputFolder, "Clusters_per_peptide", f"Clusters_peptide_{time_label}.pml")
        with open(pml_file, 'w') as f:
            f.write("\n".join(pml_lines))

        print(f"PML script saved: {pml_file}")






##### FUNCTIONS FOR TRAJECTORY#####


def plot_peptide_trajectory(self, peptide_ids, selected_states):
    import os
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import math
    import plotly.express as px
    
    
    if len(selected_states) >= 2:
        state_x, state_y = selected_states[0], selected_states[1]
    else:
        raise ValueError("At least two states must be selected for clustering")

    
    df = pd.read_csv(self.clusters_per_pep_path)
    print(f"Peptide path: {self.clusters_per_pep_path}")
    
    
    # If it's a string, or a list with one string element that needs splitting
    if isinstance(peptide_ids, str):
        peptide_ids = [p.strip() for p in peptide_ids.replace(';', ',').split(',') if p.strip()]
    elif isinstance(peptide_ids, list) and len(peptide_ids) == 1 and isinstance(peptide_ids[0], str):
        peptide_ids = [p.strip() for p in peptide_ids[0].replace(';', ',').split(',') if p.strip()]


    
    # Verify all peptides exist, warn if not
    missing = []
    for pid in peptide_ids:
        idx = (df['Start'].astype(str) + '-' + df['End'].astype(str)) == pid
        if not idx.any():
            missing.append(pid)
    if missing:
        #QMessageBox.warning(self, "Not Found", f"Peptide ID(s) not found: {', '.join(missing)}")
        # Remove missing peptides from list
        peptide_ids = [pid for pid in peptide_ids if pid not in missing]
    if not peptide_ids:
        return

    # Prepare peptide rows dict for quick access
    peptide_rows = {}
    for pid in peptide_ids:
        idx = (df['Start'].astype(str) + '-' + df['End'].astype(str)) == pid
        peptide_rows[pid] = df.loc[idx].iloc[0]


    apo_cols = [col for col in df.columns if col.startswith("Norm_noneq_Apo_t")]
    eq_cols = [col for col in df.columns if col.startswith("Norm_noneq_Eq_t")]

    def parse_time(col):
        return float(col.split("_t")[-1])

    apo_times = {parse_time(col): col for col in apo_cols}
    eq_times = {parse_time(col): col for col in eq_cols}
    common_times = sorted(set(apo_times.keys()) & set(eq_times.keys()))

    n = len(common_times)
    cols = 1
    rows = math.ceil(n / cols)
    subplot_titles = [f"{int(round(t))}" for t in common_times]

    fig = make_subplots(rows=rows, cols=cols, subplot_titles=subplot_titles,
                        horizontal_spacing=0.05, vertical_spacing=0.05)
    for annotation in fig['layout']['annotations']:
        annotation['font'] = dict(size=10)  # sm
        
        
        
        
    colors = px.colors.qualitative.Safe
    if len(peptide_ids) > len(colors):
        import itertools
        colors = list(itertools.islice(itertools.cycle(colors), len(peptide_ids)))
    else:
        colors = colors[:len(peptide_ids)]

    peptide_rows = {pid: df.loc[(df['Start'].astype(str) + '-' + df['End'].astype(str)) == pid].iloc[0]
                    for pid in peptide_ids}

    for i, t in enumerate(common_times):
        row_idx = i // cols + 1
        col_idx = i % cols + 1
        apo_col = apo_times[t]
        eq_col = eq_times[t]

        # Background grey dots for all peptides
        temp_df = df[[apo_col, eq_col]].dropna()
        fig.add_trace(go.Scatter(
            x=temp_df[apo_col],
            y=temp_df[eq_col],
            mode='markers',
            marker=dict(color='lightgrey', size=6),
            opacity=0.5,
            showlegend=False,
            hoverinfo='skip'
        ), row=row_idx, col=col_idx)

        # Add each selected peptide as colored points
        for pid, color in zip(peptide_ids, colors):
            row = peptide_rows[pid]
            apo_val = row[apo_col]
            eq_val = row[eq_col]
            if pd.notna(apo_val) and pd.notna(eq_val):
                fig.add_trace(go.Scatter(
                    x=[apo_val],
                    y=[eq_val],
                    mode='markers+text',
                    text=[f"{pid}"],
                    textposition='top center',
                    marker=dict(color=color, size=10, line=dict(width=1, color='black')),
                    name=pid,
                    showlegend=False
                ), row=row_idx, col=col_idx)

        fig.update_xaxes(title=dict(text=f"Difference from {state_x}", font=dict(size=11, color='black')),range=[-1.2, 1.2], row=row_idx, col=col_idx,
                         showline=True, linewidth=1, linecolor='black', mirror=True,
                         gridcolor='rgba(128,128,128,0.1)', zeroline=True, zerolinecolor='rgba(128,128,128,0.1)')
        fig.update_yaxes(title=dict(text=f"Difference from {state_y}", font=dict(size=11, color='black')),range=[-1.2, 1.2], row=row_idx, col=col_idx,
                         showline=True, linewidth=1, linecolor='black', mirror=True,
                         gridcolor='rgba(128,128,128,0.1)', zeroline=True, zerolinecolor='rgba(128,128,128,0.1)')

    fig.update_layout(
        title=dict(text=f"Trajectory per Timepoint for Peptides: {', '.join(peptide_ids)}",
                   font=dict(size=12, color='black',family="Arial Black")),
        
        height=370 * rows,
        width=370 * cols,
        plot_bgcolor='white',
        margin=dict(l=1, r=1, t=60, b=1),
        font=dict(size=12, color='black')
    )
    
    
    # Generate the summary plot
    fig_summary = plot_summary_trajectory(self, peptide_ids, selected_states)

    # Save plots
    save_dir = os.path.join(os.path.dirname(self.clusters_per_pep_path), "Peptide_Trajectories")
    os.makedirs(save_dir, exist_ok=True)

    filename = "Trajectory_subplots_.html"
    save_path = os.path.join(save_dir, filename)
    fig.write_html(save_path)

    filename2 = "Summary.html"
    save_path2 = os.path.join(save_dir, filename2)
    fig_summary.write_html(save_path2)

    return fig, fig_summary


    

def plot_summary_trajectory(self, peptide_ids, selected_states):
    import os
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.express as px
    from matplotlib.colors import to_rgb, to_hex
    import numpy as np
    import re
    
    
    if len(selected_states) >= 2:
        state_x, state_y = selected_states[0], selected_states[1]
    else:
        raise ValueError("At least two states must be selected for clustering")
        
        
    df = pd.read_csv(self.clusters_per_pep_path)
    
    print(f"Peptide path: {self.clusters_per_pep_path}")
    
    # Process peptide_ids as before
    if isinstance(peptide_ids, str):
        peptide_ids = [p.strip() for p in peptide_ids.replace(';', ',').split(',') if p.strip()]
    elif isinstance(peptide_ids, list) and len(peptide_ids) == 1 and isinstance(peptide_ids[0], str):
        peptide_ids = [p.strip() for p in peptide_ids[0].replace(';', ',').split(',') if p.strip()]
    
    missing = []
    for pid in peptide_ids:
        idx = (df['Start'].astype(str) + '-' + df['End'].astype(str)) == pid
        if not idx.any():
            missing.append(pid)
    if missing:
        peptide_ids = [pid for pid in peptide_ids if pid not in missing]
    if not peptide_ids:
        return

    peptide_rows = {}
    for pid in peptide_ids:
        idx = (df['Start'].astype(str) + '-' + df['End'].astype(str)) == pid
        peptide_rows[pid] = df.loc[idx].iloc[0]

    apo_cols = [col for col in df.columns if col.startswith("Norm_noneq_Apo_t")]
    eq_cols = [col for col in df.columns if col.startswith("Norm_noneq_Eq_t")]

    def parse_time(col):
        return float(col.split("_t")[-1])

    apo_times = {parse_time(col): col for col in apo_cols}
    eq_times = {parse_time(col): col for col in eq_cols}
    common_times = sorted(set(apo_times.keys()) & set(eq_times.keys()))

    fig = go.Figure()

    def lighten_color(color, amount=0.5):
        c = np.array(to_rgb(color))
        white = np.array([1, 1, 1])
        return to_hex(c + (white - c) * amount)

    def rgb_to_hex(rgb_string):
        nums = re.findall(r'\d+', rgb_string)
        r, g, b = map(int, nums)
        return '#{:02x}{:02x}{:02x}'.format(r, g, b)

    # Background peptides in grey (no legend)
    for idx, row in df.iterrows():
        x_vals_bg = []
        y_vals_bg = []
        for t in common_times:
            apo_val = row.get(apo_times[t], None)
            eq_val = row.get(eq_times[t], None)
            if pd.notna(apo_val) and pd.notna(eq_val):
                x_vals_bg.append(apo_val)
                y_vals_bg.append(eq_val)
        if len(x_vals_bg) > 0:
            fig.add_trace(go.Scatter(
                x=x_vals_bg,
                y=y_vals_bg,
                mode='markers',
                marker=dict(color='lightgrey', size=6),
                showlegend=False,
                opacity=0.3,
                hoverinfo='skip'
            ))

    colors = px.colors.qualitative.Safe
    if len(peptide_ids) > len(colors):
        import itertools
        colors = list(itertools.islice(itertools.cycle(colors), len(peptide_ids)))
    else:
        colors = colors[:len(peptide_ids)]

    # Plot selected peptides with legend shown only once per peptide
    for pid, base_color in zip(peptide_ids, colors):
        if isinstance(base_color, str) and base_color.startswith('rgb'):
            base_color = rgb_to_hex(base_color)
        row = peptide_rows[pid]
        x_vals, y_vals, labels = [], [], []
        for t in common_times:
            apo_val = row[apo_times[t]]
            eq_val = row[eq_times[t]]
            if pd.notna(apo_val) and pd.notna(eq_val):
                x_vals.append(apo_val)
                y_vals.append(eq_val)
                labels.append(str(int(round(t))))

        # Add one scatter trace for legend, without text, for legend item
        fig.add_trace(go.Scatter(
            x=[x_vals[0]],
            y=[y_vals[0]],
            mode='markers',
            marker=dict(color=base_color, size=10, line=dict(width=0.3, color='black')),
            name=pid,
            showlegend=True,
            hoverinfo='skip'
        ))

        # Plot points with text but hide legend to avoid duplicates
        for j in range(len(x_vals)):
            shade = 0.8 * (1 - j / (len(x_vals) - 1)) if len(x_vals) > 1 else 0
            point_color = lighten_color(base_color, amount=shade)
            fig.add_trace(go.Scatter(
                x=[x_vals[j]],
                y=[y_vals[j]],
                mode='markers',
                
                textposition='top center',
                marker=dict(color=point_color, size=10, line=dict(width=0.3, color='black')),
                showlegend=False,
                hovertemplate=f"Peptide: {pid}<br>t: {labels[j]}<br>Apo: {x_vals[j]:.2f}<br>Eq: {y_vals[j]:.2f}<extra></extra>"
            ))

        # Draw arrows using annotations for each peptide
        for i in range(len(x_vals) - 1):
            fig.add_annotation(
                x=x_vals[i+1],  # arrow head
                y=y_vals[i+1],
                ax=x_vals[i],   # arrow tail
                ay=y_vals[i],
                xref='x',
                yref='y',
                axref='x',
                ayref='y',
                showarrow=True,
                arrowhead=3,
                arrowsize=1,
                arrowwidth=2,
                arrowcolor=base_color,
                opacity=0.8,
                standoff=2,
            )

    # Layout with legend bottom-right
    fig.update_layout(
        title=dict(text=f"Summary Trajectory", font=dict(size=12, color='black',family="Arial Black")),
        xaxis=dict(
            title=f"Difference from {state_x}",
            range=[-1.2, 1.2],
            showline=True,
            linewidth=1,
            linecolor='black',
            mirror=True,
            showgrid=True,
            gridcolor='rgba(128,128,128,0.1)',
            zeroline=True,
            zerolinecolor='rgba(128,128,128,0.1)'
        ),
        yaxis=dict(
            title=f"Difference from {state_y}",
            range=[-1.2, 1.2],
            showgrid=True,
            showline=True,
            linewidth=1,
            linecolor='black',
            mirror=True,
            gridcolor='rgba(128,128,128,0.1)',
            zeroline=True,
            zerolinecolor='rgba(128,128,128,0.1)'
        ),
        plot_bgcolor='white',
        height=790,
        width=790,
        margin=dict(l=50, r=10, t=40, b=40),
        showlegend=True,
        legend=dict(
            y=0,          # bottom
            yanchor='bottom',
            x=1,          # right side
            xanchor='right',
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=10),
            orientation='v'  # vertical list
        )
    )

    return fig




